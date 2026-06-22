# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 19:43:55 2025

@author: joker
"""

import jax
import jax.numpy as jnp
from functools import partial

from jaxtnf.GeneralFunctions import matmul_fast
#from jaxtnf.DGSEM1DClass import Mesh1D
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver
from jaxtnf.spatial_solvers.riemann_solvers import DICT_RIEMANN_SOLVER
from jaxtnf.spatial_solvers.riemann_solvers.riemannsolver import RiemannSolver

class Burgers(SpatialSolver):
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        super().__init__(mesh, info_equ, fluid_properties, boundary_condition, numerical_setup)
        
        self.riemann_solver   : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver](self.info_equ, self.fluid_properties)
        self.riemann_solver_v : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver_v](self.info_equ, self.fluid_properties)
        
        # Initialize compiled methods after all regular methods are defined
        self._initialize_compiled_methods()
        
    # compute convection flux of burgres (0.5*q^2)
    def convectionflux(self, Q:jax.Array) -> jax.Array:
        return 0.5*jnp.square(Q)
    
    # compute diffusion flux of burgres ( - \niu*\frac{\partial q}{\partial x})
    def diffusionflux(self, G:jax.Array) -> jax.Array:
        dynamic_viscosity = self.fluid_properties.dynamic_viscosity
        J = self.mesh.J
        return dynamic_viscosity * J * G
    
    # compute total flux       
    def totalflux(self, Q:jax.Array, G:jax.Array)-> jax.Array:
        return self.convectionflux(Q) - self.diffusionflux(G)
    
    def _initialize_compiled_methods(self):
        """Initialize JIT-compiled methods after instance is fully setup"""
        # Create non-bound versions of methods to avoid self as static arg
        # compute convection flux of burgres (0.5*q^2)
        def convectionflux_fn( Q:jax.Array) -> jax.Array:
            return 0.5*jnp.square(Q)
        
        # compute diffusion flux of burgres ( - \niu*\frac{\partial q}{\partial x})
        def diffusionflux_fn( G:jax.Array) -> jax.Array:
            dynamic_viscosity = self.fluid_properties.dynamic_viscosity
            J = self.mesh.J
            return dynamic_viscosity * J * G
        
        # Compile the batched versions
        self.convectionflux_batched = jax.jit(
            jax.vmap(convectionflux_fn, in_axes=0)
        )
    
        self.diffusionflux_batched = jax.jit(
            jax.vmap(diffusionflux_fn, in_axes=0)
        )
    
        self.totalflux_batched = jax.jit(
            lambda Q, G: self.convectionflux_batched(Q) - self.diffusionflux_batched(G)
        )
    
    @partial(jax.jit, static_argnums=(0))
    def computetimederivative(self, Q:jax.Array, t: float) -> jax.Array:
        
        """
        Compute the time derivative of Q, dQ/dt, at all nodes.
        
        Parameters:
            (e : self.no_elements, f: self.no_faces, v : self.equ_info.n_eq, n : self.no_nodes)
            Name        |   Type    |  Shape  | Description
            Solution variables:
            Q           (jax.Array)  (e,v,n) : 3D array storing the variables on all nodes.
            Qdot        (jax.Array)  (e,v,n) : dQ/dt on all nodes.
            Q_L_ini     (jax.Array)  (f,v)   : Initial LEFT  values attached to faces before computing the numerical flux. 
            Q_R_ini     (jax.Array)  (f,v)   : Initial RIGHT values attached to faces before computing the numerical flux. 
            Q_ext_L     (jax.Array)  (v,)    : LEFT  values of the first faces  for exposing boundary condition.
            Q_ext_R     (jax.Array)  (v,)    : RIGHT values of the last faces  for exposing boundary condition.
            Q_L         (jax.Array)  (f,v)   : LEFT  values attached to faces after computing the numerical flux. 
            Q_R         (jax.Array)  (f,v)   : RIGHT values attached to faces after computing the numerical flux.
            Flux variables:
            F_vis       (jax.Array)  (e,v,n) : Viscous flux at all nodes.
            F_vis_L_ini (jax.Array)  (f,v)   : Initial LEFT  viscous flux attached to faces before computing the numerical flux. 
            F_vis_R_ini (jax.Array)  (f,v)   : Initial RIGHT viscous flux attached to faces before computing the numerical flux. 
            F_vis_ext_L (jax.Array)  (v,)    : LEFT  viscous flux of the first faces  for exposing boundary condition.
            F_vis_ext_R (jax.Array)  (v,)    : RIGHT viscous flux of the last faces  for exposing boundary condition.
            F_vis_L     (jax.Array)  (f,v)   : LEFT  viscous flux attached to faces after computing the numerical flux
            F_vis_L     (jax.Array)  (f,v)   : RIGHT  viscous flux attached to faces after computing the numerical flux
            F_inv       (jax.Array)  (e,v,n) : Inviscid flux on all nodes.
            F_inv_L     (jax.Array)  (f,v)   : LEFT  inviscid numerical flux on all faces.
            F_inv_R     (jax.Array)  (f,v)   : RIGHT inviscid numerical flux on all faces.
            F           (jax.Array)  (e,v,n) : Total flux on all nodes.
            F_L         (jax.Array)  (e,v,n) : LEFT  total flux on all faces.
            F_R         (jax.Array)  (e,v,n) : RIGHT total flux on all faces.

        Returns:
            Qdot (jax.Array): Time derivative of Q, dQ/dt, at all nodes.
        """
        
        no_eles    = self.mesh.no_elements
        no_faces   = self.mesh.no_faces
        no_nodes   = self.mesh.no_nodes
        weights    = self.mesh.dG.weights
        DD         = self.mesh.dG.DD
        l_L        = self.mesh.dG.l_L  # Left interpolation weights
        l_R        = self.mesh.dG.l_R  # Right interpolation weights
        # used for matrix multiplication
        l_L_extend = self.mesh.dG.l_L.reshape(1, -1)                         # Shape: (1, n)
        l_R_extend = self.mesh.dG.l_R.reshape(1, -1)                         # Shape: (1, n)
        dx_ele     = self.mesh.dx_ele
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables

        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================   
        
        # start_time1 = time.time()  # Record start time
        
        Q_L_ini = jnp.zeros((no_faces, no_eqs))         # LEFT  value of Q_ini on all faces
        Q_R_ini = jnp.zeros((no_faces, no_eqs))         # RIGHT  value of Q_ini on all faces
        Q_L_ini = Q_L_ini.at[1:,:].set(matmul_fast(Q.reshape(-1,no_nodes), l_R).reshape(no_eles, no_eqs))  
        Q_R_ini = Q_R_ini.at[:-1,:].set(matmul_fast(Q.reshape(-1,no_nodes), l_L).reshape(no_eles, no_eqs))

        #end_time1 = time.time()  # Record start time
        #print("1:", end_time1 - start_time1 )
        
        #   ==============================================================
        #   || Expose Boundary condition for Q (periodic and dirichlet) ||
        #   ==============================================================
        
        #start_time2 = time.time()  # Record start time

        if any("periodic" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            Q_ext_L, Q_ext_R = self.boundary_condition.ExternalState_Q( Q_R_ini[-1,:], Q_L_ini[0,:], t)
            Q_L_ini = Q_L_ini.at[0,:].set(Q_ext_L)
            Q_R_ini = Q_L_ini.at[-1,:].set(Q_ext_R)
        
        #end_time2 = time.time()  # Record start time
        #print("2:", end_time2 - start_time2 )
        #start_time3 = time.time()  # Record start time
        
        # Compute the Q on the interfaces using averaged face values
        Q_L = self.riemann_solver_v.compute_numerical_flux(Q_L_ini, Q_R_ini)
        Q_R = -1.0 * Q_L
        
        #end_time3 = time.time()  # Record start time
        #print("3:", end_time3 - start_time3 )
        #start_time4 = time.time()  # Record start time
                      
        # Compute the 
        Q_flatten = Q.reshape(-1, no_nodes)
        F_vis_flatten = matmul_fast(DD.T, Q_flatten.T)
        F_vis = F_vis_flatten.T.reshape(no_eles, no_eqs, no_nodes)
        # Reshape for broadcasting
        Q_L_extend = Q_L[1:,:].reshape(-1, 1)                      # Shape: (e*v, 1)
        Q_R_extend = Q_R[:-1,:].reshape(-1, 1)                     # Shape: (e*v, 1)
        #Compute the contribution of face values
        add_term = (matmul_fast(Q_R_extend , l_L_extend) + matmul_fast(Q_L_extend , l_R_extend)) / weights
        F_vis = F_vis.at[:,:,:].add(add_term.reshape(no_eles, no_eqs, no_nodes))
         
        #end_time4 = time.time()  # Record start time
        #print("4:", end_time4 - start_time4 )
        
        #   ===============================================================
        #   || Interpolate the rQ/rx on the LEFT and RIGHT element faces ||
        #   =============================================================== 
        
        #start_time5 = time.time()  # Record start time
        
        F_vis_L_ini = jnp.zeros((no_faces, no_eqs))         # LEFT  value of F on all faces
        F_vis_R_ini = jnp.zeros((no_faces, no_eqs))         # RIGHT value of F on all faces
        F_vis_L_ini = F_vis_L_ini.at[1:,:].set(matmul_fast(F_vis.reshape(-1,no_nodes), l_R).reshape(no_eles, no_eqs))  
        F_vis_R_ini = F_vis_R_ini.at[:-1,:].set(matmul_fast(F_vis.reshape(-1,no_nodes), l_L).reshape(no_eles, no_eqs))
        
        #print(f"{F_vis_L_ini[1,0]:.17f}")
        
        #end_time5 = time.time()  # Record start time
        #print("5:", end_time5 - start_time5 )
        
        #   ==============================================================
        #   || Compute the inviscid numerical flux using Riemann solver ||
        #   ==============================================================
        
        #start_time6 = time.time()  # Record start time
            
        # Compute the inviscid numerical flux using Riemann solver
        F_inv_L = self.riemann_solver.compute_numerical_flux(Q_L_ini, Q_R_ini)
        F_inv_R = -1.0 * F_inv_L
        
        #end_time6 = time.time()  # Record start time
        #print("6:", end_time6 - start_time6 )
        
        #start_time7 = time.time()  # Record start time
        
        #   ================================================================
        #   || Expose Boundary condition for rQ/rx (periodic and neumann) ||
        #   ================================================================
        
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "neumann" in self.boundary_condition.types[variable].values() for variable in variables):
            F_vis_ext_L, F_vis_ext_R = self.boundary_condition.ExternalState_rQrx(F_vis_L_ini[-1,:], F_vis_R_ini[0,:], t)
            F_vis_L_ini = F_vis_L_ini.at[0,:].set(F_vis_ext_L)
            F_vis_R_ini = F_vis_L_ini.at[-1,:].set(F_vis_ext_R)
            
        #end_time7 = time.time()  # Record start time
        #print("7:", end_time7 - start_time7 )
        #start_time8 = time.time()  # Record start time

        #   =============================================================               
        #   || Compute the viscous numerical flux using Riemann solver ||
        #   =============================================================
        
        F_vis_L =  self.riemann_solver_v.compute_numerical_flux(F_vis_L_ini,F_vis_R_ini)
        F_vis_R = -1.0 * F_vis_L
        
        #end_time8 = time.time()  # Record start time
        #print("8:", end_time8 - start_time8 )
        #start_time9 = time.time()  # Record start time

        #  Compute the total numerical flux (only for burgers)
        # On faces
        #F_inv = 0.5*jnp.square(Q)
        
        # On nodes
        F   = self.totalflux_batched(Q, F_vis)
        F_L = F_inv_L - self.diffusionflux_batched( F_vis_L)
        F_R = F_inv_R - self.diffusionflux_batched( F_vis_R)
        
        # F_L = F_inv_L - self.mesh.equ_info.eq_para[-1] * self.mesh.J * F_vis_L
        # F_R = F_inv_R - self.mesh.equ_info.eq_para[-1] * self.mesh.J * F_vis_R
        # F   = F_inv   - self.mesh.equ_info.eq_para[-1] * self.mesh.J * F_vis

        #end_time9 = time.time()  # Record start time
        #print("9:", end_time9 - start_time9 )
        #start_time10 = time.time()  # Record start time
        
        #  Compute the time derivatives of nodes of Q [self.Qdot]
        F_flatten = F.reshape(-1,no_nodes)
        Qdot_flatten = matmul_fast(DD.T, F_flatten.T)
        Qdot = Qdot_flatten.T.reshape(no_eles, no_eqs, no_nodes)
      
        # Reshape for broadcasting
        F_L_extend = F_L[1:,:].reshape(-1, 1)    # Shape: (e, v, 1)
        F_R_extend = F_R[:-1,:].reshape(-1, 1)   # Shape: (e, v, 1)
        #Compute the contribution of face values
        add_term = (matmul_fast(F_R_extend , l_L_extend) + matmul_fast(F_L_extend , l_R_extend)) / weights
        Qdot = Qdot.at[:,:,:].add(add_term.reshape(no_eles, no_eqs, no_nodes)) # Shape: (e, v, n)
        Qdot = Qdot.at[:,:,:].set(-2 * Qdot / dx_ele.reshape(no_eles, 1, 1))
        
        #end_time10 = time.time()  # Record start time
        #print("10:", end_time10 - start_time10 )
        
        
        
        return Qdot