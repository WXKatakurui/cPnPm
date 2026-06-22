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
from jaxtnf.spatial_solvers.reconstructors.reconstructor import Reconstructor

from jaxtnf.spatial_solvers.reconstructors import DICT_RECONSTRUCTORS

class Euler(SpatialSolver):
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        super().__init__(mesh, info_equ, fluid_properties, boundary_condition, numerical_setup)
        
        self.riemann_solver   : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver](self.info_equ, self.fluid_properties)
        #self.riemann_solver_v : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver_v](self.info_equ, self.fluid_properties)
        
        # Initialize compiled methods after all regular methods are defined
        #self._initialize_compiled_methods()
        
        self.gamma = self.fluid_properties.specific_heat_ratio
        
        self.reconstructor    : Reconstructor = DICT_RECONSTRUCTORS["projection_ls"](self.mesh.dG)
        
    #----------------------------------------------------------------------------------
    # functions only defined in Euler
    
    @partial(jax.jit, static_argnums=(0))
    def cons_to_prim_nodes(self, Q:jax.Array)-> jax.Array:
        """Transfer conservative variables Q to primitive variables W on all nodes
        """
        rho = Q[:, 0, :]                     
        u = Q[:, 1, :] / rho                  
        E = Q[:, 2, :]                        
        p = (self.gamma - 1.0) * (E - 0.5 * rho * jnp.square(u)) 
        
        W = jnp.stack([rho, u, p], axis=1)
        
        return W
    
    @partial(jax.jit, static_argnums=(0))
    def cons_to_prim_faces(self, Q:jax.Array)-> jax.Array:
        """Transfer conservative variables Q to primitive variables W on all faces
        """
        rho = Q[:, 0]                     
        u = Q[:, 1] / rho                  
        E = Q[:, 2]                        
        p = (self.gamma - 1.0) * (E - 0.5 * rho * jnp.square(u)) 
        
        W = jnp.stack([rho, u, p], axis=1)
        
        return W
    
    @partial(jax.jit, static_argnums=(0))
    def cons_to_prim_point(self, Q:jax.Array)-> jax.Array:
        """Transfer conservative variables Q to primitive variables W on single point
        """
        rho = Q[0]                     
        u = Q[1] / rho                  
        E = Q[2]                        
        p = (self.gamma - 1.0) * (E - 0.5 * rho * jnp.square(u)) 
        
        W = jnp.array([rho, u, p])
        
        return W
    
    @partial(jax.jit, static_argnums=(0))
    def prim_to_cons_nodes(self, W:jax.Array)-> jax.Array:
        """Transfer primitive variables W to conservative variables Q on all nodes
        """
        rho = W[:, 0, :]                     
        u = W[:, 1, :]                 
        p = W[:, 2, :]   

        rhou = rho * u        
        E = p / (self.gamma - 1.0) + 0.5 * rho * jnp.square(u)             
        
        Q = jnp.stack([rho, rhou, E], axis=1)
        
        return Q
    
    @partial(jax.jit, static_argnums=(0))
    def prim_to_cons_faces(self, W:jax.Array)-> jax.Array:
        """Transfer primitive variables W to conservative variables Q on all faces
        """
        rho = W[:, 0]                     
        u = W[:, 1]                 
        p = W[:, 2]   

        rhou = rho * u        
        E = p / (self.gamma - 1.0) + 0.5 * rho * jnp.square(u)             
        
        Q = jnp.stack([rho, rhou, E], axis=1)
        
        return Q 
    
    @partial(jax.jit, static_argnums=(0))
    def prim_to_cons_point(self, W:jax.Array)-> jax.Array:
        """Transfer primitive variables W to conservative variables Q on single point
        """
        rho = W[0]                     
        u = W[1]                 
        p = W[2]   

        rhou = rho * u        
        E = p / (self.gamma - 1.0) + 0.5 * rho * jnp.square(u)             
        
        Q = jnp.array([rho, rhou, E])
        
        return Q
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_nodes(self, Q:jax.Array) -> jax.Array:
        """Compute convection flux of euler 
        """
        rho = Q[:, 0, :]                                            # Density (ρ)
        u = Q[:, 1, :] / rho                                        # Velocity (u)
        E = Q[:, 2, :]                                              # Total energy (E)
        p = (self.gamma - 1.0) * (E - 0.5 * rho * jnp.square(u))    # Pressure (p)
        
        flux_rho = rho * u                                  # ρu
        flux_momentum = rho * u**2 + p                      # ρu² + p
        flux_energy = u * (E + p)                           # u(E + p)

        return jnp.stack([flux_rho, flux_momentum, flux_energy], axis=1)
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_faces(self, Q:jax.Array) -> jax.Array:
        """Compute convection flux of euler 
        """
        rho = Q[:, 0]                                            # Density (ρ)
        u = Q[:, 1] / rho                                        # Velocity (u)
        E = Q[:, 2]                                              # Total energy (E)
        p = (self.gamma - 1.0) * (E - 0.5 * rho * jnp.square(u))    # Pressure (p)
        
        flux_rho = rho * u                                  # ρu
        flux_momentum = rho * u**2 + p                      # ρu² + p
        flux_energy = u * (E + p)                           # u(E + p)

        return jnp.stack([flux_rho, flux_momentum, flux_energy], axis=1)
        
   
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
        weights    = self.mesh.dG.w
        DD         = self.mesh.dG.DD
        l_L        = self.mesh.dG.l_L  # Left interpolation weights
        l_R        = self.mesh.dG.l_R  # Right interpolation weights
        # used for matrix multiplication
        l_L_extend = self.mesh.dG.l_L.reshape(1, -1)                         # Shape: (1, n)
        l_R_extend = self.mesh.dG.l_R.reshape(1, -1)                         # Shape: (1, n)
        dx_ele     = self.mesh.dx_ele
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables
        
        Q_L_ini = jnp.ones((no_faces, no_eqs))         # LEFT  value of Q_ini on all faces
        Q_R_ini = jnp.ones((no_faces, no_eqs))         # RIGHT  value of Q_ini on all faces
        Q_L_ini = Q_L_ini.at[1:,:].set(matmul_fast(Q.reshape(-1,no_nodes), l_R).reshape(no_eles, no_eqs))  
        Q_R_ini = Q_R_ini.at[:-1,:].set(matmul_fast(Q.reshape(-1,no_nodes), l_L).reshape(no_eles, no_eqs))
        
        # compute primitive variables on interfaces
        W_L_ini = self.cons_to_prim_faces(Q_L_ini)
        W_R_ini = self.cons_to_prim_faces(Q_R_ini)
        
        # Attension: the input of the function ExternalState_Q
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            #Q_ext_L, Q_ext_R = self.boundary_condition.ExternalState_Q( Q_R_ini[-1,:], Q_L_ini[0,:], t)  # periodic
            W_ext_L, W_ext_R = self.boundary_condition.ExternalState_W( W_R_ini[0,:], W_L_ini[-1,:], t)  # non-reflection
            
            W_L_ini = W_L_ini.at[0,:].set(W_ext_L)
            W_R_ini = W_R_ini.at[-1,:].set(W_ext_R)
            Q_L_ini = Q_L_ini.at[0,:].set(self.prim_to_cons_point(W_ext_L))
            Q_R_ini = Q_R_ini.at[-1,:].set(self.prim_to_cons_point(W_ext_R))
            
        # Compute the inviscid numerical flux using Riemann solver
        F_inv_L = self.riemann_solver.compute_numerical_flux( Q_L_ini, Q_R_ini, W_L_ini, W_R_ini )
        F_inv_R = -1.0 * F_inv_L

        #  Compute the total flux 
        # On faces
        F_L = F_inv_L
        F_R = F_inv_R
        # On nodes
        F = self.convectionflux_nodes(Q)
        
        #  Compute the time derivatives of nodes of Q [self.Qdot]
        F_flatten = F.reshape(-1,no_nodes)
        Qdot_flatten = matmul_fast(DD, F_flatten.T)
        Qdot = Qdot_flatten.T.reshape(no_eles, no_eqs, no_nodes)
      
        # Reshape for broadcasting
        F_L_extend = F_L[1:,:].reshape(-1, 1)    # Shape: (e, v, 1)
        F_R_extend = F_R[:-1,:].reshape(-1, 1)   # Shape: (e, v, 1)
        #Compute the contribution of face values
        add_term = (matmul_fast(F_R_extend , l_L_extend) + matmul_fast(F_L_extend , l_R_extend)) / weights
        Qdot = Qdot.at[:,:,:].add(add_term.reshape(no_eles, no_eqs, no_nodes)) # Shape: (e, v, n)
        Qdot = Qdot.at[:,:,:].set(-2 * Qdot / dx_ele.reshape(no_eles, 1, 1))
        
        return Qdot
    
    @partial(jax.jit, static_argnums=(0))
    def computetimederivative_LGL(self, Q:jax.Array, t: float) -> jax.Array:
        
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
        weights    = self.mesh.dG.w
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
        
        Q_L_ini = jnp.ones((no_faces, no_eqs))         # LEFT  value of Q_ini on all faces
        Q_R_ini = jnp.ones((no_faces, no_eqs))         # RIGHT  value of Q_ini on all faces
        
        # compute primitive variables on interfaces
        W_L_ini = self.cons_to_prim_faces(Q_L_ini)
        W_R_ini = self.cons_to_prim_faces(Q_R_ini)

        #end_time1 = time.time()  # Record start time
        #print("1:", end_time1 - start_time1 )
        
        #   =============================================================================
        #   || Expose Boundary condition for W (periodic & dirichlet & non-reflection) ||
        #   =============================================================================
        
        #start_time2 = time.time()  # Record start time
        # Attension: the input of the function ExternalState_Q
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            #Q_ext_L, Q_ext_R = self.boundary_condition.ExternalState_Q( Q_R_ini[-1,:], Q_L_ini[0,:], t)  # periodic
            W_ext_L, W_ext_R = self.boundary_condition.ExternalState_W( W_R_ini[0,:], W_L_ini[-1,:], t)  # non-reflection
            
            W_L_ini = W_L_ini.at[0,:].set(W_ext_L)
            W_R_ini = W_R_ini.at[-1,:].set(W_ext_R)
            Q_L_ini = Q_L_ini.at[0,:].set(self.prim_to_cons_point(W_ext_L))
            Q_R_ini = Q_R_ini.at[-1,:].set(self.prim_to_cons_point(W_ext_R))
            
            #print('here')
        
        
        #end_time2 = time.time()  # Record start time
        #print("2:", end_time2 - start_time2 )
        #start_time3 = time.time()  # Record start time
        
        # Compute the Q on the interfaces using averaged face values
        # Q_L = self.riemann_solver_v.compute_numerical_flux(Q_L_ini, Q_R_ini)
        # Q_R = -1.0 * Q_L
        
        #end_time3 = time.time()  # Record start time
        #print("3:", end_time3 - start_time3 )
        #start_time4 = time.time()  # Record start time
                      
        # # Compute the 
        # Q_flatten = Q.reshape(-1, no_nodes)
        # F_vis_flatten = matmul_fast(DD.T, Q_flatten.T)
        # F_vis = F_vis_flatten.T.reshape(no_eles, no_eqs, no_nodes)
        # # Reshape for broadcasting
        # Q_L_extend = Q_L[1:,:].reshape(-1, 1)                      # Shape: (e*v, 1)
        # Q_R_extend = Q_R[:-1,:].reshape(-1, 1)                     # Shape: (e*v, 1)
        # #Compute the contribution of face values
        # add_term = (matmul_fast(Q_R_extend , l_L_extend) + matmul_fast(Q_L_extend , l_R_extend)) / weights
        # F_vis = F_vis.at[:,:,:].add(add_term.reshape(no_eles, no_eqs, no_nodes))
         
        #end_time4 = time.time()  # Record start time
        #print("4:", end_time4 - start_time4 )
        
        #   ===============================================================
        #   || Interpolate the rQ/rx on the LEFT and RIGHT element faces ||
        #   =============================================================== 
        
        #start_time5 = time.time()  # Record start time
        
        # F_vis_L_ini = jnp.zeros((no_faces, no_eqs))         # LEFT  value of F on all faces
        # F_vis_R_ini = jnp.zeros((no_faces, no_eqs))         # RIGHT value of F on all faces
        # F_vis_L_ini = F_vis_L_ini.at[1:,:].set(matmul_fast(F_vis.reshape(-1,no_nodes), l_R).reshape(no_eles, no_eqs))  
        # F_vis_R_ini = F_vis_R_ini.at[:-1,:].set(matmul_fast(F_vis.reshape(-1,no_nodes), l_L).reshape(no_eles, no_eqs))
        
        #print(f"{F_vis_L_ini[1,0]:.17f}")
        
        #end_time5 = time.time()  # Record start time
        #print("5:", end_time5 - start_time5 )
        
        #   ==============================================================
        #   || Compute the inviscid numerical flux using Riemann solver ||
        #   ==============================================================
        
        #start_time6 = time.time()  # Record start time
            
        # Compute the inviscid numerical flux using Riemann solver
        F_inv_L = self.riemann_solver.compute_numerical_flux( Q_L_ini, Q_R_ini, W_L_ini, W_R_ini )
        F_inv_R = -1.0 * F_inv_L
        
        #end_time6 = time.time()  # Record start time
        #print("6:", end_time6 - start_time6 )
        
        #start_time7 = time.time()  # Record start time
        
        #   ================================================================
        #   || Expose Boundary condition for rQ/rx (periodic and neumann) ||
        #   ================================================================
        
        # if any("periodic" in self.boundary_condition.types[variable].values() or
        #        "neumann" in self.boundary_condition.types[variable].values() for variable in variables):
        #     F_vis_ext_L, F_vis_ext_R = self.boundary_condition.ExternalState_rQrx(F_vis_L_ini[-1,:], F_vis_R_ini[0,:], t)
        #     F_vis_L_ini = F_vis_L_ini.at[0,:].set(F_vis_ext_L)
        #     F_vis_R_ini = F_vis_L_ini.at[-1,:].set(F_vis_ext_R)
            
        #end_time7 = time.time()  # Record start time
        #print("7:", end_time7 - start_time7 )
        #start_time8 = time.time()  # Record start time

        #   =============================================================               
        #   || Compute the viscous numerical flux using Riemann solver ||
        #   =============================================================
        
        # F_vis_L =  self.riemann_solver_v.compute_numerical_flux(F_vis_L_ini,F_vis_R_ini)
        # F_vis_R = -1.0 * F_vis_L
        
        #end_time8 = time.time()  # Record start time
        #print("8:", end_time8 - start_time8 )
        #start_time9 = time.time()  # Record start time

        #  Compute the total flux 
        # On faces
        F_L = F_inv_L
        F_R = F_inv_R
        # On nodes
        F = self.convectionflux_nodes(Q)
        
        # F_L = F_inv_L - self.mesh.equ_info.eq_para[-1] * self.mesh.J * F_vis_L
        # F_R = F_inv_R - self.mesh.equ_info.eq_para[-1] * self.mesh.J * F_vis_R
        # F   = F_inv   - self.mesh.equ_info.eq_para[-1] * self.mesh.J * F_vis

        #end_time9 = time.time()  # Record start time
        #print("9:", end_time9 - start_time9 )
        #start_time10 = time.time()  # Record start time
        
        #  Compute the time derivatives of nodes of Q [self.Qdot]
        F_flatten = F.reshape(-1,no_nodes)
        Qdot_flatten = matmul_fast(DD, F_flatten.T)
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