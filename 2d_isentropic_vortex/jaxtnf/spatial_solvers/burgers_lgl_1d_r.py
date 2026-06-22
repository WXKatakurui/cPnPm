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
from jaxtnf.basis_functions.filters.filter import Filter

from jaxtnf.spatial_solvers.reconstructors import DICT_RECONSTRUCTORS
from jaxtnf.basis_functions.filters import DICT_FILTERS


class Burgers_LGL_1D_r(SpatialSolver):
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        super().__init__(mesh, info_equ, fluid_properties, boundary_condition, numerical_setup)
        
        self.riemann_solver   : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver](self.info_equ, self.fluid_properties)
        #self.riemann_solver_v : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver_v](self.info_equ, self.fluid_properties)
        
        # Initialize compiled methods after all regular methods are defined
        #self._initialize_compiled_methods()
        
        #self.gamma = self.fluid_properties.specific_heat_ratio
        self.nu = self.fluid_properties.dynamic_viscosity
        
        self.V          = self.mesh.dG.basis.compute_legendre_vandermonde(self.mesh.dG.xi)
        self.v_q        = self.V[:,-1]
        
        self.reconstructor    : Reconstructor = DICT_RECONSTRUCTORS["projection_ls"](self.mesh.dG)
        
        self.filter_x : Filter = DICT_FILTERS['Legendre'](self.mesh.dG, self.mesh.dG_ho)
        
        self.w0_inv = 1.0/self.mesh.dG.w[0]
        self.w0_inv_ho = 1.0/self.mesh.dG_ho.w[0]
        
        self.forcing_functions = []
        for variable in self.info_equ.variables:
            if type(self.info_equ.forcing[variable]) == str:
                forcing_fun = eval(self.info_equ.forcing[variable])
            elif type(self.info_equ.forcing[variable]) == float:
                forcing_fun = self.info_equ.forcing[variable]
            self.forcing_functions.append(forcing_fun)
            
            
        self.filter_matrix = self.filter_x.compute_filter_matrix()
        
        #jax.debug.print("filter_matrix = {val}", val=self.filter_matrix)
            
        self.D_filter = self.mesh.dG.D @ self.filter_matrix
        
        self.D_ho = self.mesh.dG_ho.D 
        
        self.d_0 = self.D_ho[ 0, :]
        self.d_m = self.D_ho[-1, :]
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_nodes(self, Q:jax.Array) -> jax.Array:
        """Compute convection flux of burgers 
        """   
        
        flux = 0.5 * jnp.square(Q)                              

        return flux
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_faces(self, Q:jax.Array) -> jax.Array:
        """Compute convection flux of burgers 
        """                      
        flux = 0.5 * jnp.square(Q)                            

        return flux
    
    @partial(jax.jit, static_argnums=(0))
    def compute_corrective_forcing(self, dF_L:jax.Array, dF_R:jax.Array) -> jax.Array:
        
        tmp = dF_L[1: ,:] + jnp.power(-1, self.mesh.poly_order)*dF_R[:-1 ,:]
        
        #jax.debug.print("vq = {val}", val = self.v_q)
        
        tmp1 = jnp.einsum('ev,m->evm', tmp, self.v_q)
        
        corrective_forcing = 0.5*(self.mesh.poly_order + 1.0)*tmp1
        
        return corrective_forcing 
    
    @partial(jax.jit, static_argnums=(0))
    def compute_forcing(self, Q:jax.Array, t: float) -> jax.Array:
        
        S = jnp.zeros_like(Q)
        
        x = self.mesh.x_nodes_flatten
        for v in range(self.info_equ.n_eq):
            if callable(self.forcing_functions[v]): 
                s_flatten = self.forcing_functions[v](x, t)
                s = s_flatten.reshape(self.mesh.no_elements, self.mesh.no_nodes)
                #s = s.transpose(0, 2, 1, 3)
            elif isinstance(self.forcing_functions[v], float):
                s = self.forcing_functions[v]
            
            S = S.at[:,v,:].set(s)
            
        return S
    
    @partial(jax.jit, static_argnums=(0))
    def compute_forcing_projection(self, Q:jax.Array, t: float) -> jax.Array:
        
        S = jnp.zeros_like(Q)
        
        x = self.mesh.x_nodes_ho_flatten
        
        for v in range(self.info_equ.n_eq):
            if callable(self.forcing_functions[v]): 
                
                s_ho_flatten = self.forcing_functions[v](x, t)
                s_ho    = s_ho_flatten.reshape(self.mesh.no_elements, self.mesh.no_nodes_ho)

                s_v  = self.filter_x.apply_filtering_x_var(s_ho)
                
            elif isinstance(self.forcing_functions[v], float):
                s_v = self.forcing_functions[v]
            
            S = S.at[:,v,:].set(s_v)
            
        return S
        
    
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
        
        no_faces   = self.mesh.no_faces

        D          = self.mesh.dG.D
        #D_filter   = self.D_filter
        
        #D_ho       = self.mesh.dG_ho.D
        
        #lw_x_L       = self.mesh.dG.lw_L                               
        #lw_x_R       = self.mesh.dG.lw_R
        
        J       = self.mesh.J
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables
        
        #   ==============================================
        #   || if reconstruct the high-order solution?  ||
        #   ==============================================        
        Q_r = self.reconstructor.reconstruct_high_order_solution(Q)
        #Q_r = jnp.ones((no_faces-1, no_eqs,4))

        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================   
        
        # start_time1 = time.time()  # Record start time
        
        Q_L_ini = jnp.ones((no_faces, no_eqs))         # LEFT  value of Q_ini on all faces
        Q_R_ini = jnp.ones((no_faces, no_eqs))         # RIGHT  value of Q_ini on all faces
        
        Q_L_ini_ho = jnp.ones((no_faces, no_eqs))         
        Q_R_ini_ho = jnp.ones((no_faces, no_eqs))
        
        F_c_ini_L = jnp.ones((no_faces, no_eqs))
        F_c_ini_R = jnp.ones((no_faces, no_eqs))
        
        F_v_ini_L = jnp.ones((no_faces, no_eqs))
        F_v_ini_R = jnp.ones((no_faces, no_eqs))
        
        F_v_ini_L_ho = jnp.ones((no_faces, no_eqs))
        F_v_ini_R_ho = jnp.ones((no_faces, no_eqs))
        
        # For Legendre-Gauss-Lobatto elements
        Q_L_ini = Q_L_ini.at[ 1:, :].set(Q[:, :,-1])
        Q_R_ini = Q_R_ini.at[:-1, :].set(Q[:, :, 0])
        
        # reconstructed high-order solution 
        Q_L_ini_ho = Q_L_ini_ho.at[ 1:, :].set(Q_r[:, :,-1])
        Q_R_ini_ho = Q_R_ini_ho.at[:-1, :].set(Q_r[:, :, 0])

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
            
            # periodic or non-reflection
            Q_ext_L_ho, Q_ext_R_ho = self.boundary_condition.ExternalState1D( Q_L_ini_ho[-1,:], Q_R_ini_ho[0,:], t, 0 )
            Q_ext_L, Q_ext_R = self.boundary_condition.ExternalState1D( Q_L_ini[-1,:], Q_R_ini[0,:], t, 0 )
            
            Q_L_ini = Q_L_ini.at[ 0, :].set(Q_ext_L)
            Q_R_ini = Q_R_ini.at[-1, :].set(Q_ext_R)

            Q_L_ini_ho = Q_L_ini_ho.at[ 0, :].set(Q_ext_L_ho)
            Q_R_ini_ho = Q_R_ini_ho.at[-1, :].set(Q_ext_R_ho)
                
        # x-direction flux (F)    
        F_c_ini_L = self.convectionflux_faces(Q_L_ini)
        F_c_ini_R = -1.0 * self.convectionflux_faces(Q_R_ini)
            
        # Compute the inviscid numerical flux using Riemann solver
        F_c_L = self.riemann_solver.compute_numerical_flux( Q_L_ini_ho, Q_R_ini_ho)
        #F_c_L = self.riemann_solver.compute_numerical_flux( Q_L_ini, Q_R_ini)
        F_c_R = -1.0 * F_c_L
        
        # Compute the viscous flux using BR1 (central scheme)   
        #Q_L_ini_ast = 0.5 * (Q_R_ini + Q_L_ini)
        #Q_R_ini_ast = -1.0 * Q_L_ini_ast
        
        Q_L_ini_ho_ast = 0.5 * (Q_R_ini_ho + Q_L_ini_ho)
        Q_R_ini_ho_ast = -1.0 * Q_L_ini_ho_ast
        
        #dQ_L = Q_L_ini_ast - Q_L_ini
        #dQ_R = Q_R_ini_ast + Q_R_ini
        
        dQ_L_ho = Q_L_ini_ho_ast - Q_L_ini
        dQ_R_ho = Q_R_ini_ho_ast + Q_R_ini 
        
        dQ_L_ho_full = Q_L_ini_ho_ast - Q_L_ini_ho
        dQ_R_ho_full = Q_R_ini_ho_ast + Q_R_ini_ho 

        resi_aux = jnp.einsum('ik,xvk->xvi', D, Q)
        resi_aux_ho = resi_aux
        
        resi_aux_ho = resi_aux_ho.at[ :, :, 0].add(dQ_R_ho[:-1,:]*self.w0_inv) 
        resi_aux_ho = resi_aux_ho.at[ :, :,-1].add(dQ_L_ho[ 1:,:]*self.w0_inv) 
        
        corrective_forcing_aux = self.compute_corrective_forcing(dQ_L_ho, dQ_R_ho)
        
        F_v = 1.0/J * self.nu * (resi_aux_ho + corrective_forcing_aux)
        
        # For Legendre-Gauss-Lobatto elements
        F_v_ini_L = F_v_ini_L.at[ 1:, :].set(F_v[:, :,-1])
        F_v_ini_R = F_v_ini_R.at[:-1, :].set(F_v[:, :, 0])
        
        d0_Q = jnp.einsum('k,xvk->xv', self.d_0, Q_r)
        dm_Q = jnp.einsum('k,xvk->xv', self.d_m, Q_r)
        
        resi_aux_ho_0 = 1.0/J * self.nu * (d0_Q + dQ_R_ho_full[:-1,:] * self.w0_inv_ho)
        resi_aux_ho_m = 1.0/J * self.nu * (dm_Q + dQ_L_ho_full[ 1:,:] * self.w0_inv_ho)
        
        F_v_ini_L_ho = F_v_ini_L_ho.at[ 1:,:].set(resi_aux_ho_m) 
        F_v_ini_R_ho = F_v_ini_R_ho.at[:-1,:].set(resi_aux_ho_0) 
        
        # boundary conditions for viscous flux
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables): 
            F_v_ext_L, F_v_ext_R = self.boundary_condition.ExternalState1D( F_v_ini_L[-1,:], F_v_ini_R[0,:], t, 0 )
            F_v_ext_L_ho, F_v_ext_R_ho = self.boundary_condition.ExternalState1D( F_v_ini_L_ho[-1,:], F_v_ini_R_ho[0,:], t, 0 )
            
            F_v_ini_L = F_v_ini_L.at[ 0, :].set(F_v_ext_L)
            F_v_ini_R = F_v_ini_R.at[-1, :].set(F_v_ext_R)
            
            F_v_ini_L_ho = F_v_ini_L_ho.at[ 0, :].set(F_v_ext_L_ho)
            F_v_ini_R_ho = F_v_ini_R_ho.at[-1, :].set(F_v_ext_R_ho)
            
        # viscous numerical flux
        #F_v_L = 0.5 * (F_v_ini_L + F_v_ini_R)
        F_v_L = 0.5 * (F_v_ini_L_ho + F_v_ini_R_ho)
        F_v_R = - 1.0 * F_v_L
        
        #F_v_L_ho = 0.5 * (F_v_ini_L_ho + F_v_ini_R_ho)
        
        #  Inviscid terms
        # On nodes
        #F_c = self.convectionflux_nodes(Q)
        F_r = self.convectionflux_nodes(Q_r)
        F_p = self.filter_x.apply_filtering_x(F_r)
        
        F_c_ini_L = F_c_ini_L.at[ 1:, :].set(F_p[:, :,-1])
        F_c_ini_L = F_c_ini_L.at[ 0 , :].set(F_p[-1, :,-1])
        F_c_ini_R = F_c_ini_R.at[:-1, :].set(-1.0*F_p[:, :, 0])
        F_c_ini_R = F_c_ini_R.at[ -1, :].set(-1.0*F_p[0, :,0])
        
        dF_c_L = F_c_L - F_c_ini_L
        dF_c_R = F_c_R - F_c_ini_R
        
        # volume contributions
        #resi_c = jnp.einsum('ik,xvk->xvi', D, F_c)
        resi_c = jnp.einsum('ik,xvk->xvi', D, F_p)
        
        # add surface contributions of inviscous flux
        resi_c = resi_c.at[ :, :, 0].add(dF_c_R[:-1,:]*self.w0_inv)
        resi_c = resi_c.at[ :, :,-1].add(dF_c_L[1: ,:]*self.w0_inv)
        
        # Viscous terms
        dF_v_L = F_v_L - F_v_ini_L
        dF_v_R = F_v_R + F_v_ini_R  #attention!
        
        resi_v = jnp.einsum('ik,xvk->xvi', D, F_v)
        resi_v = resi_v.at[ :, :, 0].add(dF_v_R[:-1,:]*self.w0_inv)
        resi_v = resi_v.at[ :, :,-1].add(dF_v_L[1: ,:]*self.w0_inv)
                 
        corrective_forcing_c = self.compute_corrective_forcing(dF_c_L, dF_c_R)
        corrective_forcing_v = self.compute_corrective_forcing(dF_v_L, dF_v_R)
        
        s = self.compute_forcing_projection(Q, t)
        #s = self.compute_forcing(Q, t)
         
        #  Compute the time derivatives
        Qdot = - 1.0/J * resi_c + 1.0/J * resi_v + s - 1.0/J* (corrective_forcing_c - corrective_forcing_v)
         
        return Qdot