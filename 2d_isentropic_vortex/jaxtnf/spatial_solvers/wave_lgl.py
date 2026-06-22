# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 19:43:55 2025

@author: joker
"""

import jax
import jax.numpy as jnp

from functools import partial
from typing import Tuple

from jaxtnf.GeneralFunctions import matmul_fast, elementwise_mul
#from jaxtnf.DGSEM1DClass import Mesh1D
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver
from jaxtnf.spatial_solvers.riemann_solvers import DICT_RIEMANN_SOLVER
from jaxtnf.spatial_solvers.riemann_solvers.riemannsolver import RiemannSolver
from jaxtnf.basis_functions.filters.filter import Filter
from jaxtnf.spatial_solvers.reconstructors.reconstructor import Reconstructor

#DICT
from jaxtnf.basis_functions.filters import DICT_FILTERS
from jaxtnf.spatial_solvers.reconstructors import DICT_RECONSTRUCTORS

class Wave_LGL(SpatialSolver):
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        super().__init__(mesh, info_equ, fluid_properties, boundary_condition, numerical_setup)
        
        self.riemann_solver   : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver](self.info_equ, self.fluid_properties)
        
        self.reconstructor    : Reconstructor = DICT_RECONSTRUCTORS["projection_ls"](self.mesh.dG)
        
        # fluid parameters
        self.wave_speed = self.fluid_properties.wave_speed
        self.mu         = self.fluid_properties.dynamic_viscosity
        
        self.V          = self.mesh.dG.basis.compute_legendre_vandermonde(self.mesh.dG.xi)
        self.v_q        = self.V[:,-1] 
        
        self.forcing_functions = []
        for variable in self.info_equ.variables:
            if type(self.info_equ.forcing[variable]) == str:
                forcing_fun = eval(self.info_equ.forcing[variable])
            elif type(self.info_equ.forcing[variable]) == float:
                forcing_fun = self.info_equ.forcing[variable]
            self.forcing_functions.append(forcing_fun)
            
        #self.X_ho, self.Y_ho = jnp.meshgrid(self.mesh.x_nodes_ho_flatten, self.mesh.y_nodes_ho_flatten, indexing='ij')
        
        #self.filter_x : Filter = DICT_FILTERS['Legendre'](self.mesh.dG_x, self.mesh.dG_ho_x)
        #self.filter_y : Filter = DICT_FILTERS['Legendre'](self.mesh.dG_y, self.mesh.dG_ho_y)
            
    #----------------------------------------------------------------------------------
    # functions only defined in Euler
    
    @partial(jax.jit, static_argnums=(0))
    def cons_to_prim_nodes(self, Q:jax.Array)-> jax.Array:
        """Transfer conservative variables Q to primitive variables W on all nodes
            2D version
        """
        rho = Q[:, :, 0, :, :]                     
        u   = Q[:, :, 1, :, :] / rho
        v   = Q[:, :, 2, :, :] / rho                  
        E   = Q[:, :, 3, :, :]                        
        p = (self.gamma - 1.0) * (E - 0.5 * rho * (jnp.square(u) + jnp.square(v))) 
        
        W = jnp.stack([rho, u, v, p], axis=2)
        
        return W
    
    @partial(jax.jit, static_argnums=(0))
    def cons_to_prim_faces(self, Q:jax.Array)-> jax.Array:
        """Transfer conservative variables Q to primitive variables W on all faces
            2D version
        """
        rho = Q[:, :, 0, :]                     
        u   = Q[:, :, 1, :] / rho
        v   = Q[:, :, 2, :] / rho                     
        E   = Q[:, :, 3, :]                        
        p = (self.gamma - 1.0) * (E - 0.5 * rho * (jnp.square(u) + jnp.square(v))) 
        
        W = jnp.stack([rho, u, v, p], axis=2)   # New axis at position 2
        
        return W
    
    @partial(jax.jit, static_argnums=(0))
    def prim_to_cons_nodes(self, W:jax.Array)-> jax.Array:
        """Transfer primitive variables W to conservative variables Q on all nodes
            2D version
        """
        rho = W[:, :, 0, :, :]                     
        u   = W[:, :, 1, :, :]
        v   = W[:, :, 2, :, :]                 
        p   = W[:, :, 3, :, :]   

        rhou = rho * u
        rhov = rho * v        
        E = p / (self.gamma - 1.0) + 0.5 * rho * (jnp.square(u) + jnp.square(v))           
        
        Q = jnp.stack([rho, rhou, rhov, E], axis=2)
        
        return Q 
    
    @partial(jax.jit, static_argnums=(0))
    def prim_to_cons_boundaries(self, W:jax.Array)-> jax.Array:
        """Transfer primitive variables W to conservative variables Q on single point
            2D version
        """
        rho = W[:, 0, :]                     
        u   = W[:, 1, :]                 
        v   = W[:, 2, :] 
        p   = W[:, 3, :] 

        rhou = rho * u
        rhov = rho * v
        
        E = p / (self.gamma - 1.0) + 0.5 * rho * (jnp.square(u) + jnp.square(v))          
        
        Q = jnp.stack([rho, rhou, rhov, E], axis=1)   # New axis at position 2
        
        return Q
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_faces(self, Q:jax.Array) -> jax.Array:
        """Compute x-convection flux(F) of euler on faces 
            1D version
        """
        u     = Q[:, 0]                                            # u
        flux    = self.wave_speed * u

        return jnp.stack([flux], axis=1)
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_volume(self, Q:jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Compute convectionflux in the element
            1D version
        """
        u   = Q[:, 0, :]
        F   = jnp.stack([self.wave_speed * u], axis=1)
        
        return F
    
    # @partial(jax.jit, static_argnums=(0))
    # def compute_forcing(self, Q:jax.Array, t: float) -> jax.Array:
        
    #     S = jnp.zeros_like(Q)
        
    #     for v in range(self.info_equ.n_eq):
    #         if callable(self.forcing_functions[v]): 
                
    #             s_ho_flatten = self.forcing_functions[v](self.X_ho, self.Y_ho, t)
    #             s_ho    = s_ho_flatten.reshape(self.mesh.no_elements_x, self.mesh.no_nodes_x_ho, self.mesh.no_elements_y, self.mesh.no_nodes_y_ho)
    #             s_ho    = s_ho.transpose(0, 2, 1, 3)
                
                
    #             s_semi  = self.filter_x.apply_filtering_x_var(s_ho)
    #             s       = self.filter_y.apply_filtering_y_var(s_semi)
                
    #             #print('here')
                
                
    #         elif isinstance(self.forcing_functions[v], float):
    #             s = self.forcing_functions[v]
    #             #print('here2')
            
    #         S = S.at[:,:,v,:,:].set(s)
            
    #     return S
    
    @partial(jax.jit, static_argnums=(0))
    def compute_forcing(self, Q:jax.Array, t: float) -> jax.Array:
        
        S = jnp.zeros_like(Q)
        
        X, Y = jnp.meshgrid(self.mesh.x_nodes_flatten, self.mesh.y_nodes_flatten, indexing='ij')
        for v in range(self.info_equ.n_eq):
            if callable(self.forcing_functions[v]): 
                s_flatten = self.forcing_functions[v](X, Y, t)
                s = s_flatten.reshape(self.mesh.no_elements_x, self.mesh.no_nodes_x, self.mesh.no_elements_y, self.mesh.no_nodes_y)
                s = s.transpose(0, 2, 1, 3)
            elif isinstance(self.forcing_functions[v], float):
                s = self.forcing_functions[v]
            
            S = S.at[:,:,v,:,:].set(s)
            
        return S
    
    @partial(jax.jit, static_argnums=(0))
    def compute_corrective_forcing(self, dF_L:jax.Array, dF_R:jax.Array) -> jax.Array:
        
        tmp = dF_L[1: ,:] + jnp.power(-1, self.mesh.poly_order)*dF_R[:-1 ,:]
        
        #jax.debug.print("vq = {val}", val = self.v_q)
        
        tmp1 = jnp.einsum('ev,m->evm', tmp, self.v_q)
        
        corrective_forcing = 0.5*(self.mesh.poly_order + 1.0)*tmp1
        
        return corrective_forcing    
                
    @partial(jax.jit, static_argnums=(0))
    def computetimederivative(self, Q:jax.Array, t: float) -> jax.Array:
        

        # x-direction
        #no_eles_x    = self.mesh.no_elements
        no_faces_x   = self.mesh.no_faces
        #no_nodes_x   = self.mesh.no_nodes   
        D_x          = self.mesh.dG.D
        #Dhat_x       = self.mesh.dG.DD
        lw_x_L       = self.mesh.dG.lw_L                               
        lw_x_R       = self.mesh.dG.lw_R                               
        
        # # y-direction
        # no_eles_y    = self.mesh.no_elements_y
        # no_faces_y   = self.mesh.no_faces_y
        # no_nodes_y   = self.mesh.no_nodes_y
        # D_y          = self.mesh.dG_y.D
        # lw_y_L       = self.mesh.dG_y.lw_L
        # lw_y_R       = self.mesh.dG_y.lw_R
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables
        
        # mesh transform
        #X_xi    = self.mesh.X_xi
        # Y_eta   = self.mesh.Y_eta
        # X_eta   = self.mesh.X_eta
        # Y_xi    = self.mesh.Y_xi
        J       = self.mesh.J
        
        #jax.debug.print("Q = {val}", val = Q[0,0,:])
        #   ==============================================
        #   || if reconstruct the high-order solution?  ||
        #   ==============================================
        
        Q_r = self.reconstructor.reconstruct_high_order_solution(Q)
        #index = jnp.array([0,-1])
        #jax.debug.print("Q_r = {val}", val = Q_r[0,0,:])
        #Q_f = Q_r[:,:,index]
        #Q = Q_f
        #jax.debug.print("Q = {val}", val = Q[0,0,:])

        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================   
        
        Q_L_ini_x = jnp.ones((no_faces_x, no_eqs))         # LEFT  value of Q_ini on all faces
        Q_R_ini_x = jnp.ones((no_faces_x, no_eqs))         # RIGHT value of Q_ini on all faces       
        
        Q_L_ini_x_ho = jnp.ones((no_faces_x, no_eqs))         
        Q_R_ini_x_ho = jnp.ones((no_faces_x, no_eqs))
         
        # For Legendre-Gauss-Lobatto elements
        Q_L_ini_x = Q_L_ini_x.at[ 1:, :].set(Q[:, :,-1])
        Q_R_ini_x = Q_R_ini_x.at[:-1, :].set(Q[:, :, 0])
        
        # reconstructed high-order solution 
        Q_L_ini_x_ho = Q_L_ini_x_ho.at[ 1:, :].set(Q_r[:, :,-1])
        Q_R_ini_x_ho = Q_R_ini_x_ho.at[:-1, :].set(Q_r[:, :, 0])
           
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            
            # periodic or non-reflection
            Q_ext_L_x_ho, Q_ext_R_x_ho = self.boundary_condition.ExternalState1D( Q_L_ini_x_ho[-1,:], Q_R_ini_x_ho[0,:], t, 0 )   # x-axis
            Q_ext_L_x, Q_ext_R_x = self.boundary_condition.ExternalState1D( Q_L_ini_x[-1,:], Q_R_ini_x[0,:], t, 0 )

            Q_L_ini_x = Q_L_ini_x.at[ 0, :].set(Q_ext_L_x)
            Q_R_ini_x = Q_R_ini_x.at[-1, :].set(Q_ext_R_x)

            Q_L_ini_x_ho = Q_L_ini_x_ho.at[ 0, :].set(Q_ext_L_x_ho)
            Q_R_ini_x_ho = Q_R_ini_x_ho.at[-1, :].set(Q_ext_R_x_ho)

        # x-direction flux (F)    
        F_ini_L = self.convectionflux_faces(Q_L_ini_x)
        F_ini_R = -1 * self.convectionflux_faces(Q_R_ini_x)
        
        
        # volume flux 
        
        F = self.convectionflux_volume(Q)
        
        # # surface entropy-conservative flux
        # F_EC_sur = self.two_point_entropy_flux_surfaces_x(Q_L_ini_x, Q_R_ini_x)
        # G_EC_sur = self.two_point_entropy_flux_surfaces_y(Q_L_ini_y, Q_R_ini_y)
         
        # Compute the inviscid numerical flux using Riemann solver
        F_inv_L = self.riemann_solver.compute_numerical_flux_x( Q_L_ini_x_ho, Q_R_ini_x_ho)
        F_inv_R = -1.0 * F_inv_L

        #  Compute the total flux 
        # On faces 
        F_L     = F_inv_L
        F_R     = F_inv_R
        
        dF_L = F_L - F_ini_L
        dF_R = F_R - F_ini_R
        
        dF_L_l_R = jnp.einsum('xv,i->xvi', dF_L[1: ,:], lw_x_R)
        dF_R_l_L = jnp.einsum('xv,i->xvi', dF_R[:-1,:], lw_x_L)
        
        surf_terms =  dF_L_l_R + dF_R_l_L
        
        vol_terms = jnp.einsum('ik,xvk->xvi', D_x, F)

        # viscous terms
        # BR1 (central scheme)
        #Q_L_ast = 0.5 * (Q_L_ini_x + Q_R_ini_x)
        #Q_R_ast = - Q_L_ast
        
        #dQ_L_ast_l_R = jnp.einsum('xv,i->xvi', Q_L_ast[1: ,:], lw_x_R)
        #dQ_R_ast_l_L = jnp.einsum('xv,i->xvi', Q_R_ast[:-1,:], lw_x_L)
        
        #surf_terms_Q_ast = dQ_L_ast_l_R + dQ_R_ast_l_L 
        
        #vol_terms_Q_ast = jnp.einsum('ik,xvk->xvi', Dhat_x, Q)
        
        #rQrx = surf_terms_Q_ast + vol_terms_Q_ast
        
        #F_vis = self.mu * 1.0/J * rQrx
        
        #F_vis_L_x = jnp.ones((no_faces_x, no_eqs))         # LEFT  value of Q_ini on all faces
        #F_vis_R_x = jnp.ones((no_faces_x, no_eqs))         # RIGHT value of Q_ini on all faces 
        
        #F_vis_L_x = F_vis_L_x.at[ 1:, :].set(F_vis[:, :,-1])
        #F_vis_R_x = F_vis_R_x.at[:-1, :].set(F_vis[:, :, 0])
        
        # impose periodic boundary condition on F_vis and G_vis
        #F_vis_L_x = F_vis_L_x.at[ 0, :].set(F_vis_L_x[-1,:])
        #F_vis_R_x = F_vis_R_x.at[-1, :].set(F_vis_R_x[ 0,:])
        
        # BR1 (central scheme)
        #F_vis_L_ast = 0.5 * (F_vis_L_x + F_vis_R_x)
        #F_vis_R_ast = - F_vis_L_ast
        
        #F_vis_L_ast_l_R = jnp.einsum('xv,i->xvi', F_vis_L_ast[1: ,:], lw_x_R)
        #F_vis_R_ast_l_L = jnp.einsum('xv,i->xvi', F_vis_R_ast[:-1,:], lw_x_L)
        
        #surf_terms_v    = F_vis_L_ast_l_R + F_vis_R_ast_l_L
        
        #vol_terms_v = jnp.einsum('ik,xvk->xvi', Dhat_x, F_vis)
        
        
        #print('hhh')
        #forcing = self.compute_forcing( Q, t )
        
        corrective_forcing = self.compute_corrective_forcing(dF_L, dF_R)
        
        # time derivatives
        #Qdot = - 1.0/J * ( surf_terms + vol_terms ) + 1.0/J * ( surf_terms_v + vol_terms_v ) #- 1.0/J*corrective_forcing #+ forcing
        Qdot = - 1.0/J * ( surf_terms + vol_terms ) - 1.0/J*corrective_forcing
        
        return Qdot