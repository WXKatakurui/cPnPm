# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 19:43:55 2025

@author: joker
"""

import jax
import jax.numpy as jnp
import numpy as np

from functools import partial
from typing import Tuple

#from jaxtnf.GeneralFunctions import matmul_fast, elementwise_mul
#from jaxtnf.DGSEM1DClass import Mesh1D
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver
from jaxtnf.spatial_solvers.riemann_solvers import DICT_RIEMANN_SOLVER
from jaxtnf.spatial_solvers.riemann_solvers.riemannsolver import RiemannSolver
#from jaxtnf.dgsem import NodalDiscontinuousGalerkin
from jaxtnf.basis_functions.filters.filter import Filter
from jaxtnf.basis_functions.filters import DICT_FILTERS


class Euler_LG(SpatialSolver):
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        super().__init__(mesh, info_equ, fluid_properties, boundary_condition, numerical_setup)
        
        self.riemann_solver   : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver](self.info_equ, self.fluid_properties)
        #self.riemann_solver_v : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver_v](self.info_equ, self.fluid_properties)
        
        # Initialize compiled methods after all regular methods are defined
        #self._initialize_compiled_methods()
        
        self.gamma      = self.fluid_properties.specific_heat_ratio
        #self.mu         = self.fluid_properties.dynamic_viscosity
        #self.lambda_b   = self.fluid_properties.bulk_viscosity
        #self.k_ther_con = self.fluid_properties.thermal_conductivity
        #self.Pr         = self.fluid_properties.prandtl_number
        
        self.forcing_functions = []
        for variable in self.info_equ.variables_cons:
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
        p = (self.gamma - 1.0) * (E - 0.5 * (jnp.square(Q[:, :, 1, :, :]) + jnp.square(Q[:, :, 2, :, :])) / rho) 
        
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
        p = (self.gamma - 1.0) * (E - 0.5 * (jnp.square(Q[:, :, 1, :]) + jnp.square(Q[:, :, 2, :]))/ rho) 
        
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
    def convectionflux_x_faces(self, Q:jax.Array) -> jax.Array:
        """Compute x-convection flux(F) of euler on faces 
            2D version
        """
        rho     = Q[:, :, 0, :]
        rhou    = Q[:, :, 1, :]
        rhov    = Q[:, :, 2, :]
        E       = Q[:, :, 3, :]
        p       = (self.gamma - 1.0) * (E - 0.5 * (jnp.square(rhou) + jnp.square(rhov)) / rho)    # Pressure (p)
        invrho  = 1.0 / rho
        
        flux_rho        = rhou                                                  # rhou
        flux_momentum_x = jnp.square(rhou) * invrho + p                            # rhouu + p
        flux_momentum_y = rhou * rhov * invrho                                     # rhouv
        flux_energy     = (E + p) * rhou * invrho                                  # u(E + p)

        return jnp.stack([flux_rho, flux_momentum_x, flux_momentum_y, flux_energy], axis=2)
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_y_faces(self, Q:jax.Array) -> jax.Array:
        """Compute y-convection flux (G) of euler on faces 
            2D version
        """
        rho     = Q[:, :, 0, :]                                            
        rhou    = Q[:, :, 1, :] 
        rhov    = Q[:, :, 2, :] 
        E       = Q[:, :, 3, :]                                            
        p       = (self.gamma - 1.0) * (E - 0.5 * (jnp.square(rhou) + jnp.square(rhov)) / rho )    # Pressure (p)
        invrho  = 1.0 / rho
        
        flux_rho        = rhov                                                  # rhou
        flux_momentum_x = rhou * rhov * invrho                                     # rhovu
        flux_momentum_y = jnp.square(rhov) * invrho + p                            # rhovv + p
        flux_energy     = (E + p) * rhov * invrho                                  # v(E + p)

        return jnp.stack([flux_rho, flux_momentum_x, flux_momentum_y, flux_energy], axis=2)
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_nodes(self, Q:jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Compute convection flux
            2D version
        """
        rho     = Q[:, :, 0, :, :]                                                           # Density (rho)
        rhou    = Q[:, :, 1, :, :]
        rhov    = Q[:, :, 2, :, :]
        E       = Q[:, :, 3, :, :]                                                           # Total energy (E)
        p       = (self.gamma - 1.0) * (E - 0.5 * (jnp.square(rhou) + jnp.square(rhov)) / rho) # Pressure (p)
        invrho  = 1.0 / rho
  
        F_inv = jnp.stack([
            rhou,
            jnp.square(rhou) * invrho + p ,
            rhou * rhov * invrho ,
            (E + p) * rhou * invrho                    #h * rhou
        ], axis=2)
        
        # y-direction
        G_inv = jnp.stack([
            rhov,
            rhou * rhov * invrho ,
            jnp.square(rhov) * invrho + p,
            (E + p) * rhov * invrho
        ], axis=2)
        
        return F_inv, G_inv
        
    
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
                
                
    #         elif isinstance(self.forcing_functions[v], float):
    #             s = self.forcing_functions[v]
            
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
            #print('hh')
            
        return S

    def compute_vorticity(self, Q:jax.Array, t: float) -> jax.Array:
        # x-direction
        no_eles_x    = self.mesh.no_elements_x
        no_faces_x   = self.mesh.no_faces_x
        no_nodes_x   = self.mesh.no_nodes_x   
        Dhat_x       = self.mesh.dG_x.DD
        lw_x_L       = self.mesh.dG_x.lw_L                               
        lw_x_R       = self.mesh.dG_x.lw_R                               
        
        # y-direction
        no_eles_y    = self.mesh.no_elements_y
        no_faces_y   = self.mesh.no_faces_y
        no_nodes_y   = self.mesh.no_nodes_y
        Dhat_y       = self.mesh.dG_y.DD
        lw_y_L       = self.mesh.dG_y.lw_L
        lw_y_R       = self.mesh.dG_y.lw_R
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables
        
        # mesh transform
        X_xi    = self.mesh.X_xi
        Y_eta   = self.mesh.Y_eta
        X_eta   = self.mesh.X_eta
        Y_xi    = self.mesh.Y_xi
        J       = self.mesh.J

        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================   
        
        Q_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # LEFT  value of Q_ini on all faces
        Q_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # RIGHT value of Q_ini on all faces
        Q_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
        Q_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
         
        # For Legendre-Gauss-Lobatto elements
        Q_L_ini_x = Q_L_ini_x.at[ 1:, :, :, :].set(jnp.einsum('...j,i->...ij', Q[ 1: , : ,:, :], l_x_R))
        Q_R_ini_x = Q_R_ini_x.at[:-1, :, :, :].set(Q[:, :, :, 0, :])
        Q_L_ini_y = Q_L_ini_y.at[ 1:, :, :, :].set(Q[:, :, :, :,-1].transpose(1, 0, 2, 3))
        Q_R_ini_y = Q_R_ini_y.at[:-1, :, :, :].set(Q[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # compute primitive variables on nodes
        W = self.cons_to_prim_nodes(Q) 
        
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            
            if self.info_equ.var_type == "conservative":
            
                # periodic or non-reflection
                Q_ext_L_x, Q_ext_R_x = self.boundary_condition.ExternalState( Q_L_ini_x[-1,:,:,:], Q_R_ini_x[0,:,:,:], t, 0 )   # x-axis
                Q_ext_L_y, Q_ext_R_y = self.boundary_condition.ExternalState( Q_L_ini_y[-1,:,:,:], Q_R_ini_y[0,:,:,:], t, 1 )   # y-axis
            
                Q_L_ini_x = Q_L_ini_x.at[ 0, :, :, :].set(Q_ext_L_x)
                Q_R_ini_x = Q_R_ini_x.at[-1, :, :, :].set(Q_ext_R_x)
                Q_L_ini_y = Q_L_ini_y.at[ 0, :, :, :].set(Q_ext_L_y)
                Q_R_ini_y = Q_R_ini_y.at[-1, :, :, :].set(Q_ext_R_y)
                
                # compute primitive variables on interfaces
                W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x)
                W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x)
                W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y)
                W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y)
                
            elif self.info_equ.var_type == "primitive":
                
                # # compute primitive variables on interfaces
                W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x) 
                W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x) 
                W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y) 
                W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y) 
                
                # periodic or non-reflection
                W_ext_L_x, W_ext_R_x = self.boundary_condition.ExternalState( W_L_ini_x[-1,:,:,:], W_R_ini_x[0,:,:,:], t, 0 )   # x-axis
                W_ext_L_y, W_ext_R_y = self.boundary_condition.ExternalState( W_L_ini_y[-1,:,:,:], W_R_ini_y[0,:,:,:], t, 1 )   # y-axis
                
                W_L_ini_x = W_L_ini_x.at[ 0, :, :, :].set(W_ext_L_x)
                W_R_ini_x = W_R_ini_x.at[-1, :, :, :].set(W_ext_R_x)
                W_L_ini_y = W_L_ini_y.at[ 0, :, :, :].set(W_ext_L_y)
                W_R_ini_y = W_R_ini_y.at[-1, :, :, :].set(W_ext_R_y)
                    
                Q_L_ini_x = Q_L_ini_x.at[ 0, :, :, :].set(self.prim_to_cons_boundaries(W_ext_L_x))
                Q_R_ini_x = Q_R_ini_x.at[-1, :, :, :].set(self.prim_to_cons_boundaries(W_ext_R_x))
                Q_L_ini_y = Q_L_ini_y.at[ 0, :, :, :].set(self.prim_to_cons_boundaries(W_ext_L_y))
                Q_R_ini_y = Q_R_ini_y.at[-1, :, :, :].set(self.prim_to_cons_boundaries(W_ext_R_y))
        
        # viscous terms
        
        Q_tilde_x1 =   Y_eta * Q 
        Q_tilde_x2 = -  Y_xi * Q
        Q_tilde_y1 = - X_eta * Q
        Q_tilde_y2 =    X_xi * Q
        
        Q_tilde_L_x1 =   Y_eta * Q_L_ini_x         # LEFT  value of Q_ini on all faces
        Q_tilde_R_x1 =   Y_eta * Q_R_ini_x         # RIGHT value of Q_ini on all faces
        Q_tilde_L_x2 =  - Y_xi * Q_L_ini_y
        Q_tilde_R_x2 =  - Y_xi * Q_R_ini_y
        
        Q_tilde_L_y1 = - X_eta * Q_L_ini_x 
        Q_tilde_R_y1 = - X_eta * Q_R_ini_x
        Q_tilde_L_y2 =    X_xi * Q_L_ini_y
        Q_tilde_R_y2 =    X_xi * Q_R_ini_y
        
        # BR1 (central scheme)
        # x-dtirection
        Q_tilde_L_x1_ast = 0.5 * (Q_tilde_L_x1 + Q_tilde_R_x1)
        Q_tilde_L_x2_ast = 0.5 * (Q_tilde_L_x2 + Q_tilde_R_x2)
        Q_tilde_R_x1_ast = - Q_tilde_L_x1_ast
        Q_tilde_R_x2_ast = - Q_tilde_L_x2_ast
        
        # y-direction
        Q_tilde_L_y1_ast = 0.5 * (Q_tilde_L_y1 + Q_tilde_R_y1)
        Q_tilde_L_y2_ast = 0.5 * (Q_tilde_L_y2 + Q_tilde_R_y2)
        Q_tilde_R_y1_ast = - Q_tilde_L_y1_ast
        Q_tilde_R_y2_ast = - Q_tilde_L_y2_ast

        # Q_tilde_R_x_ast_lw_R[ex,ey,v,i,j] = Q_tilde_L_x_ast[ex,ey,v,j] * l_x_R[i]
        Q_tilde_R_x1_ast_lw_R = jnp.einsum('...j,i->...ij', Q_tilde_L_x1_ast[1: , : ,:, :], lw_x_R)
        Q_tilde_L_x1_ast_lw_L = jnp.einsum('...j,i->...ij', Q_tilde_R_x1_ast[:-1, : ,:, :], lw_x_L)
        Q_tilde_R_x2_ast_lw_R = jnp.einsum('yxvi,j->xyvij', Q_tilde_L_x2_ast[1: , : ,:, :], lw_y_R)
        Q_tilde_L_x2_ast_lw_L = jnp.einsum('yxvi,j->xyvij', Q_tilde_R_x2_ast[:-1, : ,:, :], lw_y_L)
        
        #print(Q_tilde_R_x1_ast_lw_R.shape)
        #print(Q_tilde_R_x2_ast_lw_R.shape)
        
        Q_tilde_R_y1_ast_lw_R = jnp.einsum('...j,i->...ij', Q_tilde_L_y1_ast[1: , : ,:, :], lw_x_R)
        Q_tilde_L_y1_ast_lw_L = jnp.einsum('...j,i->...ij', Q_tilde_R_y1_ast[:-1, : ,:, :], lw_x_L)
        Q_tilde_R_y2_ast_lw_R = jnp.einsum('yxvi,j->xyvij', Q_tilde_L_y2_ast[1: , : ,:, :], lw_y_R)
        Q_tilde_L_y2_ast_lw_L = jnp.einsum('yxvi,j->xyvij', Q_tilde_R_y2_ast[:-1, : ,:, :], lw_y_L)
         
        surf_terms_Q_tilde_x = Q_tilde_R_x1_ast_lw_R + Q_tilde_L_x1_ast_lw_L + Q_tilde_R_x2_ast_lw_R + Q_tilde_L_x2_ast_lw_L
        surf_terms_Q_tilde_y = Q_tilde_R_y1_ast_lw_R + Q_tilde_L_y1_ast_lw_L + Q_tilde_R_y2_ast_lw_R + Q_tilde_L_y2_ast_lw_L
        
        # vol_terms_Q_tilde_x1[ex, ey, v, i, j] = \sum_{k=1}^n Dhat_x[i,k] * Q_tilde_x1[ex, ey, v, k, j]
        # vol_terms_Q_tilde_x2[ex, ey, v, i, j] = \sum_{k=1}^n Dhat_y[j,k] * Q_tilde_x1[ex, ey, v, i, k]
        vol_terms_Q_tilde_x1 = jnp.einsum('ik,xyvkj->xyvij', Dhat_x, Q_tilde_x1)
        vol_terms_Q_tilde_x2 = jnp.einsum('jk,xyvik->xyvij', Dhat_y, Q_tilde_x2)
        vol_terms_Q_tilde_y1 = jnp.einsum('ik,xyvkj->xyvij', Dhat_x, Q_tilde_y1)
        vol_terms_Q_tilde_y2 = jnp.einsum('jk,xyvik->xyvij', Dhat_y, Q_tilde_y2) 
        
        vol_terms_Q_tilde_x = vol_terms_Q_tilde_x1 + vol_terms_Q_tilde_x2
        vol_terms_Q_tilde_y = vol_terms_Q_tilde_y1 + vol_terms_Q_tilde_y2
        
        # gradients of conservative variables
        g_cons_x = 1.0 / J * (surf_terms_Q_tilde_x + vol_terms_Q_tilde_x)
        g_cons_y = 1.0 / J * (surf_terms_Q_tilde_y + vol_terms_Q_tilde_y)

        rvrx = (g_cons_x[:,:,2,:,:] - W[:,:,2,:,:] * g_cons_x[:,:,0,:,:]) / W[:,:,0,:,:]
        rury = (g_cons_y[:,:,1,:,:] - W[:,:,1,:,:] * g_cons_y[:,:,0,:,:]) / W[:,:,0,:,:]
        
        omega = rvrx - rury
        
        return omega

                
    @partial(jax.jit, static_argnums=(0))
    def computetimederivative(self, Q:jax.Array, t: float) -> jax.Array:
        
        """
        Compute the time derivative of Q, dQ/dt, at all nodes.
        
        Parameters:
            (e : self.no_elements, f: self.no_faces, v : self.equ_info.n_eq, n : self.no_nodes_x, m: self.no_nodes_y)
            Name        |   Type    |     Shape    | Description
            Solution variables:
            Q           (jax.Array)  (ex,ey,v,n,m)      : 5D array storing the variables on all nodes.
            
            Q_L_ini_x   (jax.Array)  (fx,ey,v,m)        : Initial LEFT values attached to faces along x-direction.
            Q_R_ini_x   (jax.Array)  (fx,ey,v,m)        : Initial RIGHT values attached to faces along x-direction.
            Q_L_ini_y   (jax.Array)  (fy,ex,v,n)        : Initial LEFT values attached to faces along y-direction.
            Q_R_ini_y   (jax.Array)  (fy,ex,v,n)        : Initial RIGHT values attached to faces along y-direction.
            
            W_L_ini_x   (jax.Array)  (fx,ey,v,m)        : Initial LEFT primitive variables attached to faces along x-direction.
            W_R_ini_x   (jax.Array)  (fx,ey,v,m)        : Initial RIGHT primitive variables attached to faces along x-direction.
            W_L_ini_y   (jax.Array)  (fy,ex,v,n)        : Initial LEFT primitive variables attached to faces along y-direction.
            W_R_ini_y   (jax.Array)  (fy,ex,v,n)        : Initial RIGHT primitive variables attached to faces along y-direction.
                        
            Qdot        (jax.Array)  (ex,ey,v,n,m)      : dQ/dt on all nodes.

            Flux variables:
            F_ini_L     (jax.Array)  (fx,ey,v,m)        : Initial LEFT x-direction fluxes
            F_ini_R     (jax.Array)  (fx,ey,v,m)        : Initial RIGHT x-direction fluxes
            F_ini_L     (jax.Array)  (fy,ex,v,n)        : Initial LEFT y-direction fluxes
            F_ini_R     (jax.Array)  (fy,ex,v,n)        : Initial RIGHT y-direction fluxes
            
            F_EC        (jax.Array)  (ex,ey,v,n,m,n,m)  : Two-point entropy stable x-direction fluxes
            G_EC        (jax.Array)  (ex,ey,v,n,m,n,m)  : Two-point entropy stable y-direction fluxes

        Returns:
            Qdot        (jax.Array)                     : Time derivative of Q, dQ/dt, at all nodes.
        """
        # x-direction
        no_eles_x    = self.mesh.no_elements_x
        no_faces_x   = self.mesh.no_faces_x
        no_nodes_x   = self.mesh.no_nodes_x   
        #D_x          = self.mesh.dG_x.D
        Dhat_x       = self.mesh.dG_x.DD
        l_x_L        = self.mesh.dG_x.l_L
        l_x_R        = self.mesh.dG_x.l_R
        lw_x_L       = self.mesh.dG_x.lw_L                               
        lw_x_R       = self.mesh.dG_x.lw_R                               
        
        # y-direction
        no_eles_y    = self.mesh.no_elements_y
        no_faces_y   = self.mesh.no_faces_y
        no_nodes_y   = self.mesh.no_nodes_y
        #D_y          = self.mesh.dG_y.D
        Dhat_y       = self.mesh.dG_y.DD
        l_y_L        = self.mesh.dG_y.l_L
        l_y_R        = self.mesh.dG_y.l_R
        lw_y_L       = self.mesh.dG_y.lw_L
        lw_y_R       = self.mesh.dG_y.lw_R
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables
        
        # mesh transform
        X_xi    = self.mesh.X_xi
        Y_eta   = self.mesh.Y_eta
        X_eta   = self.mesh.X_eta
        Y_xi    = self.mesh.Y_xi
        J       = self.mesh.J

        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================   
        
        Q_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # LEFT  value of Q_ini on all faces
        Q_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # RIGHT value of Q_ini on all faces
        Q_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
        Q_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
         
        # For Legendre-Gauss elements (interior faces)
        Q_L_ini_x = Q_L_ini_x.at[ 1:, :, :, :].set(jnp.einsum('...ij,i->...j', Q , l_x_R))   #'xyvij,i->xyvj'
        Q_R_ini_x = Q_R_ini_x.at[:-1, :, :, :].set(jnp.einsum('...ij,i->...j', Q , l_x_L))
        Q_L_ini_y = Q_L_ini_y.at[ 1:, :, :, :].set(jnp.einsum('xyvij,j->yxvi', Q , l_y_R))
        Q_R_ini_y = Q_R_ini_y.at[:-1, :, :, :].set(jnp.einsum('xyvij,j->yxvi', Q , l_y_L))
        

        # #   =============================================================================
        # #   || Expose Boundary condition for W (periodic & dirichlet & non-reflection) ||
        # #   =============================================================================
            
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            
            if self.info_equ.var_type == "conservative":
            
                # periodic or non-reflection
                Q_ext_L_x, Q_ext_R_x = self.boundary_condition.ExternalState( Q_L_ini_x[-1,:,:,:], Q_R_ini_x[0,:,:,:], t, 0 )   # x-axis
                Q_ext_L_y, Q_ext_R_y = self.boundary_condition.ExternalState( Q_L_ini_y[-1,:,:,:], Q_R_ini_y[0,:,:,:], t, 1 )   # y-axis
            
                Q_L_ini_x = Q_L_ini_x.at[ 0, :, :, :].set(Q_ext_L_x)
                Q_R_ini_x = Q_R_ini_x.at[-1, :, :, :].set(Q_ext_R_x)
                Q_L_ini_y = Q_L_ini_y.at[ 0, :, :, :].set(Q_ext_L_y)
                Q_R_ini_y = Q_R_ini_y.at[-1, :, :, :].set(Q_ext_R_y)
                
                # compute primitive variables on interfaces
                W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x)
                W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x)
                W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y)
                W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y)
                
            elif self.info_equ.var_type == "primitive":
                
                # # compute primitive variables on interfaces
                W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x) 
                W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x) 
                W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y) 
                W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y) 
                
                # periodic or non-reflection
                W_ext_L_x, W_ext_R_x = self.boundary_condition.ExternalState( W_L_ini_x[-1,:,:,:], W_R_ini_x[0,:,:,:], t, 0 )   # x-axis
                W_ext_L_y, W_ext_R_y = self.boundary_condition.ExternalState( W_L_ini_y[-1,:,:,:], W_R_ini_y[0,:,:,:], t, 1 )   # y-axis
                
                W_L_ini_x = W_L_ini_x.at[ 0, :, :, :].set(W_ext_L_x)
                W_R_ini_x = W_R_ini_x.at[-1, :, :, :].set(W_ext_R_x)
                W_L_ini_y = W_L_ini_y.at[ 0, :, :, :].set(W_ext_L_y)
                W_R_ini_y = W_R_ini_y.at[-1, :, :, :].set(W_ext_R_y)
                    
                Q_L_ini_x = Q_L_ini_x.at[ 0, :, :, :].set(self.prim_to_cons_boundaries(W_ext_L_x))
                Q_R_ini_x = Q_R_ini_x.at[-1, :, :, :].set(self.prim_to_cons_boundaries(W_ext_R_x))
                Q_L_ini_y = Q_L_ini_y.at[ 0, :, :, :].set(self.prim_to_cons_boundaries(W_ext_L_y))
                Q_R_ini_y = Q_R_ini_y.at[-1, :, :, :].set(self.prim_to_cons_boundaries(W_ext_R_y))
        
        # compute primitive variables on nodes
        #W = self.cons_to_prim_nodes(Q)

        # # x-direction flux (F)    
        # F_ini_L = self.convectionflux_x_faces(Q_L_ini_x)
        # F_ini_R = -1 * self.convectionflux_x_faces(Q_R_ini_x)
        # # y-direction flux (G) 
        # G_ini_L = self.convectionflux_y_faces(Q_L_ini_y)
        # G_ini_R = -1 * self.convectionflux_y_faces(Q_R_ini_y)
        
        # volume entropy-conservative flux 
        F_inv, G_inv = self.convectionflux_nodes(Q)
        
        # # surface entropy-conservative flux
        # F_EC_sur = self.two_point_entropy_flux_surfaces_x(Q_L_ini_x, Q_R_ini_x)
        # G_EC_sur = self.two_point_entropy_flux_surfaces_y(Q_L_ini_y, Q_R_ini_y)
         
        # Compute the inviscid numerical flux using Riemann solver
        F_inv_L = self.riemann_solver.compute_numerical_flux_x( Q_L_ini_x, Q_R_ini_x, W_L_ini_x, W_R_ini_x)
        F_inv_R = -1.0 * F_inv_L
        G_inv_L = self.riemann_solver.compute_numerical_flux_y( Q_L_ini_y, Q_R_ini_y, W_L_ini_y, W_R_ini_y)
        G_inv_R = -1.0 * G_inv_L
        
        #  Compute the total flux 
        # On faces 
        F_L, G_L = F_inv_L, G_inv_L
        F_R, G_R = F_inv_R, G_inv_R
        
        # transfer to contravariant fluxes
        # volume
        F_inv_contrav =  Y_eta * F_inv - X_eta * G_inv
        G_inv_contrav = - Y_xi * F_inv +  X_xi * G_inv
        
        # surface
        F_L_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_eta) + jnp.square(X_eta)) / J * F_L
        F_R_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_eta) + jnp.square(X_eta)) / J * F_R
        G_L_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_xi) + jnp.square(X_xi)) / J * G_L
        G_R_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_xi) + jnp.square(X_xi)) / J * G_R
        
        # F_ini_L_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_eta) + jnp.square(X_eta)) / J * F_ini_L
        # F_ini_R_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_eta) + jnp.square(X_eta)) / J * F_ini_R
        # G_ini_L_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_xi) + jnp.square(X_xi)) / J * G_ini_L
        # G_ini_R_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_xi) + jnp.square(X_xi)) / J * G_ini_R
        
        # DF[ex, ey, v, i, j] = \sum_{k=1}^n D_x[i,k] * F_EC[ex, ey, v, i, j, k, j]
        # DG[ex, ey, v, i, j] = \sum_{k=1}^n D_y[j,k] * F_EC[ex, ey, v, i, j, i, k]
        DF_contrav = jnp.einsum('ik,xyvkj->xyvij', Dhat_x, F_inv_contrav)
        DG_contrav = jnp.einsum('jk,xyvik->xyvij', Dhat_y, G_inv_contrav)

        vol_terms = DF_contrav + DG_contrav
      
        # # Reshape for broadcasting
        # dF_L_contrav = F_L_contrav - F_ini_L_contrav
        # dF_R_contrav = F_R_contrav - F_ini_R_contrav
        # dG_L_contrav = G_L_contrav - G_ini_L_contrav  # do not cancel each other in the first sub-time step
        # dG_R_contrav = G_R_contrav - G_ini_R_contrav
        
        #print(dF_L_contrav.shape)
        #print(dG_L_contrav.shape)
        
        #Compute the contribution of face values
        # dF_L_l_R[ex,ey,v,i,j] = dF_L[ex,ey,v,j] * l_x_R[i]
        # dF_R_l_L[ex,ey,v,i,j] = dF_R[ex,ey,v,j] * l_x_L[i]
        # dG_L_l_R[ex,ey,v,i,j] = dG_L[ey,ex,v,i] * l_y_R[j]
        # dG_R_l_L[ex,ey,v,i,j] = dG_R[ey,ex,v,i] * l_y_L[j]
        F_L_contrav_l_R = jnp.einsum('...j,i->...ij', F_L_contrav[1: , : ,:, :], lw_x_R)
        F_R_contrav_l_L = jnp.einsum('...j,i->...ij', F_R_contrav[:-1, : ,:, :], lw_x_L)
        G_L_contrav_l_R = jnp.einsum('yxvi,j->xyvij', G_L_contrav[1: , : ,:, :], lw_y_R)
        G_R_contrav_l_L = jnp.einsum('yxvi,j->xyvij', G_R_contrav[:-1, : ,:, :], lw_y_L)
        
        surf_terms =  F_L_contrav_l_R + F_R_contrav_l_L + G_L_contrav_l_R + G_R_contrav_l_L  #
        
        # -------------------------forcing-----------------------------#

        
        forcing = self.compute_forcing( Q, t )
        # -------------------------forcing-----------------------------#
        
        #inviscid_fluxes = surf_terms + vol_terms
        
        # # viscous terms
        
        # Q_tilde_x1 =   Y_eta * Q 
        # Q_tilde_x2 = -  Y_xi * Q
        # Q_tilde_y1 = - X_eta * Q
        # Q_tilde_y2 =    X_xi * Q
        
        # Q_tilde_L_x1 =   Y_eta * Q_L_ini_x         # LEFT  value of Q_ini on all faces
        # Q_tilde_R_x1 =   Y_eta * Q_R_ini_x         # RIGHT value of Q_ini on all faces
        # Q_tilde_L_x2 =  - Y_xi * Q_L_ini_y
        # Q_tilde_R_x2 =  - Y_xi * Q_R_ini_y
        
        # Q_tilde_L_y1 = - X_eta * Q_L_ini_x 
        # Q_tilde_R_y1 = - X_eta * Q_R_ini_x
        # Q_tilde_L_y2 =    X_xi * Q_L_ini_y
        # Q_tilde_R_y2 =    X_xi * Q_R_ini_y
        
        # # BR1 (central scheme)
        # # x-dtirection
        # Q_tilde_L_x1_ast = 0.5 * (Q_tilde_L_x1 + Q_tilde_R_x1)
        # Q_tilde_L_x2_ast = 0.5 * (Q_tilde_L_x2 + Q_tilde_R_x2)
        # Q_tilde_R_x1_ast = - Q_tilde_L_x1_ast
        # Q_tilde_R_x2_ast = - Q_tilde_L_x2_ast
        
        # # y-direction
        # Q_tilde_L_y1_ast = 0.5 * (Q_tilde_L_y1 + Q_tilde_R_y1)
        # Q_tilde_L_y2_ast = 0.5 * (Q_tilde_L_y2 + Q_tilde_R_y2)
        # Q_tilde_R_y1_ast = - Q_tilde_L_y1_ast
        # Q_tilde_R_y2_ast = - Q_tilde_L_y2_ast

        # # Q_tilde_R_x_ast_lw_R[ex,ey,v,i,j] = Q_tilde_L_x_ast[ex,ey,v,j] * l_x_R[i]
        # Q_tilde_R_x1_ast_lw_R = jnp.einsum('...j,i->...ij', Q_tilde_L_x1_ast[1: , : ,:, :], lw_x_R)
        # Q_tilde_L_x1_ast_lw_L = jnp.einsum('...j,i->...ij', Q_tilde_R_x1_ast[:-1, : ,:, :], lw_x_L)
        # Q_tilde_R_x2_ast_lw_R = jnp.einsum('yxvi,j->xyvij', Q_tilde_L_x2_ast[1: , : ,:, :], lw_y_R)
        # Q_tilde_L_x2_ast_lw_L = jnp.einsum('yxvi,j->xyvij', Q_tilde_R_x2_ast[:-1, : ,:, :], lw_y_L)
        
        # #print(Q_tilde_R_x1_ast_lw_R.shape)
        # #print(Q_tilde_R_x2_ast_lw_R.shape)
        
        # Q_tilde_R_y1_ast_lw_R = jnp.einsum('...j,i->...ij', Q_tilde_L_y1_ast[1: , : ,:, :], lw_x_R)
        # Q_tilde_L_y1_ast_lw_L = jnp.einsum('...j,i->...ij', Q_tilde_R_y1_ast[:-1, : ,:, :], lw_x_L)
        # Q_tilde_R_y2_ast_lw_R = jnp.einsum('yxvi,j->xyvij', Q_tilde_L_y2_ast[1: , : ,:, :], lw_y_R)
        # Q_tilde_L_y2_ast_lw_L = jnp.einsum('yxvi,j->xyvij', Q_tilde_R_y2_ast[:-1, : ,:, :], lw_y_L)
         
        # surf_terms_Q_tilde_x = Q_tilde_R_x1_ast_lw_R + Q_tilde_L_x1_ast_lw_L + Q_tilde_R_x2_ast_lw_R + Q_tilde_L_x2_ast_lw_L
        # surf_terms_Q_tilde_y = Q_tilde_R_y1_ast_lw_R + Q_tilde_L_y1_ast_lw_L + Q_tilde_R_y2_ast_lw_R + Q_tilde_L_y2_ast_lw_L
        
        # # vol_terms_Q_tilde_x1[ex, ey, v, i, j] = \sum_{k=1}^n Dhat_x[i,k] * Q_tilde_x1[ex, ey, v, k, j]
        # # vol_terms_Q_tilde_x2[ex, ey, v, i, j] = \sum_{k=1}^n Dhat_y[j,k] * Q_tilde_x1[ex, ey, v, i, k]
        # vol_terms_Q_tilde_x1 = jnp.einsum('ik,xyvkj->xyvij', Dhat_x, Q_tilde_x1)
        # vol_terms_Q_tilde_x2 = jnp.einsum('jk,xyvik->xyvij', Dhat_y, Q_tilde_x2)
        # vol_terms_Q_tilde_y1 = jnp.einsum('ik,xyvkj->xyvij', Dhat_x, Q_tilde_y1)
        # vol_terms_Q_tilde_y2 = jnp.einsum('jk,xyvik->xyvij', Dhat_y, Q_tilde_y2) 
        
        # vol_terms_Q_tilde_x = vol_terms_Q_tilde_x1 + vol_terms_Q_tilde_x2
        # vol_terms_Q_tilde_y = vol_terms_Q_tilde_y1 + vol_terms_Q_tilde_y2
        
        # # gradients of conservative variables
        # g_cons_x = 1.0 / J * (surf_terms_Q_tilde_x + vol_terms_Q_tilde_x)
        # g_cons_y = 1.0 / J * (surf_terms_Q_tilde_y + vol_terms_Q_tilde_y)
        
        # rurx = (g_cons_x[:,:,1,:,:] - W[:,:,1,:,:] * g_cons_x[:,:,0,:,:]) / W[:,:,0,:,:]
        # rvrx = (g_cons_x[:,:,2,:,:] - W[:,:,2,:,:] * g_cons_x[:,:,0,:,:]) / W[:,:,0,:,:]
        # rury = (g_cons_y[:,:,1,:,:] - W[:,:,1,:,:] * g_cons_y[:,:,0,:,:]) / W[:,:,0,:,:]
        # rvry = (g_cons_y[:,:,2,:,:] - W[:,:,2,:,:] * g_cons_y[:,:,0,:,:]) / W[:,:,0,:,:]
        
        # #compute Taylor microscale \lambda
        # #self.compute_lambda_Taylor(W, rurx, rury, rvrx, rvry)
        
        # tau_xx = (2 * self.mu + self.lambda_b) * rurx + self.lambda_b * rvry 
        # tau_yy = (2 * self.mu + self.lambda_b) * rvry + self.lambda_b * rurx
        # tau_xy = self.mu * (rury + rvrx)
        
        # cons1 = jnp.square(W[:,:,1,:,:]) + jnp.square(W[:,:,2,:,:]) - Q[:,:,3,:,:]/Q[:,:,0,:,:]
        
        # q_x = - self.gamma * self.mu / self.Pr * (cons1 * g_cons_x[:,:,0,:,:] - W[:,:,1,:,:] * g_cons_x[:,:,1,:,:] - W[:,:,2,:,:] * g_cons_x[:,:,2,:,:] + g_cons_x[:,:,3,:,:])
        # q_y = - self.gamma * self.mu / self.Pr * (cons1 * g_cons_y[:,:,0,:,:] - W[:,:,1,:,:] * g_cons_y[:,:,1,:,:] - W[:,:,2,:,:] * g_cons_y[:,:,2,:,:] + g_cons_y[:,:,3,:,:])
        
        # F_vis_energy = W[:,:,1,:,:] * tau_xx + W[:,:,2,:,:] * tau_xy - q_x
        # G_vis_energy = W[:,:,1,:,:] * tau_xy + W[:,:,2,:,:] * tau_yy - q_y
        
        # F_vis = jnp.zeros_like(Q)
        # G_vis = jnp.zeros_like(Q)
        
        # F_vis = F_vis.at[:,:,1,:,:].set(tau_xx)
        # F_vis = F_vis.at[:,:,2,:,:].set(tau_xy)
        # F_vis = F_vis.at[:,:,3,:,:].set(F_vis_energy)
        
        # G_vis = G_vis.at[:,:,1,:,:].set(tau_xy)
        # G_vis = G_vis.at[:,:,2,:,:].set(tau_yy)
        # G_vis = G_vis.at[:,:,3,:,:].set(G_vis_energy)
        
        # F_vis_L = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # LEFT  value of Q_ini on all faces
        # F_vis_R = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # RIGHT value of Q_ini on all faces
        # G_vis_L = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
        # G_vis_R = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
         
        # # For Legendre-Gauss-Lobatto elements
        # F_vis_L = F_vis_L.at[ 1:, :, :, :].set(F_vis[:, :, :,-1, :])
        # F_vis_R = F_vis_R.at[:-1, :, :, :].set(F_vis[:, :, :, 0, :])
        # G_vis_L = G_vis_L.at[ 1:, :, :, :].set(G_vis[:, :, :, :,-1].transpose(1, 0, 2, 3))
        # G_vis_R = G_vis_R.at[:-1, :, :, :].set(G_vis[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # # impose periodic boundary condition on F_vis and G_vis
        # F_vis_L = F_vis_L.at[ 0, :, :, :].set(F_vis_L[-1,:,:,:])
        # F_vis_R = F_vis_R.at[-1, :, :, :].set(F_vis_R[ 0,:,:,:])
        # G_vis_L = G_vis_L.at[ 0, :, :, :].set(G_vis_L[-1,:,:,:])
        # G_vis_R = G_vis_R.at[-1, :, :, :].set(G_vis_R[ 0,:,:,:])
        
        # # BR1 (central scheme)
        # F_vis_L_ast = 0.5 * (F_vis_L + F_vis_R)
        # G_vis_L_ast = 0.5 * (G_vis_L + G_vis_R)
        # F_vis_R_ast = - F_vis_L_ast
        # G_vis_R_ast = - G_vis_L_ast
        
        # # transfer to contravariant fluxes
        # # volume
        # F_vis_contrav =  Y_eta * F_vis - X_eta * G_vis
        # G_vis_contrav = - Y_xi * F_vis +  X_xi * G_vis
        # # surface
        # F_vis_L_ast_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_eta) + jnp.square(X_eta)) / J * F_vis_L_ast
        # F_vis_R_ast_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_eta) + jnp.square(X_eta)) / J * F_vis_R_ast
        # G_vis_L_ast_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_xi) + jnp.square(X_xi)) / J * G_vis_L_ast
        # G_vis_R_ast_contrav = jnp.abs(J) * jnp.sqrt(jnp.square(Y_xi) + jnp.square(X_xi)) / J * G_vis_R_ast
        
        # # F_vis_L_ast_lw_R[ex,ey,v,i,j] = F_vis_L_ast[ex,ey,v,j] * l_x_R[i]
        # F_vis_L_ast_contrav_lw_R = jnp.einsum('...j,i->...ij', F_vis_L_ast_contrav[1: , : ,:, :], lw_x_R)
        # F_vis_R_ast_contrav_lw_L = jnp.einsum('...j,i->...ij', F_vis_R_ast_contrav[:-1, : ,:, :], lw_x_L)
        # G_vis_L_ast_contrav_lw_R = jnp.einsum('yxvi,j->xyvij', G_vis_L_ast_contrav[1: , : ,:, :], lw_y_R)
        # G_vis_R_ast_contrav_lw_L = jnp.einsum('yxvi,j->xyvij', G_vis_R_ast_contrav[:-1, : ,:, :], lw_y_L)
        
        # surf_terms_v    = F_vis_L_ast_contrav_lw_R + F_vis_R_ast_contrav_lw_L + G_vis_L_ast_contrav_lw_R + G_vis_R_ast_contrav_lw_L
        
        # vol_terms_v_x = jnp.einsum('ik,xyvkj->xyvij', Dhat_x, F_vis_contrav)
        # vol_terms_v_y = jnp.einsum('jk,xyvik->xyvij', Dhat_y, G_vis_contrav)
        
        # vol_terms_v = vol_terms_v_x + vol_terms_v_y 
        
        # time derivatives
        Qdot = - 1.0/J * ( surf_terms + vol_terms ) + forcing
        #Qdot = - 1.0/J * ( surf_terms + vol_terms ) + 1.0/J * ( surf_terms_v + vol_terms_v) + forcing
        
        #Qdot = - 1.0/J * ( vol_terms ) + 1.0/J * ( vol_terms_v) + forcing
        
        return Qdot