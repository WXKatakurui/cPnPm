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

class Euler_LGL_R_HO_P(SpatialSolver):
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        super().__init__(mesh, info_equ, fluid_properties, boundary_condition, numerical_setup)
        
        self.riemann_solver   : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver](self.info_equ, self.fluid_properties)
        #self.riemann_solver_v : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver_v](self.info_equ, self.fluid_properties)
        
        # Initialize compiled methods after all regular methods are defined
        #self._initialize_compiled_methods()
        
        self.gamma = self.fluid_properties.specific_heat_ratio
        
        self.reconstructor    : Reconstructor = DICT_RECONSTRUCTORS["projection_ls_2d"](self.mesh.dG_x)
        
        self.V_x          = self.mesh.dG_x.basis.compute_legendre_vandermonde(self.mesh.dG_x.xi)
        self.V_y          = self.mesh.dG_y.basis.compute_legendre_vandermonde(self.mesh.dG_y.xi)
        self.v_q_x        = self.V_x[:,-1]
        self.v_q_y        = self.V_y[:,-1]
        
        self.forcing_functions = []
        for variable in self.info_equ.variables:
            if type(self.info_equ.forcing[variable]) == str:
                forcing_fun = eval(self.info_equ.forcing[variable])
            elif type(self.info_equ.forcing[variable]) == float:
                forcing_fun = self.info_equ.forcing[variable]
            self.forcing_functions.append(forcing_fun)
            
        self.X_ho, self.Y_ho = jnp.meshgrid(self.mesh.x_nodes_ho_flatten, self.mesh.y_nodes_ho_flatten, indexing='ij')
        
        self.filter_x : Filter = DICT_FILTERS['Legendre'](self.mesh.dG_x, self.mesh.dG_ho_x)
        self.filter_y : Filter = DICT_FILTERS['Legendre'](self.mesh.dG_y, self.mesh.dG_ho_y)
        
        self.w0_inv_x = 1.0/self.mesh.dG_x.w[0]
        self.w0_inv_y = 1.0/self.mesh.dG_y.w[0]
        
        self.w0_inv_x_ho = 1.0/self.mesh.dG_ho_x.w[0]
        self.w0_inv_y_ho = 1.0/self.mesh.dG_ho_y.w[0]
            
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
    def convectionflux_x_faces(self, Q:jax.Array) -> jax.Array:
        """Compute x-convection flux(F) of euler on faces 
            2D version
        """
        rho_inv = 1.0/Q[:, :, 0, :]
        p       = (self.gamma - 1.0) * (Q[:, :, 3, :] - 0.5 * rho_inv * (jnp.square(Q[:, :, 1, :]) + jnp.square(Q[:, :, 2, :])))    # Pressure (p)
        
        flux_rho        = Q[:, :, 1, :]                                    # rhou
        flux_momentum_x = rho_inv * jnp.square(Q[:, :, 1, :]) + p          # rhouu + p
        flux_momentum_y = rho_inv * Q[:, :, 1, :] * Q[:, :, 2, :]          # rhouv
        flux_energy     = rho_inv * Q[:, :, 1, :] * (Q[:, :, 3, :] + p)    # u(E + p)

        return jnp.stack([flux_rho, flux_momentum_x, flux_momentum_y, flux_energy], axis=2)
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_y_faces(self, Q:jax.Array) -> jax.Array:
        """Compute y-convection flux (G) of euler on faces 
            2D version
        """
        rho_inv     = 1.0/Q[:, :, 0, :]                                           
        p       = (self.gamma - 1.0) * (Q[:, :, 3, :] - 0.5 * rho_inv * (jnp.square(Q[:, :, 1, :]) + jnp.square(Q[:, :, 2, :])))    # Pressure (p)
        
        flux_rho        = Q[:, :, 2, :]                                           # rhou
        flux_momentum_x = rho_inv * Q[:, :, 1, :] * Q[:, :, 2, :]                 # rhovu
        flux_momentum_y = rho_inv * jnp.square(Q[:, :, 2, :]) + p                 # rhovv + p
        flux_energy     = rho_inv * Q[:, :, 2, :] * (Q[:, :, 3, :] + p)           # v(E + p)

        return jnp.stack([flux_rho, flux_momentum_x, flux_momentum_y, flux_energy], axis=2)
    
    @partial(jax.jit, static_argnums=(0))
    def convectionflux_nodes(self, Q:jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Compute convection flux(F and G) of euler on interior nodes 
            2D version
        """
        rho_inv = 1.0/Q[:, :, 0, :, :] 
        p       = (self.gamma - 1.0) * (Q[:, :, 3, :, :] - 0.5 * rho_inv * (jnp.square(Q[:, :, 1, :, :]) + jnp.square(Q[:, :, 2, :, :])))    # Pressure (p)
        
        flux_rho_x        = Q[:, :, 1, :, :]                                       # rhou
        flux_rho_y        = Q[:, :, 2, :, :]                                       # rhov
        flux_momentum_x_x = rho_inv * jnp.square(Q[:, :, 1, :, :]) + p             # rhouu + p
        flux_momentum_y_x = rho_inv * Q[:, :, 1, :, :] * Q[:, :, 2, :, :]          # rhouv
        flux_momentum_x_y = flux_momentum_y_x                                      # rhovu
        flux_momentum_y_y = rho_inv * jnp.square(Q[:, :, 2, :, :]) + p                # rhovv + p
        flux_energy_x     = rho_inv * Q[:, :, 1, :, :] * (Q[:, :, 3, :, :] + p)    # u(E + p)
        flux_energy_y     = rho_inv * Q[:, :, 2, :, :] * (Q[:, :, 3, :, :] + p)          # v(E + p)
        
        F = jnp.stack([flux_rho_x, flux_momentum_x_x, flux_momentum_y_x, flux_energy_x], axis=2)
        G = jnp.stack([flux_rho_y, flux_momentum_x_y, flux_momentum_y_y, flux_energy_y], axis=2)

        return F, G
    
    @partial(jax.jit, static_argnums=(0))
    def two_point_entropy_flux(self, Q:jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Compute two-point entropy flux: F#_EC (Pirozzoli form)
            2D version
        """
        rho = Q[:, :, 0, :, :]                                                # Density (rho)
        u   = Q[:, :, 1, :, :] / rho                                          # Velocity (u)
        v   = Q[:, :, 2, :, :] / rho                                          # Velocity (v)
        E   = Q[:, :, 3, :, :]                                                # Total energy (E)
        p   = (self.gamma - 1.0) * (E - 0.5 * rho * (jnp.square(u) + jnp.square(v)))      # Pressure (p)
        h   = (E + p) / rho                                                   # specific enthalpy (h)
        
        rho_mean    = 0.5 * (rho[:, :, None, None, :, :] + rho[:, :, :, :, None, None])
        u_mean      = 0.5 * (u[:, :, None, None, :, :] + u[:, :, :, :, None, None])
        v_mean      = 0.5 * (v[:, :, None, None, :, :] + v[:, :, :, :, None, None])
        p_mean      = 0.5 * (p[:, :, None, None, :, :] + p[:, :, :, :, None, None])
        h_mean      = 0.5 * (h[:, :, None, None, :, :] + h[:, :, :, :, None, None])
        
        F_EC = jnp.stack([
            rho_mean * u_mean,
            rho_mean * jnp.square(u_mean) + p_mean,
            rho_mean * u_mean * v_mean,
            rho_mean * u_mean * h_mean
        ], axis=2)
        
        # y-direction
        G_EC = jnp.stack([
            rho_mean * v_mean,
            rho_mean * u_mean * v_mean,
            rho_mean * jnp.square(v_mean) + p_mean,
            rho_mean * v_mean * h_mean
        ], axis=2)
        
        return F_EC, G_EC
    
    @partial(jax.jit, static_argnums=(0))
    def compute_forcing_projection(self, Q:jax.Array, t: float) -> jax.Array:
        
        S = jnp.zeros_like(Q)
        
        for v in range(self.info_equ.n_eq):
            if callable(self.forcing_functions[v]): 
                
                s_ho_flatten = self.forcing_functions[v](self.X_ho, self.Y_ho, t)
                s_ho    = s_ho_flatten.reshape(self.mesh.no_elements_x, self.mesh.no_nodes_x_ho, self.mesh.no_elements_y, self.mesh.no_nodes_y_ho)
                s_ho    = s_ho.transpose(0, 2, 1, 3)
                
                
                s_semi  = self.filter_x.apply_filtering_x_var(s_ho)
                s       = self.filter_y.apply_filtering_y_var(s_semi)
                
                #print('here')
                
                
            elif isinstance(self.forcing_functions[v], float):
                s = self.forcing_functions[v]
                #print('here2')
            
            S = S.at[:,:,v,:,:].set(s)
            
        return S
    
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
    def compute_corrective_forcing(self, dF_L_contrav:jax.Array, dF_R_contrav:jax.Array, dG_L_contrav:jax.Array, dG_R_contrav:jax.Array)-> jax.Array:
        
        tmp_x = (dF_L_contrav[1: , : ,:, :] + jnp.power(-1, self.mesh.poly_order_x)*dF_R_contrav[:-1, : ,:, :])
        tmp_y = (dG_L_contrav[1: , : ,:, :] + jnp.power(-1, self.mesh.poly_order_y)*dG_R_contrav[:-1, : ,:, :])
        
        c_x = 0.5*(self.mesh.poly_order_x + 1.0)*jnp.einsum('xyvj,i->xyvij', tmp_x,self.v_q_x)
        c_y = 0.5*(self.mesh.poly_order_y + 1.0)*jnp.einsum('xyvi,j->xyvij', tmp_y,self.v_q_y)
        
        correction = c_x + c_y
        
        return correction
    
    @partial(jax.jit, static_argnums=(0))
    def compute_vorticity_ho(self, Q:jax.Array, t: float) -> jax.Array:
        # x-direction
        no_eles_x    = self.mesh.no_elements_x
        no_faces_x   = self.mesh.no_faces_x
        #no_nodes_x   = self.mesh.no_nodes_x
        no_nodes_x_ho   = self.mesh.no_nodes_x_ho
        D_x          = self.mesh.dG_ho_x.D
        #lw_x_L       = self.mesh.dG_x.lw_L                               
        #lw_x_R       = self.mesh.dG_x.lw_R  
                                     
        
        # y-direction
        no_eles_y    = self.mesh.no_elements_y
        no_faces_y   = self.mesh.no_faces_y
        #no_nodes_y   = self.mesh.no_nodes_y
        no_nodes_y_ho   = self.mesh.no_nodes_y_ho
        D_y          = self.mesh.dG_ho_y.D
        #lw_y_L       = self.mesh.dG_y.lw_L
        #lw_y_R       = self.mesh.dG_y.lw_R
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables
        
        # mesh transform
        X_xi    = self.mesh.X_xi
        Y_eta   = self.mesh.Y_eta
        X_eta   = self.mesh.X_eta
        Y_xi    = self.mesh.Y_xi
        J       = self.mesh.J
  
        # assciate memery
  
        Q_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))         # LEFT  value of Q_ini on all faces
        Q_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))         # RIGHT value of Q_ini on all faces
        Q_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho))         
        Q_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho))
        
        W_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs + 1, no_nodes_y_ho))         # LEFT  value of Q_ini on all faces
        W_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs + 1, no_nodes_y_ho))         # RIGHT value of Q_ini on all faces
        W_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs + 1, no_nodes_x_ho))         
        W_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs + 1, no_nodes_x_ho))


        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================           
         
        # For Legendre-Gauss-Lobatto elements
        Q_L_ini_x = Q_L_ini_x.at[ 1:, :, :, :].set(Q[:, :, :,-1, :])
        Q_R_ini_x = Q_R_ini_x.at[:-1, :, :, :].set(Q[:, :, :, 0, :])
        Q_L_ini_y = Q_L_ini_y.at[ 1:, :, :, :].set(Q[:, :, :, :,-1].transpose(1, 0, 2, 3))
        Q_R_ini_y = Q_R_ini_y.at[:-1, :, :, :].set(Q[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # #   =============================================================================
        # #   || Expose Boundary condition for W (periodic & dirichlet & non-reflection) ||
        # #   =============================================================================
            
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            
            # periodic or non-reflection
            Q_ext_L_x, Q_ext_R_x = self.boundary_condition.ExternalState( Q_L_ini_x[-1,:,:,:], Q_R_ini_x[0,:,:,:], t, 0 )   # x-axis
            Q_ext_L_y, Q_ext_R_y = self.boundary_condition.ExternalState( Q_L_ini_y[-1,:,:,:], Q_R_ini_y[0,:,:,:], t, 1 )   # y-axis
            
            Q_L_ini_x = Q_L_ini_x.at[ 0, :, :, :].set(Q_ext_L_x)
            Q_R_ini_x = Q_R_ini_x.at[-1, :, :, :].set(Q_ext_R_x)
            Q_L_ini_y = Q_L_ini_y.at[ 0, :, :, :].set(Q_ext_L_y)
            Q_R_ini_y = Q_R_ini_y.at[-1, :, :, :].set(Q_ext_R_y)
            
        # compute primitive variables on nodes
        W = self.cons_to_prim_nodes(Q)
        
        # compute primitive variables on interfaces
        W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x)
        W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x)
        W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y)
        W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y)
        
        # 
        W_tilde_x1 =  Y_eta * W[:,:,1:3,:,:] 
        W_tilde_x2 = - Y_xi * W[:,:,1:3,:,:]
        W_tilde_y1 = -X_eta * W[:,:,1:3,:,:]
        W_tilde_y2 =   X_xi * W[:,:,1:3,:,:]
        
        W_tilde_L_x1 = Y_eta * W_L_ini_x[:,:,1:3,:]
        W_tilde_R_x1 = Y_eta * W_R_ini_x[:,:,1:3,:]
        W_tilde_L_x2 = -Y_xi * W_L_ini_x[:,:,1:3,:]
        W_tilde_R_x2 = -Y_xi * W_R_ini_x[:,:,1:3,:]
        
        W_tilde_L_y1 = -X_eta * W_L_ini_y[:,:,1:3,:]
        W_tilde_R_y1 = -X_eta * W_R_ini_y[:,:,1:3,:]
        W_tilde_L_y2 =  X_xi * W_L_ini_y[:,:,1:3,:]
        W_tilde_R_y2 =  X_xi * W_R_ini_y[:,:,1:3,:]
                
        # BR1 (central scheme)
        W_L_R_mean_x = 0.5 * (W_L_ini_x[:,:,1:3,:] + W_R_ini_x[:,:,1:3,:])
        W_L_R_mean_y = 0.5 * (W_L_ini_y[:,:,1:3,:] + W_R_ini_y[:,:,1:3,:])
        # x-dtirection
        W_tilde_L_x1_ast =   Y_eta * W_L_R_mean_x
        W_tilde_L_x2_ast = - Y_xi * W_L_R_mean_y
        W_tilde_R_x1_ast = - W_tilde_L_x1_ast
        W_tilde_R_x2_ast = - W_tilde_L_x2_ast
        
        # y-direction
        W_tilde_L_y1_ast = - X_eta * W_L_R_mean_x
        W_tilde_L_y2_ast =   X_xi * W_L_R_mean_y
        W_tilde_R_y1_ast = - W_tilde_L_y1_ast
        W_tilde_R_y2_ast = - W_tilde_L_y2_ast
        
        # volume
        vol_terms_W_tilde_x1 = jnp.einsum('ik,xyvkj->xyvij', D_x, W_tilde_x1)
        vol_terms_W_tilde_x2 = jnp.einsum('jk,xyvik->xyvij', D_y, W_tilde_x2)
        vol_terms_W_tilde_y1 = jnp.einsum('ik,xyvkj->xyvij', D_x, W_tilde_y1)
        vol_terms_W_tilde_y2 = jnp.einsum('jk,xyvik->xyvij', D_y, W_tilde_y2) 
        
        g_primitive_x = vol_terms_W_tilde_x1 + vol_terms_W_tilde_x2
        g_primitive_y = vol_terms_W_tilde_y1 + vol_terms_W_tilde_y2
        
        #-x
        dW_tilde_L_x1 = W_tilde_L_x1_ast - W_tilde_L_x1
        dW_tilde_R_x1 = W_tilde_R_x1_ast + W_tilde_R_x1
        dW_tilde_L_x2 = W_tilde_L_x2_ast - W_tilde_L_x2
        dW_tilde_R_x2 = W_tilde_R_x2_ast + W_tilde_R_x2
        
        #-y
        dW_tilde_L_y1 = W_tilde_L_y1_ast - W_tilde_L_y1
        dW_tilde_R_y1 = W_tilde_R_y1_ast + W_tilde_R_y1
        dW_tilde_L_y2 = W_tilde_L_y2_ast - W_tilde_L_y2
        dW_tilde_R_y2 = W_tilde_R_y2_ast + W_tilde_R_y2
        
        g_primitive_x = g_primitive_x.at[ :, :, :, 0, :].add(dW_tilde_R_x1[:-1, : ,:, :]*self.w0_inv_x_ho)
        g_primitive_x = g_primitive_x.at[ :, :, :,-1, :].add(dW_tilde_L_x1[ 1:, : ,:, :]*self.w0_inv_x_ho)
        g_primitive_x = g_primitive_x.at[ :, :, :, :, 0].add(dW_tilde_R_x2[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y_ho)
        g_primitive_x = g_primitive_x.at[ :, :, :, :,-1].add(dW_tilde_L_x2[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y_ho)
        
        g_primitive_y = g_primitive_y.at[ :, :, :, 0, :].add(dW_tilde_R_y1[:-1, : ,:, :]*self.w0_inv_x_ho)
        g_primitive_y = g_primitive_y.at[ :, :, :,-1, :].add(dW_tilde_L_y1[ 1:, : ,:, :]*self.w0_inv_x_ho)
        g_primitive_y = g_primitive_y.at[ :, :, :, :, 0].add(dW_tilde_R_y2[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y_ho)
        g_primitive_y = g_primitive_y.at[ :, :, :, :,-1].add(dW_tilde_L_y2[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y_ho)
        
        g_primitive_x = 1.0 / J * g_primitive_x
        g_primitive_y = 1.0 / J * g_primitive_y
        
        rvrx = g_primitive_x[:,:,1,:,:]
        rury = g_primitive_y[:,:,0,:,:]
        
        omega = rvrx - rury
        
        #print('here')
        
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
        no_nodes_x_ho   = self.mesh.no_nodes_x_ho
        D_x          = self.mesh.dG_x.D
        D_x_ho        = self.mesh.dG_ho_x.D
        #lw_x_L       = self.mesh.dG_x.lw_L                               
        #lw_x_R       = self.mesh.dG_x.lw_R  
                                     
        
        # y-direction
        no_eles_y    = self.mesh.no_elements_y
        no_faces_y   = self.mesh.no_faces_y
        no_nodes_y   = self.mesh.no_nodes_y
        no_nodes_y_ho   = self.mesh.no_nodes_y_ho
        D_y          = self.mesh.dG_y.D
        D_y_ho        = self.mesh.dG_ho_y.D
        #lw_y_L       = self.mesh.dG_y.lw_L
        #lw_y_R       = self.mesh.dG_y.lw_R
        
        no_eqs     = self.info_equ.n_eq
        variables  = self.info_equ.variables
        
        # mesh transform
        X_xi    = self.mesh.X_xi
        Y_eta   = self.mesh.Y_eta
        X_eta   = self.mesh.X_eta
        Y_xi    = self.mesh.Y_xi
        J       = self.mesh.J
        contrav_x   = jnp.abs(J) * jnp.sqrt(jnp.square(Y_eta) + jnp.square(X_eta)) / J
        contrav_y   = jnp.abs(J) * jnp.sqrt(jnp.square(Y_xi) + jnp.square(X_xi)) / J
        
        # reconstructor
        Q_ho_semi    = self.reconstructor.reconstruct_high_order_solution_y(Q)
        Q_ho         = self.reconstructor.reconstruct_high_order_solution_x(Q_ho_semi)
        
        #print(Q_ho.shape)

        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================   
        
        Q_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # LEFT  value of Q_ini on all faces
        Q_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # RIGHT value of Q_ini on all faces
        Q_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
        Q_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))   
        
        Q_L_ini_x_ho = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))        
        Q_R_ini_x_ho = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))        
        Q_L_ini_y_ho = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho))         
        Q_R_ini_y_ho = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho))
        
        # ho test
        F_ini_L = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))         
        F_ini_R = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))         
        G_ini_L = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho))         
        G_ini_R = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho)) 
         
        # For Legendre-Gauss-Lobatto elements
        Q_L_ini_x = Q_L_ini_x.at[ 1:, :, :, :].set(Q[:, :, :,-1, :])
        Q_R_ini_x = Q_R_ini_x.at[:-1, :, :, :].set(Q[:, :, :, 0, :])
        Q_L_ini_y = Q_L_ini_y.at[ 1:, :, :, :].set(Q[:, :, :, :,-1].transpose(1, 0, 2, 3))
        Q_R_ini_y = Q_R_ini_y.at[:-1, :, :, :].set(Q[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        Q_L_ini_x_ho = Q_L_ini_x_ho.at[ 1:, :, :, :].set(Q_ho[:, :, :,-1, :])
        Q_R_ini_x_ho = Q_R_ini_x_ho.at[:-1, :, :, :].set(Q_ho[:, :, :, 0, :])
        Q_L_ini_y_ho = Q_L_ini_y_ho.at[ 1:, :, :, :].set(Q_ho[:, :, :, :,-1].transpose(1, 0, 2, 3))
        Q_R_ini_y_ho = Q_R_ini_y_ho.at[:-1, :, :, :].set(Q_ho[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # # compute primitive variables on interfaces
        # W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x)
        # W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x)
        # W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y)
        # W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y)
        
        # #   =============================================================================
        # #   || Expose Boundary condition for W (periodic & dirichlet & non-reflection) ||
        # #   =============================================================================
        
        # #start_time2 = time.time()  # Record start time
        # # Attension: the input of the function ExternalState_Q
        # if any("periodic" in self.boundary_condition.types[variable].values() or
        #        "non-reflection" in self.boundary_condition.types[variable].values() or
        #        "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            
        #     # periodic or non-reflection
        #     W_ext_L_x, W_ext_R_x = self.boundary_condition.ExternalState_W( W_L_ini_x[-1,:,:,:], W_R_ini_x[0,:,:,:], t, 0 )   # x-axis
        #     W_ext_L_y, W_ext_R_y = self.boundary_condition.ExternalState_W( W_L_ini_y[-1,:,:,:], W_R_ini_y[0,:,:,:], t, 1 )   # y-axis

        #     W_L_ini_x = W_L_ini_x.at[ 0, :, :, :].set(W_ext_L_x)
        #     W_R_ini_x = W_R_ini_x.at[-1, :, :, :].set(W_ext_R_x)
        #     W_L_ini_y = W_L_ini_y.at[ 0, :, :, :].set(W_ext_L_y)
        #     W_R_ini_y = W_R_ini_y.at[-1, :, :, :].set(W_ext_R_y)
            
        #     Q_L_ini_x = Q_L_ini_x.at[ 0, :, :, :].set(self.prim_to_cons_boundaries(W_ext_L_x))
        #     Q_R_ini_x = Q_R_ini_x.at[-1, :, :, :].set(self.prim_to_cons_boundaries(W_ext_R_x))
        #     Q_L_ini_y = Q_L_ini_y.at[ 0, :, :, :].set(self.prim_to_cons_boundaries(W_ext_L_y))
        #     Q_R_ini_y = Q_R_ini_y.at[-1, :, :, :].set(self.prim_to_cons_boundaries(W_ext_R_y))
            
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            
            # periodic or non-reflection
            #Q_ext_L_x, Q_ext_R_x = self.boundary_condition.ExternalState_W( Q_L_ini_x[-1,:,:,:], Q_R_ini_x[0,:,:,:], t, 0 )   # x-axis
            #Q_ext_L_y, Q_ext_R_y = self.boundary_condition.ExternalState_W( Q_L_ini_y[-1,:,:,:], Q_R_ini_y[0,:,:,:], t, 1 )   # y-axis
            # Q_ext_L_x, Q_ext_R_x = self.boundary_condition.ExternalState( Q_L_ini_x[-1,:,:,:], Q_R_ini_x[0,:,:,:], t, 0 )   # x-axis
            # Q_ext_L_y, Q_ext_R_y = self.boundary_condition.ExternalState( Q_L_ini_y[-1,:,:,:], Q_R_ini_y[0,:,:,:], t, 1 )   # y-axis
            
            Q_ext_L_x_ho, Q_ext_R_x_ho = self.boundary_condition.ExternalState( Q_L_ini_x_ho[-1,:,:,:], Q_R_ini_x_ho[0,:,:,:], t, 0 )   # x-axis
            Q_ext_L_y_ho, Q_ext_R_y_ho = self.boundary_condition.ExternalState( Q_L_ini_y_ho[-1,:,:,:], Q_R_ini_y_ho[0,:,:,:], t, 1 )   # y-axis
            
            # Q_L_ini_x = Q_L_ini_x.at[ 0, :, :, :].set(Q_ext_L_x)
            # Q_R_ini_x = Q_R_ini_x.at[-1, :, :, :].set(Q_ext_R_x)
            # Q_L_ini_y = Q_L_ini_y.at[ 0, :, :, :].set(Q_ext_L_y)
            # Q_R_ini_y = Q_R_ini_y.at[-1, :, :, :].set(Q_ext_R_y)
            
            Q_L_ini_x_ho = Q_L_ini_x_ho.at[ 0, :, :, :].set(Q_ext_L_x_ho)
            Q_R_ini_x_ho = Q_R_ini_x_ho.at[-1, :, :, :].set(Q_ext_R_x_ho)
            Q_L_ini_y_ho = Q_L_ini_y_ho.at[ 0, :, :, :].set(Q_ext_L_y_ho)
            Q_R_ini_y_ho = Q_R_ini_y_ho.at[-1, :, :, :].set(Q_ext_R_y_ho)
            
        # # compute primitive variables on interfaces
        # W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x)
        # W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x)
        # W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y)
        # W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y)
        
        W_L_ini_x_ho = self.cons_to_prim_faces(Q_L_ini_x_ho)
        W_R_ini_x_ho = self.cons_to_prim_faces(Q_R_ini_x_ho)
        W_L_ini_y_ho = self.cons_to_prim_faces(Q_L_ini_y_ho)
        W_R_ini_y_ho = self.cons_to_prim_faces(Q_R_ini_y_ho)


        # # # x-direction flux (F)    
        # F_ini_L = self.convectionflux_x_faces(Q_L_ini_x)
        # F_ini_R = -1 * self.convectionflux_x_faces(Q_R_ini_x)
        # # y-direction flux (G) 
        # G_ini_L = self.convectionflux_y_faces(Q_L_ini_y)
        # G_ini_R = -1 * self.convectionflux_y_faces(Q_R_ini_y)
        
        
        # # # x-direction flux (F)    
        # F_ini_L_ho = self.convectionflux_x_faces(Q_L_ini_x_ho)
        # F_ini_R_ho = -1 * self.convectionflux_x_faces(Q_R_ini_x_ho)
        # # y-direction flux (G) 
        # G_ini_L_ho = self.convectionflux_y_faces(Q_L_ini_y_ho)
        # G_ini_R_ho = -1 * self.convectionflux_y_faces(Q_R_ini_y_ho)
        
        # F_ini_L = self.filter_x.apply_filtering_x_face(F_ini_L_ho)
        # F_ini_R = self.filter_x.apply_filtering_x_face(F_ini_R_ho)
        # G_ini_L = self.filter_y.apply_filtering_y_face(G_ini_L_ho)
        # G_ini_R = self.filter_y.apply_filtering_y_face(G_ini_R_ho)
        
        # volume entropy-conservative flux 
        #F_EC, G_EC = self.two_point_entropy_flux(Q)
        F_ho, G_ho = self.convectionflux_nodes(Q_ho)
        # F_ho_semi = self.filter_x.apply_filtering_x(F_ho)
        # G_ho_semi = self.filter_y.apply_filtering_y(G_ho)
        # F = self.filter_y.apply_filtering_y(F_ho_semi)
        # G = self.filter_x.apply_filtering_x(G_ho_semi)
        F, G = F_ho, G_ho
        
        # F_ini_L = F_ini_L.at[ 1:, :, :, :].set(F[:, :, :,-1, :])
        # F_ini_R = F_ini_R.at[:-1, :, :, :].set(-1.0*F[:, :, :, 0, :])
        # G_ini_L = G_ini_L.at[ 1:, :, :, :].set(G[:, :, :, :,-1].transpose(1, 0, 2, 3))
        # G_ini_R = G_ini_R.at[:-1, :, :, :].set(-1.0*G[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # ho 
        F_ini_L = F_ini_L.at[ 1:, :, :, :].set(F_ho[:, :, :,-1, :])
        F_ini_R = F_ini_R.at[:-1, :, :, :].set(-1.0*F_ho[:, :, :, 0, :])
        G_ini_L = G_ini_L.at[ 1:, :, :, :].set(G_ho[:, :, :, :,-1].transpose(1, 0, 2, 3))
        G_ini_R = G_ini_R.at[:-1, :, :, :].set(-1.0*G_ho[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # # surface entropy-conservative flux
        # F_EC_sur = self.two_point_entropy_flux_surfaces_x(Q_L_ini_x, Q_R_ini_x)
        # G_EC_sur = self.two_point_entropy_flux_surfaces_y(Q_L_ini_y, Q_R_ini_y)
         
        # Compute the inviscid numerical flux using Riemann solver
        # F_inv_L = self.riemann_solver.compute_numerical_flux_x( Q_L_ini_x, Q_R_ini_x, W_L_ini_x, W_R_ini_x)
        # F_inv_R = -1.0 * F_inv_L
        # G_inv_L = self.riemann_solver.compute_numerical_flux_y( Q_L_ini_y, Q_R_ini_y, W_L_ini_y, W_R_ini_y)
        # G_inv_R = -1.0 * G_inv_L
        
        F_inv_L_ho = self.riemann_solver.compute_numerical_flux_x( Q_L_ini_x_ho, Q_R_ini_x_ho, W_L_ini_x_ho, W_R_ini_x_ho)
        G_inv_L_ho = self.riemann_solver.compute_numerical_flux_y( Q_L_ini_y_ho, Q_R_ini_y_ho, W_L_ini_y_ho, W_R_ini_y_ho)
         
        #F_inv_L = self.filter_y.apply_filtering_y_face(F_inv_L_ho)
        #G_inv_L = self.filter_x.apply_filtering_x_face(G_inv_L_ho)
        
        # ho
        F_inv_L = F_inv_L_ho
        G_inv_L = G_inv_L_ho
        
        F_inv_R = -1.0 * F_inv_L
        G_inv_R = -1.0 * G_inv_L
        
        #  Compute the total flux 
        # On faces 
        F_L, G_L = F_inv_L, G_inv_L
        F_R, G_R = F_inv_R, G_inv_R
        
        # volume
        # transfer to contravariant fluxes
        #F_EC_contrav =  Y_eta * F_EC - X_eta * G_EC
        #G_EC_contrav = - Y_xi * F_EC +  X_xi * G_EC
        F_contrav =  Y_eta * F - X_eta * G
        G_contrav = - Y_xi * F +  X_xi * G
        
        # F_contrav_ho =  Y_eta * F_ho- X_eta * G_ho
        # G_contrav_ho = - Y_xi * F_ho +  X_xi * G_ho
        
        # F_contrav_semi = self.filter_x.apply_filtering_x(F_contrav_ho)
        # G_contrav_semi = self.filter_y.apply_filtering_y(G_contrav_ho)
        
        # F_contrav = self.filter_y.apply_filtering_y(F_contrav_semi)
        # G_contrav = self.filter_x.apply_filtering_x(G_contrav_semi)
        
        #DF_contrav = 2 * jnp.einsum('ik,xyvijkj->xyvij', D_x, F_EC_contrav)
        #DG_contrav = 2 * jnp.einsum('jk,xyvijik->xyvij', D_y, G_EC_contrav)
        
        #DF_contrav = jnp.einsum('ik,xyvkj->xyvij', D_x, F_contrav)
        #DG_contrav = jnp.einsum('jk,xyvik->xyvij', D_y, G_contrav)
        
        DF_contrav_ho = jnp.einsum('ik,xyvkj->xyvij', D_x_ho, F_contrav)
        DG_contrav_ho = jnp.einsum('jk,xyvik->xyvij', D_y_ho, G_contrav)
        
        # DF_contrav = self.filter_y.apply_filtering_y(DF_contrav_ho)
        # DG_contrav = self.filter_x.apply_filtering_x(DG_contrav)
        
        #resi_c = DF_contrav + DG_contrav
        resi_c = DF_contrav_ho + DG_contrav_ho
        
        # surface
        # Reshape for broadcasting
        dF_L_contrav = contrav_x * (F_L - F_ini_L)
        dF_R_contrav = contrav_x * (F_R - F_ini_R)
        dG_L_contrav = contrav_y * (G_L - G_ini_L)  
        dG_R_contrav = contrav_y * (G_R - G_ini_R)
        
        #add the contribution of face values
        resi_c = resi_c.at[ :, :, :, 0, :].add(dF_R_contrav[:-1, : ,:, :]*self.w0_inv_x_ho)
        resi_c = resi_c.at[ :, :, :,-1, :].add(dF_L_contrav[ 1:, : ,:, :]*self.w0_inv_x_ho)
        resi_c = resi_c.at[ :, :, :, :, 0].add(dG_R_contrav[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y_ho)
        resi_c = resi_c.at[ :, :, :, :,-1].add(dG_L_contrav[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y_ho)
        
        resi_c_f_semi   = self.filter_x.apply_filtering_x(resi_c)
        resi_c_f        = self.filter_y.apply_filtering_y(resi_c_f_semi)
        
        #forcing = self.compute_forcing(Q, t)
        #forcing = self.compute_forcing_projection(Q, t)
        
        # corrective forcing
        #corrective_forcing = self.compute_corrective_forcing(dF_L_contrav, dF_R_contrav, dG_L_contrav, dG_R_contrav)
        
        # time derivatives
        Qdot = - 1.0/J * resi_c_f #+ forcing #- 1.0/J * 
        
        return Qdot