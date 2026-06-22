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

class NS_LGL_R(SpatialSolver):
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        super().__init__(mesh, info_equ, fluid_properties, boundary_condition, numerical_setup)
        
        self.riemann_solver   : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver](self.info_equ, self.fluid_properties)
        #self.riemann_solver_v : RiemannSolver = DICT_RIEMANN_SOLVER[self.numerical_setup.riemann_solver_v](self.info_equ, self.fluid_properties)
        
        # Initialize compiled methods after all regular methods are defined
        #self._initialize_compiled_methods()
        
        self.gamma = self.fluid_properties.specific_heat_ratio
        self.mu         = self.fluid_properties.dynamic_viscosity
        self.lambda_b   = self.fluid_properties.bulk_viscosity
        self.Pr         = self.fluid_properties.prandtl_number
        
        self.c_grad_q   = - self.gamma * self.mu / (self.gamma - 1.0 ) /self.Pr
        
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
        rho_inv = 1.0 /  rho                
        u   = Q[:, :, 1, :] * rho_inv
        v   = Q[:, :, 2, :] * rho_inv                    
        E   = Q[:, :, 3, :]                        
        p   = (self.gamma - 1.0) * (E - 0.5 * rho * (jnp.square(u) + jnp.square(v))) 
        T   = (self.gamma - 1.0) * (E * rho_inv  - 0.5 * (jnp.square(u) + jnp.square(v)))   # without R  :T = p/rho
        
        W = jnp.stack([rho, u, v, T, p], axis=2)   # New axis at position 2
        
        return W
    
    @partial(jax.jit, static_argnums=(0))
    def prim_to_cons_nodes(self, W:jax.Array)-> jax.Array:
        """Transfer primitive variables W to conservative variables Q on all nodes
            2D version
        """
        rho = W[:, :, 0, :, :]                     
        u   = W[:, :, 1, :, :]
        v   = W[:, :, 2, :, :]                 
        p   = W[:, :, 4, :, :]   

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
        p   = W[:, 4, :] 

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
        
        tmp_x = 0.5*(self.mesh.poly_order_x + 1.0)*(dF_L_contrav[1: , : ,:, :] + jnp.power(-1, self.mesh.poly_order_x)*dF_R_contrav[:-1, : ,:, :])
        tmp_y = 0.5*(self.mesh.poly_order_y + 1.0)*(dG_L_contrav[1: , : ,:, :] + jnp.power(-1, self.mesh.poly_order_y)*dG_R_contrav[:-1, : ,:, :])
        
        c_x = jnp.einsum('xyvj,i->xyvij', tmp_x,self.v_q_x)
        c_y = jnp.einsum('yxvi,j->xyvij', tmp_y,self.v_q_y)
        
        correction = c_x + c_y
        
        return correction
    
    @partial(jax.jit, static_argnums=(0))
    def compute_vorticity(self, Q:jax.Array, t: float) -> jax.Array:
        # x-direction
        no_eles_x    = self.mesh.no_elements_x
        no_faces_x   = self.mesh.no_faces_x
        no_nodes_x   = self.mesh.no_nodes_x   
        D_x          = self.mesh.dG_x.D
        #lw_x_L       = self.mesh.dG_x.lw_L                               
        #lw_x_R       = self.mesh.dG_x.lw_R  
                                     
        
        # y-direction
        no_eles_y    = self.mesh.no_elements_y
        no_faces_y   = self.mesh.no_faces_y
        no_nodes_y   = self.mesh.no_nodes_y
        D_y          = self.mesh.dG_y.D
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
  
        Q_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # LEFT  value of Q_ini on all faces
        Q_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # RIGHT value of Q_ini on all faces
        Q_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
        Q_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))
        
        W_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs + 1, no_nodes_y))         # LEFT  value of Q_ini on all faces
        W_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs + 1, no_nodes_y))         # RIGHT value of Q_ini on all faces
        W_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs + 1, no_nodes_x))         
        W_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs + 1, no_nodes_x))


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
        
        # W_L_ini_x = W_L_ini_x.at[ 1:, :, :, :].set(W[:, :, :,-1, :])
        # W_R_ini_x = W_R_ini_x.at[:-1, :, :, :].set(W[:, :, :, 0, :])
        # W_L_ini_y = W_L_ini_y.at[ 1:, :, :, :].set(W[:, :, :, :,-1].transpose(1, 0, 2, 3))
        # W_R_ini_y = W_R_ini_y.at[:-1, :, :, :].set(W[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # viscous tems
        # Q_tilde_x1 =  Y_eta * Q 
        # Q_tilde_x2 = - Y_xi * Q
        # Q_tilde_y1 = -X_eta * Q
        # Q_tilde_y2 =   X_xi * Q
        
        # Q_tilde_L_x1 = Y_eta * Q_L_ini_x
        # Q_tilde_R_x1 = Y_eta * Q_R_ini_x
        # Q_tilde_L_x2 = -Y_xi * Q_L_ini_x
        # Q_tilde_R_x2 = -Y_xi * Q_R_ini_x
        
        # Q_tilde_L_y1 = -X_eta * Q_L_ini_y
        # Q_tilde_R_y1 = -X_eta * Q_R_ini_y
        # Q_tilde_L_y2 =  X_xi * Q_L_ini_y
        # Q_tilde_R_y2 =  X_xi * Q_R_ini_y
                
        # # BR1 (central scheme)
        # Q_L_R_mean_x = 0.5 * (Q_L_ini_x + Q_R_ini_x)
        # Q_L_R_mean_y = 0.5 * (Q_L_ini_y + Q_R_ini_y)
        # # x-dtirection
        # Q_tilde_L_x1_ast =   Y_eta * Q_L_R_mean_x
        # Q_tilde_L_x2_ast = - Y_xi * Q_L_R_mean_y
        # Q_tilde_R_x1_ast = - Q_tilde_L_x1_ast
        # Q_tilde_R_x2_ast = - Q_tilde_L_x2_ast
        
        # # y-direction
        # Q_tilde_L_y1_ast = - X_eta * Q_L_R_mean_x
        # Q_tilde_L_y2_ast =   X_xi * Q_L_R_mean_y
        # Q_tilde_R_y1_ast = - Q_tilde_L_y1_ast
        # Q_tilde_R_y2_ast = - Q_tilde_L_y2_ast
        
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
        
        # g_cons_x = vol_terms_Q_tilde_x1 + vol_terms_Q_tilde_x2
        # g_cons_y = vol_terms_Q_tilde_y1 + vol_terms_Q_tilde_y2
        
        g_primitive_x = vol_terms_W_tilde_x1 + vol_terms_W_tilde_x2
        g_primitive_y = vol_terms_W_tilde_y1 + vol_terms_W_tilde_y2
        
        # surface
        # #-x
        # dQ_tilde_L_x1 = Q_tilde_L_x1_ast - Q_tilde_L_x1
        # dQ_tilde_R_x1 = Q_tilde_R_x1_ast + Q_tilde_R_x1
        # dQ_tilde_L_x2 = Q_tilde_L_x2_ast - Q_tilde_L_x2
        # dQ_tilde_R_x2 = Q_tilde_R_x2_ast + Q_tilde_R_x2
        
        # #-y
        # dQ_tilde_L_y1 = Q_tilde_L_y1_ast - Q_tilde_L_y1
        # dQ_tilde_R_y1 = Q_tilde_R_y1_ast + Q_tilde_R_y1
        # dQ_tilde_L_y2 = Q_tilde_L_y2_ast - Q_tilde_L_y2
        # dQ_tilde_R_y2 = Q_tilde_R_y2_ast + Q_tilde_R_y2
        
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
        
        g_primitive_x = g_primitive_x.at[ :, :, :, 0, :].add(dW_tilde_R_x1[:-1, : ,:, :]*self.w0_inv_x)
        g_primitive_x = g_primitive_x.at[ :, :, :,-1, :].add(dW_tilde_L_x1[ 1:, : ,:, :]*self.w0_inv_x)
        g_primitive_x = g_primitive_x.at[ :, :, :, :, 0].add(dW_tilde_R_x2[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        g_primitive_x = g_primitive_x.at[ :, :, :, :,-1].add(dW_tilde_L_x2[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        
        g_primitive_y = g_primitive_y.at[ :, :, :, 0, :].add(dW_tilde_R_y1[:-1, : ,:, :]*self.w0_inv_x)
        g_primitive_y = g_primitive_y.at[ :, :, :,-1, :].add(dW_tilde_L_y1[ 1:, : ,:, :]*self.w0_inv_x)
        g_primitive_y = g_primitive_y.at[ :, :, :, :, 0].add(dW_tilde_R_y2[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        g_primitive_y = g_primitive_y.at[ :, :, :, :,-1].add(dW_tilde_L_y2[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        
        g_primitive_x = 1.0 / J * g_primitive_x
        g_primitive_y = 1.0 / J * g_primitive_y
        
        rvrx = g_primitive_x[:,:,1,:,:]
        rury = g_primitive_y[:,:,0,:,:]
        
        omega = rvrx - rury
        
        print('here')
        
        return omega
    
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
        #lw_x_L       = self.mesh.dG_x.lw_L                               
        #lw_x_R       = self.mesh.dG_x.lw_R  
                                     
        
        # y-direction
        no_eles_y    = self.mesh.no_elements_y
        no_faces_y   = self.mesh.no_faces_y
        no_nodes_y   = self.mesh.no_nodes_y
        no_nodes_y_ho   = self.mesh.no_nodes_y_ho
        D_y          = self.mesh.dG_y.D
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

        # assciate memery  
        Q_L_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # LEFT  value of Q_ini on all faces
        Q_R_ini_x = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         # RIGHT value of Q_ini on all faces
        Q_L_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
        Q_R_ini_y = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))
        
        Q_L_ini_x_ho = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))        
        Q_R_ini_x_ho = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y_ho))        
        Q_L_ini_y_ho = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho))         
        Q_R_ini_y_ho = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x_ho))
        
        F_inv_L = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         
        F_inv_R = jnp.ones((no_faces_x, no_eles_y, no_eqs, no_nodes_y))         
        G_inv_L = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x))         
        G_inv_R = jnp.ones((no_faces_y, no_eles_x, no_eqs, no_nodes_x)) 
        
        F_vis_L = jnp.ones((no_faces_x, no_eles_y, no_eqs - 1, no_nodes_y))         
        F_vis_R = jnp.ones((no_faces_x, no_eles_y, no_eqs - 1, no_nodes_y))         
        G_vis_L = jnp.ones((no_faces_y, no_eles_x, no_eqs - 1, no_nodes_x))         
        G_vis_R = jnp.ones((no_faces_y, no_eles_x, no_eqs - 1, no_nodes_x))
        
        resi = jnp.zeros_like(Q)

        #   ================================================================
        #   || Interpolate the values on the LEFT and RIGHT element faces ||
        #   ================================================================           
         
        # For Legendre-Gauss-Lobatto elements
        Q_L_ini_x = Q_L_ini_x.at[ 1:, :, :, :].set(Q[:, :, :,-1, :])
        Q_R_ini_x = Q_R_ini_x.at[:-1, :, :, :].set(Q[:, :, :, 0, :])
        Q_L_ini_y = Q_L_ini_y.at[ 1:, :, :, :].set(Q[:, :, :, :,-1].transpose(1, 0, 2, 3))
        Q_R_ini_y = Q_R_ini_y.at[:-1, :, :, :].set(Q[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        Q_L_ini_x_ho = Q_L_ini_x_ho.at[ 1:, :, :, :].set(Q_ho[:, :, :,-1, :])
        Q_R_ini_x_ho = Q_R_ini_x_ho.at[:-1, :, :, :].set(Q_ho[:, :, :, 0, :])
        Q_L_ini_y_ho = Q_L_ini_y_ho.at[ 1:, :, :, :].set(Q_ho[:, :, :, :,-1].transpose(1, 0, 2, 3))
        Q_R_ini_y_ho = Q_R_ini_y_ho.at[:-1, :, :, :].set(Q_ho[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # #   =============================================================================
        # #   || Expose Boundary condition for W (periodic & dirichlet & non-reflection) ||
        # #   =============================================================================
            
        if any("periodic" in self.boundary_condition.types[variable].values() or
               "non-reflection" in self.boundary_condition.types[variable].values() or
               "dirichlet" in self.boundary_condition.types[variable].values() for variable in variables):  
            
            # periodic or non-reflection  
            Q_ext_L_x_ho, Q_ext_R_x_ho = self.boundary_condition.ExternalState( Q_L_ini_x_ho[-1,:,:,:], Q_R_ini_x_ho[0,:,:,:], t, 0 )   # x-axis
            Q_ext_L_y_ho, Q_ext_R_y_ho = self.boundary_condition.ExternalState( Q_L_ini_y_ho[-1,:,:,:], Q_R_ini_y_ho[0,:,:,:], t, 1 )   # y-axis
            
            Q_L_ini_x_ho = Q_L_ini_x_ho.at[ 0, :, :, :].set(Q_ext_L_x_ho)
            Q_R_ini_x_ho = Q_R_ini_x_ho.at[-1, :, :, :].set(Q_ext_R_x_ho)
            Q_L_ini_y_ho = Q_L_ini_y_ho.at[ 0, :, :, :].set(Q_ext_L_y_ho)
            Q_R_ini_y_ho = Q_R_ini_y_ho.at[-1, :, :, :].set(Q_ext_R_y_ho)
            
        # compute primitive variables on nodes
        W = self.cons_to_prim_nodes(Q)
        
        # compute primitive variables on interfaces
        W_L_ini_x_ho = self.cons_to_prim_faces(Q_L_ini_x_ho)
        W_R_ini_x_ho = self.cons_to_prim_faces(Q_R_ini_x_ho)
        W_L_ini_y_ho = self.cons_to_prim_faces(Q_L_ini_y_ho)
        W_R_ini_y_ho = self.cons_to_prim_faces(Q_R_ini_y_ho)
        
        W_L_ini_x = self.filter_y.apply_filtering_y_face(W_L_ini_x_ho)
        W_R_ini_x = self.filter_y.apply_filtering_y_face(W_R_ini_x_ho)
        W_L_ini_y = self.filter_x.apply_filtering_x_face(W_L_ini_y_ho)
        W_R_ini_y = self.filter_x.apply_filtering_x_face(W_R_ini_y_ho)
        
        # W_L_ini_x = self.cons_to_prim_faces(Q_L_ini_x)
        # W_R_ini_x = self.cons_to_prim_faces(Q_R_ini_x)
        # W_L_ini_y = self.cons_to_prim_faces(Q_L_ini_y)
        # W_R_ini_y = self.cons_to_prim_faces(Q_R_ini_y)

        # inviscid flux
        #F, G = self.convectionflux_nodes(Q) 
        F_inv_ho, G_inv_ho = self.convectionflux_nodes(Q_ho)
        F_inv_ho_semi = self.filter_y.apply_filtering_y(F_inv_ho)
        G_inv_ho_semi = self.filter_y.apply_filtering_y(G_inv_ho)
        F_inv = self.filter_x.apply_filtering_x(F_inv_ho_semi)
        G_inv = self.filter_x.apply_filtering_x(G_inv_ho_semi)

        # x-direction flux (F)
        
        F_inv_L = F_inv_L.at[ 1:, :, :, :].set(F_inv[:, :, :,-1, :])
        F_inv_R = F_inv_R.at[:-1, :, :, :].set(-1.0*F_inv[:, :, :, 0, :])
        G_inv_L = G_inv_L.at[ 1:, :, :, :].set(G_inv[:, :, :, :,-1].transpose(1, 0, 2, 3))
        G_inv_R = G_inv_R.at[:-1, :, :, :].set(-1.0*G_inv[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # F_ini_L = self.convectionflux_x_faces(Q_L_ini_x)
        # F_ini_R = -1 * self.convectionflux_x_faces(Q_R_ini_x)
        # # y-direction flux (G) 
        # G_ini_L = self.convectionflux_y_faces(Q_L_ini_y)
        # G_ini_R = -1 * self.convectionflux_y_faces(Q_R_ini_y)
        

         
        # Compute the inviscid numerical flux using Riemann solver
        # F_inv_L = self.riemann_solver.compute_numerical_flux_x( Q_L_ini_x, Q_R_ini_x, W_L_ini_x, W_R_ini_x)
        # G_inv_L = self.riemann_solver.compute_numerical_flux_y( Q_L_ini_y, Q_R_ini_y, W_L_ini_y, W_R_ini_y)
        # F_inv_R = -1.0 * F_inv_L
        # G_inv_R = -1.0 * G_inv_L
        
        # Compute the inviscid numerical flux using Riemann solver
        F_inv_L_ast_ho = self.riemann_solver.compute_numerical_flux_x( Q_L_ini_x_ho, Q_R_ini_x_ho, W_L_ini_x_ho, W_R_ini_x_ho)
        G_inv_L_ast_ho = self.riemann_solver.compute_numerical_flux_y( Q_L_ini_y_ho, Q_R_ini_y_ho, W_L_ini_y_ho, W_R_ini_y_ho)
         
        F_inv_L_ast = self.filter_y.apply_filtering_y_face(F_inv_L_ast_ho)
        G_inv_L_ast = self.filter_x.apply_filtering_x_face(G_inv_L_ast_ho)
        
        F_inv_R_ast = -1.0 * F_inv_L_ast
        G_inv_R_ast = -1.0 * G_inv_L_ast
        
        #  Compute the total flux 
        # # On faces 
        # F_L, G_L = F_inv_L, G_inv_L
        # F_R, G_R = F_inv_R, G_inv_R
        
        # surface
        # Reshape for broadcasting
        dF_inv_L_contrav = contrav_x * (F_inv_L_ast - F_inv_L)
        dF_inv_R_contrav = contrav_x * (F_inv_R_ast - F_inv_R)
        dG_inv_L_contrav = contrav_y * (G_inv_L_ast - G_inv_L)  # do not cancel each other in the first sub-time step
        dG_inv_R_contrav = contrav_y * (G_inv_R_ast - G_inv_R)
        
        # #add the surface contribution of inviscid terms
        # resi = resi.at[ :, :, :, 0, :].add(dF_inv_R_contrav[:-1, : ,:, :]*self.w0_inv_x)
        # resi = resi.at[ :, :, :,-1, :].add(dF_inv_L_contrav[ 1:, : ,:, :]*self.w0_inv_x)
        # resi = resi.at[ :, :, :, :, 0].add(dG_inv_R_contrav[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        # resi = resi.at[ :, :, :, :,-1].add(dG_inv_L_contrav[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        
        # viscous tems
        # 
        W_tilde_x1 =  Y_eta * W[:,:,1:4,:,:]  
        W_tilde_x2 = - Y_xi * W[:,:,1:4,:,:]
        W_tilde_y1 = -X_eta * W[:,:,1:4,:,:]
        W_tilde_y2 =   X_xi * W[:,:,1:4,:,:]
        
        W_tilde_L_x1 = Y_eta * W_L_ini_x[:,:,1:4,:]
        W_tilde_R_x1 = Y_eta * W_R_ini_x[:,:,1:4,:]
        W_tilde_L_x2 = -Y_xi * W_L_ini_x[:,:,1:4,:]
        W_tilde_R_x2 = -Y_xi * W_R_ini_x[:,:,1:4,:]
        
        W_tilde_L_y1 = -X_eta * W_L_ini_y[:,:,1:4,:]
        W_tilde_R_y1 = -X_eta * W_R_ini_y[:,:,1:4,:]
        W_tilde_L_y2 =  X_xi * W_L_ini_y[:,:,1:4,:]
        W_tilde_R_y2 =  X_xi * W_R_ini_y[:,:,1:4,:]
                
        #BR1 (central scheme)
        W_L_R_mean_x = 0.5 * (W_L_ini_x[:,:,1:4,:] + W_R_ini_x[:,:,1:4,:])   # modified here!!!
        W_L_R_mean_y = 0.5 * (W_L_ini_y[:,:,1:4,:] + W_R_ini_y[:,:,1:4,:])
        
        # W_L_R_mean_x_ho = 0.5 * (W_L_ini_x_ho[:,:,1:4,:] + W_R_ini_x_ho[:,:,1:4,:])
        # W_L_R_mean_y_ho = 0.5 * (W_L_ini_y_ho[:,:,1:4,:] + W_R_ini_y_ho[:,:,1:4,:])
        
        # W_L_R_mean_x = self.filter_y.apply_filtering_y_face(W_L_R_mean_x_ho)
        # W_L_R_mean_y = self.filter_x.apply_filtering_x_face(W_L_R_mean_y_ho)
        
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
        
        g_uvT_x = vol_terms_W_tilde_x1 + vol_terms_W_tilde_x2
        g_uvT_y = vol_terms_W_tilde_y1 + vol_terms_W_tilde_y2
        
        # surface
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
        
        g_uvT_x = g_uvT_x.at[ :, :, :, 0, :].add(dW_tilde_R_x1[:-1, : ,:, :]*self.w0_inv_x)
        g_uvT_x = g_uvT_x.at[ :, :, :,-1, :].add(dW_tilde_L_x1[ 1:, : ,:, :]*self.w0_inv_x)
        g_uvT_x = g_uvT_x.at[ :, :, :, :, 0].add(dW_tilde_R_x2[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        g_uvT_x = g_uvT_x.at[ :, :, :, :,-1].add(dW_tilde_L_x2[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        
        g_uvT_y = g_uvT_y.at[ :, :, :, 0, :].add(dW_tilde_R_y1[:-1, : ,:, :]*self.w0_inv_x)
        g_uvT_y = g_uvT_y.at[ :, :, :,-1, :].add(dW_tilde_L_y1[ 1:, : ,:, :]*self.w0_inv_x)
        g_uvT_y = g_uvT_y.at[ :, :, :, :, 0].add(dW_tilde_R_y2[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        g_uvT_y = g_uvT_y.at[ :, :, :, :,-1].add(dW_tilde_L_y2[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        
        # corrective forcing for g_uvT
        corrective_forcing_g_uvT_x = self.compute_corrective_forcing(dW_tilde_L_x1, dW_tilde_R_x1, dW_tilde_L_x2, dW_tilde_R_x2)
        corrective_forcing_g_uvT_y = self.compute_corrective_forcing(dW_tilde_L_y1, dW_tilde_R_y1, dW_tilde_L_y2, dW_tilde_R_y2)
        
        g_uvT_x = 1.0 / J * (g_uvT_x + corrective_forcing_g_uvT_x)
        g_uvT_y = 1.0 / J * (g_uvT_y + corrective_forcing_g_uvT_y)
        
        #compute Taylor microscale \lambda
        #self.compute_lambda_Taylor(W, rurx, rury, rvrx, rvry)
        
        tau_xx = (2 * self.mu + self.lambda_b) * g_uvT_x[:,:,0,:,:] + self.lambda_b * g_uvT_y[:,:,1,:,:]
        tau_yy = (2 * self.mu + self.lambda_b) * g_uvT_y[:,:,1,:,:] + self.lambda_b * g_uvT_x[:,:,0,:,:]
        tau_xy = self.mu * (g_uvT_x[:,:,1,:,:] + g_uvT_y[:,:,0,:,:])
        
        #cons1 = jnp.square(W[:,:,1,:,:]) + jnp.square(W[:,:,2,:,:]) - Q[:,:,3,:,:]/Q[:,:,0,:,:]
        
        q_x = self.c_grad_q * g_uvT_x[:,:,3,:,:]
        q_y = self.c_grad_q * g_uvT_y[:,:,3,:,:]
        
        F_vis_energy = W[:,:,1,:,:] * tau_xx + W[:,:,2,:,:] * tau_xy - q_x
        G_vis_energy = W[:,:,1,:,:] * tau_xy + W[:,:,2,:,:] * tau_yy - q_y
        
        # F_vis = jnp.zeros_like(Q)
        # G_vis = jnp.zeros_like(Q)
        
        # F_vis and G_vis are peojected ho viscous flux
        F_vis = jnp.stack([tau_xx, tau_xy, F_vis_energy], axis=2)
        G_vis = jnp.stack([tau_xy, tau_yy, G_vis_energy], axis=2)
        
        # For Legendre-Gauss-Lobatto elements
        F_vis_L = F_vis_L.at[ 1:, :, :, :].set( F_vis[:, :, :,-1, :])
        F_vis_R = F_vis_R.at[:-1, :, :, :].set(-F_vis[:, :, :, 0, :])
        G_vis_L = G_vis_L.at[ 1:, :, :, :].set( G_vis[:, :, :, :,-1].transpose(1, 0, 2, 3))
        G_vis_R = G_vis_R.at[:-1, :, :, :].set(-G_vis[:, :, :, :, 0].transpose(1, 0, 2, 3))
        
        # impose periodic boundary condition on F_vis and G_vis
        F_vis_L = F_vis_L.at[ 0, :, :, :].set(F_vis_L[-1,:,:,:])
        F_vis_R = F_vis_R.at[-1, :, :, :].set(F_vis_R[ 0,:,:,:])
        G_vis_L = G_vis_L.at[ 0, :, :, :].set(G_vis_L[-1,:,:,:])
        G_vis_R = G_vis_R.at[-1, :, :, :].set(G_vis_R[ 0,:,:,:])
        
        # BR1 (central scheme)
        F_vis_L_ast = 0.5 * (F_vis_L - F_vis_R)
        G_vis_L_ast = 0.5 * (G_vis_L - G_vis_R)
        F_vis_R_ast = - F_vis_L_ast
        G_vis_R_ast = - G_vis_L_ast
        
        # compute the total flux
        F_total = F_inv.at[:,:,1:4,:,:].add( - F_vis )
        G_total = G_inv.at[:,:,1:4,:,:].add( - G_vis )
    
        # transfer to contravariant fluxes
        # volume
        F_total_contrav =  Y_eta * F_total - X_eta * G_total
        G_total_contrav = - Y_xi * F_total +  X_xi * G_total
        
        # surface 
        dF_vis_L_ast_contrav = contrav_x * (F_vis_L_ast - F_vis_L)
        dF_vis_R_ast_contrav = contrav_x * (F_vis_R_ast - F_vis_R)
        dG_vis_L_ast_contrav = contrav_y * (G_vis_L_ast - G_vis_L)
        dG_vis_R_ast_contrav = contrav_y * (G_vis_R_ast - G_vis_R)
        
        resi = resi + jnp.einsum('ik,xyvkj->xyvij', D_x, F_total_contrav)
        resi = resi + jnp.einsum('jk,xyvik->xyvij', D_y, G_total_contrav)
        
        #forcing = self.compute_forcing(Q, t)
        #forcing = self.compute_forcing_projection(Q, t)
        
        dF_L_contrav = dF_inv_L_contrav.at[:,:,1:4,:].add( - dF_vis_L_ast_contrav )
        dF_R_contrav = dF_inv_R_contrav.at[:,:,1:4,:].add( - dF_vis_R_ast_contrav )
        dG_L_contrav = dG_inv_L_contrav.at[:,:,1:4,:].add( - dG_vis_L_ast_contrav )
        dG_R_contrav = dG_inv_R_contrav.at[:,:,1:4,:].add( - dG_vis_R_ast_contrav )
        
        #add the surface contribution of viscous terms
        resi = resi.at[ :, :, :, 0, :].add(dF_R_contrav[:-1, : ,:, :]*self.w0_inv_x)
        resi = resi.at[ :, :, :,-1, :].add(dF_L_contrav[ 1:, : ,:, :]*self.w0_inv_x)
        resi = resi.at[ :, :, :, :, 0].add(dG_R_contrav[:-1, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        resi = resi.at[ :, :, :, :,-1].add(dG_L_contrav[ 1:, : ,:, :].transpose(1, 0, 2, 3)*self.w0_inv_y)
        
        corrective_forcing = self.compute_corrective_forcing(dF_L_contrav, dF_R_contrav, dG_L_contrav, dG_R_contrav)
        
        #corrective_forcing = self.compute_corrective_forcing(dF_inv_L_contrav, dF_inv_R_contrav, dG_inv_L_contrav, dG_inv_R_contrav)
        
        # time derivatives
        Qdot = - 1.0/J * (resi + corrective_forcing) #+ forcing
        
        return Qdot