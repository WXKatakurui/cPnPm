# -*- coding: utf-8 -*-
"""
Created on Sat Mar  8 00:01:50 2025

@author: joker
"""

# from abc import ABC, abstractmethod
# from typing import Callable
from typing import Tuple

import jax
import jax.numpy as jnp
from functools import partial

# from jaxtnf.fluid_properties import FluidProperties
# from jaxtnf.info_equation import InfoEquation
from jaxtnf.spatial_solvers.reconstructors.reconstructor import Reconstructor
from jaxtnf.dgsem import NodalDiscontinuousGalerkin

class Projection_Reconstructor_LS_2D(Reconstructor):
    """
    Reconstruct high-order solution from low-order one for two-dimensional cases (structured)
    
    [1][2][3]
    [8][0][4]
    [7][6][5]
    
    """

    def __init__(self, dG) -> None:
        super().__init__(dG)
        self.point_type = self.dG.point_type
        self.n          = self.dG.order       
        self.r          = 4
        self.m          = self.n + self.r
        self.n_prime    = self.n + self.r
        self.dG_n_prime = NodalDiscontinuousGalerkin(self.n_prime, self.point_type)
        self.dG_m       = NodalDiscontinuousGalerkin(self.m, self.point_type)
        self.R,_        = self.compute_restriction_interpolation(self.dG, self.dG_n_prime)
        
        self.V_n_prime  = self.dG_n_prime.compute_legendre_vandermonde()
        self.V_n_prime_m, self.V_n_prime_p    = self.dG_n_prime.compute_legendre_vandermonde_mp(2.0)
        
        self.V_n             = self.dG.compute_legendre_vandermonde()
        self.V_n_inv         = jnp.linalg.inv(self.V_n)
        
        self.V_m             = self.dG_m.compute_legendre_vandermonde()
        self.V_m_tilde       = self.V_m[:,self.n+1:]
        
        #jax.debug.print("V_p_tilde = {val}", val = self.V_p_tilde)
        #self.V_p_tilde_pinv  = jnp.linalg.pinv(self.V_p_tilde)
        
        self.V_extend_n      = self.dG.compute_legendre_vandermonde_tilde(self.r)
        self.V_extend_n_pinv  = jnp.linalg.pinv(self.V_extend_n)
        
        self.RVV_m           = self.R @ self.V_n_prime_m[:,:self.n+1] @ self.V_n_inv
        self.RVV_0           = self.R @ self.V_n_prime[:,:self.n+1] @ self.V_n_inv
        self.RVV_p           = self.R @ self.V_n_prime_p[:,:self.n+1] @ self.V_n_inv
        
        self.reconstruction_matrix    = self.compute_reconstruction_matrix()
        self.phi_pinv           = self.compute_phi_pinv()
        
        
        
        self.R_ho,self.I_ho       = self.compute_restriction_interpolation(self.dG, self.dG_m)
        
    def compute_restriction_interpolation(self, dG, dG_m) -> Tuple[jax.Array, jax.Array]:
        
        # low-order(original)
        V       = dG.compute_legendre_vandermonde()
        V_inv   = dG.compute_legendre_vandermonde_inverse(V)
        
        # high-order(original)
        V_m       = dG_m.compute_legendre_vandermonde()
        V_m_inv   = dG_m.compute_legendre_vandermonde_inverse(V_m)
            
        R     = V@V_m_inv[:dG.num_nodes,:]  
        I     = V_m[:,:dG.num_nodes]@V_inv
        
        return R,I
    
    def compute_reconstruction_matrix(self) -> jax.Array:
        
        RV_m = self.R@self.V_n_prime_m[:,self.n+1:]
        RV_p = self.R@self.V_n_prime_p[:,self.n+1:]
        
        phi = jnp.vstack([RV_m, RV_p])
        
        #jax.debug.print("phi = {val}", val = phi)
        
        phi_pinv = jnp.linalg.pinv(phi)
        
        reconstruction_matrix = self.V_m_tilde@phi_pinv
        
        #jax.debug.print("self.V_m_tilde = {val}", val = self.V_m_tilde)
        #jax.debug.print("reconstruction_matrix = {val}", val = reconstruction_matrix)
        
        return reconstruction_matrix
    
    def compute_phi_pinv(self) -> jax.Array:
        
        RV_m = self.R@self.V_n_prime_m[:,self.n+1:]
        RV_p = self.R@self.V_n_prime_p[:,self.n+1:]
        
        phi = jnp.vstack([RV_m, RV_p])
        
        phi_pinv = jnp.linalg.pinv(phi)
        
        #jax.debug.print("phi_pinv = {val}", val = phi_pinv)
        
        return phi_pinv
    
    @partial(jax.jit, static_argnums=(0))
    def compute_left_term_x(self, Q) -> jax.Array:
        
        #extend the solution array in x -direction
        Q_left      = Q[-1:, :, :, :, :]
        Q_right     = Q[0:1, :, :, :, :]
        Q_extened   = jnp.concatenate([Q_left, Q, Q_right], axis=0)
        
        l = Q_extened[ :-2, :, :, :, :]
        c = Q_extened[1:-1, :, :, :, :]
        r = Q_extened[ 2: , :, :, :, :]
        
        mu_m = l - jnp.einsum('ik,xyvkj->xyvij', self.RVV_m, c)
        mu_p = r - jnp.einsum('ik,xyvkj->xyvij', self.RVV_p, c)
        
        #jax.debug.print("mu_p = {val}", val = mu_p)

        left_term = jnp.concatenate([mu_m, mu_p], axis=-2)
        
        return left_term
    
    @partial(jax.jit, static_argnums=(0))
    def reconstruct_high_order_components_x(self, Q) -> jax.Array:
        
        left_term = self.compute_left_term_x(Q)
        
        #jax.debug.print("left_term = {val}", val = left_term)
        #print(left_term.shape)
        
        Q_tilde = jnp.einsum('ik,xyvkj->xyvij', self.reconstruction_matrix, left_term)
        
        #Q_tilde_hat = jnp.einsum('ij,evj->evi', self.phi_pinv, left_term)        
        #Q_tilde = jnp.einsum('ij,evj->evi', self.V_p_tilde, Q_tilde_hat)
                
        return Q_tilde
    
    @partial(jax.jit, static_argnums=(0))
    def reconstruct_high_order_solution_x(self, Q) -> jax.Array:
        
        Q_tilde = self.reconstruct_high_order_components_x(Q)
        Q_lo_interpolated = jnp.einsum('ik,xyvkj->xyvij', self.I_ho, Q)
        
        Q_ho =  Q_tilde + Q_lo_interpolated
        
        return Q_ho
    
    @partial(jax.jit, static_argnums=(0))
    def compute_left_term_y(self, Q) -> jax.Array:
        
        #extend the solution array in y -direction
        Q_up        = Q[ :,-1:, :, :, :]
        Q_down      = Q[ :,0:1, :, :, :]
        Q_extened   = jnp.concatenate([Q_up, Q, Q_down], axis=1)
        
        l = Q_extened[ :, :-2, :, :, :]
        c = Q_extened[ :,1:-1, :, :, :]
        r = Q_extened[ :, 2: , :, :, :]
        
        mu_m = l - jnp.einsum('jl,xyvil->xyvij', self.RVV_m, c)
        mu_p = r - jnp.einsum('jl,xyvil->xyvij', self.RVV_p, c)

        left_term = jnp.concatenate([mu_m, mu_p], axis=-1)
        
        return left_term
    
    @partial(jax.jit, static_argnums=(0))
    def reconstruct_high_order_components_y(self, Q) -> jax.Array:
        
        left_term = self.compute_left_term_y(Q)
        
        Q_tilde = jnp.einsum('jl,xyvil->xyvij', self.reconstruction_matrix, left_term)
        
        #Q_tilde_hat = jnp.einsum('ij,evj->evi', self.phi_pinv, left_term)        
        #Q_tilde = jnp.einsum('ij,evj->evi', self.V_p_tilde, Q_tilde_hat)
                
        return Q_tilde
    
    @partial(jax.jit, static_argnums=(0))
    def reconstruct_high_order_solution_y(self, Q) -> jax.Array:
        
        Q_tilde = self.reconstruct_high_order_components_y(Q)
        Q_lo_interpolated = jnp.einsum('jl,xyvil->xyvij', self.I_ho, Q)
        
        Q_ho =  Q_tilde + Q_lo_interpolated
        
        return Q_ho

    