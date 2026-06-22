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

class Projection_Reconstructor_LS(Reconstructor):
    """
    Reconstruct high-order solution from low-order one.
    """

    def __init__(self, dG) -> None:
        super().__init__(dG)
        self.point_type = self.dG.point_type
        self.q          = self.dG.order       
        self.r          = 2
        self.p          = self.q + self.r
        self.q_prime    = self.q + self.r
        self.dG_prime   = NodalDiscontinuousGalerkin(self.q_prime, self.point_type)
        self.dG_ho      = NodalDiscontinuousGalerkin(self.p, self.point_type)
        self.R,_        = self.compute_restriction_interpolation(self.dG, self.dG_prime)
        
        self.V_q_prime  = self.dG_prime.compute_legendre_vandermonde()
        self.V_q_prime_m, self.V_q_prime_p    = self.dG_prime.compute_legendre_vandermonde_mp(2.0)
        
        self.V_q             = self.dG.compute_legendre_vandermonde()
        self.V_q_inv         = jnp.linalg.inv(self.V_q)
        
        self.V_p             = self.dG_ho.compute_legendre_vandermonde()
        self.V_p_tilde       = self.V_p[:,self.q+1:]
        #jax.debug.print("V_p_tilde = {val}", val = self.V_p_tilde)
        #self.V_p_tilde_pinv  = jnp.linalg.pinv(self.V_p_tilde)
        
        self.V_extend_q      = self.dG.compute_legendre_vandermonde_tilde(self.r)
        self.V_extend_q_pinv  = jnp.linalg.pinv(self.V_extend_q)
        
        self.RVV_m           = self.R@self.V_q_prime_m[:,:self.q+1]@self.V_q_inv
        self.RVV_p           = self.R@self.V_q_prime_p[:,:self.q+1]@self.V_q_inv
        
        self.reconstruction_matrix    = self.compute_reconstruction_matrix()
        self.phi_pinv           = self.compute_phi_pinv()
        
        self.R_ho,self.I_ho       = self.compute_restriction_interpolation(self.dG, self.dG_ho)
        
    def compute_restriction_interpolation(self, dG, dG_ho) -> Tuple[jax.Array, jax.Array]:
        
        # low-order(original)
        V       = dG.compute_legendre_vandermonde()
        V_inv   = dG.compute_legendre_vandermonde_inverse(V)
        
        # high-order(original)
        V_ho       = dG_ho.compute_legendre_vandermonde()
        V_ho_inv   = dG_ho.compute_legendre_vandermonde_inverse(V_ho)
            
        R     = V@V_ho_inv[:dG.num_nodes,:]  
        I     = V_ho[:,:dG.num_nodes]@V_inv
        
        return R,I
    
    def compute_reconstruction_matrix(self) -> jax.Array:
        
        RV_m = self.R@self.V_q_prime_m[:,self.q+1:]
        RV_p = self.R@self.V_q_prime_p[:,self.q+1:]
        
        phi = jnp.vstack([RV_m, RV_p])
        
        #jax.debug.print("phi = {val}", val = phi)
        
        phi_pinv = jnp.linalg.pinv(phi)
        
        reconstruction_matrix = self.V_p_tilde@phi_pinv
        
        return reconstruction_matrix
    
    def compute_phi_pinv(self) -> jax.Array:
        
        RV_m = self.R@self.V_q_prime_m[:,self.q+1:]
        RV_p = self.R@self.V_q_prime_p[:,self.q+1:]
        
        phi = jnp.vstack([RV_m, RV_p])
        
        phi_pinv = jnp.linalg.pinv(phi)
        
        return phi_pinv
    
    @partial(jax.jit, static_argnums=(0))
    def compute_left_term(self, Q) -> jax.Array:
        
        #extend the solution array
        Q_left      = Q[-1:, :, :]
        Q_right     = Q[0:1, :, :]
        Q_extened   = jnp.concatenate([Q_left, Q, Q_right], axis=0)
        
        l = Q_extened[:-2, :, :]
        c = Q_extened[1:-1, :, :]
        r = Q_extened[2:, :, :]
        
        mu_m = l - jnp.einsum('ij,evj->evi', self.RVV_m, c)
        mu_p = r - jnp.einsum('ij,evj->evi', self.RVV_p, c)

        left_term = jnp.concatenate([mu_m, mu_p], axis=-1)
        
        return left_term
    
    @partial(jax.jit, static_argnums=(0))
    def reconstruct_high_order_components(self, Q) -> jax.Array:
        
        left_term = self.compute_left_term(Q)
        
        Q_tilde = jnp.einsum('ij,evj->evi', self.reconstruction_matrix, left_term)
        
        #Q_tilde_hat = jnp.einsum('ij,evj->evi', self.phi_pinv, left_term)        
        #Q_tilde = jnp.einsum('ij,evj->evi', self.V_p_tilde, Q_tilde_hat)
                
        return Q_tilde
    
    @partial(jax.jit, static_argnums=(0))
    def reconstruct_high_order_solution(self, Q) -> jax.Array:
        
        Q_tilde = self.reconstruct_high_order_components(Q)
        Q_lo_interpolated = jnp.einsum('ij,evj->evi', self.I_ho, Q)
        
        Q_ho =  Q_tilde + Q_lo_interpolated
        
        return Q_ho

    