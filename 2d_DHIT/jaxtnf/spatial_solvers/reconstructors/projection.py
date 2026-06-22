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

# from jaxtnf.fluid_properties import FluidProperties
# from jaxtnf.info_equation import InfoEquation
from jaxtnf.spatial_solvers.reconstructors.reconstructor import Reconstructor
from jaxtnf.dgsem import NodalDiscontinuousGalerkin

class Projection_Reconstructor(Reconstructor):
    """
    Reconstruct high-order solution from low-order one.
    """

    def __init__(self, dG) -> None:
        super().__init__(dG)
        self.point_type = self.dG.point_type
        self.q          = self.dG.order
        self.q_prime    = 2*self.q + 2
        self.p          = 3*self.q + 2
        self.dG_prime   = NodalDiscontinuousGalerkin(self.q_prime, self.point_type)
        self.dG_ho      = NodalDiscontinuousGalerkin(self.p, self.point_type)
        self.R,_        = self.compute_restriction_interpolation(self.dG, self.dG_prime)
        
        self.Vandermonde_q_prime_p      = self.compute_Vandermonde_xi(self.dG_prime, self.p, 0.0)
        self.Vandermonde_q_prime_p_p    = self.compute_Vandermonde_xi(self.dG_prime, self.p, 2.0)
        self.Vandermonde_q_prime_p_m    = self.compute_Vandermonde_xi(self.dG_prime, self.p,-2.0)
        self.Vandermonde_pp             = self.compute_Vandermonde_xi(self.dG_ho, self.p, 0.0)
        self.reconstruction_matrix    = self.compute_reconstruction_matrix()
        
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
    
    def compute_Vandermonde_xi(self, dG_q, p, shift) -> jax.Array:
        
        xi_q        = dG_q.xi
        shift_xi_q  = xi_q + shift
        powers = jnp.arange(p + 1)
        V_xi_qp = jnp.power(shift_xi_q[:, jnp.newaxis], powers[jnp.newaxis, :])
        
        return V_xi_qp
    
    def compute_reconstruction_matrix(self) -> jax.Array:
        
        RV = self.R@self.Vandermonde_q_prime_p
        RV_m = self.R@self.Vandermonde_q_prime_p_m
        RV_p = self.R@self.Vandermonde_q_prime_p_p
        
        phi = jnp.vstack([RV_m, RV, RV_p])
        
        reconstruction_matrix = self.Vandermonde_pp@jnp.linalg.inv(phi)
        
        return reconstruction_matrix
    
    def compute_left_term(self, Q) -> jax.Array:
        
        #extend the solution array
        Q_left      = Q[-1:, :, :]
        Q_right     = Q[0:1, :, :]
        Q_extened   = jnp.concatenate([Q_left, Q, Q_right], axis=0)
        
        l = Q_extened[:-2, :, :]
        c = Q_extened[1:-1, :, :]
        r = Q_extened[2:, :, :]

        # Concatenate along the last dimension (m)
        # Result shape: (num_ele, num_variable, 3*m)
        left_term = jnp.concatenate([l, c, r], axis=-1)
        
        return left_term
    
    def reconstruct_high_order_solution(self, Q) -> jax.Array:
        
        left_term = self.compute_left_term(Q)
        
        Q_r = jnp.einsum('ij,evj->evi', self.reconstruction_matrix, left_term)
                
        return Q_r

    