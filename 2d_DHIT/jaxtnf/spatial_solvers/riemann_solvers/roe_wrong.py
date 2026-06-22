# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 17:21:41 2025

@author: joker
"""

import jax
import jax.numpy as jnp

from functools import partial

from jaxtnf.spatial_solvers.riemann_solvers.riemannsolver import RiemannSolver
from jaxtnf.fluid_properties import FluidProperties
from jaxtnf.info_equation import InfoEquation

    
class Roe(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.alpha = 1.0
        self.gamma = self.fluid_properties.specific_heat_ratio
        self.eps = 1e-10
        
    @partial(jax.jit, static_argnums=(0))
    def two_point_entropy_flux_surfaces_x(self, Q_L:jax.Array, Q_R:jax.Array) -> jax.Array:
        
        # left values
        rho_L = Q_L[:, :, 0, :]
        u_L   = Q_L[:, :, 1, :]/rho_L
        v_L   = Q_L[:, :, 2, :]/rho_L
        E_L   = Q_L[:, :, 3, :]
        p_L   = (self.gamma - 1.0) * (E_L - 0.5 * rho_L * (jnp.square(u_L) + jnp.square(v_L)))
        h_L   = (E_L + p_L) / rho_L
        
        # right values
        rho_R = Q_L[:, :, 0, :]
        u_R   = Q_L[:, :, 1, :]/rho_R
        v_R   = Q_L[:, :, 2, :]/rho_R
        E_R   = Q_L[:, :, 3, :]
        p_R   = (self.gamma - 1.0) * (E_R - 0.5 * rho_R * (jnp.square(u_R) + jnp.square(v_R)))
        h_R   = (E_R + p_R) / rho_R
        
        # compute mean
        rho_mean = 0.5 * (rho_L + rho_R)
        u_mean   = 0.5 * (u_L + u_R)
        v_mean   = 0.5 * (v_L + v_R)
        p_mean   = 0.5 * (p_L + p_R)
        h_mean   = 0.5 * (h_L + h_R)
        
        # two point entropy flux F_EC(Q_L, Q_R)
        F_EC = jnp.stack([
            rho_mean * u_mean,
            rho_mean * jnp.square(u_mean) + p_mean,
            rho_mean * u_mean * v_mean,
            rho_mean * u_mean * h_mean
        ], axis=2)
        
        return F_EC
    
    @partial(jax.jit, static_argnums=(0))
    def two_point_entropy_flux_surfaces_y(self, Q_L:jax.Array, Q_R:jax.Array) -> jax.Array:
        
        # left values
        rho_L = Q_L[:, :, 0, :]
        u_L   = Q_L[:, :, 1, :]/rho_L
        v_L   = Q_L[:, :, 2, :]/rho_L
        E_L   = Q_L[:, :, 3, :]
        p_L   = (self.gamma - 1.0) * (E_L - 0.5 * rho_L * (jnp.square(u_L) + jnp.square(v_L)))
        h_L   = (E_L + p_L) / rho_L
        
        # right values
        rho_R = Q_L[:, :, 0, :]
        u_R   = Q_L[:, :, 1, :]/rho_R
        v_R   = Q_L[:, :, 2, :]/rho_R
        E_R   = Q_L[:, :, 3, :]
        p_R   = (self.gamma - 1.0) * (E_R - 0.5 * rho_R * (jnp.square(u_R) + jnp.square(v_R)))
        h_R   = (E_R + p_R) / rho_R
        
        # compute mean
        rho_mean = 0.5 * (rho_L + rho_R)
        u_mean   = 0.5 * (u_L + u_R)
        v_mean   = 0.5 * (v_L + v_R)
        p_mean   = 0.5 * (p_L + p_R)
        h_mean   = 0.5 * (h_L + h_R)
        
        # two point entropy flux F_EC(Q_L, Q_R)
        G_EC = jnp.stack([
            rho_mean * v_mean,
            rho_mean * u_mean * v_mean,
            rho_mean * jnp.square(v_mean) + p_mean,
            rho_mean * v_mean * h_mean
        ], axis=2)
        
        return G_EC
    
    @partial(jax.jit, static_argnums=(0,))
    def compute_roe_eigenvectors_x(self, u_tilde, v_tilde, c_tilde, H_tilde):
        # Right eigenvectors R (shape: ..., 4, 4)
        R = jnp.zeros_like(u_tilde[..., None, None] * jnp.zeros((4, 4)))  # Broadcast to (..., 4, 4)
        R = R.at[..., 0, 0].set(1.0)
        R = R.at[..., 1, 0].set(u_tilde - c_tilde)
        R = R.at[..., 2, 0].set(v_tilde)
        R = R.at[..., 3, 0].set(H_tilde - u_tilde * c_tilde)
    
        R = R.at[..., 0, 1].set(1.0)
        R = R.at[..., 1, 1].set(u_tilde)
        R = R.at[..., 2, 1].set(v_tilde)
        R = R.at[..., 3, 1].set(0.5 * (u_tilde**2 + v_tilde**2))
    
        R = R.at[..., 0, 2].set(0.0)
        R = R.at[..., 1, 2].set(0.0)
        R = R.at[..., 2, 2].set(1.0)
        R = R.at[..., 3, 2].set(v_tilde)
    
        R = R.at[..., 0, 3].set(1.0)
        R = R.at[..., 1, 3].set(u_tilde + c_tilde)
        R = R.at[..., 2, 3].set(v_tilde)
        R = R.at[..., 3, 3].set(H_tilde + u_tilde * c_tilde)
    
        # Left eigenvectors L = R^{-1} (shape: ..., 4, 4)
        term = (self.gamma - 1) / (c_tilde**2 + 1e-10)  # Avoid division by zero
    
        L = jnp.zeros_like(R)
        L = L.at[..., 0, 0].set(0.5 * (u_tilde / c_tilde + 1))
        L = L.at[..., 0, 1].set(-0.5 / c_tilde)
        L = L.at[..., 0, 2].set(0.0)
        L = L.at[..., 0, 3].set(0.5 * term * (u_tilde**2 + v_tilde**2 - u_tilde * c_tilde))
    
        L = L.at[..., 1, 0].set(1 - 0.5 * term * (u_tilde**2 + v_tilde**2))
        L = L.at[..., 1, 1].set(term * u_tilde)
        L = L.at[..., 1, 2].set(-term * v_tilde)
        L = L.at[..., 1, 3].set(term)
    
        L = L.at[..., 2, 0].set(-v_tilde)
        L = L.at[..., 2, 1].set(0.0)
        L = L.at[..., 2, 2].set(1.0)
        L = L.at[..., 2, 3].set(0.0)
    
        L = L.at[..., 3, 0].set(-0.5 * (u_tilde / c_tilde - 1))
        L = L.at[..., 3, 1].set(0.5 / c_tilde)
        L = L.at[..., 3, 2].set(0.0)
        L = L.at[..., 3, 3].set(0.5 * term * (u_tilde**2 + v_tilde**2 + u_tilde * c_tilde))
    
        return R, L
    
    @partial(jax.jit, static_argnums=(0,))
    def compute_roe_eigenvectors_y(self, u_tilde, v_tilde, c_tilde, H_tilde):
        # Right eigenvectors R (shape: ..., 4, 4)
        R = jnp.zeros_like(u_tilde[..., None, None] * jnp.zeros((4, 4)))  # Broadcast to (..., 4, 4)
        R = R.at[..., 0, 0].set(1.0)
        R = R.at[..., 1, 0].set(u_tilde)
        R = R.at[..., 2, 0].set(v_tilde - c_tilde)
        R = R.at[..., 3, 0].set(H_tilde - v_tilde * c_tilde)
    
        R = R.at[..., 0, 1].set(0.0)
        R = R.at[..., 1, 1].set(1.0)
        R = R.at[..., 2, 1].set(0.0)
        R = R.at[..., 3, 1].set(u_tilde)
    
        R = R.at[..., 0, 2].set(1.0)
        R = R.at[..., 1, 2].set(u_tilde)
        R = R.at[..., 2, 2].set(v_tilde)
        R = R.at[..., 3, 2].set(0.5 * (u_tilde**2 + v_tilde**2))
    
        R = R.at[..., 0, 3].set(1)
        R = R.at[..., 1, 3].set(u_tilde)
        R = R.at[..., 2, 3].set(v_tilde + c_tilde)
        R = R.at[..., 3, 3].set(H_tilde + v_tilde * c_tilde)
    
        # Left eigenvectors L = R^{-1} (shape: ..., 4, 4)
        term = (self.gamma - 1) / (c_tilde**2 + 1e-10)  # Avoid division by zero
    
        L = jnp.zeros_like(R)
        L = L.at[..., 0, 0].set(0.5 * (v_tilde / c_tilde + 1))
        L = L.at[..., 0, 1].set(-0.5 * u_tilde / c_tilde)
        L = L.at[..., 0, 2].set(-0.5 / c_tilde)
        L = L.at[..., 0, 3].set(0.5 * term * (u_tilde**2 + v_tilde**2 - v_tilde * c_tilde))
    
        L = L.at[..., 1, 0].set(-u_tilde)
        L = L.at[..., 1, 1].set(1.0)
        L = L.at[..., 1, 2].set(0.0)
        L = L.at[..., 1, 3].set(term * u_tilde)
    
        L = L.at[..., 2, 0].set(1 - 0.5 * term * (u_tilde**2 + v_tilde**2))
        L = L.at[..., 2, 1].set(term * u_tilde)
        L = L.at[..., 2, 2].set(term * v_tilde)
        L = L.at[..., 2, 3].set(-term)
    
        L = L.at[..., 3, 0].set(-0.5 * (v_tilde / c_tilde - 1))
        L = L.at[..., 3, 1].set(0.5 * u_tilde / c_tilde)
        L = L.at[..., 3, 2].set(0.5 / c_tilde)
        L = L.at[..., 3, 3].set(0.5 * term * (u_tilde**2 + v_tilde**2 + v_tilde * c_tilde))
    
        return R, L
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Unpack primitive variables (all faces at once)
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
    
        # Step 1: Compute Roe-averaged variables
        sqrt_rho_L = jnp.sqrt(rho_L)
        sqrt_rho_R = jnp.sqrt(rho_R)
        sum_sqrt = sqrt_rho_L + sqrt_rho_R
        H_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        H_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        #rho_roe = sqrt_rho_L * sqrt_rho_R
        u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        H_roe = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / sum_sqrt
        c_roe = jnp.sqrt((self.gamma - 1) * (H_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))  # Speed of sound
        
        # Batched eigen decomposition
        R, L = self.compute_roe_eigenvectors_x(u_roe, v_roe, c_roe, H_roe)
    
        # Eigenvalues (..., 4)
        lambda_ = jnp.stack([
            u_roe - c_roe,
            u_roe,
            u_roe,
            u_roe + c_roe
            ], axis=2)
        
        # Entropy fix (vectorized)
        epsilon = 0.1 * c_roe[..., None,:]
        lambda_ = jnp.where(
                jnp.abs(lambda_) < epsilon,
                (lambda_**2 + epsilon**2) / (2 * epsilon),
                jnp.abs(lambda_)
                )
        
        # wave strengths (alpha)
        
        
        
        # Wave strengths (alpha)
        delta_Q = Q_R - Q_L  # Shape (num_faces, 4)
        L_delta_Q = jnp.einsum('...nij,...jn->...in', L, delta_Q)   
        abs_Lambda_L_delta_Q = lambda_ * L_delta_Q                              
        dissipation = jnp.einsum('...nij,...jn->...in', R, abs_Lambda_L_delta_Q )
    
        F_EC = self.two_point_entropy_flux_surfaces_x(Q_L, Q_R)
    
        # Roe flux formula (batched)
        roe_flux = F_EC - 0.5 * dissipation
    
        return roe_flux
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_y(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Unpack primitive variables (all faces at once)
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
    
        # Step 1: Compute Roe-averaged variables
        sqrt_rho_L = jnp.sqrt(rho_L)
        sqrt_rho_R = jnp.sqrt(rho_R)
        sum_sqrt = sqrt_rho_L + sqrt_rho_R
        H_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        H_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        #rho_roe = sqrt_rho_L * sqrt_rho_R
        u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        H_roe = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / sum_sqrt
        c_roe = jnp.sqrt((self.gamma - 1) * (H_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))  # Speed of sound
        
        # Batched eigen decomposition
        # R, L size of (f, e, n, 4, 4)
        R, L = self.compute_roe_eigenvectors_y(u_roe, v_roe, c_roe, H_roe)
    
        # Eigenvalues (f,e,4,n)
        lambda_ = jnp.stack([
            v_roe - c_roe,
            v_roe,
            v_roe,
            v_roe + c_roe
            ], axis=2)
        
        # Entropy fix (vectorized)
        epsilon = 0.1 * c_roe[..., None,:]
        lambda_ = jnp.where(
                jnp.abs(lambda_) < epsilon,
                (lambda_**2 + epsilon**2) / (2 * epsilon),
                jnp.abs(lambda_)
                )
    
        # Wave strengths (alpha)
        # L_delta_Q[f,e,4,n] = L[f,e,n,4,4] * delta_Q[f,e,4,n]
        # abs_Lambda_L_delta_Q[f,e,4,n] = lambda_[[f,e,4,n]] * L_delta_Q[f,e,4,n]
        # dissipation[f,e,4,n] = R[f,e,n,4,4] * abs_Lambda_L_delta_Q[f,e,4,n]
         
        delta_Q = Q_R - Q_L  # Shape (f, e, 4, n)
        L_delta_Q = jnp.einsum('...nij,...jn->...in', L, delta_Q)   
        abs_Lambda_L_delta_Q = lambda_ * L_delta_Q                             
        dissipation = jnp.einsum('...nij,...jn->...in', R, abs_Lambda_L_delta_Q )
    
        
        G_EC = self.two_point_entropy_flux_surfaces_y(Q_L, Q_R)
    
        # Roe flux formula (batched)
        roe_flux = G_EC - 0.5 * dissipation
    
        return roe_flux