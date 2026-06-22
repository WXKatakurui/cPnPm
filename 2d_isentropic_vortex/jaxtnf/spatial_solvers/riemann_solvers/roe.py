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
        
        # Left acoustic wave
        R = R.at[..., 0, 0].set(1.0)
        R = R.at[..., 1, 0].set(u_tilde - c_tilde)
        R = R.at[..., 2, 0].set(v_tilde)
        R = R.at[..., 3, 0].set(H_tilde - u_tilde * c_tilde)
    
        # Entropy wave
        R = R.at[..., 0, 1].set(1.0)
        R = R.at[..., 1, 1].set(u_tilde)
        R = R.at[..., 2, 1].set(v_tilde)
        R = R.at[..., 3, 1].set(0.5 * (jnp.square(u_tilde) + jnp.square(v_tilde)))
        
        # Shear wave
        R = R.at[..., 0, 2].set(0.0)
        R = R.at[..., 1, 2].set(0.0)
        R = R.at[..., 2, 2].set(1.0)
        R = R.at[..., 3, 2].set(v_tilde)
    
        # Right acoustic wave
        R = R.at[..., 0, 3].set(1.0)
        R = R.at[..., 1, 3].set(u_tilde + c_tilde)
        R = R.at[..., 2, 3].set(v_tilde)
        R = R.at[..., 3, 3].set(H_tilde + u_tilde * c_tilde)
    
        return R
    
    @partial(jax.jit, static_argnums=(0,))
    def compute_roe_eigenvectors_y(self, u_tilde, v_tilde, c_tilde, H_tilde):
        # Right eigenvectors R (shape: ..., 4, 4)
        R = jnp.zeros_like(u_tilde[..., None, None] * jnp.zeros((4, 4)))  # Broadcast to (..., 4, 4)
        
        # Left acoustic wave
        R = R.at[..., 0, 0].set(1.0)
        R = R.at[..., 1, 0].set(u_tilde)
        R = R.at[..., 2, 0].set(v_tilde - c_tilde)
        R = R.at[..., 3, 0].set(H_tilde - v_tilde * c_tilde)
        
        # Shear wave
        R = R.at[..., 0, 1].set(0.0)
        R = R.at[..., 1, 1].set(1.0)
        R = R.at[..., 2, 1].set(0.0)
        R = R.at[..., 3, 1].set(u_tilde)
        
        # Entropy wave
        R = R.at[..., 0, 2].set(1.0)
        R = R.at[..., 1, 2].set(u_tilde)
        R = R.at[..., 2, 2].set(v_tilde)
        R = R.at[..., 3, 2].set(0.5 * (jnp.square(u_tilde) + jnp.square(v_tilde)))
        
        # Right acoustic wave
        R = R.at[..., 0, 3].set(1.0)
        R = R.at[..., 1, 3].set(u_tilde)
        R = R.at[..., 2, 3].set(v_tilde + c_tilde)
        R = R.at[..., 3, 3].set(H_tilde + v_tilde * c_tilde)
    
        return R
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Unpack primitive variables (all faces at once)
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
        
        rhou_L, rhov_L, E_L = Q_L[:,:,1,:], Q_L[:,:,2,:], Q_L[:,:,3,:]
        rhou_R, rhov_R, E_R = Q_R[:,:,1,:], Q_R[:,:,2,:], Q_R[:,:,3,:]
        
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        #Standard Average
        F_L = jnp.stack([
            rhou_L,
            jnp.square(rhou_L) / rho_L + p_L ,
            rhou_L * rhov_L / rho_L ,
            (E_L + p_L) * rhou_L / rho_L                    
        ], axis=2)
        
        F_R = jnp.stack([
            rhou_R,
            jnp.square(rhou_R) / rho_R + p_R ,
            rhou_R * rhov_R / rho_R ,
            (E_R + p_R) * rhou_R / rho_R                    
        ], axis=2)
        
        # # Pirozzoli Average
        # rho_Avg = 0.5 * (rho_L + rho_R)
        # u_Avg   = 0.5 * (u_L + u_R)
        # v_Avg   = 0.5 * (v_L + v_R)
        # p_Avg   = 0.5 * (p_L + p_R)
        # h_Avg   = 0.5 * ((E_R + p_R) / rho_R + (E_L + p_L) / rho_L)
        
        # F_Avg = jnp.stack([
        #     rho_Avg * u_Avg,
        #     rho_Avg * jnp.square(u_Avg) + p_Avg ,
        #     rho_Avg * u_Avg * v_Avg,
        #     rho_Avg * u_Avg * h_Avg                    
        # ], axis=2)
        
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
        R = self.compute_roe_eigenvectors_x(u_roe, v_roe, c_roe, H_roe)
    
        # Eigenvalues (..., 4)
        lambda1 = u_roe - c_roe
        lambda2 = u_roe
        lambda3 = u_roe
        lambda4 = u_roe + c_roe
        
        # Entropy fix (vectorized)
        # Here we use Van Leer's modification of Harten's entropy fix, derived
        # in: A. Harten, "High resolution schemes for hyperbolic conservation laws". To recover the
        # Harten entropy fix, set dLambda to 0.5
        # dlambda1 = jnp.maximum((u_L - c_L) - (u_R - c_R), 0.0)
        # # Wave 1
        # lambda1 = jnp.where(
        #         jnp.abs(lambda1) < 2 * dlambda1,
        #         jnp.square(lambda1) / (4 * dlambda1) + dlambda1,
        #         jnp.abs(lambda1)
        #         )
        
        # dlambda4 = jnp.maximum((u_L + c_L) - (u_R + c_R), 0.0)
        # # Wave 4
        # lambda4 = jnp.where(
        #         jnp.abs(lambda4) < 2 * dlambda4,
        #         jnp.square(lambda4) / (4 * dlambda4) + dlambda4,
        #         jnp.abs(lambda4)
        #         )
        
        # Eigenvalue matrix is corrected for PI and KG variants, see Winters et. al.
        # "A comparative study on polynomial dealiasing and split form discontinuous
        # Galerkin schemes for under-resolved turbulence computations"
        
        #lambda1 = lambda4 
             
        lambda_ = jnp.stack([
            lambda1,
            lambda2,
            lambda3,
            lambda4
            ], axis=2)
        
        # wave strengths (alpha)
        delta_Q = Q_R - Q_L
        delta_Q1 = delta_Q[:,:,0,:] #rho
        delta_Q2 = delta_Q[:,:,1,:] #rhou
        delta_Q3 = delta_Q[:,:,2,:] #rhov
        delta_Q4 = delta_Q[:,:,3,:] #E
        
        alpha3 = delta_Q3 - v_roe * delta_Q1 
        delta_Q4_bar = delta_Q4 - alpha3 * v_roe 
        alpha2 = (self.gamma - 1.0) * (delta_Q1 * (H_roe - jnp.square(u_roe)) + u_roe * delta_Q2 - delta_Q4_bar) / jnp.square(c_roe)
        alpha1 = 0.5 * (delta_Q1 * ( u_roe + c_roe ) - delta_Q2 - c_roe * alpha2) / c_roe
        alpha4 = delta_Q1 - alpha1 - alpha2   
        
        alpha       = jnp.stack([alpha1, alpha2, alpha3, alpha4], axis=2)
        weights     = alpha * lambda_
        
        dissipation = jnp.einsum('xykm,xymlk->xylm', weights, R)
    
        #F_EC = self.two_point_entropy_flux_surfaces_x(Q_L, Q_R)
    
        # Roe flux formula (batched)
        roe_flux = 0.5 * (F_L + F_R) - 0.5 * dissipation
        #roe_flux = F_Avg - 0.5 * dissipation
    
        return roe_flux
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_y(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Unpack primitive variables (all faces at once)
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
        
        rhou_L, rhov_L, E_L = Q_L[:,:,1,:], Q_L[:,:,2,:], Q_L[:,:,3,:]
        rhou_R, rhov_R, E_R = Q_R[:,:,1,:], Q_R[:,:,2,:], Q_R[:,:,3,:]
        
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        G_L = jnp.stack([
            rhov_L,
            rhov_L * rhou_L / rho_L,
            jnp.square(rhov_L) / rho_L + p_L,
            (E_L + p_L) * rhov_L / rho_L                   
        ], axis=2)
        
        G_R = jnp.stack([
            rhov_R,
            rhov_R * rhou_R / rho_R ,
            jnp.square(rhov_R) / rho_R + p_R ,
            (E_R + p_R) * rhov_R / rho_R                    
        ], axis=2)
        
        # # Pirozzoli Average
        # rho_Avg = 0.5 * (rho_L + rho_R)
        # u_Avg   = 0.5 * (u_L + u_R)
        # v_Avg   = 0.5 * (v_L + v_R)
        # p_Avg   = 0.5 * (p_L + p_R)
        # h_Avg   = 0.5 * ((E_R + p_R) / rho_R + (E_L + p_L) / rho_L)
        
        # G_Avg = jnp.stack([
        #     rho_Avg * v_Avg,
        #     rho_Avg * v_Avg * u_Avg,
        #     rho_Avg * jnp.square(v_Avg) + p_Avg ,
        #     rho_Avg * v_Avg * h_Avg                    
        # ], axis=2)
    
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
        
        #c_maen = jnp.mean(c_roe)
        #jax.debug.print("c_roe = {}", c_maen)
        
        # Batched eigen decomposition
        R = self.compute_roe_eigenvectors_y(u_roe, v_roe, c_roe, H_roe)
        
        # Eigenvalues (..., 4)
        lambda1 = v_roe - c_roe
        lambda2 = v_roe
        lambda3 = v_roe
        lambda4 = v_roe + c_roe
        
        # Entropy fix (vectorized)
        # Here we use Van Leer's modification of Harten's entropy fix, derived
        # in: A. Harten, "High resolution schemes for hyperbolic conservation laws". To recover the
        # Harten entropy fix, set dLambda to 0.5
        # dlambda1 = jnp.maximum((v_L - c_L) - (v_R - c_R), 0.0)
        # # Wave 1
        # lambda1 = jnp.where(
        #         jnp.abs(lambda1) < 2.0 * dlambda1,
        #         jnp.square(lambda1) / (4.0 * dlambda1) + dlambda1,
        #         jnp.abs(lambda1)
        #         )
        
        # dlambda4 = jnp.maximum((v_L + c_L) - (v_R + c_R), 0.0)
        # # Wave 4
        # lambda4 = jnp.where(
        #         jnp.abs(lambda4) < 2.0 * dlambda4,
        #         jnp.square(lambda4) / (4.0 * dlambda4) + dlambda4,
        #         jnp.abs(lambda4)
        #         )
        
        # Eigenvalue matrix is corrected for PI and KG variants, see Winters et. al.
        # "A comparative study on polynomial dealiasing and split form discontinuous
        # Galerkin schemes for under-resolved turbulence computations"
        
        #lambda1 = lambda4
        
        lambda_ = jnp.stack([
            lambda1,
            lambda2,
            lambda3,
            lambda4
            ], axis=2)
    
        # Wave strengths (alpha)
        delta_Q = Q_R - Q_L
        delta_Q1 = delta_Q[:,:,0,:]  # rho
        delta_Q2 = delta_Q[:,:,1,:]  # rhou
        delta_Q3 = delta_Q[:,:,2,:]  # rhov
        delta_Q4 = delta_Q[:,:,3,:]  # E
        
        alpha2 = delta_Q2 - u_roe * delta_Q1  # Shear wave (u-component)
        delta_Q4_bar = delta_Q4 - alpha2 * u_roe
        alpha3 = (self.gamma - 1.0) * (delta_Q1 * (H_roe - jnp.square(v_roe)) + v_roe * delta_Q3 - delta_Q4_bar) / jnp.square(c_roe)
        alpha1 = 0.5 * (delta_Q1 * (v_roe + c_roe) - delta_Q3 - c_roe * alpha3) / c_roe
        alpha4 = delta_Q1 - (alpha1 + alpha3)
        
        alpha = jnp.stack([alpha1, alpha2, alpha3, alpha4], axis=2)
        weights = alpha * lambda_
        
        dissipation = jnp.einsum('xykm,xymlk->xylm', weights, R)
    
        #G_EC = self.two_point_entropy_flux_surfaces_y(Q_L, Q_R)
    
        # Roe flux formula (batched)
        roe_flux = 0.5 * (G_L + G_R) - 0.5 * dissipation
        #roe_flux = G_Avg - 0.5 * dissipation
    
        return roe_flux
    
class Roe_isen(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.alpha = 1.0
        self.gamma = self.fluid_properties.specific_heat_ratio
        self.eps = 1e-10
        self.Ma = 0.5
    
    @partial(jax.jit, static_argnums=(0,))
    def compute_roe_eigenvectors_x(self, u_tilde, v_tilde, c_tilde):
        # Right eigenvectors R (shape: ..., 3, 3)
        R = jnp.zeros_like(u_tilde[..., None, None] * jnp.zeros((3, 3)))  # Broadcast to (..., 3, 3)
        
        # Left acoustic wave
        R = R.at[..., 0, 0].set(1.0)
        R = R.at[..., 1, 0].set(u_tilde - c_tilde)
        R = R.at[..., 2, 0].set(v_tilde)
        #R = R.at[..., 3, 0].set(H_tilde - u_tilde * c_tilde)
    
        # # Entropy wave
        # R = R.at[..., 0, 1].set(1.0)
        # R = R.at[..., 1, 1].set(u_tilde)
        # R = R.at[..., 2, 1].set(v_tilde)
        # R = R.at[..., 3, 1].set(0.5 * (jnp.square(u_tilde) + jnp.square(v_tilde)))
        
        # Shear wave
        R = R.at[..., 0, 1].set(0.0)
        R = R.at[..., 1, 1].set(0.0)
        R = R.at[..., 2, 1].set(1.0)
        #R = R.at[..., 3, 2].set(v_tilde)
    
        # Right acoustic wave
        R = R.at[..., 0, 2].set(1.0)
        R = R.at[..., 1, 2].set(u_tilde + c_tilde)
        R = R.at[..., 2, 2].set(v_tilde)
        #R = R.at[..., 3, 3].set(H_tilde + u_tilde * c_tilde)
    
        return R
    
    @partial(jax.jit, static_argnums=(0,))
    def compute_roe_eigenvectors_y(self, u_tilde, v_tilde, c_tilde):
        # Right eigenvectors R (shape: ..., 4, 4)
        R = jnp.zeros_like(u_tilde[..., None, None] * jnp.zeros((3, 3)))  # Broadcast to (..., 4, 4)
        
        # Left acoustic wave
        R = R.at[..., 0, 0].set(1.0)
        R = R.at[..., 1, 0].set(u_tilde)
        R = R.at[..., 2, 0].set(v_tilde - c_tilde)
        #R = R.at[..., 3, 0].set(H_tilde - v_tilde * c_tilde)
        
        # Shear wave
        R = R.at[..., 0, 1].set(0.0)
        R = R.at[..., 1, 1].set(1.0)
        R = R.at[..., 2, 1].set(0.0)
        #R = R.at[..., 3, 1].set(u_tilde)
        
        # # Entropy wave
        # R = R.at[..., 0, 2].set(1.0)
        # R = R.at[..., 1, 2].set(u_tilde)
        # R = R.at[..., 2, 2].set(v_tilde)
        # R = R.at[..., 3, 2].set(0.5 * (jnp.square(u_tilde) + jnp.square(v_tilde)))
        
        # Right acoustic wave
        R = R.at[..., 0, 2].set(1.0)
        R = R.at[..., 1, 2].set(u_tilde)
        R = R.at[..., 2, 2].set(v_tilde + c_tilde)
        #R = R.at[..., 3, 3].set(H_tilde + v_tilde * c_tilde)
    
        return R
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Unpack primitive variables (all faces at once)
        rho_L, u_L, v_L= W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:]
        rho_R, u_R, v_R= W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:]
        
        p_L = jnp.power(rho_L, self.gamma) / (self.gamma * self.Ma ** 2 )
        p_R = jnp.power(rho_R, self.gamma) / (self.gamma * self.Ma ** 2 )
        
        rhou_L, rhov_L = Q_L[:,:,1,:], Q_L[:,:,2,:]
        rhou_R, rhov_R = Q_R[:,:,1,:], Q_R[:,:,2,:]
        
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        #Standard Average
        F_L = jnp.stack([
            rhou_L,
            jnp.square(rhou_L) / rho_L + p_L ,
            rhou_L * rhov_L / rho_L                  
        ], axis=2)
        
        F_R = jnp.stack([
            rhou_R,
            jnp.square(rhou_R) / rho_R + p_R ,
            rhou_R * rhov_R / rho_R                 
        ], axis=2)
        
        # # Pirozzoli Average
        # rho_Avg = 0.5 * (rho_L + rho_R)
        # u_Avg   = 0.5 * (u_L + u_R)
        # v_Avg   = 0.5 * (v_L + v_R)
        # p_Avg   = 0.5 * (p_L + p_R)
        # h_Avg   = 0.5 * ((E_R + p_R) / rho_R + (E_L + p_L) / rho_L)
        
        # F_Avg = jnp.stack([
        #     rho_Avg * u_Avg,
        #     rho_Avg * jnp.square(u_Avg) + p_Avg ,
        #     rho_Avg * u_Avg * v_Avg,
        #     rho_Avg * u_Avg * h_Avg                    
        # ], axis=2)
        
        # Step 1: Compute Roe-averaged variables
        sqrt_rho_L = jnp.sqrt(rho_L)
        sqrt_rho_R = jnp.sqrt(rho_R)
        sum_sqrt = sqrt_rho_L + sqrt_rho_R
        #H_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        #H_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        #rho_roe = sqrt_rho_L * sqrt_rho_R
        u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        #H_roe = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / sum_sqrt
        c_roe = 0.5 * (c_L + c_R)  # Speed of sound
        
        #print()
        #jax.debug.print("c_roe: {x}", x=jnp.min(c_roe))
        
        # Batched eigen decomposition
        R = self.compute_roe_eigenvectors_x(u_roe, v_roe, c_roe)
    
        # Eigenvalues (..., 4)
        lambda1 = u_roe - c_roe
        lambda2 = u_roe
        #lambda3 = u_roe
        lambda3 = u_roe + c_roe
        
        # Eigenvalue matrix is corrected for PI and KG variants, see Winters et. al.
        # "A comparative study on polynomial dealiasing and split form discontinuous
        # Galerkin schemes for under-resolved turbulence computations"
        
        #lambda1 = lambda4 
             
        lambda_ = jnp.stack([
            lambda1,
            lambda2,
            lambda3
            ], axis=2)
        
        # wave strengths (alpha)
        delta_Q = Q_R - Q_L
        delta_Q1 = delta_Q[:,:,0,:] #rho
        delta_Q2 = delta_Q[:,:,1,:] #rhou
        delta_Q3 = delta_Q[:,:,2,:] #rhov
        #delta_Q4 = delta_Q[:,:,3,:] #E
        
        alpha2 = delta_Q3 - v_roe * delta_Q1 
        #delta_Q4_bar = delta_Q4 - alpha3 * v_roe 
        #alpha2 = (self.gamma - 1.0) * (delta_Q1 * (H_roe - jnp.square(u_roe)) + u_roe * delta_Q2 - delta_Q4_bar) / jnp.square(c_roe)
        alpha1 = 0.5 * (delta_Q1 * ( u_roe + c_roe ) - delta_Q2) / c_roe
        alpha3 = delta_Q1 - alpha1 #- alpha2   
        
        alpha       = jnp.stack([alpha1, alpha2, alpha3], axis=2)
        weights     = alpha * jnp.abs(lambda_)
        
        dissipation = jnp.einsum('xykm,xymlk->xylm', weights, R)
    
        #F_EC = self.two_point_entropy_flux_surfaces_x(Q_L, Q_R)
    
        # Roe flux formula (batched)
        roe_flux = 0.5 * (F_L + F_R) - 0.5 * dissipation
        #roe_flux = F_Avg - 0.5 * dissipation
    
        return roe_flux
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_y(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Unpack primitive variables (all faces at once)
        rho_L, u_L, v_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:]
        rho_R, u_R, v_R = W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:]
        
        rhou_L, rhov_L = Q_L[:,:,1,:], Q_L[:,:,2,:]
        rhou_R, rhov_R = Q_R[:,:,1,:], Q_R[:,:,2,:]
        
        p_L = jnp.power(rho_L, self.gamma) / (self.gamma * self.Ma ** 2 )
        p_R = jnp.power(rho_R, self.gamma) / (self.gamma * self.Ma ** 2 )
        
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        G_L = jnp.stack([
            rhov_L,
            rhov_L * rhou_L / rho_L,
            jnp.square(rhov_L) / rho_L + p_L                 
        ], axis=2)
        
        G_R = jnp.stack([
            rhov_R,
            rhov_R * rhou_R / rho_R ,
            jnp.square(rhov_R) / rho_R + p_R                 
        ], axis=2)
        
        # # Pirozzoli Average
        # rho_Avg = 0.5 * (rho_L + rho_R)
        # u_Avg   = 0.5 * (u_L + u_R)
        # v_Avg   = 0.5 * (v_L + v_R)
        # p_Avg   = 0.5 * (p_L + p_R)
        # h_Avg   = 0.5 * ((E_R + p_R) / rho_R + (E_L + p_L) / rho_L)
        
        # G_Avg = jnp.stack([
        #     rho_Avg * v_Avg,
        #     rho_Avg * v_Avg * u_Avg,
        #     rho_Avg * jnp.square(v_Avg) + p_Avg ,
        #     rho_Avg * v_Avg * h_Avg                    
        # ], axis=2)
    
        # Step 1: Compute Roe-averaged variables
        sqrt_rho_L = jnp.sqrt(rho_L)
        sqrt_rho_R = jnp.sqrt(rho_R)
        sum_sqrt = sqrt_rho_L + sqrt_rho_R
        #H_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        #H_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        #rho_roe = sqrt_rho_L * sqrt_rho_R
        u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        #H_roe = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / sum_sqrt
        c_roe = 0.5 * (c_L + c_R) #jnp.sqrt((self.gamma - 1) * (H_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))  # Speed of sound
        
        #c_maen = jnp.mean(c_roe)
        #jax.debug.print("c_roe = {}", c_maen)
        
        # Batched eigen decomposition
        R = self.compute_roe_eigenvectors_y(u_roe, v_roe, c_roe)
        
        # Eigenvalues (..., 4)
        lambda1 = v_roe - c_roe
        lambda2 = v_roe
        #lambda3 = v_roe
        lambda3 = v_roe + c_roe
        
        # Entropy fix (vectorized)
        # Here we use Van Leer's modification of Harten's entropy fix, derived
        # in: A. Harten, "High resolution schemes for hyperbolic conservation laws". To recover the
        # Harten entropy fix, set dLambda to 0.5
        # dlambda1 = jnp.maximum((v_L - c_L) - (v_R - c_R), 0.0)
        # # Wave 1
        # lambda1 = jnp.where(
        #         jnp.abs(lambda1) < 2.0 * dlambda1,
        #         jnp.square(lambda1) / (4.0 * dlambda1) + dlambda1,
        #         jnp.abs(lambda1)
        #         )
        
        # dlambda4 = jnp.maximum((v_L + c_L) - (v_R + c_R), 0.0)
        # # Wave 4
        # lambda4 = jnp.where(
        #         jnp.abs(lambda4) < 2.0 * dlambda4,
        #         jnp.square(lambda4) / (4.0 * dlambda4) + dlambda4,
        #         jnp.abs(lambda4)
        #         )
        
        # Eigenvalue matrix is corrected for PI and KG variants, see Winters et. al.
        # "A comparative study on polynomial dealiasing and split form discontinuous
        # Galerkin schemes for under-resolved turbulence computations"
        
        #lambda1 = lambda4
        
        lambda_ = jnp.stack([
            lambda1,
            lambda2,
            lambda3
            ], axis=2)
    
        # Wave strengths (alpha)
        delta_Q = Q_R - Q_L
        delta_Q1 = delta_Q[:,:,0,:]  # rho
        delta_Q2 = delta_Q[:,:,1,:]  # rhou
        delta_Q3 = delta_Q[:,:,2,:]  # rhov
        #delta_Q4 = delta_Q[:,:,3,:]  # E
        
        alpha2 = delta_Q2 - u_roe * delta_Q1  # Shear wave (u-component)
        #delta_Q4_bar = delta_Q4 - alpha2 * u_roe
        #alpha3 = (self.gamma - 1.0) * (delta_Q1 * (H_roe - jnp.square(v_roe)) + v_roe * delta_Q3 - delta_Q4_bar) / jnp.square(c_roe)
        alpha1 = 0.5 * (delta_Q1 * (v_roe + c_roe) - delta_Q3) / c_roe
        alpha3 = delta_Q1 - alpha1 #- alpha3)
        
        alpha = jnp.stack([alpha1, alpha2, alpha3], axis=2)
        weights = alpha * jnp.abs(lambda_)
        
        dissipation = jnp.einsum('xykm,xymlk->xylm', weights, R)
    
        #G_EC = self.two_point_entropy_flux_surfaces_y(Q_L, Q_R)
    
        # Roe flux formula (batched)
        roe_flux = 0.5 * (G_L + G_R) - 0.5 * dissipation
        #roe_flux = G_Avg - 0.5 * dissipation
    
        return roe_flux