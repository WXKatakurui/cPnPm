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

    
class Rusanov_LD(RiemannSolver):
    # low dissipation version of Rusanov riemann solver
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.alpha = 0.5
        self.gamma = self.fluid_properties.specific_heat_ratio
        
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
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        """2D version
        """
        F_EC_sur = self.two_point_entropy_flux_surfaces_x(Q_L, Q_R)
        
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
        
        # q = 0.5 * (u^2 +v^2)
        velocity_square_L = jnp.square(u_L) + jnp.square(v_L)
        velocity_square_R = jnp.square(u_R) + jnp.square(v_R)
        q_L     = 0.5 * velocity_square_L
        q_R     = 0.5 * velocity_square_R
        
        delta_u     = u_R - u_L
        delta_v     = v_R - v_L
        delta_q     = q_R - q_L
        zero_matrix = jnp.zeros_like(delta_u)
        
        # decomposition
        delta_Q_u   = jnp.stack([zero_matrix, delta_u, delta_v, delta_q], axis=2) 
        delta_Q     = Q_R - Q_L
        delta_Q_rho = delta_Q - delta_Q_u
        
        # compute lambda_max
        sqrt_rho_L = jnp.sqrt(rho_L)
        sqrt_rho_R = jnp.sqrt(rho_R)
        sum_sqrt = sqrt_rho_L + sqrt_rho_R
        h_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        h_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        h_roe = (sqrt_rho_L * h_L + sqrt_rho_R * h_R) / sum_sqrt
        c_roe = jnp.sqrt((self.gamma - 1) * (h_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))
        
        lambda_max = c_roe + jnp.abs(u_roe)
        lambda_max_4d = jnp.repeat(lambda_max[:, :, None, :], 4, axis=2)
        
        # scale function
        c_L         = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R         = jnp.sqrt(self.gamma * p_R / rho_R)
        Mach_L      = jnp.sqrt(velocity_square_L)/c_L
        Mach_R      = jnp.sqrt(velocity_square_R)/c_R
        Mach_max    = jnp.maximum(Mach_L, Mach_R)
        fM          = jnp.minimum(1.0, Mach_max)
        fM_4d       = jnp.repeat(fM[:, :, None, :], 4, axis=2)
        
        return F_EC_sur - 0.5 * lambda_max_4d * (delta_Q_rho + fM_4d * delta_Q_u)
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_y(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        """2D version
        """
        G_EC_sur = self.two_point_entropy_flux_surfaces_y(Q_L, Q_R)
         
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = W_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
        
        # q = 0.5 * (u^2 +v^2)
        velocity_square_L = jnp.square(u_L) + jnp.square(v_L)
        velocity_square_R = jnp.square(u_R) + jnp.square(v_R)
        q_L     = 0.5 * velocity_square_L
        q_R     = 0.5 * velocity_square_R
        
        delta_u     = u_R - u_L
        delta_v     = v_R - v_L
        delta_q     = q_R - q_L
        zero_matrix = jnp.zeros_like(delta_u)
        
        # decomposition
        delta_Q_u   = jnp.stack([zero_matrix, delta_u, delta_v, delta_q], axis=2) 
        delta_Q     = Q_R - Q_L
        delta_Q_rho = delta_Q - delta_Q_u
        
        # compute lambda_max
        sqrt_rho_L = jnp.sqrt(rho_L)
        sqrt_rho_R = jnp.sqrt(rho_R)
        sum_sqrt = sqrt_rho_L + sqrt_rho_R
        h_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        h_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        h_roe = (sqrt_rho_L * h_L + sqrt_rho_R * h_R) / sum_sqrt
        c_roe = jnp.sqrt((self.gamma - 1) * (h_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))
        
        lambda_max = c_roe + jnp.abs(v_roe)
        lambda_max_4d = jnp.repeat(lambda_max[:, :, None, :], 4, axis=2)
        
        # scale function
        c_L         = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R         = jnp.sqrt(self.gamma * p_R / rho_R)
        Mach_L      = jnp.sqrt(velocity_square_L)/c_L
        Mach_R      = jnp.sqrt(velocity_square_R)/c_R
        Mach_max    = jnp.maximum(Mach_L, Mach_R)
        fM          = jnp.minimum(1.0, Mach_max)
        fM_4d       = jnp.repeat(fM[:, :, None, :], 4, axis=2)
        
        return G_EC_sur - 0.5 * lambda_max_4d * (delta_Q_rho + fM_4d * delta_Q_u)