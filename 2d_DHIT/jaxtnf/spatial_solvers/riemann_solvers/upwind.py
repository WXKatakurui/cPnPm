# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 22:41:16 2025

@author: joker
"""

import jax
import jax.numpy as jnp

from functools import partial

from jaxtnf.spatial_solvers.riemann_solvers.riemannsolver import RiemannSolver
from jaxtnf.fluid_properties import FluidProperties
from jaxtnf.info_equation import InfoEquation

class UpwindWave(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.wave_speed = self.fluid_properties.wave_speed
        
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array) -> jax.Array:
        return jnp.where(self.wave_speed > 0.0, self.wave_speed * Q_L, self.wave_speed * Q_R)
    
class UpwindBurgers(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array) -> jax.Array:
        wave_speed = jnp.maximum(jnp.abs(Q_L), jnp.abs(Q_R))  # Element-wise maximum
        # F_L = 0.5 * jnp.square(Q_L)  # Element-wise square
        # F_R = 0.5 * jnp.square(Q_R)  # Element-wise square
        return jnp.where(wave_speed > 0, 0.5*jnp.square(Q_L), 0.5*jnp.square(Q_R))
    
class UpwindEuler(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]

        F_L = jnp.stack([
            rho_L * u_L,
            rho_L * u_L**2 + p_L,
            rho_L * u_L * v_L,
            u_L * (Q_L[:, :, 3, :] + p_L)
        ], axis=2)
        
        # F_R = 0.5 * jnp.square(Q_R)  # Element-wise square
        return F_L
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_y(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        
        rho_L, u_L, v_L, p_L = W_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]

        G_L = jnp.stack([
            rho_L * u_L,
            rho_L * u_L * v_L,
            rho_L * v_L**2 + p_L,
            v_L * (Q_L[:, :, 3, :] + p_L)
        ], axis=2)
        
        # F_R = 0.5 * jnp.square(Q_R)  # Element-wise square
        return G_L
    