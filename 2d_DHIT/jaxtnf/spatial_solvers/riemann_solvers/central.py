# -*- coding: utf-8 -*-
"""
Created on Wed Apr  2 16:19:01 2025

@author: joker
"""

import jax
import jax.numpy as jnp

from functools import partial

from jaxtnf.spatial_solvers.riemann_solvers.riemannsolver import RiemannSolver
from jaxtnf.fluid_properties import FluidProperties
from jaxtnf.info_equation import InfoEquation

class Central(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        #self.wave_speed = self.fluid_properties.wave_speed
      
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize 
    def compute_numerical_flux(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Primitive variables (average)
        rho_L = W_L[:,0]
        u_L   = W_L[:,1]
        p_L   = W_L[:,2]
        
        rho_R = W_R[:,0]
        u_R   = W_R[:,1]
        p_R   = W_R[:,2]
        
        F_L =  jnp.stack([
            rho_L * u_L,
            rho_L * u_L**2 + p_L,
            u_L * (Q_L[:, 2] + p_L)
        ], axis=1)
        
        F_R =  jnp.stack([
            rho_R * u_R,
            rho_R * u_R**2 + p_R,
            u_R * (Q_R[:, 2] + p_R)
        ], axis=1)
        return 0.5 * (F_L + F_R)