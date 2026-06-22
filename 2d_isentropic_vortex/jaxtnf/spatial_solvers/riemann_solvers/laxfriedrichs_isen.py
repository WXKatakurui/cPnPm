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


class LaxFriedrichsWave(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.wave_speed = self.fluid_properties.wave_speed
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux(self, Q_L: jax.Array, Q_R: jax.Array) -> jax.Array:
        #wave_speed = 0.5*(Q_L + Q_R)
        wave_speed = jnp.maximum(jnp.abs(Q_L), jnp.abs(Q_R))
        F_L = 0.5 * jnp.square(Q_L)
        F_R = 0.5 * jnp.square(Q_R)
        return 0.5 * (F_L + F_R) - 0.5 * self.alpha * wave_speed * (Q_R - Q_L)
    
class LaxFriedrichsBurgers(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.alpha = 1.0
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux(self, Q_L: jax.Array, Q_R: jax.Array) -> jax.Array:
        #wave_speed = 0.5*(Q_L + Q_R)
        wave_speed = jnp.maximum(jnp.abs(Q_L), jnp.abs(Q_R))
        F_L = 0.5 * jnp.square(Q_L)
        F_R = 0.5 * jnp.square(Q_R)
        return 0.5 * (F_L + F_R) - 0.5 * self.alpha * wave_speed * (Q_R - Q_L)
    
class LaxFriedrichs_old(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.alpha = 0.5
        self.gamma = self.fluid_properties.specific_heat_ratio
        
    @partial(jax.jit, static_argnums=(0))
    def two_point_entropy_flux_surfaces(self, Q_L:jax.Array, Q_R:jax.Array) -> jax.Array:
        # left values
        
        rho_L = Q_L[:, 0]
        u_L   = Q_L[:, 1]/rho_L
        E_L   = Q_L[:, 2]
        p_L   = (self.gamma - 1.0) * (E_L - 0.5 * rho_L * (jnp.square(u_L)))
        h_L   = (E_L + p_L) / rho_L
        
        # right values
        
        rho_R = Q_R[:, 0]
        u_R   = Q_R[:, 1]/rho_L
        E_R   = Q_R[:, 2]
        p_R   = (self.gamma - 1.0) * (E_R - 0.5 * rho_R * (jnp.square(u_R)))
        h_R   = (E_R + p_R) / rho_R
        
        # compute mean
        rho_mean = 0.5 * (rho_L + rho_R)
        u_mean   = 0.5 * (u_L + u_R)
        p_mean   = 0.5 * (p_L + p_R)
        h_mean   = 0.5 * (h_L + h_R)
        
        # two point entropy flux F_EC(Q_L, Q_R)
        F_EC = jnp.stack([
            rho_mean * u_mean,
            rho_mean * jnp.square(u_mean) + p_mean,
            rho_mean * u_mean * h_mean
        ], axis=1)
        
        return F_EC
    
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        # Unpack primitive variables (all faces at once)
        rho_L, u_L, p_L = W_L[:, 0], W_L[:, 1], W_L[:, 2]  # Each shape (no_faces,)
        rho_R, u_R, p_R = W_R[:, 0], W_R[:, 1], W_R[:, 2]
        
        #E_L = Q_L[:, 2]
        #E_R = Q_R[:, 2]
        
        # #Pirozzoli Average
        # rho_Avg = 0.5 * (rho_L + rho_R)
        # u_Avg   = 0.5 * (u_L + u_R)
        # p_Avg   = 0.5 * (p_L + p_R)
        # h_Avg   = 0.5 * ((E_R + p_R) / rho_R + (E_L + p_L) / rho_L)
        
        # F_Avg = jnp.stack([
        #     rho_Avg * u_Avg ,
        #     rho_Avg * jnp.square(u_Avg) + p_Avg ,
        #     rho_Avg * u_Avg * h_Avg                    
        # ], axis=1)
        
        # Compute left/right fluxes (vectorized)
        F_L = jnp.stack([
            rho_L * u_L,
            rho_L * u_L**2 + p_L,
            u_L * (Q_L[:, 2] + p_L)
        ], axis=1)
        
        F_R = jnp.stack([
            rho_R * u_R,
            rho_R * u_R**2 + p_R,
            u_R * (Q_R[:, 2] + p_R)
        ], axis=1)
        
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        lambda_max_L = c_L + jnp.abs(u_L)
        lambda_max_R = c_R + jnp.abs(u_R)
        
        lambda_max = jnp.maximum(lambda_max_L, lambda_max_R)
        
        lambda_max_2d = jnp.repeat(lambda_max[:, None], 3, axis=1)
        
        #F_EC_sur = self.two_point_entropy_flux_surfaces(Q_L, Q_R)
        
        #0.5 *(F_L + F_R)
        
        return F_av - 0.5 * lambda_max_2d * (Q_R - Q_L)
    
class LaxFriedrichs(RiemannSolver):
    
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
        #F_EC_sur = self.two_point_entropy_flux_surfaces_x(Q_L, Q_R)
        
        rho_L, u_L, v_L, p_L = Q_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = Q_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
        
        rhou_L, rhov_L, E_L = Q_L[:,:,1,:], Q_L[:,:,2,:], Q_L[:,:,3,:]
        rhou_R, rhov_R, E_R = Q_R[:,:,1,:], Q_R[:,:,2,:], Q_R[:,:,3,:]
        
        # sqrt_rho_L = jnp.sqrt(rho_L)
        # sqrt_rho_R = jnp.sqrt(rho_R)
        # sum_sqrt = sqrt_rho_L + sqrt_rho_R
        # h_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        # h_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        # u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        # v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        # h_roe = (sqrt_rho_L * h_L + sqrt_rho_R * h_R) / sum_sqrt
        # c_roe = jnp.sqrt((self.gamma - 1) * (h_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))
        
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
        
        F_av = 0.5 * (F_L + F_R)
        
        # # Pirozzoli Average
        # rho_Avg = 0.5 * (rho_L + rho_R)
        # u_Avg   = 0.5 * (u_L + u_R)
        # v_Avg   = 0.5 * (v_L + v_R)
        # p_Avg   = 0.5 * (p_L + p_R)
        # h_Avg   = 0.5 * ((E_R + p_R) / rho_R + (E_L + p_L) / rho_L)
        
        # F_Avg = jnp.stack([
        #     rho_Avg * u_Avg ,
        #     rho_Avg * jnp.square(u_Avg) + p_Avg ,
        #     rho_Avg * u_Avg * v_Avg,
        #     rho_Avg * u_Avg * h_Avg                    
        # ], axis=2)
        
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        
        
        normal_velocity_L = u_L
        normal_velocity_R = u_R
        
        lambda_max_L = c_L + jnp.abs(normal_velocity_L)
        lambda_max_R = c_R + jnp.abs(normal_velocity_R)
        
        lambda_max = jnp.maximum(lambda_max_L, lambda_max_R)
        #lambda_max = c_roe + jnp.abs(u_roe)
        
        #lambda_max_global = jnp.max(lambda_max)   # scalar
        
        # lambda_max = jnp.array([50,0,0,50])
        # lambda_max_4d = lambda_max[None, None, :, None]
        
        #lambda_max_4d = lambda_max[:, :, None, :]
        
        lambda_max_4d = jnp.repeat(lambda_max[:, :, None, :], 4, axis=2)
        #lambda_max_4d = lambda_max_4d.at[:, :, 1:3, :].set(0.0)
        #dQmean = jnp.mean(Q_R - Q_L)
        #jax.debug.print("{}", dQmean)
        
        return F_L # - 0.5 * lambda_max_4d * (Q_R - Q_L)
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_y(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        """2D version
        """
        #G_EC_sur = self.two_point_entropy_flux_surfaces_y(Q_L, Q_R)
         
        rho_L, u_L, v_L, p_L = Q_L[:,:,0,:], W_L[:,:,1,:], W_L[:,:,2,:], W_L[:,:,3,:]
        rho_R, u_R, v_R, p_R = Q_R[:,:,0,:], W_R[:,:,1,:], W_R[:,:,2,:], W_R[:,:,3,:]
        
        rhou_L, rhov_L, E_L = Q_L[:,:,1,:], Q_L[:,:,2,:], Q_L[:,:,3,:]
        rhou_R, rhov_R, E_R = Q_R[:,:,1,:], Q_R[:,:,2,:], Q_R[:,:,3,:]
        
        # sqrt_rho_L = jnp.sqrt(rho_L)
        # sqrt_rho_R = jnp.sqrt(rho_R)
        # sum_sqrt = sqrt_rho_L + sqrt_rho_R
        # h_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        # h_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        # u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        # v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        # h_roe = (sqrt_rho_L * h_L + sqrt_rho_R * h_R) / sum_sqrt
        # c_roe = jnp.sqrt((self.gamma - 1) * (h_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))
        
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
        
        G_av = 0.5 * (G_L + G_R)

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
               
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        normal_velocity_L = v_L
        normal_velocity_R = v_R
        
        lambda_max_L = c_L + jnp.abs(normal_velocity_L)
        lambda_max_R = c_R + jnp.abs(normal_velocity_R)
        
        #lambda_max = c_roe + jnp.abs(v_roe)
        lambda_max = jnp.maximum(lambda_max_L, lambda_max_R)
        
        #print(lambda_max.shape)
        #lambda_max_global = jnp.max(lambda_max)   # scalar
        
        # lambda_max = jnp.array([50,0,0,50])
        # lambda_max_4d = lambda_max[None, None, :, None]
        
        #lambda_max_4d = lambda_max[:, :, None, :]
        lambda_max_4d = jnp.repeat(lambda_max[:, :, None, :], 4, axis=2)
        #lambda_max_4d = lambda_max_4d.at[:, :, 1:3, :].set(0.0)
        
        # jax.debug.print("lambda_0 = {}", lambda_max_4d[0,0,0,0])
        # jax.debug.print("lambda_1 = {}", lambda_max_4d[0,0,1,0])
        # jax.debug.print("lambda_2 = {}", lambda_max_4d[0,0,2,0])
        # jax.debug.print("lambda_3 = {}", lambda_max_4d[0,0,3,0])

        
        return G_L #- 0.5 * lambda_max_4d * (Q_R - Q_L)
    
class LaxFriedrichs_isen(RiemannSolver):
    
    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        super().__init__(info_equ, fluid_properties)
        self.alpha = 0.5
        self.gamma = self.fluid_properties.specific_heat_ratio
        self.Ma    = 0.5
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_x(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        """2D version
        """
        #F_EC_sur = self.two_point_entropy_flux_surfaces_x(Q_L, Q_R)
        
        rho_L, u_L = Q_L[:,:,0,:], W_L[:,:,1,:]
        rho_R, u_R = Q_R[:,:,0,:], W_R[:,:,1,:]
        
        p_L = jnp.power(rho_L, self.gamma) / (self.gamma * self.Ma ** 2 )
        p_R = jnp.power(rho_R, self.gamma) / (self.gamma * self.Ma ** 2 )
        
        rhou_L, rhov_L = Q_L[:,:,1,:], Q_L[:,:,2,:]
        rhou_R, rhov_R = Q_R[:,:,1,:], Q_R[:,:,2,:]
        
        # sqrt_rho_L = jnp.sqrt(rho_L)
        # sqrt_rho_R = jnp.sqrt(rho_R)
        # sum_sqrt = sqrt_rho_L + sqrt_rho_R
        # h_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        # h_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        # u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        # v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        # h_roe = (sqrt_rho_L * h_L + sqrt_rho_R * h_R) / sum_sqrt
        # c_roe = jnp.sqrt((self.gamma - 1) * (h_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))
        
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
        
        F_av = 0.5 * (F_L + F_R)
        
        # # Pirozzoli Average
        # rho_Avg = 0.5 * (rho_L + rho_R)
        # u_Avg   = 0.5 * (u_L + u_R)
        # v_Avg   = 0.5 * (v_L + v_R)
        # p_Avg   = 0.5 * (p_L + p_R)
        # h_Avg   = 0.5 * ((E_R + p_R) / rho_R + (E_L + p_L) / rho_L)
        
        # F_Avg = jnp.stack([
        #     rho_Avg * u_Avg ,
        #     rho_Avg * jnp.square(u_Avg) + p_Avg ,
        #     rho_Avg * u_Avg * v_Avg,
        #     rho_Avg * u_Avg * h_Avg                    
        # ], axis=2)
        
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        

        normal_velocity_L = u_L
        normal_velocity_R = u_R
        
        lambda_max_L = c_L + jnp.abs(normal_velocity_L)
        lambda_max_R = c_R + jnp.abs(normal_velocity_R)
        
        lambda_max = jnp.maximum(lambda_max_L, lambda_max_R)
        #lambda_max = c_roe + jnp.abs(u_roe)
        
        #lambda_max_global = jnp.max(lambda_max)   # scalar
        
        # lambda_max = jnp.array([50,0,0,50])
        # lambda_max_4d = lambda_max[None, None, :, None]
        
        #lambda_max_4d = lambda_max[:, :, None, :]
        
        lambda_max_4d = jnp.repeat(lambda_max[:, :, None, :], 4, axis=2)
        #lambda_max_4d = lambda_max_4d.at[:, :, 1:3, :].set(0.0)
        #dQmean = jnp.mean(Q_R - Q_L)
        #jax.debug.print("{}", dQmean)
        
        return F_av - 0.5 * lambda_max_4d * (Q_R - Q_L)
    
    @partial(jax.jit, static_argnums=(0,))  # Compile + optimize
    def compute_numerical_flux_y(self, Q_L: jax.Array, Q_R: jax.Array, W_L: jax.Array, W_R: jax.Array) -> jax.Array:
        """2D version
        """
        #G_EC_sur = self.two_point_entropy_flux_surfaces_y(Q_L, Q_R)
         
        rho_L, v_L = Q_L[:,:,0,:], W_L[:,:,2,:]
        rho_R, v_R = Q_R[:,:,0,:], W_R[:,:,2,:]
        
        p_L = jnp.power(rho_L, self.gamma) / (self.gamma * self.Ma ** 2 )
        p_R = jnp.power(rho_R, self.gamma) / (self.gamma * self.Ma ** 2 )
        
        rhou_L, rhov_L = Q_L[:,:,1,:], Q_L[:,:,2,:]
        rhou_R, rhov_R = Q_R[:,:,1,:], Q_R[:,:,2,:]
        
        # sqrt_rho_L = jnp.sqrt(rho_L)
        # sqrt_rho_R = jnp.sqrt(rho_R)
        # sum_sqrt = sqrt_rho_L + sqrt_rho_R
        # h_L = (Q_L[:,:,3,:] + p_L) / rho_L  # Total enthalpy (left)
        # h_R = (Q_R[:,:,3,:] + p_R) / rho_R  # Total enthalpy (right)
        
        # u_roe = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / sum_sqrt
        # v_roe = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / sum_sqrt
        # h_roe = (sqrt_rho_L * h_L + sqrt_rho_R * h_R) / sum_sqrt
        # c_roe = jnp.sqrt((self.gamma - 1) * (h_roe - 0.5 * (jnp.square(u_roe) + jnp.square(v_roe))))
        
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
        
        G_av = 0.5 * (G_L + G_R)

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
               
        c_L = jnp.sqrt(self.gamma * p_L / rho_L)
        c_R = jnp.sqrt(self.gamma * p_R / rho_R)
        
        normal_velocity_L = v_L
        normal_velocity_R = v_R
        
        lambda_max_L = c_L + jnp.abs(normal_velocity_L)
        lambda_max_R = c_R + jnp.abs(normal_velocity_R)
        
        #lambda_max = c_roe + jnp.abs(v_roe)
        lambda_max = jnp.maximum(lambda_max_L, lambda_max_R)
        
        #print(lambda_max.shape)
        #lambda_max_global = jnp.max(lambda_max)   # scalar
        
        # lambda_max = jnp.array([50,0,0,50])
        # lambda_max_4d = lambda_max[None, None, :, None]
        
        #lambda_max_4d = lambda_max[:, :, None, :]
        lambda_max_4d = jnp.repeat(lambda_max[:, :, None, :], 4, axis=2)
        #lambda_max_4d = lambda_max_4d.at[:, :, 1:3, :].set(0.0)
        
        # jax.debug.print("lambda_0 = {}", lambda_max_4d[0,0,0,0])
        # jax.debug.print("lambda_1 = {}", lambda_max_4d[0,0,1,0])
        # jax.debug.print("lambda_2 = {}", lambda_max_4d[0,0,2,0])
        # jax.debug.print("lambda_3 = {}", lambda_max_4d[0,0,3,0])

        
        return G_av - 0.5 * lambda_max_4d * (Q_R - Q_L)