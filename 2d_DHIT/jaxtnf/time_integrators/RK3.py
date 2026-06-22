# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 19:10:14 2025

@author: joker
"""
import jax
import jax.numpy as jnp

from jaxtnf.time_integrators.time_integrator import TimeIntegrator
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver

class RungeKutta3(TimeIntegrator):
    """Williamson's 3rd-order low storage Runge-Kutta method
    """
    def __init__(self, spatial_solver: SpatialSolver ) -> None:
        super(RungeKutta3, self).__init__(spatial_solver)
        self.spatial_solver = spatial_solver
        self.no_stages = 3
        
        self.a_m = jnp.array([0.0, -5/9, -153/128]) 
        self.b_m = jnp.array([0.0, 1/3, 3/4])
        self.g_m = jnp.array([1/3, 15/16, 8/15])
        
    def taketimestep(self, tn: float, dt: float, Q:jax.Array) -> jax.Array:
        
        G = jnp.zeros(Q.shape)
        
        for stage in range(self.no_stages):
            
            t = tn + self.b_m[stage] * dt
            
            # Compute time derivatives (Qdot) at all nodes
            Qdot = self.spatial_solver.computetimederivative(Q, t)
            
            # Updates
            G = G.at[...].set( self.a_m[stage] * G + Qdot )
            Q = Q.at[...].add( self.g_m[stage] * dt * G )
            
            #jax.debug.print("Q: {}", Q)
        
        return Q