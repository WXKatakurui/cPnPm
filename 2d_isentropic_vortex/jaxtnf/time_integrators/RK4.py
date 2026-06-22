# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 19:10:14 2025

@author: joker
"""
import jax
import jax.numpy as jnp

from jaxtnf.time_integrators.time_integrator import TimeIntegrator
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver

class RungeKutta4(TimeIntegrator):
    """Carpenter & Kennedy's 4rd-order 5-stage low storage Runge-Kutta method
    """
    def __init__(self, spatial_solver: SpatialSolver ) -> None:
        super(RungeKutta4, self).__init__(spatial_solver)
        self.spatial_solver = spatial_solver
        self.no_stages = 5
        
        # a
        a1 = 0.0
        a2 = -567301805773/1357537059087
        a3 = -2404267990393/2016746695238
        a4 = -3550918686646/2091501179385
        a5 = -1275806237668/842570457699
        
        # b 
        b1 = 0
        b2 = 1432997174477/9575080441755
        b3 = 2526269341429/6820363962896
        b4 = 2006345519317/3224310063776
        b5 = 2802321613138/2924317926251
        
        # g
        g1 = 1432997174477/9575080441755
        g2 = 5161836677717/13612068292357
        g3 = 1720146321549/2090206949498
        g4 = 3134564353537/4481467310338
        g5 = 2277821191437/14882151754819
        
        self.a_m = jnp.array([a1,a2,a3,a4,a5]) 
        self.b_m = jnp.array([b1,b2,b3,b4,b5])
        self.g_m = jnp.array([g1,g2,g3,g4,g5])
        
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