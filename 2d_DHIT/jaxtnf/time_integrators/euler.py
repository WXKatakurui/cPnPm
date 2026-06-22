# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 19:10:14 2025

@author: joker
"""
import jax
import jax.numpy as jnp
import numpy as np

from jaxtnf.time_integrators.time_integrator import TimeIntegrator
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver

class Euler1(TimeIntegrator):
    """1st-order euler method
    """
    def __init__(self, spatial_solver: SpatialSolver ) -> None:
        super(Euler1, self).__init__(spatial_solver)
        self.spatial_solver = spatial_solver
        
        #self.no_stages = 1
        
        #self.a_m = jnp.array([0.0, -5/9, -153/128]) 
        #self.b_m = jnp.array([0.0, 1/3, 3/4])
        #self.g_m = jnp.array([1/3, 15/16, 8/15])
        
    def taketimestep(self, tn: float, dt: float, Q:jax.Array) -> jax.Array:
        
        t = tn

        Qdot = self.spatial_solver.computetimederivative(Q, t)        
        #Q = Q.at[:,:,:,:,:].add( Qdot * dt )
        Q = Q.at[:,:].add( Qdot * dt )
        
        np.save("dQdt_p5_t=0.npy", np.array(Qdot))
        
        return Q