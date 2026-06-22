# -*- coding: utf-8 -*-
"""
Created on Wed Jan  1 19:46:35 2025

@author: joker
"""

from typing import Dict, List
import jax.numpy as jnp

class NumericalSetup:
    
    def __init__(self, eq_name:str, time_integrator: str, dt, n_time_steps: int, riemann_solver: str, riemann_solver_v: str) -> None:
        
        self.eq_name            = eq_name
        self.time_integrator    = time_integrator
        self.dt                 = dt
        self.n_time_steps       = n_time_steps
        if self.eq_name == "euler" or "ns": 
            self.riemann_solver     = riemann_solver
        else:
            self.riemann_solver     = f"{riemann_solver}_{self.eq_name}"
            
        self.riemann_solver_v   = riemann_solver_v