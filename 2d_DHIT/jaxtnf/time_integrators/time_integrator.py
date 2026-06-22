# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 18:57:28 2025

@author: joker
"""

from abc import ABC, abstractmethod
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver
# from functools import partial
# from typing import List

import jax

class TimeIntegrator(ABC):
    """Abstract base class for explicit time integration schemes.
    All time intergration schemes are derived from TimeIntegrator.
    """
    
    def __init__(self, spatial_solver: SpatialSolver ) -> None:
        
        self.spatial_solver = spatial_solver
    
        # self.no_elements    = no_elements
        # self.no_equs        = no_equs
        # self.no_nodes       = no_nodes    
        
    @abstractmethod
    def taketimestep(self, tn: float, dt: float, Q:jax.Array) -> jax.Array:
        """Integrate the sollution on mesh along time by dt
        """
        pass