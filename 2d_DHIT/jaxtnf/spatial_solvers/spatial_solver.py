# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 19:32:53 2025

@author: joker
"""

from abc import ABC, abstractmethod
# from functools import partial
# from typing import List

import jax

class SpatialSolver(ABC):
    """Abstract base class for spatial solvers.
    All spatial schemes are derived from SpatialSolver.
    """
    
    def __init__(self, mesh, info_equ, fluid_properties, boundary_condition, numerical_setup) -> None:
        
        self.mesh  = mesh
        
        self.info_equ                  = info_equ
        self.fluid_properties          = fluid_properties
        self.boundary_condition        = boundary_condition
        self.numerical_setup           = numerical_setup
    
    # @abstractmethod
    # def convectionflux(self, Q:jax.Array) -> jax.Array:
    #     """compute the convection flux from conservative variables
    #     """
    #     pass
    
    # @abstractmethod
    # def diffusionflux(self, G:jax.Array) -> jax.Array:
    #     """compute the diffusion flux from conservative variables
    #     """
    #     pass
    
    # @abstractmethod
    # def totalflux(self, Q:jax.Array, G:jax.Array) -> jax.Array:
    #     """compute the total flux from conservative variables
    #     """
    #     pass
        
    # @abstractmethod
    # def computetimederivative(self, Q:jax.Array, tn: float) -> jax.Array:
    #     """compute the time derivatives on all nodes
    #     """
    #     pass
    
    # @abstractmethod
    # def _initialize_compiled_methods(self):
    #     """Initialize JIT-compiled methods after instance is fully setup"""
    #     pass
    
    # @abstractmethod
    # def cons_to_prim_nodes(self, Q:jax.Array)-> jax.Array:
    #     """Transfer conservative variables Q to primitive variables W on all nodes
    #     """
    #     pass
    
    # @abstractmethod
    # def prim_to_cons_nodes(self, W:jax.Array)-> jax.Array:
    #     """Transfer primitive variables W to conservative variables Q on all nodes
    #     """
    #     pass
    
    # @abstractmethod
    # def cons_to_prim_faces(self, Q:jax.Array)-> jax.Array:
    #     """Transfer conservative variables Q to primitive variables W on all interfaces
    #     """
    #     pass
    
    # @abstractmethod
    # def prim_to_cons_faces(self, W:jax.Array)-> jax.Array:
    #     """Transfer primitive variables W to conservative variables Q on all interfaces
    #     """
    #     pass