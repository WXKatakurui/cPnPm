# -*- coding: utf-8 -*-
"""
Created on Sat Mar  8 00:01:50 2025

@author: joker
"""

from abc import ABC, abstractmethod
from typing import Callable
from typing import List, Tuple, Union, Dict

import jax
#import jax.numpy as jnp

from jaxtnf.fluid_properties import FluidProperties
from jaxtnf.info_equation import InfoEquation

class RiemannSolver(ABC):
    """Abstract base class for Riemann solvers.

    RiemannSolver has two fundamental attributes: a material manager and a signal speed.
    The solve_riemann_problem_xi method solves the one-dimensional Riemann problem.
    """

    def __init__(self, info_equ: InfoEquation, fluid_properties: FluidProperties) -> None:
        self.info_equ           = info_equ
        self.fluid_properties   = fluid_properties
    
    @abstractmethod
    def compute_numerical_flux_x(self, F_EC_sur: jax.Array, Q_L: jax.Array, Q_R: jax.Array, W_L: Union[jax.Array, None] = None, W_R: Union[jax.Array, None] = None) -> jax.Array:
        """Solves one-dimensional Riemann problem in the direction as specified 
        by the axis argument.

        :param W_L: primtive variable buffer left of cell face
        :param W_R: primtive variable buffer right of cell face
        :param Q_L: conservative variable buffer left of cell face
        :param Q_R: conservative variable buffer right of cell face
        :param axis: Spatial direction along which Riemann problem is solved.
        :return: numerical fluxes on interfaces 
        """
        pass
    
    @abstractmethod
    def compute_numerical_flux_y(self, F_EC_sur: jax.Array, Q_L: jax.Array, Q_R: jax.Array, W_L: Union[jax.Array, None] = None, W_R: Union[jax.Array, None] = None) -> jax.Array:
        """Solves one-dimensional Riemann problem in the direction as specified 
        by the axis argument.

        :param W_L: primtive variable buffer left of cell face
        :param W_R: primtive variable buffer right of cell face
        :param Q_L: conservative variable buffer left of cell face
        :param Q_R: conservative variable buffer right of cell face
        :param axis: Spatial direction along which Riemann problem is solved.
        :return: numerical fluxes on interfaces 
        """
        pass