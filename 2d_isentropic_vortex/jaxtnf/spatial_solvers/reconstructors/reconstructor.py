# -*- coding: utf-8 -*-
"""
Created on Sat Mar  8 00:01:50 2025

@author: joker
"""

from abc import ABC, abstractmethod
from typing import Callable
from typing import List, Tuple, Union, Dict

import jax
import jax.numpy as jnp

from jaxtnf.fluid_properties import FluidProperties
from jaxtnf.info_equation import InfoEquation
#from jaxtnf.dgsem import NodalDiscontinuousGalerkin

class Reconstructor(ABC):
    """Abstract base class for reconstructors.

    Reconstruct high-order solution from low-order one.
    """

    def __init__(self, dG) -> None:
        self.dG         = dG
        
    
    # @abstractmethod
    # def reconstruct_high_order_solution(self, F_EC_sur: jax.Array, Q_L: jax.Array, Q_R: jax.Array, W_L: Union[jax.Array, None] = None, W_R: Union[jax.Array, None] = None) -> jax.Array:
    #     """
    #     kkkl
    #     """
    #     pass
    