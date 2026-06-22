# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 14:59:39 2025

@author: joker
"""


import jax
import jax.numpy as jnp
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple


class Filter(ABC):
    """Abstract base class for filters.
    All kinds of filters are derived from Filter.
    """
    
    def __init__(self, dG_lo, dG_ho) -> None:
        # low-order
        self.num_nodes_lo = dG_lo.num_nodes
        self.xi_lo = np.array(dG_lo.xi)
        self.w_lo = dG_lo.w
        
        # high-order
        self.num_nodes_ho = dG_ho.num_nodes
        self.xi_ho = np.array(dG_ho.xi)
        self.w_ho = dG_ho.w

    @abstractmethod
    def compute_transform_matrix(self, num_nodes, xi, w) -> jax.Array:
        """compute the transform matrix
        """
        pass
        
    @abstractmethod
    def compute_filter_matrix(self) -> Tuple[jax.Array, jax.Array]:
        """compute the filter matrix
        """
        pass
    
    
    
    
        
        