# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 14:59:39 2025

@author: joker
"""


import jax
import jax.numpy as jnp
from abc import ABC, abstractmethod
from typing import Tuple

from jaxtnf.GeneralFunctions import AlmostEqual

class BasisFunction(ABC):
    """Abstract base class for basis functions.
    All kinds of basises are derived from Basisfuntions.
    """
    
    def __init__(self, num_nodes:int) -> None:
        self.num_nodes = num_nodes
        self.order = self.num_nodes - 1
        
    @abstractmethod
    def nodes_weights(self) -> Tuple[jax.Array, jax.Array]:
        """compute the coordinates of quadrature nodes and weights
        """
        pass
    
    @abstractmethod
    def deritive_matrix(self, xi_nodes: jax.Array, w: jax.Array) -> jax.Array:
        """compute the deritive_matirx
        """
        pass
    
    
    # Shared (uniform) method for all derived classes
    def barycentric_weights(self, xi: jax.Array) -> jax.Array:
        n = jnp.size(xi)  # Number of nodes
        wb = jnp.ones(n)  # Initialize weights to 1       
        for j in range(1,n):
            for k in range(j):
                #if j != k:
                wb = wb.at[k].set(wb[k]*(xi[k] - xi[j]))
                wb = wb.at[j].set(wb[j]*(xi[j] - xi[k]))
        for j in range(n):
            wb = wb.at[j].set(1.0/wb[j])          
        return wb 
    
    def lagrange_interpolating_polynomials(self, xi: float, xi_nodes: jax.Array, w: jax.Array) -> jax.Array:
        """Algoritm 34: compute the interpolating polynomial (a vector) to location xi
        """
        n = jnp.size(xi_nodes)
        xMatchesNode = 'FALSE'
        l = jnp.zeros(n)
        for j in range(n):
            if AlmostEqual(xi, xi_nodes[j]) == 'TRUE':
                l = l.at[j].set(1.0)
                xMatchesNode = 'TRUE'
        if xMatchesNode == 'TRUE': return l
        s = 0
        for j in range(n):
            t = w[j]/(xi - xi_nodes[j])
            l = l.at[j].set(t)
            s = s + t
        for j in range(n):
            l = l.at[j].set(l[j]/s)
        return l
    
    
        
        