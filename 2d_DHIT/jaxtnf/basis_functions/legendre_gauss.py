# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 15:28:49 2025

@author: joker
"""

import jax
import jax.numpy as jnp
import numpy as np

from typing import Tuple
from jaxtnf.basis_functions.basis_function import BasisFunction


class LegendreGauss(BasisFunction):
    
    def __init__(self, num_nodes:int) -> None:
        super().__init__(num_nodes)
        
    def L_evaluation(self, num_nodes:int, xi: float) -> float:
        """Algoritm to compute L_N(x)"""
        L_n = 1.0
        if num_nodes == 0:
            L_n = 1.0
        elif num_nodes == 1:
            L_n = xi
        else:
            L_ns2 = 1.0
            L_ns1 = xi
            for k in range(2, num_nodes + 1):
                L_n = ((2 * k - 1) / k) * xi * L_ns1 - ((k - 1) /k) * L_ns2
                L_ns2 = L_ns1
                L_ns1 = L_n
                
        return L_n 
    
    #@staticmethod
    def poly_derivative(self, num_nodes : int , xi : float) -> Tuple[float, float]:
        """
        This function can NOT be differentiable!
        """
        if num_nodes == 0:
            L_N = 1.0
            LPrime_N = 0.0
        elif num_nodes == 1:
            L_N = xi
            LPrime_N = 1.0
        else:
            L_NM2 = 1.0
            LPrime_NM2 = 0.0
            L_NM1 = xi
            LPrime_NM1 = 1.0
            for k in range( 2, num_nodes + 1 ):
                L_N        = ((2*k-1) * xi * L_NM1 - (k-1) * L_NM2)/k
                LPrime_N   = LPrime_NM2 + (2*k-1)*L_NM1
                L_NM2      = L_NM1
                L_NM1      = L_N
                LPrime_NM2 = LPrime_NM1
                LPrime_NM1 = LPrime_N
        return L_N, LPrime_N
        
    def nodes_weights(self) -> Tuple[jax.Array, jax.Array]:
        
        xi = np.zeros(self.num_nodes)
        w = np.zeros(self.num_nodes)
        nit = 10
        epsilon = 1e-15
        tol = 4*epsilon
        if self.num_nodes == 1:
            xi = 0.0
            w = 2.0
        elif self.num_nodes == 2:
            xi[0] = - np.sqrt(1.0/3.0)   #   x.at[0].set(jnp.sqrt(1.0/3.0))
            w[0] = 1.0                #   w = w.at[0].set(1.0) 
            xi[1] = - xi[0]             #   x = x.at[1].set(-x[0])
            w[1] = w[0]               #   w = w.at[1].set(w[0])
        else:
            NDiv2 = np.floor(self.num_nodes/2.0)
            for j in range(int(NDiv2)):
                xj = - np.cos(( 2*j + 1 ) * np.pi/( 2 * self.num_nodes ))   #xj = - jnp.cos((2*j+1)*jnp.pi/(2*n))
                for k in range(nit):
                    L_n, LPrime_n = self.poly_derivative(self.num_nodes, xj)
                    delta = -L_n/LPrime_n
                    xj = xj + delta
                    if np.abs(delta) < tol*np.abs(xj):
                        break
                L_n, LPrime_n = self.poly_derivative(self.num_nodes, xj)
                xi[j]                = xj                                           # x = x.at[j].set(xj)
                w[j]                = 2.0 / ((1.0 - xj**2) * LPrime_n**2 )              # w = w.at[j].set(2.0/( (1.0- xj**2)*LPrime_n**2 ))
                xi[self.num_nodes-1-j]    = -xj                                          # x = x.at[n-1-j].set(-xj)
                w[self.num_nodes-1-j]    = w[j]                                         # w = w.at[n-1-j].set(w[j])
        if (self.num_nodes - 1)%2 == 0 and self.num_nodes > 2:
            L_n, LPrime_n = self.poly_derivative(self.num_nodes, 0.0)
            xi[int((self.num_nodes-1)/2)] = 0.0                                       # x = x.at[int((n-1)/2)].set(0.0)
            w[int((self.num_nodes-1)/2)] = 2.0/np.power(LPrime_n, 2)                # w = w.at[int((n-1)/2)].set(2.0/jnp.power(LPrime_n, 2))
        return xi,w
    
    def deritive_matrix(self, xi_nodes: jax.Array, w: jax.Array) -> jax.Array:
        """compute the deritive_matirx: D_{i,j} = l^{prime}_j(xi_i)
        """
        D = jnp.zeros((self.num_nodes, self.num_nodes))
        for i in range(self.num_nodes):
            D = D.at[i,i].set(0.0)
            for j in range(self.num_nodes):
                if j != i:
                    D = D.at[i,j].set(w[j] / (w[i] * (xi_nodes[i] - xi_nodes[j]))) #attention the index order!!!!
                    D = D.at[i,i].set(D[i,i] - D[i,j])
        return D
    
    def compute_transform_matrix(self, num_nodes, xi, w) -> jax.Array:

        transform_matrix = jnp.zeros((num_nodes, num_nodes))
        
        for i in range(num_nodes):     
            for j in range(num_nodes):
                k = i
                L_k_j = self.L_evaluation(k, xi[j])
                L_k_norm = 2.0 / (2.0 * k + 1)
                transform_matrix = transform_matrix.at[i,j].set(L_k_j * w[j] / L_k_norm)
                
        return transform_matrix