# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 16:54:06 2025

@author: joker
"""

import jax
import jax.numpy as jnp
import numpy as np

from typing import Tuple
from jaxtnf.basis_functions.basis_function import BasisFunction   #from jaxtnf.GeneralFunctions import AlmostEqual


class LegendreGaussLobatto(BasisFunction):
    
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
    
    def q_L_evaluation(self, xi: float) -> Tuple[float, float, float]:
        """Algorithm 24: Combined Algoritm to compute L_N(x) and q(x)"""
        k = 2.0
        L_ns2 = 1.0
        L_ns1 = xi
        Lprime_ns2 = 0.0
        Lprime_ns1 = 1.0
        for k in range(2, self.num_nodes):
            L_n = ((2 * k - 1) / k) * xi * L_ns1 - ((k - 1) /k) * L_ns2
            Lprime_n = Lprime_ns2 + (2 * k - 1) * L_ns1
            L_ns2 = L_ns1
            L_ns1 = L_n
            Lprime_ns2 = Lprime_ns1
            Lprime_ns1 = Lprime_n
        k = self.num_nodes
        L_np1 = ((2 * k - 1) / k) * xi * L_n - ((k - 1) / k) * L_ns2
        Lprime_np1 = Lprime_ns2 + (2 * k - 1) * L_ns1
        q = L_np1 - L_ns2
        qprime = Lprime_np1 - Lprime_ns2
        
        return q, qprime, L_n          

    def nodes_weights(self) -> Tuple[jax.Array, jax.Array]:
        """compute the coordinates of quadrature nodes and weights
        """
        xi = np.zeros(self.num_nodes)
        w = np.zeros(self.num_nodes)
        nit = 10
        epsilon = 1e-15
        tol = 4*epsilon
        if self.num_nodes == 2:
            xi[0], xi[1] = -1.0, 1.0
            w[0], w[1] = 1.0, 1.0
        elif self.num_nodes == 1:
            xi[0] = 0.0
            w[0] = 2.0
        else:
            xi[0] = -1.0
            w[0] = 2.0 / (self.num_nodes * (self.num_nodes - 1))
            xi[-1] = 1.0
            w[-1] = w[0]
            NDiv2 = np.floor(self.num_nodes/2.0)
            for j in range(1, int(NDiv2)):
                xj = - np.cos(( j + 0.25 ) * np.pi/( self.num_nodes - 1 ) - 3/(8 * (self.num_nodes - 1) * np.pi) / (j + 0.25))
                for k in range(nit):
                    q, qprime, L_n = self.q_L_evaluation(xj)
                    delta = - q / qprime
                    xj = xj + delta
                    if np.abs(delta) < tol * np.abs(xj):
                        break
                q, qprime, L_n = self.q_L_evaluation(xj)
                xi[j]                       = xj                                           
                xi[self.num_nodes - 1 - j]  = - xi[j]
                w[j]                        = 2.0 / (self.num_nodes * (self.num_nodes - 1) * L_n**2 )              
                w[self.num_nodes - 1 - j]   = w[j]                                         
        if (self.num_nodes - 1)%2 == 0 and self.num_nodes > 2:
            q, qprime, L_n = self.q_L_evaluation(0.0)
            xi[int((self.num_nodes - 1)/2)] = 0.0                                       
            w[int((self.num_nodes - 1)/2)] = 2.0/L_n**2/(self.num_nodes * (self.num_nodes - 1))              
        return xi, w
    
    def deritive_matrix(self, xi_nodes: jax.Array, w: jax.Array) -> jax.Array:
        """compute the deritive_matirx
        """
        D = jnp.zeros((self.num_nodes, self.num_nodes))
        for i in range(self.num_nodes):
            D = D.at[i,i].set(0.0)
            for j in range(self.num_nodes):
                if j != i:
                    D = D.at[i,j].set(w[j] / (w[i] * (xi_nodes[i] - xi_nodes[j]))) #attention the index order!!!!
                    D = D.at[i,i].set(D[i,i] - D[i,j])
        return D
    
    # def compute_transform_matrix(self, num_nodes, xi, w) -> jax.Array:

    #     transform_matrix = jnp.zeros((num_nodes, num_nodes))
        
    #     for i in range(num_nodes):     
    #         for j in range(num_nodes):
    #             k = i
    #             L_k_j = self.L_evaluation(k, xi[j])
    #             L_k_norm = 2.0 / (2.0 * k + 1)
    #             transform_matrix = transform_matrix.at[i,j].set(L_k_j * w[j] / L_k_norm)
                
    #     return transform_matrix
    
    def compute_transform_matrix_back(self, num_nodes, xi) -> jax.Array:

        transform_matrix_back = jnp.zeros((num_nodes,num_nodes))
        
        for j in range(num_nodes):     
            for i in range(num_nodes):
                k = j
                L_k_i = self.L_evaluation(k, xi[i])
                transform_matrix_back = transform_matrix_back.at[i,j].set(L_k_i)
                
        return transform_matrix_back
    
    def compute_legendre_vandermonde(self, xi) -> jax.Array:
        V = jnp.zeros((self.num_nodes,self.num_nodes))
        
        for j in range(self.num_nodes):     
            for i in range(self.num_nodes):
                k = j
                L_k_i = self.L_evaluation(k, xi[i])
                V = V.at[i,j].set(L_k_i)
                
        return V
    

    
    def compute_legendre_vandermonde_inverse(self, V) -> jax.Array:
        """Compute the transform matrix from nodal to modal solution
        """
        
        V_inv = jnp.linalg.inv(V)
        
        return V_inv
    

        
        