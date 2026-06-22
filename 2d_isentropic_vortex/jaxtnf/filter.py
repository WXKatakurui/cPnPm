#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 21 14:44:03 2025

@author: joker
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxtnf.basis_functions.basis_function import BasisFunction
from jaxtnf.dgsem import Mesh1D

# Legendre-Gauss-Filer
class LegendreGaussFilter:
    
    def __init__(self, mesh:Mesh1D, mesh_f:Mesh1D):
        
        # number of nodes of high- and low-order mesh
        n       = mesh.no_nodes
        n_f     = mesh_f.no_nodes
        
        # Original Mesh
        Projection_Matrix_large = jnp.zeros((n,n))
        
        x_np = np.array(mesh.dG.xi)
        w = mesh.dG.weights
        
        for i in range(n):     
            for j in range(n):
                k = i
                L_k = jnp.zeros(n)
                LPrime_k = jnp.zeros(n)
                
                L_k_j, LPrime_k_j = BasisFunctions.LegendrePolyAndDerivative(k, x_np[j])
                
                L_k = L_k.at[j].set(L_k_j)
                LPrime_k = LPrime_k.at[j].set(LPrime_k_j)
                
                L_k_norm = 2.0 / (2.0 * k + 1)
                
                Projection_Matrix_large = Projection_Matrix_large.at[i,j].set(L_k[j]*w[j]/L_k_norm)
                
        self.Projection_Matrix_large = Projection_Matrix_large
        
        # Filtered Mesh
        Projection_Matrix_small = jnp.zeros((n_f,n_f))
        
        x_np = np.array(mesh_f.dG.xi)
        w = mesh_f.dG.weights
        
        for i in range(n_f):     
            for j in range(n_f):
                k = i
                L_k = jnp.zeros(n_f)
                LPrime_k = jnp.zeros(n_f)
                
                L_k_j, LPrime_k_j = BasisFunctions.LegendrePolyAndDerivative(k, x_np[j])
                
                L_k = L_k.at[j].set(L_k_j)
                LPrime_k = LPrime_k.at[j].set(LPrime_k_j)
                
                L_k_norm = 2.0 / (2.0 * k + 1)
                
                Projection_Matrix_small = Projection_Matrix_small.at[i,j].set(L_k[j]*w[j]/L_k_norm)
                
        self.Projection_Matrix_small = Projection_Matrix_small
        
        self.Projection_Matrix_back = jnp.linalg.inv(self.Projection_Matrix_small)
        self.Filter_Matrix = jnp.matmul(self.Projection_Matrix_back, self.Projection_Matrix_large[:n_f,:])  #size of (n_f,n)

                
    def FilterMatrix(self, Q:jax.Array, n_f:int):
        
        #n_f : target order + 1
        
        self.Projection_Matrix_back = jnp.linalg.inv(self.Projection_Matrix_small)
        
        q_ks = self.Projection_Matrix_large[:n_f,:] @ Q
        Q_f = self.Projection_Matrix_back @ q_ks
        
        Q_f = self.Projection_Matrix_back @ self.Projection_Matrix_large[:n_f,:] @ Q
        
        Filter_Matrix = jnp.matmul(self.Projection_Matrix_back, self.Projection_Matrix_large[:n_f,:])
        
        return Filter_Matrix
                
