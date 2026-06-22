# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 15:28:49 2025

@author: joker
"""

import jax
import jax.numpy as jnp
import numpy as np

from typing import Tuple
from functools import partial
from jaxtnf.basis_functions.filters.filter import Filter


class LegendreFilter(Filter):
    
    def __init__(self, dG_lo, dG_ho) -> None:
        super().__init__(dG_lo, dG_ho)
        
        self.M = self.compute_filter_matrix()
        
    def L_evaluation(self, num_nodes:int, xi: float) -> float:
        """Algoritm to compute L_N(x) and q(x)"""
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
    
    def compute_transform_matrix(self, num_nodes, xi, w) -> jax.Array:
        """
        This function can NOT be differentiable!
        M[i,j] = 1/|L_{i-1}|^2 * L_{i-1}(xi_j)w_j
        """
        transform_matrix = jnp.zeros((num_nodes,num_nodes))
        
        for i in range(num_nodes):     
            for j in range(num_nodes):
                k = i
                L_k_j = self.L_evaluation(k, xi[j])
                #print(L_k_j)
                L_k_norm = 2.0 / (2.0 * k + 1)  # ||L_k||_2^2
                transform_matrix = transform_matrix.at[i,j].set(L_k_j * w[j] / L_k_norm)
                
        return transform_matrix
    
    def compute_transform_matrix_back(self, num_nodes, xi) -> jax.Array:
        """
        This function can NOT be differentiable!
        M[i,j] = L_{j-1}(xi_i)
        """
        transform_matrix_back = jnp.zeros((num_nodes,num_nodes))
        
        for j in range(num_nodes):     
            for i in range(num_nodes):
                k = j
                L_k_i = self.L_evaluation(k, xi[i])
                #print(L_k_j)
                #L_k_norm = 2.0 / (2.0 * k + 1)  # ||L_k||_2^2
                transform_matrix_back = transform_matrix_back.at[i,j].set(L_k_i)
                
        return transform_matrix_back
    
    def compute_K_tensor(self, V, w) -> jax.Array:
        """Computes the Legendre triple product tensor K_ijk.
            V: Vandermonde matrix (p+1, p+1)
            w: Quadrature weights vector (p+1,)
        """
        # V has shape (nodes, modes) -> i.e., (LGL_nodes, polynomial_degree)
        # w has shape (nodes,)
    
        # K_ijk = sum_l ( w_l * V_li * V_lj * V_lk )
        # Using Einstein summation for high-performance contraction:
        K = jnp.einsum('l,li, lj, lk -> ijk', w, V, V, V)
    
        return K
    
    #def compute_interpolation(self, V, w) -> jax.Array:
    
    def compute_filter_matrix(self) -> jax.Array:
        
        #transform_matrix_ho = self.compute_transform_matrix(self.num_nodes_ho, self.xi_ho, self.w_ho)
        transform_matrix_ho_back = self.compute_transform_matrix_back(self.num_nodes_ho, self.xi_ho)
        transform_matrix_ho = jnp.linalg.inv(transform_matrix_ho_back)
        
        
        # validation
        #W_dia = jnp.diag(self.w_ho)
        #d = jnp.array([0.5, 3.0/2.0, 5.0/2.0, 7.0/2.0, 9.0/2.0, 11.0/2.0, 13.0/2.0, 15.0/2.0])
        #d = jnp.array([0.5, 3.0/2.0, 5.0/2.0, 7.0/2.0, 9.0/2.0, 11.0/2.0, 13.0/2.0])
        #d = jnp.array([0.5, 3.0/2.0, 5.0/2.0, 7.0/2.0, 9.0/2.0, 5.0/2.0])
        #d = jnp.array([0.5, 3.0/2.0, 5.0/2.0, 7.0/2.0, 9.0/2.0])
        #D_dia = jnp.diag(d)
        #transform_matrix_ho0 = D_dia @ transform_matrix_ho_back.T @ W_dia 
        
        #u = jnp.array([1.51, 1.12, 1.83, 2.5, 2.81, 2.66])
        #U_dia = jnp.diag(u)
        
        
        #I = transform_matrix_ho_back @ transform_matrix_ho
        
        #transform_matrix_lo = self.compute_transform_matrix(self.num_nodes_lo, self.xi_lo, self.w_lo)
        #transform_matrix_ho1 = self.compute_transform_matrix(self.num_nodes_lo, self.xi_lo, self.w_lo)
        transform_matrix_lo_back = self.compute_transform_matrix_back(self.num_nodes_lo, self.xi_lo)
        #transform_matrix_lo = jnp.linalg.inv(transform_matrix_lo_back)
        #II = transform_matrix_ho0 @ transform_matrix_ho_back
        #II = transform_matrix_ho0 @ U_dia @ transform_matrix_ho_back
        
        #K
        #K = self.compute_K_tensor(transform_matrix_ho_back, self.w_ho)
        
        #interpolation and restriction
        # Interpolation   = transform_matrix_ho_back[:,:3]@transform_matrix_lo
        # Restriction     = transform_matrix_lo_back@transform_matrix_ho[:3,:]
        
        # u_ho = jnp.array([0.1, 0.23, 0.267, 0.134, 0.109, 0.12])
        # u_lo = Restriction @ u_ho
        
        # validation
        #I = Restriction @ Interpolation
        # u_lo = jnp.array([1.51, 1.12, 1.83])
        # u_ho_I = Interpolation @ u_lo
        # U_dia = jnp.diag(u_ho_I)
        # u_dia = Restriction @ U_dia @ Interpolation
        # jax.debug.print("U_dia = {val}", val=U_dia)
        # jax.debug.print("u_dia = {val}", val=u_dia)
        
        #jax.debug.print("I = {val}", val=I)
        #jax.debug.print("u_lo = {val}", val=u_lo)
        #jax.debug.print("II = {val}", val = II)
        
        #jax.debug.print("II = {val}", val=transform_matrix_ho0 @ u)
        #jax.debug.print("K2 = {val}", val=K[2])
        
        #transform_matrix_lo_back = jnp.linalg.inv(transform_matrix_lo)
        
        filter_matrix = jnp.einsum('ik,kj->ij',transform_matrix_lo_back, transform_matrix_ho[:self.num_nodes_lo,:])
        
        return filter_matrix
    
    @partial(jax.jit, static_argnums=(0))
    def apply_filtering_x(self, Q: jax.Array) -> jax.Array:
        
        #2d
        Q_f = jnp.einsum('ik,xyvkj->xyvij', self.M, Q)
        #1d
        #Q_f = jnp.einsum('ik,xvk->xvi', M, Q)
        
        return Q_f
    
    @partial(jax.jit, static_argnums=(0))
    def apply_filtering_2d(self, Q: jax.Array) -> jax.Array:
        
        #2d
        Q_f_semi = jnp.einsum('ik,xyvkj->xyvij', self.M, Q)
        Q_f = jnp.einsum('jk,xyvik->xyvij', self.M, Q_f_semi)
        
        return Q_f
    
    @partial(jax.jit, static_argnums=(0))
    def apply_filtering_x_face(self, Q: jax.Array) -> jax.Array:
        
        #M = self.compute_filter_matrix()
        #2d
        Q_f = jnp.einsum('ik,xyvk->xyvi', self.M, Q)
        
        return Q_f
    
    @partial(jax.jit, static_argnums=(0))
    def apply_filtering_y(self, Q: jax.Array) -> jax.Array:
        
        #M = self.compute_filter_matrix()
        
        # Q_f[x,y,v,i,j] = \sum_{k=0}^p M[j,k] * Q[x,y,v,i,k]
        Q_f = jnp.einsum('jk,xyvik->xyvij', self.M, Q)
        
        return Q_f
    
    @partial(jax.jit, static_argnums=(0))
    def apply_filtering_y_face(self, Q: jax.Array) -> jax.Array:
        
        #M = self.compute_filter_matrix()
        #2d
        Q_f = jnp.einsum('jk,xyvk->xyvj', self.M, Q)
        
        return Q_f
    
    @partial(jax.jit, static_argnums=(0))
    def apply_filtering_x_var(self, Q: jax.Array) -> jax.Array:
        
        #M = self.compute_filter_matrix()
        
        #transform_matrix_ho = self.compute_transform_matrix(self.num_nodes_ho, self.xi_ho, self.w_ho)
        #q_coefficient = jnp.einsum('ik,xk->xi', transform_matrix_ho, Q)
        #jax.debug.print("q_coefficient: {}", q_coefficient)
        #print(q_coefficient)
        
        # Q_f[x,y,v,i,j] = \sum_{k=0}^p M[i,k] * Q[x,y,v,k,j]
        #2d
        Q_f = jnp.einsum('ik,xykj->xyij', self.M, Q)
        # 1d
        #Q_f = jnp.einsum('ik,xk->xi', M, Q)
        
        return Q_f
    
    @partial(jax.jit, static_argnums=(0))
    def apply_filtering_y_var(self, Q: jax.Array) -> jax.Array:
        
        #M = self.compute_filter_matrix()
        
        # Q_f[x,y,v,i,j] = \sum_{k=0}^p M[j,k] * Q[x,y,v,i,k]
        Q_f = jnp.einsum('jk,xyik->xyij', self.M, Q)
        
        return Q_f
        
        
        
        
        
        