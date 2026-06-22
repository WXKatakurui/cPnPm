#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  4 15:44:58 2024

@author: joker
"""
import jax
import numpy as np
import jax.numpy as jnp
import time

from jax import vmap, jit
from typing import Dict, List, Tuple
from functools import partial

#import jaxtnf.GeneralFunctions as GeneralFunctions
from jaxtnf.GeneralFunctions import AlmostEqual
#from jaxtnf.info_equation import InfoEquation
from jaxtnf.info_domain import InfoDomain
#from jaxtnf.fluid_properties import FluidProperties
#from jaxtnf.boundary_condition import BoundaryCondition
#from jaxtnf.numerical_setup import NumericalSetup
#from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver
from jaxtnf.basis_functions.basis_function import BasisFunction


#from jaxtnf.spatial_solvers import DICT_SPATIAL_SOLVER
from jaxtnf.basis_functions import DICT_BASIS_FUNCTIONS



# Set global float64 precision
jax.config.update("jax_enable_x64", True)

# Global JAX array variable

class NodalDiscontinuousGalerkin:
    def __init__(self, order: int, point_type: str):
        self.order = order
        self.num_nodes = self.order + 1
        self.point_type = point_type
        
        self.basis : BasisFunction = DICT_BASIS_FUNCTIONS[self.point_type](self.num_nodes)
        
        
        xi, w = self.basis.nodes_weights()
        wb = self.basis.barycentric_weights(xi)
        #self.xi      = jnp.array(xi).reshape(self.num_nodes,)        
        #self.w       = jnp.array(w).reshape(self.num_nodes,)
        
        # reshape
        self.xi      = jnp.array(xi).reshape(self.num_nodes,)
        
        self.w       = jnp.array(w).reshape(self.num_nodes,)
        self.wb      = jnp.array(wb).reshape(self.num_nodes,)
         
        self.l_L = self.basis.lagrange_interpolating_polynomials(-1.0, self.xi, self.wb) 
        self.l_R = self.basis.lagrange_interpolating_polynomials( 1.0, self.xi, self.wb) 
        
        self.lw_L = self.l_L/self.w 
        self.lw_R = self.l_R/self.w

        self.D = self.basis.deritive_matrix( self.xi, self.wb )
        
        #jax.debug.print("D = {val}", val = self.D)
        #jax.debug.print("l_L = {val}", val = self.l_L)
        #jax.debug.print("l_R = {val}", val = self.l_R)
        
        #jax.debug.print("wb = {val}", val = self.wb)
        
        self.DD = jnp.zeros((self.num_nodes,self.num_nodes))
        for j in range(self.num_nodes):
            for i in range(self.num_nodes):
                self.DD = self.DD.at[i,j].set( - self.D[j,i]*self.w[j]/self.w[i])
        
        # transform from nodal to modal
        self.transform_matrix_back = self.basis.compute_transform_matrix_back(self.num_nodes, self.xi)
        self.transform_matrix = jnp.linalg.inv(self.transform_matrix_back)
        
        #DDD = self.transform_matrix @ self.D @ self.transform_matrix_back
        
        #jax.debug.print("DDD = {val}", val = DDD)
                
    def polynomial_interpolation_matrix(self, xi_nodes_new: jax.Array):
        
        m = xi_nodes_new.shape[0]
        n = self.num_nodes
        T = jnp.zeros((m,n))
        
        for k in range (m):
            rowHasMatch = 'FALSE'
            for j in range(n):
                if AlmostEqual(xi_nodes_new[k],self.xi[j])=='TRUE':
                    rowHasMatch = 'TRUE'
                    T = T.at[k,j].set(1.0)
                    #print(rowHasMatch)
            if rowHasMatch == 'FALSE':
                s = 0
                for j in range(n):
                    t = self.wb[j]/(xi_nodes_new[k] - self.xi[j])
                    T = T.at[k,j].set(t)
                    s = s + t
                for j in range(n):
                    T = T.at[k,j].set(T[k,j]/s)
        
        return T
    
    @partial(jax.jit, static_argnums=(0))
    def interplolate_to_newpoints(self, T:jax.Array, f:jax.Array):
        return jnp.dot(T, f)
    
    #@partial(jax.jit, static_argnums=(0))
    def compute_legendre_vandermonde(self) -> jax.Array:
        V = jnp.zeros((self.num_nodes,self.num_nodes))
        
        for j in range(self.num_nodes):     
            for i in range(self.num_nodes):
                k = j
                L_k_i = self.basis.L_evaluation(k, self.xi[i])
                V = V.at[i,j].set(L_k_i)
                
        return V
    
    #@partial(jax.jit, static_argnums=(0))
    def compute_legendre_vandermonde_inverse(self, V) -> jax.Array:
        """Compute the transform matrix from nodal to modal solution
        """
        
        V_inv = jnp.linalg.inv(V)
        
        return V_inv
    
    #@partial(jax.jit, static_argnums=(0))
    def compute_legendre_vandermonde_mp(self, shift) -> Tuple[jax.Array, jax.Array]:
        V_m = jnp.zeros((self.num_nodes,self.num_nodes))
        V_p = jnp.zeros((self.num_nodes,self.num_nodes))
        
        for j in range(self.num_nodes):     
            for i in range(self.num_nodes):
                k = j
                L_k_i_m = self.basis.L_evaluation(k, self.xi[i]-shift)
                L_k_i_p = self.basis.L_evaluation(k, self.xi[i]+shift)
                V_m = V_m.at[i,j].set(L_k_i_m)
                V_p = V_p.at[i,j].set(L_k_i_p)
                
        return V_m, V_p
    
    #@partial(jax.jit, static_argnums=(0))
    def compute_legendre_vandermonde_tilde(self, r:int) -> jax.Array:
        V_tilde = jnp.zeros((self.num_nodes,r))
        
        for j in range(r):     
            for i in range(self.num_nodes):
                k = j + self.num_nodes
                L_k_i = self.basis.L_evaluation(k, self.xi[i])
                V_tilde = V_tilde.at[i,j].set(L_k_i)
                
        return V_tilde
                                
class Mesh1D:
    
    def __init__(self, info_domain: InfoDomain, point_type: str ) -> None:
        
        #  ===========================================================================
        #  || Global variables, can only be read but not modified during simulation ||
        #  ===========================================================================
        
        # Information about spacial discretization
        self.no_elements             = info_domain.number_of_elements[0]
        self.no_faces                = info_domain.number_of_faces[0]
        self.poly_order              = info_domain.element_order[0]
        self.faces_x                 = info_domain.element_faces[0]
        self.no_nodes                = self.poly_order + 1
        
        self.point_type              = point_type
        
        # Create a type of DG element
        self.dG                      = NodalDiscontinuousGalerkin(self.poly_order, self.point_type)
        
        # Initialize spatial discretization
        self.dx_ele             = jnp.diff(self.faces_x)
        self.x_nodes            = jnp.repeat(self.faces_x[:-1],self.no_nodes).reshape(-1,self.no_nodes) + (self.dG.xi.reshape(1, - 1) + 1.0)/2.0 * self.dx_ele.reshape(-1, 1)
        self.x_nodes_flatten    = self.x_nodes.flatten()
        
        # high-order (p_ho = 3 * p + 2)
        self.poly_order_ho = 3 #3 * self.poly_order + 2
        self.no_nodes_ho   = self.poly_order_ho + 1
        
        self.dG_ho = NodalDiscontinuousGalerkin(self.poly_order_ho, self.point_type )
        
        self.x_nodes_ho            = jnp.repeat(self.faces_x[:-1], self.no_nodes_ho).reshape(-1, self.no_nodes_ho) + (self.dG_ho.xi.reshape(1, - 1) + 1.0)/2.0 * self.dx_ele.reshape(-1, 1)
        self.x_nodes_ho_flatten    = self.x_nodes_ho.flatten()
        
        # compute the minimum of dx bewteen nodes in the entire domain
        self.dx_node_min_global = jnp.min(jnp.abs(jnp.diff(self.x_nodes[:,:]))) if self.poly_order != 0 else jnp.min(self.dx_ele)
        self.dx_node_max_global = jnp.max(jnp.abs(jnp.diff(self.x_nodes[:,:]))) if self.poly_order != 0 else jnp.min(self.dx_ele)
        
        # jacobian 
        self.X_xi = self.dx_ele[0] / 2.0
        self.J = self.X_xi
        
        #self.R,self.I = self.compute_restriction_interpolation(self.dG,self.dG_ho)
        
        # I = self.R @ self.I
        # jax.debug.print("I = {val}", val=I)
        
    def compute_restriction_interpolation(self, dG, dG_ho) -> Tuple[jax.Array, jax.Array]:
        
        # low-order(original)
        V       = dG.compute_legendre_vandermonde()
        V_inv   = dG.compute_legendre_vandermonde_inverse(V)
        
        # high-order(original)
        V_ho       = dG_ho.compute_legendre_vandermonde()
        V_ho_inv   = dG_ho.compute_legendre_vandermonde_inverse(V_ho)
            
        R     = V@V_ho_inv[:dG.no_nodes,:]  
        I     = V_ho[:,:dG.no_nodes]@V_inv
        
        return R,I
        
class Mesh2D:
    
    def __init__(self, info_domain: InfoDomain, point_type: str ) -> None:
        
        #  ===========================================================================
        #  || Global variables, can only be read but not modified during simulation ||
        #  ===========================================================================
        
        # Information about spacial discretization
        
        # x-direction
        self.no_elements_x           = info_domain.number_of_elements[0]   
        self.no_faces_x              = info_domain.number_of_faces[0]
        self.poly_order_x            = info_domain.element_order[0] 
        self.faces_x                 = info_domain.element_faces[0]   
        self.no_nodes_x              = self.poly_order_x + 1
        
        # y-direction
        self.no_elements_y           = info_domain.number_of_elements[1]   
        self.no_faces_y              = info_domain.number_of_faces[1]
        self.poly_order_y            = info_domain.element_order[1]
        self.faces_y                 = info_domain.element_faces[1]
        self.no_nodes_y              = self.poly_order_y + 1
        
        # Legendre-Gauss or Legendre-Gauss-Lobatto points
        self.point_type              = point_type
        
        # Create a type of DG element
        self.dG_x                    = NodalDiscontinuousGalerkin(self.poly_order_x, self.point_type)
        self.dG_y                    = NodalDiscontinuousGalerkin(self.poly_order_y, self.point_type)
        
        # Initialize spatial discretization
        self.dx_ele             = jnp.diff(self.faces_x)
        self.dy_ele             = jnp.diff(self.faces_y)
        self.x_nodes            = jnp.repeat(self.faces_x[:-1],self.no_nodes_x).reshape(-1,self.no_nodes_x) + (self.dG_x.xi.reshape(1, - 1) + 1.0)/2.0 * self.dx_ele.reshape(-1, 1)
        self.y_nodes            = jnp.repeat(self.faces_y[:-1],self.no_nodes_y).reshape(-1,self.no_nodes_y) + (self.dG_y.xi.reshape(1, - 1) + 1.0)/2.0 * self.dy_ele.reshape(-1, 1)
        self.x_nodes_flatten    = self.x_nodes.flatten()
        self.y_nodes_flatten    = self.y_nodes.flatten()
        
        #print(self.x_nodes_flatten)
        
        # high-order (p_ho = 2 * p + 1)
        self.poly_order_x_ho = 6 #2 * self.poly_order_x + 4 
        self.poly_order_y_ho = 6 #2 * self.poly_order_y + 4 
        self.no_nodes_x_ho   = self.poly_order_x_ho + 1
        self.no_nodes_y_ho   = self.poly_order_y_ho + 1
        
        # construct filter
        self.dG_ho_x = NodalDiscontinuousGalerkin(self.poly_order_x_ho, self.point_type )
        self.dG_ho_y = NodalDiscontinuousGalerkin(self.poly_order_y_ho, self.point_type )
        
        self.x_nodes_ho            = jnp.repeat(self.faces_x[:-1], self.no_nodes_x_ho).reshape(-1, self.no_nodes_x_ho) + (self.dG_ho_x.xi.reshape(1, - 1) + 1.0)/2.0 * self.dx_ele.reshape(-1, 1)
        self.y_nodes_ho            = jnp.repeat(self.faces_y[:-1], self.no_nodes_y_ho).reshape(-1, self.no_nodes_y_ho) + (self.dG_ho_y.xi.reshape(1, - 1) + 1.0)/2.0 * self.dy_ele.reshape(-1, 1)
        
        self.x_nodes_ho_flatten    = self.x_nodes_ho.flatten()
        self.y_nodes_ho_flatten    = self.y_nodes_ho.flatten()
        
        # compute the minimum of dx bewteen nodes in the entire domain
        #self.dx_node_min_global = jnp.min(jnp.abs(jnp.diff(self.x_nodes[:,:]))) if self.poly_order_x != 0 else jnp.min(self.dx_ele)
        
        # jacobian 
        self.X_xi = self.dx_ele[0] / 2.0
        self.Y_eta = self.dy_ele[0] / 2.0
        self.X_eta = 0.0
        self.Y_xi = 0.0
        
        self.J = self.X_xi * self.Y_eta - self.X_eta * self.Y_xi
        
        # compute the minimum of dx bewteen nodes in the entire domain
        self.dx_node_min_global = jnp.min(jnp.abs(jnp.diff(self.x_nodes[:,:]))) if self.poly_order_x != 0 else jnp.min(self.dx_ele)
        self.dy_node_min_global = jnp.min(jnp.abs(jnp.diff(self.y_nodes[:,:]))) if self.poly_order_y != 0 else jnp.min(self.dx_ele)
        
        self.dx_node_max_global = jnp.max(jnp.abs(jnp.diff(self.x_nodes[:,:]))) if self.poly_order_x != 0 else jnp.min(self.dx_ele)
        
        #np.save("x_nodes_flatten.npy", self.x_nodes_flatten)
        #np.save("y_nodes_flatten.npy", self.y_nodes_flatten)
        
    def transform_to_modal(self, Q_n:jax.Array ) -> jax.Array:
        
        Q_m_x   = jnp.einsum('ik,xyvkj->xyvij', self.dG_x.transform_matrix, Q_n)
        Q_m     = jnp.einsum('jk,xyvik->xyvij', self.dG_y.transform_matrix, Q_m_x)
        
        return Q_m
    
    def transform_to_nodal(self, Q_m:jax.Array ) -> jax.Array:
        
        Q_n_y     = jnp.einsum('jk,xyvik->xyvij', self.dG_y.transform_matrix_back, Q_m)
        Q_n       = jnp.einsum('ik,xyvkj->xyvij', self.dG_x.transform_matrix_back, Q_n_y)
        
        return Q_n
    
    @partial(jax.jit, static_argnums=0)
    def inputforcnn(self, Q: jax.Array) -> jax.Array:
        
        Q_cnn = jnp.zeros((self.no_elements_x, self.no_elements_y, 4, self.no_nodes_x + 2, self.no_nodes_y + 2))
        Q_cnn = Q_cnn.at[:,:,:,1:self.no_nodes_x+1,1:self.no_nodes_y+1].set(Q[:,:,:,:,:])
        
        Q_cnn = Q_cnn.at[  :,:-1, :,1:self.no_nodes_x+1, -1].set(Q[  :, 1:, :, :, 0])
        Q_cnn = Q_cnn.at[  :, 1:, :,1:self.no_nodes_x+1,  0].set(Q[  :,:-1, :, :,-1])
        Q_cnn = Q_cnn.at[:-1,  :, :,-1, 1:self.no_nodes_y+1].set(Q[ 1:,  :, :, 0, :])
        Q_cnn = Q_cnn.at[ 1:,  :, :, 0, 1:self.no_nodes_y+1].set(Q[:-1,  :, :,-1, :])
 
        # periodical condition
        Q_cnn = Q_cnn.at[ :,-1, :, 1:self.no_nodes_x+1, -1].set(Q[ :, 0, :, :, 0])
        Q_cnn = Q_cnn.at[ :, 0, :, 1:self.no_nodes_x+1,  0].set(Q[ :,-1, :, :,-1])
        Q_cnn = Q_cnn.at[-1, :, :, -1, 1:self.no_nodes_y+1].set(Q[ 0, :, :, 0, :])
        Q_cnn = Q_cnn.at[ 0, :, :,  0, 1:self.no_nodes_y+1].set(Q[-1, :, :,-1, :])
        
        # vertex 
        Q_cnn = Q_cnn.at[:-1,:-1, :, -1, -1].set(Q[1: , 1:, :,  0,  0])
        Q_cnn = Q_cnn.at[:-1, 1:, :, -1,  0].set(Q[1: ,:-1, :,  0, -1])
        Q_cnn = Q_cnn.at[ 1:, 1:, :,  0,  0].set(Q[:-1,:-1, :, -1, -1])
        Q_cnn = Q_cnn.at[ 1:,:-1, :,  0, -1].set(Q[:-1, 1:, :, -1,  0])
        
        # periodical condition (vertex)
        Q_cnn = Q_cnn.at[1: ,  0, :,  0,  0].set(Q[:-1, -1, :, -1, -1])
        Q_cnn = Q_cnn.at[:-1,  0, :, -1,  0].set(Q[ 1:, -1, :,  0, -1])
        Q_cnn = Q_cnn.at[1: , -1, :,  0, -1].set(Q[:-1,  0, :, -1,  0])
        Q_cnn = Q_cnn.at[:-1, -1, :, -1, -1].set(Q[ 1:,  0, :,  0,  0])
        
        Q_cnn = Q_cnn.at[  0, 1:, :,  0,  0].set(Q[ -1,:-1, :, -1, -1])
        Q_cnn = Q_cnn.at[  0,:-1, :,  0, -1].set(Q[ -1, 1:, :, -1,  0])
        Q_cnn = Q_cnn.at[ -1, 1:, :, -1,  0].set(Q[  0,:-1, :,  0, -1])
        Q_cnn = Q_cnn.at[ -1,:-1, :, -1, -1].set(Q[  0, :1, :,  0,  0])
        
        Q_cnn = Q_cnn.at[ 0, 0, :, 0, 0].set(Q[ -1, -1, :, -1, -1])
        Q_cnn = Q_cnn.at[ 0,-1, :, 0,-1].set(Q[ -1,  0, :, -1,  0])
        Q_cnn = Q_cnn.at[-1, 0, :,-1, 0].set(Q[  0, -1, :,  0, -1])
        Q_cnn = Q_cnn.at[-1,-1, :,-1,-1].set(Q[  0,  0, :,  0,  0])
        
        return Q_cnn
    
    def compute_interface_jumps(self, Q: jax.Array) -> jax.Array:
        
        jumps_x = jnp.zeros((self.no_elements_x, self.no_elements_y, 4, 2, self.no_nodes_y))
        jumps_y = jnp.zeros((self.no_elements_x, self.no_elements_y, 4, 2, self.no_nodes_x))
        
        # x-direction
        jumps_x = jumps_x.at[:-1, :, :, 0, : ].set(Q[ 1:, :, :, 0, : ] - Q[:-1, :, :, -1, : ])
        jumps_x = jumps_x.at[ 1:, :, :, 1, : ].set(Q[:-1, :, :,-1, : ] - Q[ 1:, :, :,  0, : ])
        
        # periodical condition (x)
        jumps_x = jumps_x.at[ -1, :, :, 0, : ].set(Q[ 0, :, :, 0, : ] - Q[-1, :, :, -1, : ])
        jumps_x = jumps_x.at[  0, :, :, 1, : ].set(Q[-1, :, :,-1, : ] - Q[ 0, :, :,  0, : ])
        
        # y-direction
        jumps_y = jumps_y.at[ :,:-1, :, 0, : ].set(Q[ :, 1:, :, :, 0] - Q[ :,:-1, :, :,-1])
        jumps_y = jumps_y.at[ :, 1:, :, 1, : ].set(Q[ :,:-1, :, :,-1] - Q[ :, 1:, :, :, 0])
        
        # periodical condition (y)
        jumps_y = jumps_y.at[ :, -1, :, 0, : ].set(Q[ :, 0, :, :, 0 ] - Q[ :, -1, :, :, -1])
        jumps_y = jumps_y.at[ :,  0, :, 1, : ].set(Q[ :,-1, :, :, -1] - Q[ :,  0, :, :,  0])
        
        jumps = jnp.stack([jumps_x, jumps_y], axis = 3)
        
        return jumps
    
    def extract_interface_values(self, Q: jax.Array) -> jax.Array:
        
        # for p3
        #clockwise fashion
        top    = Q[...,   0, : ]              # shape (..., 4)
        right  = Q[...,1:-1, -1]              # shape (..., 2)
        bottom = Q[...,  -1, : ]              # shape (..., 4)
        left   = Q[...,1:-1, 0 ]              # shape (..., 2)
        
        Q_interface     = jnp.concatenate([
                            top,                # (..., 4)
                            right,              # (..., 2)
                            bottom,             # (..., 4)
                            left                # (..., 2)
                        ], axis=-1)
        
        return Q_interface 
    
    def reshape_face_values(self, Q_flatten: jax.Array) -> jax.Array:
        Q_faces = jnp.zeros((self.no_elements_x, self.no_elements_y, 4, self.no_nodes_x, self.no_nodes_y))
        
        Q_reshape  = Q_flatten.reshape(self.no_elements_x, self.no_elements_y, 4, 12 )
        
        # Assign each boundary value
        Q_faces = Q_faces.at[..., 0, 0].set(Q_reshape[..., 0])
        Q_faces = Q_faces.at[..., 0, 1].set(Q_reshape[..., 1])
        Q_faces = Q_faces.at[..., 0, 2].set(Q_reshape[..., 2])
        Q_faces = Q_faces.at[..., 0, 3].set(Q_reshape[..., 3])

        Q_faces = Q_faces.at[..., 1, 3].set(Q_reshape[..., 4])
        Q_faces = Q_faces.at[..., 2, 3].set(Q_reshape[..., 5])

        Q_faces = Q_faces.at[..., 3, 3].set(Q_reshape[..., 6])
        Q_faces = Q_faces.at[..., 3, 2].set(Q_reshape[..., 7])
        Q_faces = Q_faces.at[..., 3, 1].set(Q_reshape[..., 8])
        Q_faces = Q_faces.at[..., 3, 0].set(Q_reshape[..., 9])

        Q_faces = Q_faces.at[..., 2, 0].set(Q_reshape[...,10])
        Q_faces = Q_faces.at[..., 1, 0].set(Q_reshape[...,11])
        
        return Q_faces
        
        
        
        
        
        
        
        
        
        
        

        

        

        
    
        
    
 
        
        
            
        
                
                
        
        
        
        
        
        
    

                
        
        




        

                 
            
