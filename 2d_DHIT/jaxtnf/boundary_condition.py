# -*- coding: utf-8 -*-
"""
Created on Sat Dec 28 23:38:52 2024

@author: joker
"""

import jax
import jax.numpy as jnp

from functools import partial
from typing import Dict, Tuple
from jaxtnf.info_domain import InfoDomain
from jaxtnf.info_equation import InfoEquation

class BoundaryCondition:
    
    def __init__(self, info_domain: InfoDomain, info_equ: InfoEquation, boundary_types: Dict, dirichlet_functions: Dict )->None:
        
        self.info_equ = info_equ
        self.dirichlet_functions        = dirichlet_functions
        self.neumann_functions          = None
        self.dim                        = info_domain.dim
        
        self.types                      = boundary_types
        self.boundaries = ["left", "right", "front", "back", "bottom", "top"]
        
        self.axis_to_boundaries = {
            0: ["left", "right"],    # Axis 0 boundaries
            1: ["front", "back"],    # Axis 1 boundaries
            2: ["bottom", "top"]     # Axis 2 boundaries (if 3D)
        }
        
        self.periodic_masks = {
            boundary: jnp.array([
                self.types[var].get(boundary, "inactive") == "periodic"
                for var in self.info_equ.variables
                ])
            for boundary in self.boundaries
            }
        
        #print(self.periodic_masks)
        
        # mask for dirichlet boundary condition (shape: (num_variables,))
        self.dirichlet_masks = {
            boundary: jnp.array([
                self.types[var].get(boundary, "inactive") == "dirichlet"
                for var in self.info_equ.variables
                ])
            for boundary in self.boundaries
            }
        
        # mask for nonreflection boundary condition
        self.nonreflection_masks = {
            boundary: jnp.array([
                self.types[var].get(boundary, "inactive") == "nonreflection"
                for var in self.info_equ.variables
                ])
            for boundary in self.boundaries
            }
        
        # mask for neumann boundary condition
        self.neumann_masks = {
            boundary: jnp.array([
                self.types[var].get(boundary, "inactive") == "neumann"
                for var in self.info_equ.variables
                ])
            for boundary in self.boundaries
            }
        
        # Apply Dirichlet boundary conditions  # to be continue
        def get_dirichlet_value(func, coordinate, t):
            if isinstance(func, str):
                evaluated_func = eval(func)
                return evaluated_func(coordinate, t)                  
            elif isinstance(func, float):
                return jnp.broadcast_to(func, coordinate.shape)
            
        self.get_dirichlet_value = get_dirichlet_value
        
    def compute_boudary_coordinates(self, mesh) -> None:
        
        self.mesh = mesh
        self.boundary_coordinates = {}
        self.boundary_coordinates["left"]   = self.mesh.y_nodes_flatten
        self.boundary_coordinates["right"]  = self.mesh.y_nodes_flatten
        self.boundary_coordinates["front"]  = self.mesh.x_nodes_flatten
        self.boundary_coordinates["back"]   = self.mesh.x_nodes_flatten 
        
    @partial(jax.jit, static_argnums=(0, 4))      
    def ExternalState1D(self,
                        W_L         : jax.Array,
                        W_R         : jax.Array,
                        current_t   : float,
                        axis        : int
                        ) -> Tuple[jax.Array, jax.Array]:
        
        # Initialize external states
        W_ext_L         = jnp.ones_like(W_L)
        W_ext_R         = jnp.ones_like(W_R)
        
        # axis
        boundary = self.axis_to_boundaries[axis]
        
        # masks 
        left_periodic_mask          = self.periodic_masks[boundary[0]] 
        right_periodic_mask         = self.periodic_masks[boundary[1]]
        left_nonreflection_mask     = self.nonreflection_masks[boundary[0]] 
        right_nonreflection_mask    = self.nonreflection_masks[boundary[1]]
        left_dirichlet_mask         = self.dirichlet_masks[boundary[0]] 
        right_dirichlet_mask        = self.dirichlet_masks[boundary[1]]
        
        # Apply periodic boundary conditions
        W_ext_L = W_ext_L.at[left_periodic_mask].set(W_L[left_periodic_mask])
        W_ext_R = W_ext_R.at[right_periodic_mask].set(W_R[right_periodic_mask])

        # Apply non-reflection boundary conditions
        W_ext_L = W_ext_L.at[left_nonreflection_mask].set(W_R[left_nonreflection_mask])
        W_ext_R = W_ext_R.at[right_nonreflection_mask].set(W_L[right_nonreflection_mask])
        
        # #Apply dirichlet boundary conditions (to be continued)
        # # shape of (num_variables, e*n)
        # dirichlet_left_values = jnp.where(
        #     left_dirichlet_mask[:, None],  # Reshape mask from (v,) to (v, 1) for broadcasting
        #     jnp.array([
        #         self.get_dirichlet_value(
        #             self.dirichlet_functions[variable][boundary[0]], 
        #             self.boundary_coordinates[boundary[0]], 
        #             current_t
        #             )                                                   # Ensure shape (e*n,)
        #         for variable in self.info_equ.variables
        #     ]),  # This creates array of shape (v, e*n)
        #     0.0
        # )
        
        # dirichlet_right_values = jnp.where(
        #     right_dirichlet_mask[:, None],  # Reshape mask from (v,) to (v, 1) for broadcasting
        #     jnp.array([
        #         self.get_dirichlet_value(
        #             self.dirichlet_functions[variable][boundary[1]], 
        #             self.boundary_coordinates[boundary[1]], 
        #             current_t
        #             )                                                   # Ensure shape (e*n,)
        #         for variable in self.info_equ.variables
        #     ]),  # This creates array of shape (v, e*n)
        #     0.0
        # )
        
        # #print(W_ext_L.shape[2])
        
        # W_ext_L = W_ext_L.at[left_dirichlet_mask].set(dirichlet_left_values.reshape(-1, W_ext_L.shape[0], W_ext_L.shape[2]).transpose(1, 0, 2)[:, left_dirichlet_mask, :])
        # W_ext_R = W_ext_R.at[left_dirichlet_mask].set(dirichlet_right_values.reshape(-1, W_ext_R.shape[0], W_ext_R.shape[2]).transpose(1, 0, 2)[:, right_dirichlet_mask, :])
            
        return W_ext_L, W_ext_R
    
    @partial(jax.jit, static_argnums=(0, 4))      
    def ExternalState(self,
                        W_L         : jax.Array,
                        W_R         : jax.Array,
                        current_t   : float,
                        axis        : int
                        ) -> Tuple[jax.Array, jax.Array]:
        
        # Initialize external states
        W_ext_L         = jnp.ones_like(W_L)
        W_ext_R         = jnp.ones_like(W_R)
        
        # axis
        boundary = self.axis_to_boundaries[axis]
        
        # masks 
        left_periodic_mask          = self.periodic_masks[boundary[0]] 
        right_periodic_mask         = self.periodic_masks[boundary[1]]
        left_nonreflection_mask     = self.nonreflection_masks[boundary[0]] 
        right_nonreflection_mask    = self.nonreflection_masks[boundary[1]]
        left_dirichlet_mask         = self.dirichlet_masks[boundary[0]] 
        right_dirichlet_mask        = self.dirichlet_masks[boundary[1]]
        
        #print(left_periodic_mask.shape)
        
        # Apply periodic boundary conditions
        W_ext_L = W_ext_L.at[:, left_periodic_mask].set(W_L[:, left_periodic_mask])
        W_ext_R = W_ext_R.at[:, right_periodic_mask].set(W_R[:, right_periodic_mask])

        # Apply non-reflection boundary conditions
        W_ext_L = W_ext_L.at[:, left_nonreflection_mask].set(W_R[:, left_nonreflection_mask])
        W_ext_R = W_ext_R.at[:, right_nonreflection_mask].set(W_L[:, right_nonreflection_mask])
        
        #Apply dirichlet boundary conditions (to be continued)
        # shape of (num_variables, e*n)
        # dirichlet_left_values = jnp.where(
        #     left_dirichlet_mask[:, None],  # Reshape mask from (v,) to (v, 1) for broadcasting
        #     jnp.array([
        #         self.get_dirichlet_value(
        #             self.dirichlet_functions[variable][boundary[0]], 
        #             self.boundary_coordinates[boundary[0]], 
        #             current_t
        #             )                                                   # Ensure shape (e*n,)
        #         for variable in self.info_equ.variables
        #     ]),  # This creates array of shape (v, e*n)
        #     0.0
        # )
        
        # dirichlet_right_values = jnp.where(
        #     right_dirichlet_mask[:, None],  # Reshape mask from (v,) to (v, 1) for broadcasting
        #     jnp.array([
        #         self.get_dirichlet_value(
        #             self.dirichlet_functions[variable][boundary[1]], 
        #             self.boundary_coordinates[boundary[1]], 
        #             current_t
        #             )                                                   # Ensure shape (e*n,)
        #         for variable in self.info_equ.variables
        #     ]),  # This creates array of shape (v, e*n)
        #     0.0
        # )
        
        #print(W_ext_L.shape[2])
        
        #W_ext_L = W_ext_L.at[:, left_dirichlet_mask, :].set(dirichlet_left_values.reshape(-1, W_ext_L.shape[0], W_ext_L.shape[2]).transpose(1, 0, 2)[:, left_dirichlet_mask, :])
        #W_ext_R = W_ext_R.at[:, left_dirichlet_mask, :].set(dirichlet_right_values.reshape(-1, W_ext_R.shape[0], W_ext_R.shape[2]).transpose(1, 0, 2)[:, right_dirichlet_mask, :])
            
        return W_ext_L, W_ext_R
    
    
            
