# -*- coding: utf-8 -*-
"""
Created on Sat Dec 28 16:14:08 2024

@author: joker
"""
from typing import Dict, List
import jax.numpy as jnp

class InfoDomain:
    
    def __init__(self, dim: int, nx: int, ny: int, nz: int, px: int, py: int, pz: int, domain_size: Dict) -> None:

        self.dim                = dim
        self.number_of_elements = []
        self.number_of_faces    = []
        self.element_faces      = []
        self.element_sizes      = []

        # Mesh
        number_of_elements = {"x": nx, "y": ny, "z": nz}
        number_of_faces = {"x": nx + 1, "y": ny + 1, "z": nz + 1}
        for axis in ["x", "y", "z"]:
            self.number_of_elements.append( number_of_elements[axis] )
            self.number_of_faces.append( number_of_faces[axis] )
            
        # Active Axis
        self.active_axis            = []
        self.inactive_axis          = []
        self.active_axis_indices    = []
        self.inactive_axis_indices  = []
        for i, axis in enumerate(["x", "y", "z"]):
            self.active_axis.append( axis )        if self.number_of_elements[i] > 0  else None
            self.inactive_axis.append( axis )      if self.number_of_elements[i] == 0 else None
            self.active_axis_indices.append( i )   if self.number_of_elements[i] > 0  else None
            self.inactive_axis_indices.append( i ) if self.number_of_elements[i] == 0 else None
            
            
        for axis in ["x", "y", "z"]:
            if axis in self.active_axis:
                x_min,x_max = domain_size[axis]
                element_faces = jnp.linspace(x_min , x_max, number_of_faces[axis])
                element_sizes = (x_max - x_min)/number_of_elements[axis]
                self.element_faces.append( element_faces )
                self.element_sizes.append( element_sizes )
            elif axis in self.inactive_axis:
                element_faces = jnp.zeros(1)
                element_sizes = jnp.zeros(1)
            
        # Polynomial order
        self.element_order      = []
        polynomial_of_elements = {"x": px, "y": py, "z": pz}
        for axis in ["x", "y", "z"]:
            self.element_order.append( polynomial_of_elements[axis] )
            
        # Number of degree of freedom (DOF)
        self.number_dof = []
        for axis in range(3):
            number_dof = ((self.element_order[axis]+1)*self.number_of_elements[axis] if self.number_of_elements != 0 else  1)
            self.number_dof.append( number_dof )
        
        self.resolution         = jnp.prod(jnp.array(self.number_dof))