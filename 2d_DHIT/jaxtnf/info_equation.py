# -*- coding: utf-8 -*-
"""
Created on Sat Dec 28 23:15:01 2024

@author: joker
"""

from typing import Dict, List
import jax.numpy as jnp

class InfoEquation:
    
    def __init__(self, eq_name: str, dim: int, n_eq: int, var_type: str, forcing: Dict, variables: List)-> None:
        self.eq_name = eq_name
        self.n_eq       = n_eq
        #self.eq_para    = []
        self.var_type   = var_type 
        self.forcing    = forcing 
        self.variables  = variables
        self.variables_cons = ["rho","rhou","rhov","rhoe"]
        
        
        
        