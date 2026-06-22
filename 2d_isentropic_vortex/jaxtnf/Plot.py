# -*- coding: utf-8 -*-
"""
Created on Sun Dec 29 12:57:19 2024

@author: joker
"""

from typing import Dict, List
#from DGSEM1DClass import Mesh1D
import jax.numpy as jnp
from jaxtnf.info_domain import InfoDomain
from jaxtnf.info_equation import InfoEquation

class Plot:
    
    def __init__(self, info_domain: InfoDomain, info_equ: InfoEquation, num_nodes_plot: int, skip_num_steps_plot: int, num_snap_plot: int) -> None:
        self.dim                    = info_domain.dim
        self.num_elements           = info_domain.number_of_elements[0]
        self.element_order          = info_domain.element_order[0]
        self.num_nodes_per_element  = self.element_order + 1
        self.dof                    = info_domain.number_dof[0]
        self.n_eq                   = info_equ.n_eq
        self.num_nodes_plot         = num_nodes_plot
        self.skip_num_steps_plot    = skip_num_steps_plot
        self.num_snap_plot          = num_snap_plot
        
        self.Q_snap = jnp.zeros((self.dof, self.n_eq, self.num_snap_plot))
        self.t_snap = jnp.zeros(self.num_snap_plot + 1)
        
    def SaveSnapshots(self, Mesh, i_snap: int) -> None:
        k = 0
        for j in range(self.num_elements):
            for i in range(self.num_nodes_per_element):
                self.Q_snap = self.Q_snap.at[k,:,i_snap].set(Mesh.elements[j].Q[i,:])
                k = k + 1
        print("========= A snapshot is collected!==========")
