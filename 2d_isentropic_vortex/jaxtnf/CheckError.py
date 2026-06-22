# -*- coding: utf-8 -*-
"""
Created on Mon Dec 30 00:10:02 2024

@author: joker
"""

import jax.numpy as jnp
from typing import Dict, List
from jaxtnf.dgsem import Mesh1D
from jaxtnf.numerical_setup import NumericalSetup

class CheckError:
    
    def __init__(self, if_check_error: bool, type_ref_solution: str, numerical_setup:NumericalSetup, mesh: Mesh1D, analytic_solution: List, n_eq: int) -> None:
        
        self.if_check_error     = if_check_error
        self.type_ref_solution  = type_ref_solution
        self.numerical_setup    = numerical_setup
        self.mesh               = mesh
        self.analytic_solution  = analytic_solution
        self.n_eq               = n_eq
        self.error_all = jnp.zeros((self.numerical_setup.n_time_steps + 1,3, self.n_eq))
         
        # initialize the error
        
    def update_error(self, n: int) -> None :
        if self.if_check_error == True:
            error_L1, error_L2, error_Linf = self.computing_error_Analytic( n*self.numerical_setup.dt ) if self.type_ref_solution == "analytic" else None
            self.error_all = self.error_all.at[n,0,:].set(error_L1)
            self.error_all = self.error_all.at[n,1,:].set(error_L2)
            self.error_all = self.error_all.at[n,2,:].set(error_Linf)

    def computing_error_Analytic(self, t):
        numofele = self.mesh.number_of_elements
        
        e           = []
        Q_analytic  = []
        for i in range(numofele):
            e.append(jnp.zeros((self.mesh.elements[i].num_nodes, self.n_eq)))
            Q_analytic.append(jnp.zeros((self.mesh.elements[i].num_nodes, self.n_eq)))
            
        e_ele1 = jnp.zeros((numofele,self.n_eq))
        e_ele2 = jnp.zeros((numofele,self.n_eq))
        
        for i in range(numofele):
            for j in range(self.mesh.elements[i].num_nodes):
                for n in range(self.n_eq):
                    x = self.mesh.elements[i].AffineMap(self.mesh.elements[i].dG.xi[j])
                    Q_analytic[i] = Q_analytic[i].at[j,n].set(eval(self.analytic_solution[n]))
                    e[i] = e[i].at[j,n].set(self.mesh.elements[i].Q[j,n] - Q_analytic[i][j,n])
        
        #error_L1 = jnp.zeros(self.n_eq)
        #error_L2 = jnp.zeros(self.n_eq)
        for i in range(numofele):
            for n in range(self.n_eq):
                e_ele1 = e_ele1.at[i,n].set(jnp.abs(jnp.dot(e[i][:,n], self.mesh.elements[i].dG.weights))*self.mesh.elements[i].dx/2.0)
                e_ele2 = e_ele2.at[i,n].set(jnp.dot(jnp.square(e[i][:,n]), self.mesh.elements[i].dG.weights)*self.mesh.elements[i].dx/2.0)

        error_L1 = jnp.sum(e_ele1,axis=0)
        error_L2 = jnp.sqrt(jnp.sum(e_ele2,axis=0))
        e_max = jnp.array([jnp.max(arr,axis=0) for arr in e])
        error_Linf = jnp.max(e_max)
        return error_L1, error_L2, error_Linf
