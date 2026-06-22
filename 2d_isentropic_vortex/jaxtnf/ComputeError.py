#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 21 12:14:19 2024

@author: joker
"""
import jax.numpy as jnp
import jaxtnf.BasisFunctions as BasisFunctions
import jax

# Set global float64 precision
jax.config.update("jax_enable_x64", True)

def computing_error_HO(Mesh_ref, Mesh):
    eps = 10e-12
    numofele_ref = jnp.size(Mesh_ref.elements)
    numofele = jnp.size(Mesh.elements)
    Q_on_Mesh_ref_nodes = jnp.zeros((Mesh_ref.num_nodes,numofele_ref))
    e = jnp.zeros((Mesh_ref.num_nodes,numofele_ref))
    for i in range(numofele_ref):
        for j in range(numofele):
            if Mesh_ref.elements[i].x_L + eps > Mesh.elements[j].x_L and Mesh_ref.elements[i].x_R - eps < Mesh.elements[j].x_R:
                index = j
        for j in range(Mesh_ref.num_nodes):  ###need to modify
            x_ref = Mesh_ref.elements[i].AffineMap(Mesh_ref.elements[i].dG.xi[j])
            xi = Mesh.elements[index].AffineMapInverse(x_ref)
            Q_on_Mesh_ref_nodes = Q_on_Mesh_ref_nodes.at[j,i].set(BasisFunctions.LagrangeInterpolation(xi, Mesh.elements[index].dG.xi, Mesh.elements[index].Q[:,0], Mesh.elements[index].dG.wb))
            e = e.at[j,i].set(Mesh_ref.elements[i].Q[i,0] - Q_on_Mesh_ref_nodes)
    
    # L1 error
    error_L1 = 0.0
    error_L2 = 0.0
    for i in range(numofele_ref):
        error_L1 = error_L1 + jnp.abs(jnp.dot(e[:,i], Mesh_ref.elements[i].Q[:,0]))
        error_L2 = error_L2 + jnp.dot(jnp.square(e[:,i]), Mesh_ref.elements[i].Q[:,0])
    
    error_Linf = jnp.max(e)
    return error_L1, error_L2, error_Linf

def computing_error_Analytic(Mesh,t):
    sigma = 0.2
    numofele = jnp.size(Mesh.elements)
    e = jnp.zeros((Mesh.num_nodes,numofele))
    e_ele1 = jnp.zeros(numofele)
    e_ele2 = jnp.zeros(numofele)
    Q_analytic = jnp.zeros((Mesh.num_nodes,numofele))
    for i in range(numofele):
        for j in range(Mesh.elements[i].num_nodes):
            x = Mesh.elements[i].AffineMap(Mesh.elements[i].dG.xi[j]) - t
            #Q_analytic = Q_analytic.at[j,i].set(jnp.power(jnp.e, -jnp.log(2)*(jnp.power(x,2)/jnp.power(sigma,2))))
            Q_analytic = Q_analytic.at[j,i].set(jnp.sin(2*jnp.pi*x) + 1.5)
            e = e.at[j,i].set(Mesh.elements[i].Q[j,0] - Q_analytic[j,i])
    
    error_L1 = 0.0
    error_L2 = 0.0
    for i in range(numofele):
        e_ele1 = e_ele1.at[i].set(jnp.abs(jnp.dot(e[:,i], Mesh.elements[i].dG.weights))*Mesh.elements[i].dx/2.0)
        e_ele2 = e_ele2.at[i].set(jnp.dot(jnp.square(e[:,i]), Mesh.elements[i].dG.weights)*Mesh.elements[i].dx/2.0)

    #error_Linf = jnp.max(e)
    error_L1 = jnp.sum(e_ele1)
    error_L2 = jnp.sqrt(jnp.sum(e_ele2))
    error_Linf = jnp.max(jnp.abs(e))
    return error_L1, error_L2, error_Linf

            
    
            
            
            
            
    
