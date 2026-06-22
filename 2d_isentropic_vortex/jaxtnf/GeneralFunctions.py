#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 00:06:25 2024

@author: joker
"""
import jax
import jax.numpy as jnp
from functools import partial
import numpy as np

from jax import vmap
from typing import Dict, List
#from DGSEM1DClass import Mesh1D
from jaxtnf.info_equation import InfoEquation
from jaxtnf.boundary_condition import BoundaryCondition

from jaxtnf.MachineLearning import parabolic_mlp,normalize,denormalize,normalize1,denormalize1
import haiku as hk

# Set global float64 precision
jax.config.update("jax_enable_x64", True)

@jax.jit
def matmul_fast(A, B):
    return jnp.matmul(A, B)

@jax.jit
def elementwise_mul(A, B):
    return A * B
    

def AlmostEqual(a,b):
    eps = 1e-8
    if a == 0 or b == 0:
        if np.abs(a-b)<=2*eps:
            AlmostEqual = 'TRUE'
        else:
            AlmostEqual = 'FALSE'
    else:
        if np.abs(a-b) <= eps*np.abs(a) and np.abs(a-b) <= eps*np.abs(b):
            AlmostEqual = 'TRUE'
        else:
            AlmostEqual = 'FALSE'    
    return AlmostEqual    


def RiemannSolver(Q_L:jax.Array, Q_R:jax.Array, normal:float, RiemanSolver_type:str, equ_info : InfoEquation)-> jax.Array:
    def upwind_wave_propagation(Q_L, Q_R):
        wavespeed = equ_info.eq_para[0]  # Scalar wave speed
        return jnp.where(wavespeed > 0.0, wavespeed * Q_L, wavespeed * Q_R)

    def upwind_burgers(Q_L, Q_R):
        wavespeed = jnp.maximum(jnp.abs(Q_L), jnp.abs(Q_R))  # Element-wise maximum
        F_L = 0.5 * jnp.square(Q_L)  # Element-wise square
        F_R = 0.5 * jnp.square(Q_R)  # Element-wise square
        return 0.5 * (F_L + F_R) - 0.5 * wavespeed * (Q_R - Q_L)

    def centered(Q_L, Q_R):
        return 0.5 * (Q_L + Q_R)  # Element-wise average

    # Vectorize the Riemann solver over batch dimensions
    if RiemanSolver_type == 'upwind':
        if equ_info.eq_name == 'wave_propagation':
            F = vmap(upwind_wave_propagation)(Q_L, Q_R)
        else:
            F = vmap(upwind_burgers)(Q_L, Q_R)
    elif RiemanSolver_type == 'center':
        F = vmap(centered)(Q_L, Q_R)
    else:
        raise ValueError(f"Unknown Riemann solver type: {RiemanSolver_type}")

    # Multiply by normal vector (element-wise)
    FF = F * normal
    return FF

#@partial(jax.jit, static_argnums=(0,1,2))
def DGStepByRK3(tn: float, dt: float, mesh, Q:jax.Array, mlp, params) -> jax.Array:
    
    # RK3 coefficients
    rk_a = jnp.array([0.0, -5/9, -153/128]) 
    rk_g = jnp.array([1/3, 15/16, 8/15])
    
    n_stage = 3
    rk_b = jnp.array([0.0, 1/3, 3/4])
    
    G = jnp.zeros(Q.shape)
    
    no_elements     = Q.shape[0]
    no_equs         = Q.shape[1]
    no_nodes        = Q.shape[2]
    
    # correction_NN
    input_nn = normalize1(Q.reshape(-1,no_nodes),params["normalization"]) 
    S_nn_normalized = mlp.apply(params, input_nn)
    S_nn = denormalize1(S_nn_normalized,params["normalization"])
    S_nn = S_nn.reshape(no_elements,no_equs,no_nodes)
    
    for stage in range(n_stage):
        
        t = tn + rk_b[stage] * dt
        
        # Compute time derivatives (Qdot) at all nodes
        Qdot = mesh.GlobalTimeDerivative(Q, t)
        
        # Updates
        G = G.at[:,:,:].set( rk_a[stage] * G + Qdot )
        Q = Q.at[:,:,:].add( rk_g[stage] * dt * G )
        
    # add correction
    Q = Q.at[:,:,:].add( S_nn )
    
    return Q
                 

    
    
    

    
        
        

    
        
    
