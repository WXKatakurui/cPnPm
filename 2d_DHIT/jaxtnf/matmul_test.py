# -*- coding: utf-8 -*-
"""
Created on Sun Mar  2 15:42:03 2025

@author: joker
"""

import jax.numpy as jnp

e = 4
v = 1
n = 2
D = jnp.arange(n*n).reshape(n,n)
Q = jnp.arange(e * v * n).reshape(e,v,n)
Q1 = jnp.zeros((e,v,n))
Q2 = jnp.zeros((e,v,n))

for i in range(Q.shape[0]):
    for j in range(Q.shape[1]):
        Q1 = Q1.at[i,j,:].set(jnp.dot(D.T,Q[i,j,:]))
    
Q_flatten = Q.reshape(-1,n)
F_vis_flatten = jnp.matmul(D.T, Q_flatten.T)
Q2 = Q2.at[:,:,:].set(F_vis_flatten.T.reshape(e, v, n))