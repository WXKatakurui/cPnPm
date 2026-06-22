#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  4 16:25:33 2024

@author: joker
"""
import jax
import jax.numpy as jnp
from jax import vmap, jit

import numpy as np
from jaxtnf.GeneralFunctions import AlmostEqual
from functools import partial

# Set global float64 precision
jax.config.update("jax_enable_x64", True)

#####################################################
#            Chebyshev-Gauss-Lobatto                #
#####################################################
def ChebyshevGaussLobattoNodesAndWeights(n):
    #calculate the nodes
    x = - jnp.cos(jnp.pi * jnp.arange(n) / (n - 1))
    # Calculate weights
    w = jnp.pi / (n - 1) * jnp.ones(n)
    w = w.at[0].set(w[0] / 2)  # First node weight
    w = w.at[-1].set(w[-1] / 2)  # Last node weight
    return x, w

#####################################################
#                  Chebyshev-Gauss                  #
#####################################################
def ChebyshevGaussNodesAndWeights(n):
    x = jnp.zeros(n)
    w = jnp.zeros(n)
    for j in range(n):
        x = x.at[j].set(jnp.cos((2*j+1)/(2*n)*jnp.pi))
        w = w.at[j].set(jnp.pi/n)
    return x, w   

#####################################################
#                  Legendre-Gauss                   #
#####################################################
def LegendreGaussNodesAndWeights(n:int):
    x = np.zeros(n)
    w = np.zeros(n)
    nit = 10
    epsilon = 1e-15
    tol = 4*epsilon
    if n == 1:
        x = 0.0
        w = 2.0
    elif n == 2:
        x[0] = np.sqrt(1.0/3.0)   #   x.at[0].set(jnp.sqrt(1.0/3.0))
        w[0] = 1.0                #   w = w.at[0].set(1.0) 
        x[1] = - x[0]             #   x = x.at[1].set(-x[0])
        w[1] = w[0]               #   w = w.at[1].set(w[0])
    else:
        NDiv2 = np.floor(n/2.0)
        for j in range(int(NDiv2)):
            xj = - np.cos((2*j+1)*np.pi/(2*n))   #xj = - jnp.cos((2*j+1)*jnp.pi/(2*n))
            for k in range(nit):
                L_n, LPrime_n = LegendrePolyAndDerivative(n, xj)
                delta = -L_n/LPrime_n
                xj = xj + delta
                if np.abs(delta) < tol*np.abs(xj):
                    break
            L_n, LPrime_n = LegendrePolyAndDerivative(n, xj)
            x[j]     = xj                                           # x = x.at[j].set(xj)
            w[j]     = 2.0/((1.0- xj**2)*LPrime_n**2 )              # w = w.at[j].set(2.0/( (1.0- xj**2)*LPrime_n**2 ))
            x[n-1-j] = -xj                                          # x = x.at[n-1-j].set(-xj)
            w[n-1-j] = w[j]                                         # w = w.at[n-1-j].set(w[j])
    if (n-1)%2 == 0 and n > 2:
        L_n, LPrime_n = LegendrePolyAndDerivative(n, 0.0)
        x[int((n-1)/2)] = 0.0                                       # x = x.at[int((n-1)/2)].set(0.0)
        w[int((n-1)/2)] = 2.0/np.power(LPrime_n, 2)                # w = w.at[int((n-1)/2)].set(2.0/jnp.power(LPrime_n, 2))
    return x,w
                
def LegendrePolyAndDerivative(n:int ,x: float):
    """
    This function can NOT be differentiable!

    """
    if n == 0:
        L_N = 1.0
        LPrime_N = 0.0
    elif n == 1:
        L_N = x
        LPrime_N = 1.0
    else:
        L_NM2 = 1.0
        LPrime_NM2 = 0.0
        L_NM1 = x
        LPrime_NM1 = 1.0
        for k in range(2,n+1):
            L_N        = ((2*k-1)*x*L_NM1 - (k-1)*L_NM2)/k
            LPrime_N   = LPrime_NM2 + (2*k-1)*L_NM1
            L_NM2      = L_NM1
            L_NM1      = L_N
            LPrime_NM2 = LPrime_NM1
            LPrime_NM1 = LPrime_N
    return L_N, LPrime_N
               
def LegendreGaussNodes2PolynomialCoefficient(Q:jax.Array, x:jax.Array, w:jax.Array, n:int, k:int):
    """
    Compute the k-order Legrendre Polynomial coeffcient q_k from all the Q on Gauss points and their weights w
    This function is designed to be differentiable with respective to Q.

    """
    # Compute the Legendre polynomial L_k(x) and its derivative at the Gauss points
    L_k = jnp.zeros(n)
    LPrime_k = jnp.zeros(n)
    
    x_np = np.array(x)
    for i in range(n):
        L_k[i], LPrime_k[i] = LegendrePolyAndDerivative(k, x_np[i])
        
    # Compute the normalization of L_k
    L_k_norm = 2.0 / (2.0 * k + 1)

    # Compute the coefficient q_k = (Q, L_k)_N
    q_k = 0.0
    for i in range(n):
        q_k += Q[i] * L_k[i] * w[i]

    q_k /= L_k_norm

    return q_k


def LegendreGaussNodes2PolynomialCoefficients_v(Q:jax.Array, x:jax.Array, w:jax.Array, n:int, k:int):
    """
    Vectorized LegendreGaussNodes2PolynomialCoefficient with the last argument k
    """
    orders = jnp.arange(k + 1)  # 0, 1, 2, ..., k
    
    vectorized_LegendreGaussNodes2PolynomialCoefficient = vmap(LegendreGaussNodes2PolynomialCoefficient,  in_axes=(4,))
    
    q_ks = vectorized_LegendreGaussNodes2PolynomialCoefficient(Q, x, w, n, orders)
    
    return q_ks

# Compute the Barycentric weights
def BarycentricWeights(x):
    n = jnp.size(x)  # Number of nodes
    w = jnp.ones(n)  # Initialize weights to 1       
    for j in range(1,n):
        for k in range(j):
            if j != k:
                w = w.at[k].set(w[k]*(x[k] - x[j]))
                w = w.at[j].set(w[j]*(x[j] - x[k]))
    for j in range(n):
        w = w.at[j].set(1.0/w[j])          
    return w 

#//////////////////////////////////////////////////////////////////////////////

def PolynoimialDeritiveMatrix(x):
    #the (transpose) of the derivative matrix
    n = jnp.size(x)
    w = BarycentricWeights(x)
    D = jnp.zeros((n, n))
    for i in range(n):
        D = D.at[i,i].set(0.0)
        for j in range(n):
            if j != i:
                D = D.at[j,i].set(w[j]/(w[i]*(x[i]-x[j]))) #attention the index order!!!!
                D = D.at[i,i].set(D[i,i] - D[j,i])
    return D

#//////////////////////////////////////////////////////////////////////////////
def PolynoimialDeritiveMatrix_ChebyshevGaussLobatto(x):
    n = jnp.size(x)
    nn = n - 1
    c = jnp.ones(n)
    c = c.at[0].set(2.0)
    c = c.at[-1].set(2.0)
    D = jnp.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if j!= i:
                D = D.at[i,j].set(-0.5*c[i]/c[j]*jnp.power(-1, i+j)/(jnp.sin((i+j)*jnp.pi/2/(n-1))*jnp.sin((i-j)*jnp.pi/2/(n-1))))
            elif j == i:
                if i != 0 and i != n-1:
                    #D = D.at[i,i].set(-0.5*x[i]/jnp.power(jnp.sin(i*jnp.pi/(n-1)), 2))
                    D = D.at[i,i].set(-0.5*x[i]/(1-jnp.power(x[i],2)))
                elif i == 0:
                    D = D.at[0,0].set((2*(n-1)**2+1)/6)
                    D = D.at[nn,nn].set(-(2*(n-1)**2+1)/6)
    return D
                
    

def LagrangeInterpolatingPolynomials(x,x_nodes,w):
    n = jnp.size(x_nodes)
    xMatchesNode = 'FALSE'
    l = jnp.zeros(n)
    for j in range(n):
        if AlmostEqual(x, x_nodes[j]) == 'TRUE':
            l = l.at[j].set(1.0)
            xMatchesNode = 'TRUE'
    if xMatchesNode == 'TRUE': return l
    s = 0
    for j in range(n):
        t = w[j]/(x - x_nodes[j])
        l = l.at[j].set(t)
        s = s + t
    for j in range(n):
        l = l.at[j].set(l[j]/s)
    return l

def InterpolateToBoundary(Phi,l_L,l_R,direction):
    if direction == 'LEFT':
        coefficients = l_L
    elif direction == 'RIGHT':
        coefficients = l_R
    else:
        raise ValueError("Direction must be 'LEFT' or 'RIGHT'.")
    return Phi.T @ coefficients

def LagrangeInterpolation(x,x_nodes, Q_nodes, w):
    numerator = 0
    denominator = 0
    n = jnp.size(x_nodes)
    for j in range(n):
        if AlmostEqual(x, x_nodes[j]) =='TRUE':return Q_nodes[j]
        else:
            t = w[j]/(x - x_nodes[j])
            numerator = numerator + t*Q_nodes[j]
            denominator = denominator + t
    return numerator/denominator            
    
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
