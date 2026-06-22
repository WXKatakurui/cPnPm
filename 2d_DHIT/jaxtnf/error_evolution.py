#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 29 12:22:34 2024

@author: joker
"""
import jax.numpy as jnp
import numpy as np
import jaxtnf.BasisFunctions as BasisFunctions
import matplotlib.pyplot as plt
import matplotlib as mpl

#import data
Data0 = np.loadtxt("Error_ele16_p0_50steps.dat")
Data1 = np.loadtxt("Error_ele16_p1_50steps.dat")
Data2 = np.loadtxt("Error_ele16_p2_50steps.dat")

t = Data0[:,0]
error_L1_p0 = Data0[:,1]
error_L2_p0 = Data0[:,2]
error_Linf_p0 = Data0[:,3]
error_L1_p1 = Data1[:,1]
error_L2_p1 = Data1[:,2]
error_Linf_p1 = Data1[:,3]
error_L1_p2 = Data2[:,1]
error_L2_p2 = Data2[:,2]
error_Linf_p2 = Data2[:,3]

#plot
fontsize = 14
plt.rcParams.update({
    'font.size': fontsize,
    'text.usetex': True,
    # 'font.family': 'cm',
})
mpl.rcParams.update({
    'text.latex.preamble': r'\usepackage{amsmath,amssymb}',
    'figure.max_open_warning': False,
    'xtick.labelsize': fontsize,
    'ytick.labelsize': fontsize,
    'axes.titlesize': fontsize+1,
    'axes.linewidth': 0.5,
    'axes.unicode_minus': False,
})

phi = (1+np.sqrt(5))/2.0
phi_inv = 1.0/phi

fig, ax = plt.subplots(3, 1,figsize=(7, 6))
ax[0].plot(t, error_L1_p0, '#2feb12', linewidth=1.2 , label= r'$\mathbb{P}=0$')
ax[0].plot(t, error_L1_p1, '#009eea', linewidth=1.2 , label= r'$\mathbb{P}=1$')
ax[0].plot(t, error_L1_p2, '#151caa', linewidth=1.2 , label= r'$\mathbb{P}=2$')
ax[1].plot(t, error_L2_p0, '#2feb12', linewidth=1.2)
ax[1].plot(t, error_L2_p1, '#009eea', linewidth=1.2)
ax[1].plot(t, error_L2_p2, '#151caa', linewidth=1.2)
ax[2].plot(t, error_Linf_p0, '#2feb12', linewidth=1.2)
ax[2].plot(t, error_Linf_p1, '#009eea', linewidth=1.2)
ax[2].plot(t, error_Linf_p2, '#151caa', linewidth=1.2)

ax[0].set(xlabel=r'$t$',box_aspect=phi_inv/2.0,yscale='log')
ax[1].set(xlabel=r'$t$',box_aspect=phi_inv/2.0,yscale='log')
ax[2].set(xlabel=r'$t$',box_aspect=phi_inv/2.0,yscale='log')

ax[0].set_title(r'$l_1\: error$')
ax[1].set_title(r'$l_2\: error$')
ax[2].set_title(r'$l_{\infty}\: error$')

handles, labels = ax.flatten()[0].get_legend_handles_labels()
leg = fig.legend(handles, labels, loc='center right', ncol=1)

fig.tight_layout() 
