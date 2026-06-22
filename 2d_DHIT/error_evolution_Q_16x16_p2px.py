#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 12 11:07:30 2024

@author: joker
"""
import jax.numpy as jnp
import numpy as np
#from jaxtnf.DGSEM1DClass import NodalDiscontinuousGalerkin
from jaxtnf.read_setup_file import ReadSetupFile
from jaxtnf.dg_solver import DGsolver
import jaxtnf.Postprocessing as Postprocessing

import matplotlib.pyplot as plt
import matplotlib as mpl

#from jaxtnf.GeneralFunctions import matmul_fast

# Load data

#solution_ref = jnp.load("./solutions/Q_p9_t=0-5.npy")
#solution_p8 = jnp.load("./solutions/Q_p8_refined_t=0-5.npy") 
#solution_p2p5 = jnp.load("./solutions/Q_p2p5_refined_t=0-5.npy") 
# solution_p2p6 = jnp.load("./solutions/Q_p2p6_refined_t=0-5.npy") 
# solution_p2p7 = jnp.load("./solutions/Q_p2p7_refined_t=0-5.npy")  

#solution_p2p8 = jnp.load("./solutions/Q_p2p8_refined_t=0-5.npy") 
# solution_p6 = jnp.load("./solutions/Q_p6_refined_t=0-5.npy")  
# solution_p5 = jnp.load("./solutions/Q_p5_refined_t=0-5.npy") 
# solution_p4 = jnp.load("./solutions/Q_p4_refined_t=0-5.npy") 
#solution_p3 = jnp.load("./solutions/Q_p3_refined_t=0-5.npy") 
#solution_p2 = jnp.load("./solutions/Q_p2_refined_t=0-5.npy")  

# load the error
error_p2p5_l2 = jnp.load("./errors/error_p2p5_l2.npy")
error_p2p6_l2 = jnp.load("./errors/error_p2p6_l2.npy")
error_p2p7_l2 = jnp.load("./errors/error_p2p7_l2.npy")

error_p2_l2 = jnp.load("./errors/error_p2_l2.npy")
error_p3_l2 = jnp.load("./errors/error_p3_l2.npy")
error_p4_l2 = jnp.load("./errors/error_p4_l2.npy")
error_p5_l2 = jnp.load("./errors/error_p5_l2.npy")


# Setting
dt = 0.002
# num_time_steps  = solution_ref.shape[0] 
# num_elements_x  = solution_ref.shape[1]
# num_elements_y  = solution_ref.shape[2]
# num_variables   = solution_ref.shape[3]
# num_nodes_x     = solution_ref.shape[4]
# num_nodes_y     = solution_ref.shape[5]

# order_x = num_nodes_x - 1
# order_y = num_nodes_y - 1
#num_dof = num_nodes*num_elements

num_time_steps = error_p3_l2.shape[0]
time = jnp.arange(num_time_steps)*dt 

# Create sem info
Setup = ReadSetupFile("2dDHIT_Q.json", "numerical_setup.json")
Simulator = DGsolver( Setup )
w_x     = Simulator.Mesh.dG_ho_x.w
w_y     = Simulator.Mesh.dG_ho_y.w
J       = Simulator.Mesh.J

domain_size = 2.0 * 2.0

#Q_ref_step2    = Simulator.spatial_solver.prim_to_cons_nodes(solution_ref[1,:,:,:,:,:])
#np.save("E_p8-3_step2.npy", np.array(Q_ref_step2[:,:,3,:,:]))

# variable index
var_index1 = 1  # 1: rhou  ; 2: rhov

# Compute error
print('Computing error...')

# # p2
# error_p2_nodes = jnp.abs(solution_p2[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p2_nodes_square = jnp.square(error_p2_nodes)
# error_p2_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p2_nodes_square, w_x, w_y)
# error_p2_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p2_ele_square, axis=(1,2)))

# # p3
# error_p3_nodes = jnp.abs(solution_p3[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p3_nodes_square = jnp.square(error_p3_nodes)
# error_p3_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p3_nodes_square, w_x, w_y)
# error_p3_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p3_ele_square, axis=(1,2)))

# # p4
# error_p4_nodes = jnp.abs(solution_p4[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p4_nodes_square = jnp.square(error_p4_nodes)
# error_p4_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p4_nodes_square, w_x, w_y)
# error_p4_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p4_ele_square, axis=(1,2)))

# # p5
# error_p5_nodes = jnp.abs(solution_p5[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p5_nodes_square = jnp.square(error_p5_nodes)
# error_p5_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p5_nodes_square, w_x, w_y)
# error_p5_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p5_ele_square, axis=(1,2)))

# # p6
# error_p6_nodes = jnp.abs(solution_p6[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p6_nodes_square = jnp.square(error_p6_nodes)
# error_p6_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p6_nodes_square, w_x, w_y)
# error_p6_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p6_ele_square, axis=(1,2)))

# # p7
# error_p7_nodes = jnp.abs(solution_p7[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p7_nodes_square = jnp.square(error_p7_nodes)
# error_p7_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p7_nodes_square, w_x, w_y)
# error_p7_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p7_ele_square, axis=(1,2)))



# # p8
# error_p8_nodes = jnp.abs(solution_p8[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# #error_p8_l1_ele = J * jnp.einsum('tijvkl,k,l->tvij', error_p8_nodes, w_x, w_y)
# error_p8_nodes_square = jnp.square(error_p8_nodes)
# error_p8_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p8_nodes_square, w_x, w_y)

# #error_p8_l1 = 1.0/domain_size*jnp.sum(error_p8_l1_ele, axis=(1,2))
# error_p8_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p8_ele_square, axis=(1,2)))
# #error_p8_inf = jnp.max(error_p8_nodes, axis=(1, 2, 3, 4))

# #p2p5
# error_p2p5_nodes = jnp.abs(solution_p2p5[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p2p5_nodes_square = jnp.square(error_p2p5_nodes)
# error_p2p5_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p2p5_nodes_square, w_x, w_y)
# error_p2p5_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p2p5_ele_square, axis=(1,2)))

# p2p7
# error_p2p7_nodes = jnp.abs(solution_p2p7[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p2p7_nodes_square = jnp.square(error_p2p7_nodes)
# error_p2p7_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p2p7_nodes_square, w_x, w_y)
# error_p2p7_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p2p7_ele_square, axis=(1,2)))
#error_p2p7_l2 = jnp.load("./solutions/error_p2p7_l2.npy")

# p2p6
# error_p2p6_nodes = jnp.abs(solution_p2p6[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p2p6_nodes_square = jnp.square(error_p2p6_nodes)
# error_p2p6_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p2p6_nodes_square, w_x, w_y)
# error_p2p6_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p2p6_ele_square, axis=(1,2)))

#error_p2p6_l2 = jnp.load("./solutions/error_p2p6_l2.npy")

# # p2p8
# error_p2p8_nodes = jnp.abs(solution_p2p8[:,:,:,:,:,:] - solution_ref[:,:,:,:,:,:])
# error_p2p8_nodes_square = jnp.square(error_p2p8_nodes)
# error_p2p8_ele_square = J * jnp.einsum('tijvkl,k,l->tijv', error_p2p8_nodes_square, w_x, w_y)
# error_p2p8_l2= jnp.sqrt(1.0/domain_size*jnp.sum(error_p2p8_ele_square, axis=(1,2)))

#diff = np.abs(error_p2p7_l2 - error_p2p7_n_l2)

#print(np.max(diff))

    
print('\nPlotting figures...')
#plot
fontsize = 12
plt.rcParams.update({
    'font.size': fontsize,
    'text.usetex': True,
    'font.family': 'Times New Roman',
})
mpl.rcParams.update({
    'text.latex.preamble': r'\usepackage{amsmath,amssymb,bm}',
    'figure.max_open_warning': False,
    'xtick.labelsize': fontsize,
    'ytick.labelsize': fontsize,
    'axes.titlesize': fontsize+1,
    'axes.linewidth': 0.5,
    'axes.unicode_minus': False,
})
# figure
#colors from color space
# Get Viridis colormap
#viridis = mpl.colormaps.get_cmap('viridis', 4)
#'#051937', '#004d7a', '#008793', '#00bf72', '#a8eb12'
colors = ['#051937', '#004d7a', '#008793', '#00bf72', '#a8eb12']

colors_seq_warm = ['#fc9271','#ef3b2c','#a50f15']
colors_seq_cold = ['#6baed6','#2170b5','#08306b']
colors_seq_warm_list = list(colors_seq_warm)
colors_seq_cold_list = list(colors_seq_cold)

fig, ax = plt.subplots(1,1,figsize=(6, 4))
  # [left, bottom, right, top]


#p2
ax.plot(time,error_p2_l2[:,var_index1], linewidth = 0.8, linestyle = 'dotted', c = 'k',
                                marker="v",markersize=4, markevery=250, markerfacecolor='none',
                                label = r'$\mathbb{P}_2$') 


#p3
ax.plot(time,error_p3_l2[:,var_index1], linewidth = 0.8, linestyle = 'dotted', c = 'k',
                                marker="^",markersize=4, markevery=250, markerfacecolor='none',
                                label = r'$\mathbb{P}_3$')


# p4
ax.plot(time,error_p4_l2[:,var_index1], linewidth = 0.8, linestyle = 'dotted', c = 'k',
                                marker="s",markersize=4, markevery=250, markerfacecolor='none',
                                label = r'$\mathbb{P}_4$')


# p5
ax.plot(time,error_p5_l2[:,var_index1], linewidth = 0.8, linestyle = 'dotted', c = 'k',
                                marker="o",markersize=4, markevery=250, markerfacecolor='none',
                                label = r'$\mathbb{P}_5$') 


# p2p5
ax.plot(time,error_p2p5_l2[:,var_index1], linewidth = 0.8, linestyle = 'solid', c = 'k',
                                marker="o",markersize=4, markevery=250, markerfacecolor='none',
                                label = r'$c\mathbb{P}_2\mathbb{P}_5$') 


# p2p6
ax.plot(time,error_p2p6_l2[:,var_index1], linewidth = 0.8, linestyle = 'solid', c = 'k',
                                marker="x",markersize=4, markevery=250, markerfacecolor='none',
                                label = r'$c\mathbb{P}_2\mathbb{P}_6$') 


# p2p7
ax.plot(time,error_p2p7_l2[:,var_index1], linewidth = 0.8, linestyle = 'solid', c = 'k',
                                marker="D",markersize=4, markevery=250, markerfacecolor='none',
                                label = r'$c\mathbb{P}_2\mathbb{P}_7$') 




# # p2p8
# ax[0].plot(time,error_p2p8_l2[:,1],label = r'$\mathbb{P}_2\mathbb{P}_8$', c = '#051937', alpha=0.8) #,marker="o"
# ax[1].plot(time,error_p2p8_l2[:,2],label = r'$\mathbb{P}_2\mathbb{P}_8$', c = '#051937', alpha=0.8)

# # p6
# ax[0].plot(time,error_p6_l2[:,1],label = r'$\mathbb{P}_6$', c = colors_seq_cold_list[0], alpha=0.8) #,marker="o"
# ax[1].plot(time,error_p6_l2[:,2],label = r'$\mathbb{P}_6$', c = colors_seq_cold_list[0], alpha=0.8)







# # p2
# ax[0].plot(time,error_p2_l2[:,1],label = r'$\mathbb{P}_2$', c = '#051937', alpha=0.8) #,marker="o"
# ax[1].plot(time,error_p2_l2[:,2],label = r'$\mathbb{P}_2$', c = '#051937', alpha=0.8)


#text
# Add text at (x=2, y=0.5)
#ax[0].text(-0.4, 10, 'Training', fontsize=12, color='k')
#ax[0].text(0.4, 10, 'Inference', fontsize=12, color='k')

#ax[0].set_xticklabels([]) 
#ax[1].set_xticklabels([]) 
#ax[2].set_xticklabels([])



#ax[0].set(ylabel=r'$\vert \bm{\rho} - \bm{\bar{\rho}}_{ho} \vert_2$',yscale='log', ylim=[1e-7,1e-1]) 
ax.set(yscale='log',xlim=[-0.2,5.0],ylim=[3e-4,3]) #,ylim=[1e-4,0.1] ,xlabel=r'$Time(s)$' ,xlim=[0.99,1.2]
#ax.set(yscale='log',xlim=[-0.2,5.0],ylim=[3e-4,3])#, ylim=[2e-14,0.9])  #,ylim=[1e-4,0.1] ,xlabel=r'$Time(s)$'
#ax[2].set(ylabel=r'$\rho v$',yscale='log')#, ylim=[2e-14,0.9])  #,ylim=[1e-4,0.1] ,xlabel=r'$Time(s)$' ,xlim=[0.99,1.2]

#ax[3].set(ylabel=r'$\vert \bm{E} - \bm{\bar{E}}_{ho} \vert_2$',yscale='log', ylim=[3e-5,10])
#ax.set(box_aspect = 1,yscale='log')

#ax[1].set_yticklabels([])  
#ax[1].set_yticks([])

ax.set(xlabel=r'$t$')
#ax[1].set(xlabel=r'$t$')

ax.set(ylabel=r'$L^2$ error of $\rho v$')
#ax.set(ylabel=r'$L^2$ error of $\rho v$')

# print("erro1:",l2_error_nn1_u[1])
# print("erro2:",l2_error_nn2_u[1])



#Title
#ax[0].set_title(r'$L^2$ error of $\rho u$')
#ax[1].set_title(r'$L^2$ error of $\rho v$')
#ax[2].set_title(r'$Test\:data$')
#ax[0].legend(fontsize=12)
#ax[1].legend(fontsize=12)
#ax[2].legend(fontsize=12)
# handles, labels = ax.flatten()[0].get_legend_handles_labels()
# leg = fig.legend(handles, labels, loc=(0.2, 0.95), ncol=2)
#leg = fig.legend(handles, labels, loc=(0.2, 0.2), bbox_to_anchor=(0.14, 0.90), ncol=7, fontsize=13)

handles, labels = ax.get_legend_handles_labels()
leg = fig.legend(handles, labels, loc=(0.6, 0.2), ncol=2)

#ax.legend(fontsize=14, loc="best")

plt.tight_layout(w_pad=1.0, h_pad=0.5)

fig.tight_layout() 
fig.tight_layout(rect=[0, 0, 1, 0.90])
#plt.grid(True, axis='y')  # Show only horizontal grid lines

plt.show

#diff_step1 = solution_real[1] - solution_ref[1]

#print(np.max(diff_step1))

#np.save("error_p2_l2.npy", np.array(error_p2_l2))
# np.save("error_p4_l2.npy", np.array(error_p4_l2))
# np.save("error_p5_l2.npy", np.array(error_p5_l2))
# np.save("error_p6_l2.npy", np.array(error_p6_l2))

# np.save("error_p3_l2.npy", np.array(error_p3_l2))
# np.save("error_p2p5_l2.npy", np.array(error_p2p5_l2))

#Postprocessing.plot_2d_refined(Simulator, diff_step1)
    
figname = './error_p2px_t0-5_rhov.pdf'
fig.savefig(figname, transparent=True )      
            
    











