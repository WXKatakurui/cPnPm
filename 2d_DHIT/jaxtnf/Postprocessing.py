#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 12 11:07:30 2024

@author: upm
"""
import jax.numpy as jnp
import jax
from jax import vmap
import numpy as np
from numpy.fft import fftfreq
#import jaxtnf.BasisFunctions as BasisFunctions
import matplotlib.pyplot as plt
import matplotlib as mpl
#from jaxtnf.dg_solver import DGsolver
from jaxtnf.info_domain import InfoDomain
from jaxtnf.info_equation import InfoEquation
from jaxtnf.Plot import Plot
from jaxtnf.filter import LegendreGaussFilter
from jaxtnf.dgsem import Mesh1D, Mesh2D, NodalDiscontinuousGalerkin
from jaxtnf.basis_functions.filters.filter import Filter
from jaxtnf.basis_functions.filters import DICT_FILTERS
from jaxtnf.spatial_solvers import DICT_SPATIAL_SOLVER
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver
import seaborn
from scipy.integrate import trapezoid

#postprocessing

                
def Plot1D(simulator, solution ) -> None:
    
    mesh = simulator.Mesh
    num_eles = mesh.no_elements
    #num_nodes = mesh.no_nodes
    num_nodes_plot = 50 #plot.num_nodes_plot
    #num_eqs = simulator.info_equ.n_eq
    num_eqs = 1
    variables = simulator.info_equ.variables
  
    xi_inelements = jnp.linspace(-1.0,1.0, num_nodes_plot)
    #Q_plot_all = jnp.zeros((num_eles, num_eqs,num_nodes_plot))
    
    # interpolate low-order solution to more nodes
    xi = simulator.Mesh.dG.xi
    T_x = simulator.Mesh.dG.polynomial_interpolation_matrix(xi_inelements)  #(N_ho x N_lo)
    
    solution_semi = jnp.einsum('xvm,lm->xvl', solution, T_x)
    
    x_nodes            = jnp.repeat(simulator.Mesh.faces_x[:-1],num_nodes_plot).reshape(-1,num_nodes_plot) + (xi_inelements.reshape(1, - 1) + 1.0)/2.0 * simulator.Mesh.dx_ele.reshape(-1, 1)
    x_all_flatten = x_nodes.flatten()
                
    Q_nodes = solution_semi.transpose(0, 2, 1).reshape(-1,num_eqs)  
    #Q_flatten = Q.flatten(-1, )
           
    #plot Q
    print("====== Ploting the 1D solution ======")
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

    fig, ax = plt.subplots(1, num_eqs,figsize=(4, 3))
    #x_inelements = jnp.linspace(-1.0,1.0,plot.num_nodes_plot)
    colors_seq={'#ff2121','#ff004e', '#ff0079', '#eb00a6', '#c100cf', '#915af0', '#577eff', '#0097ff', '#00beff', '#00dded', '#00f49f', '#99ff3b'}
    color_list = list(colors_seq)
    
    for v in range(num_eqs):
        variable = variables[v]
        #for i in range(num_eles):
        #    ax[v].plot(x_all[i,:], Q_plot_all[i,v,:],color = '#F22020')
        
        ax.plot(x_all_flatten, Q_nodes[:,v], color ="#004d7a")
 
        ax.set_xlabel(r'$x$',fontsize=14)
        ax.set_ylabel(r'$u$',fontsize=14) if v == 0 else ax.set_ylabel(rf'${variable}$',fontsize=14)
        ax.set(box_aspect = 1)
        #ax[v].legend()
        
    fig.tight_layout() 
    plt.show

def Plot_error(error_all, num_steps: int, dt, info_equ:InfoEquation ) -> None:
    #data
    steps = jnp.arange(num_steps+1)
    t = steps*dt
    error_L1 = error_all[:,0,:]
    error_L2 = error_all[:,1,:]
    error_Linf = error_all[:,2,:]
    n_variables = info_equ.n_eq
    variables = info_equ.variables
    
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
    
    for i,variable in enumerate(variables):
        fig, ax = plt.subplots(3, 1,figsize=(6, 6))
        ax[0].plot(t, error_L1[:,i], '#F22020', linewidth=1.2)
        ax[1].plot(t, error_L2[:,i], '#F22020', linewidth=1.2)
        ax[2].plot(t, error_Linf[:,i], '#F22020', linewidth=1.2)
    
        ax[0].set(xlabel=r'$t$',box_aspect=phi_inv/2.0,yscale='log')
        ax[1].set(xlabel=r'$t$',box_aspect=phi_inv/2.0,yscale='log')
        ax[2].set(xlabel=r'$t$',box_aspect=phi_inv/2.0,yscale='log')
        
        ax[0].set(ylabel=rf'$\vert {variable} - \hat{{{variable}}} \vert_1$',box_aspect=phi_inv/2.0,yscale='log')
        ax[1].set(ylabel=rf'$\vert {variable} - \hat{{{variable}}} \vert_2$',box_aspect=phi_inv/2.0,yscale='log')
        ax[2].set(ylabel=rf'$\vert {variable} - \hat{{{variable}}} \vert_\infty$',box_aspect=phi_inv/2.0,yscale='log')
    
        #ax[0].set_title(r'$l_1\: error$')
        #ax[1].set_title(r'$l_2\: error$')
        #ax[2].set_title(r'$l_{\infty}\: error$')
    
        fig.tight_layout() 
    
def Save_error(error_all,num_elements,element_order,num_steps, dt):
    steps = np.arange(num_steps+1)
    t = steps*dt
    filename = f"Error_ele{num_elements}_p{element_order}_{num_steps}steps.dat"
    
    
    data = np.zeros((num_steps+2,4))
    data[:-1,0] = t
    data[:-1,1:4] = error_all
    data[-1,0] = 0.0
    data[-1,1] = np.mean(error_all[1:,0])
    data[-1,2] = np.mean(error_all[1:,1])
    data[-1,3] = np.mean(error_all[1:,2])
    
    np.savetxt(filename, data )
    
    print("Data saved to .dat")

def compute_error_1d(simulator, solution) -> None:  #, solution_exact 
    
    # high-order nodes
    poly_order_ho = 10
    info_domain_ho = simulator.info_domain
    info_domain_ho.element_order[0] = poly_order_ho
    
    mesh_ho =  Mesh1D(info_domain_ho, simulator.setup.point_type)
    J = mesh_ho.J
    #dG_ho = NodalDiscontinuousGalerkin(mesh_ho.poly_order, mesh.point_type)
    
    info_domain_ho.element_order[0] = 3
    mesh_p =  Mesh1D(info_domain_ho, simulator.setup.point_type)
    
    x_nodes_ho_flatten = mesh_ho.x_nodes_flatten
    xi_ho = mesh_ho.dG.xi
    num_nodes_ho = mesh_ho.no_nodes

    w_x_ho = mesh_ho.dG.w
    
    #mesh = simulator.Mesh
    mesh = mesh_p
    num_eles = mesh.no_elements
    
    w_x = mesh.dG.w

    #num_eqs = simulator.info_equ.n_eq
    num_eqs = 1
    #variables = simulator.info_equ.variables
  
    #xi_ho = jnp.linspace(-1.0,1.0, num_nodes_plot)
    #Q_plot_all = jnp.zeros((num_eles, num_eqs,num_nodes_plot))
    
    # interpolate low-order solution to more nodes
    #xi = simulator.Mesh.dG.xi
    T_x = mesh.dG.polynomial_interpolation_matrix(xi_ho)  #(N_ho x N_lo)
    
    #solution = np.array([2.136619772,2.136619772,0.8633802276,0.8633802276]).reshape(4,1,1)
    
    solution_ho_inteporlate = jnp.einsum('xvm,lm->xvl', solution, T_x)
    
    #func_analy = lambda x: jnp.sin(x*2.0*jnp.pi) + 1.5
    func_analy = lambda x: 0.1*jnp.sin(x*jnp.pi) + 2
    #func_analy = lambda x: jnp.exp(-jnp.log(2) * (x**2 / 0.2**2)) + 1.0
    
    sol_ref_flatten = func_analy(x_nodes_ho_flatten)
    
    sol_ref = sol_ref_flatten.reshape(num_eles, num_eqs, num_nodes_ho)
    

    error_nodes_ho = jnp.abs(solution_ho_inteporlate[:,0,:] - sol_ref[:,0,:])
    
    domain_size = 2.0
    
    error_nodes_square_ho = jnp.square(error_nodes_ho)
    error_l1_ele_ho = J * jnp.einsum('ij,j->i', error_nodes_ho, w_x_ho)
    error_ele_square_ho = J * jnp.einsum('ij,j->i', error_nodes_square_ho, w_x_ho)
    error_l1_ho = 1.0/domain_size*jnp.sum(error_l1_ele_ho)
    error_l2_ho = jnp.sqrt(1.0/domain_size*jnp.sum(error_ele_square_ho))
    error_inf_ho = jnp.max(error_nodes_ho, axis=(0, 1))
    
    # projected exact solution
    
    # error_nodes = jnp.abs(solution[:,0,:] - solution_exact[:,0,:])
    
    # error_nodes_square = jnp.square(error_nodes)
    # error_l1_ele = J * jnp.einsum('ij,j->i', error_nodes, w_x)
    # error_ele_square = J * jnp.einsum('ij,j->i', error_nodes_square, w_x)
    # error_l1 = 1.0/domain_size*jnp.sum(error_l1_ele)
    # error_l2 = jnp.sqrt(1.0/domain_size*jnp.sum(error_ele_square))
    # error_inf = jnp.max(error_nodes, axis=(0, 1))
    
    # print('l1_error:', error_l1)
    # print('l2_error:', error_l2)  
    # print('inf_error:', error_inf)     
    print('')
    print('l1_error_ho:', error_l1_ho)
    print('l2_error_ho:', error_l2_ho)  
    print('inf_error_ho:', error_inf_ho)       

def plot_x_t(simulator, time_array, solution_array, plot:Plot, order:int):
    
    mesh = simulator.Mesh
    
    number_of_elements = solution_array.shape[1]
    
    if order == mesh.poly_order:
        print(f"\n Plotting uses original polynomial order: P = {mesh.poly_order}")
        mesh_plot = mesh
        plot_order = mesh_plot.poly_order
        
        solution_array_plot = solution_array
        plot_dof = plot.dof
        
    elif order < mesh.poly_order:
        plot_order = order
        print(f"\n Plotting uses filterd polynomial order: P = {plot_order}")
        plot_dof = number_of_elements*(order+1)
        
        #construct the filtered mesh
        info_domain_filtered = simulator.info_domain
        info_domain_filtered.element_order[0] = plot_order
        mesh_filtered = Mesh1D(info_domain_filtered)
        
        mesh_plot = mesh_filtered
        
        # construct the filter
        filter_class = LegendreGaussFilter(mesh, mesh_filtered)
        
        solution_array_filtered = jnp.zeros((solution_array.shape[0], solution_array.shape[1], solution_array.shape[2],plot_order+1))
        
        print("\n Filtering...")
        for t in range(solution_array.shape[0]):
            
            sol_flatten = solution_array[t,:,:,:].reshape(-1, mesh.no_nodes)
            sol_flatten = jnp.matmul(sol_flatten, filter_class.Filter_Matrix.T)
            solution_array_filtered = solution_array_filtered.at[t,:,:,:].set(sol_flatten.reshape(mesh_plot.no_elements, simulator.info_equ.n_eq, mesh_plot.no_nodes))

            # for ele in range(solution_array.shape[1]):
            #     for var in range(solution_array.shape[3]):
            #         solution_array_filtered = solution_array_filtered.at[t,ele,:,var].set(filter_class.Filter(solution_array[t,ele,:,var], plot_order+1))
        
        solution_array_plot = solution_array_filtered
    
    
    savefiltered_solution = 'false'
    if savefiltered_solution == 'true':
        np.save("solution_p2_nn1.npy", np.array(solution_array_plot))  #, dtype=np.float64
        
    if_plot = 'true'
    #if_plot = 'false'
    if if_plot == 'true':
        # k = 0
        # x_nodes_all = jnp.zeros(plot_dof)
        # for i in range(number_of_elements):
        #     for j in range(plot_order):
        #         x_nodes_all = x_nodes_all.at[k].set(mesh_plot.elements[i].AffineMap(mesh_plot.elements[i].dG.xi[j]))
        #         k = k + 1
                    
        n_t = time_array.shape[0]
        solution_array_plot1 = solution_array_plot[:,:,0,:]  #The 1st variable
            
        print("====================================")
        print("!      Ploting the x-t figure      !")
        print("====================================")
    
        #z = solution_flatten[:,:]
        
        #min_value = jnp.min(z)
        #max_value = jnp.max(z)
        #shared_levels = np.linspace(min_value, max_value, 100)  # Shared levels for all contours
        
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
        fig, ax = plt.subplots(figsize=(4, 3))
        
        #contours = []
        x_inelements = jnp.linspace(-1.0,1.0,plot.num_nodes_plot)
        Q_plot_all = jnp.zeros((time_array.shape[0],number_of_elements, plot.num_nodes_plot))
        
        min_Q = np.zeros(number_of_elements)
        max_Q = np.zeros(number_of_elements)
        
        print("\n Finding the max and min...")
        #for i in range(number_of_elements):
        #    x = jnp.zeros(plot.num_nodes_plot)  
        #    for j in range(plot.num_nodes_plot):
        #        x = x.at[:].set(mesh_plot.elements[i].AffineMap(x_inelements[:]))
        #        for t in range(n_t):
        #            Q_inelements = Q_inelements.at[t,j].set(BasisFunctions.LagrangeInterpolation(x_inelements[j], mesh_plot.elements[i].dG.xi, z[t,i*mesh_plot.elements[i].num_nodes:(i+1)*mesh_plot.elements[i].num_nodes], mesh_plot.elements[i].dG.wb))
        #        
        #        min_Q[i] = np.min(Q_inelements)
        #        max_Q[i] = np.max(Q_inelements)
                
        #  Shared levels for all contours
        #min_value = np.min(min_Q)
        #max_value = np.max(max_Q)
        #maxmax_value = max(np.abs(max_value),np.abs(min_value))
        #minmin_value = -maxmax_value
        min_value = 0.5
        max_value = 1.500001
        
        #print(minmin_value,maxmax_value)
        shared_levels = np.linspace(min_value, max_value, 50)
        
        # Define the tick positions for the colorbar 
        ticks = np.arange(min_value, max_value, 0.2)
        
        x_all = jnp.repeat(mesh_plot.x_faces[:-1],plot.num_nodes_plot).reshape(-1,plot.num_nodes_plot) + (x_inelements.reshape(1, - 1) + 1.0)/2.0 * mesh_plot.dx_ele.reshape(-1, 1) 
        x_all_flatten = x_all.flatten()
        
        print("Ploting the contours...")
        for i in range(number_of_elements):
            for j in range(plot.num_nodes_plot): 
                for t in range(n_t):
                    Q_plot_all = Q_plot_all.at[t,i,j].set(BasisFunctions.LagrangeInterpolation(x_inelements[j], mesh_plot.dG.xi, solution_array_plot1[t,i,:] , mesh_plot.dG.wb)) 
            
            #Z = z[:,i*mesh.elements[i].num_nodes: (i+1)*mesh.elements[i].num_nodes]
        Q_plot_all_flatten = Q_plot_all.reshape(n_t,number_of_elements*plot.num_nodes_plot)
            
        X,Y = np.meshgrid(x_all_flatten, time_array)
            
        contour = ax.contourf(X, Y, Q_plot_all_flatten, levels=shared_levels, cmap="RdBu_r")
    
        # Add a single colorbar for all contours
        cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
        cbar.set_label(r'$u$', fontsize=14)  # Add label for colorbar
        cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
        
        ax.set(xlabel = r'$x$', ylabel = r'$t$',box_aspect = 1)  #box_aspect=1
        
        fig.tight_layout() 
        plt.show
        
        figname = './figs/x-t.pdf'
        fig.savefig(figname, transparent=True, bbox_inches='tight')       
    
def plot_x_t_error(simulator, time_array, solution_array, plot:Plot, order:int):
    
    mesh = simulator.Mesh
    
    number_of_elements = solution_array.shape[1]
    
    if order == mesh.element_order:
        print(f"\n Plotting uses original polynomial order: P = {mesh.element_order}")
        mesh_plot = mesh
        plot_order = mesh_plot.element_order
        
        
        solution_array_plot = solution_array
        plot_dof = plot.dof
        
    elif order < mesh.element_order:
        plot_order = order
        print(f"\n Plotting uses filterd polynomial order: P = {plot_order}")
        plot_dof = number_of_elements*(order+1)
        
        #construct the filtered mesh
        info_domain_filtered = simulator.info_domain
        info_domain_filtered.element_order[0] = plot_order
        mesh_filtered = Mesh1D(info_domain_filtered, simulator.info_equ, simulator.boundary_condition, simulator.numerical_setup)
        
        mesh_plot = mesh_filtered
        
        # construct the filter
        filter_class = LegendreGaussFilter(mesh.element_order+1, plot_order+1, mesh, mesh_filtered)
        
        solution_array_filtered = jnp.zeros((solution_array.shape[0], solution_array.shape[1], plot_order+1, solution_array.shape[3]))
        
        print("\n Filtering...")
        for t in range(solution_array.shape[0]):
            for ele in range(solution_array.shape[1]):
                for var in range(solution_array.shape[3]):
                    solution_array_filtered = solution_array_filtered.at[t,ele,:,var].set(filter_class.Filter(solution_array[t,ele,:,var], plot_order+1))
        
        solution_array_plot = solution_array_filtered
        
    solution_ref = np.load("solution_ref.npy")
    
    #print(solution_array_plot[9])  
    #print("=========================")
    #print(solution_ref[9])
    
    
    error_array = solution_array_plot - solution_ref     
    
    

    k = 0
    x_nodes_all = jnp.zeros(plot_dof)
    for i in range(number_of_elements):
        for j in range(plot_order):
            x_nodes_all = x_nodes_all.at[k].set(mesh_plot.elements[i].AffineMap(mesh_plot.elements[i].dG.xi[j]))
            k = k + 1
                
    n_t = time_array.shape[0]
    solution_flatted = error_array.transpose(1, 2, 0, 3).reshape(plot_dof, n_t, 1)
        
        
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")

    z = solution_flatted[:,:,0].T
    
    #min_value = jnp.min(z)
    #max_value = jnp.max(z)
    #shared_levels = np.linspace(min_value, max_value, 100)  # Shared levels for all contours
    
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
    fig, ax = plt.subplots(figsize=(9, 6))
    
    #contours = []
    x_inelements = jnp.linspace(-1.0,1.0,plot.num_nodes_plot)
    Q_inelements = jnp.zeros((time_array.shape[0], plot.num_nodes_plot))
    
    min_Q = np.zeros(number_of_elements)
    max_Q = np.zeros(number_of_elements)
    
    print("\n Finding the max and min...")
    for i in range(number_of_elements):
        x = jnp.zeros(plot.num_nodes_plot)  
        for j in range(plot.num_nodes_plot):
            x = x.at[:].set(mesh_plot.elements[i].AffineMap(x_inelements[:]))
            for t in range(n_t):
                Q_inelements = Q_inelements.at[t,j].set(BasisFunctions.LagrangeInterpolation(x_inelements[j], mesh_plot.elements[i].dG.xi, z[t,i*mesh_plot.elements[i].num_nodes:(i+1)*mesh_plot.elements[i].num_nodes], mesh_plot.elements[i].dG.wb))
            
            min_Q[i] = np.min(Q_inelements)
            max_Q[i] = np.max(Q_inelements)
            
    #  Shared levels for all contours
    min_value = np.min(min_Q)
    max_value = np.max(max_Q)
    maxmax_value = max(np.abs(max_value),np.abs(min_value))
    minmin_value = -maxmax_value
    #min_value = 0.5
    #max_value = 1.5
    
    print(min_value,max_value)
    print("=================")
    print(minmin_value,maxmax_value)
    shared_levels = np.linspace(minmin_value, maxmax_value, 50)
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, 0.2)
    
    print("Ploting the contours...")
    for i in range(number_of_elements):
        
        #x = x_nodes_all[i*mesh.elements[i].num_nodes: (i+1)*mesh.elements[i].num_nodes]
        x = jnp.zeros(plot.num_nodes_plot)
        y = time_array
        
        for j in range(plot.num_nodes_plot):
            x = x.at[:].set(mesh_plot.elements[i].AffineMap(x_inelements[:]))
            for t in range(n_t):
                Q_inelements = Q_inelements.at[t,j].set(BasisFunctions.LagrangeInterpolation(x_inelements[j], mesh_plot.elements[i].dG.xi, z[t,i*mesh_plot.elements[i].num_nodes:(i+1)*mesh_plot.elements[i].num_nodes], mesh_plot.elements[i].dG.wb))
        
        #Z = z[:,i*mesh.elements[i].num_nodes: (i+1)*mesh.elements[i].num_nodes]
        X,Y = np.meshgrid(x, y)
        
        contour = ax.contourf(X, Y, Q_inelements, levels=shared_levels, cmap="RdBu_r")

    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$u$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$t$',box_aspect = 1)  #box_aspect=1
    
    fig.tight_layout() 
    plt.show
    
    figname = './figs/x-t_error.pdf'
    fig.savefig(figname, transparent=True, bbox_inches='tight')      

def compute_error(simulator, solution):
    
    x_nodes_flatten = simulator.Mesh.x_nodes_flatten
    no_nodes = simulator.Mesh.no_nodes
    w = simulator.Mesh.dG.w
    dx = simulator.Mesh.dx_ele[0]
    
    # Define the function
    func_analy = lambda x: 1.5 + jnp.sin(2 * jnp.pi * x)
    
    sol_ref = func_analy(x_nodes_flatten)
    
    sol_ref = sol_ref.reshape(-1,no_nodes)
    
    # rho
    error_nodes = solution[:,0,:] - sol_ref
    
    error_nodes_square = jnp.square(error_nodes)
    error_nodes_integration = dx * jnp.matmul(error_nodes_square, w) / 2
    error_l2 = jnp.sqrt(jnp.sum(error_nodes_integration))
    
    print('l2_error:', error_l2)
    
def plot_2d_refined(simulator, solution):
    
    info_domain_ho = simulator.info_domain
    
    info_domain_ho.element_order[0] = 6
    info_domain_ho.element_order[1] = 6
    mesh_p =  Mesh2D(info_domain_ho, simulator.setup.point_type)
    
    #mesh = simulator.Mesh
    mesh = mesh_p
    
    num_nodes_plot = 10
    
    xi_refined = jnp.linspace(-1.0,1.0, num_nodes_plot)
    
    T_x = mesh.dG_x.polynomial_interpolation_matrix(xi_refined)
    T_y = mesh.dG_y.polynomial_interpolation_matrix(xi_refined)
    
    solution_semi = jnp.einsum('xyvmj,im->xyvij', solution, T_x)
    solution_refined = jnp.einsum('xyvin,jn->xyvij', solution_semi, T_y)
    
    x_nodes_refined = jnp.repeat(mesh.faces_x[:-1],num_nodes_plot).reshape(-1,num_nodes_plot) + (xi_refined.reshape(1, - 1) + 1.0)/2.0 * mesh.dx_ele.reshape(-1, 1)
    y_nodes_refined = jnp.repeat(mesh.faces_y[:-1],num_nodes_plot).reshape(-1,num_nodes_plot) + (xi_refined.reshape(1, - 1) + 1.0)/2.0 * mesh.dy_ele.reshape(-1, 1)
    
    x = x_nodes_refined.flatten()
    y = y_nodes_refined.flatten()
    
    #x = simulator.Mesh.x_nodes_flatten
    #y = simulator.Mesh.y_nodes_flatten
    
    X, Y = np.meshgrid(x, y, indexing='ij')         # 2D grid
    
    # ref
    #func_analy = lambda x, y: 2.0 + 0.1 * jnp.sin( jnp.pi*(x + y - 1.0))
    #sol_ref_flatten = func_analy(X,Y)
    #sol_ref = sol_ref_flatten.reshape(simulator.Mesh.no_elements_x, simulator.Mesh.no_nodes_x, simulator.Mesh.no_elements_y, simulator.Mesh.no_nodes_y)
    #sol_ref = sol_ref.transpose(0, 2, 1, 3)
    #sol_ref_
    

    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    #rho = solution_refined[:,:,0,:,:]
    rhou = solution_refined[:,:,1,:,:]
    #u   = solution_refined[:,:,1,:,:]/rho
    #v   = solution_refined[:,:,2,:,:]/rho
    #p   = solution_refined[:,:,3,:,:] #- 1 * 1 / (1.4 * 0.05**2)
    
    #rho_flatten = rho.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    #u_flatten   = u.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    rhou_flatten   = rhou.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    #v_flatten   = v.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    #p_flatten   = p.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y) 
    
    #rho_error_flatten = rho_flatten - sol_ref_flatten
    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(4, 3))
        
    min_value = np.min(rhou_flatten)
    max_value = np.max(rhou_flatten) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/5)
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    # # Define positions and labels
    # xticks = [-1, 0, 1 - 1e-8]
    # xlabels = [r'$-1$', r'$0$', r'$1$']

    # yticks = [-1, 0, 1 - 1e-8]
    # ylabels = [r'$1$', r'$0$', r'$1$']
    
    shared_levels = np.linspace(min_value, max_value, 50)
    
    #cmap = seaborn.cm.icefire
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_over(cmap(max_value))   # Values > vmax will use the max color
    cmap.set_under(cmap(min_value))  # Values < vmin will use the min color
    
    contour = ax.contourf(X, Y, rhou_flatten, levels=shared_levels, cmap=cmap, extend='both')
    
    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$\rho u$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    plt.show
    
    #plt.savefig("rhou_t=0_p7-1.png", dpi=500, bbox_inches='tight')
      
def plot_2d(simulator, solution):
    
    x = simulator.Mesh.x_nodes_flatten
    y = simulator.Mesh.y_nodes_flatten
    
    X, Y = np.meshgrid(x, y, indexing='ij')         # 2D grid
    
    # ref
    #func_analy = lambda x, y: 2.0 + 0.1 * jnp.sin( jnp.pi*(x + y - 1.0))
    #sol_ref_flatten = func_analy(X,Y)
    #sol_ref = sol_ref_flatten.reshape(simulator.Mesh.no_elements_x, simulator.Mesh.no_nodes_x, simulator.Mesh.no_elements_y, simulator.Mesh.no_nodes_y)
    #sol_ref = sol_ref.transpose(0, 2, 1, 3)
    #sol_ref_
    

    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    rho = solution[:,:,0,:,:]
    u   = solution[:,:,1,:,:]/rho
    v   = solution[:,:,2,:,:]/rho
    p   = solution[:,:,3,:,:] #- 1 * 1 / (1.4 * 0.05**2)
    
    rho_flatten = rho.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    u_flatten   = u.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    v_flatten   = v.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    p_flatten   = p.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y) 
    
    #rho_error_flatten = rho_flatten - sol_ref_flatten
    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(4, 3))
        
    min_value = np.min(u_flatten)
    max_value = np.max(u_flatten) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/5)
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    # # Define positions and labels
    # xticks = [-1, 0, 1 - 1e-8]
    # xlabels = [r'$-1$', r'$0$', r'$1$']

    # yticks = [-1, 0, 1 - 1e-8]
    # ylabels = [r'$1$', r'$0$', r'$1$']
    
    shared_levels = np.linspace(min_value, max_value, 50)
    
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_over(cmap(max_value))   # Values > vmax will use the max color
    cmap.set_under(cmap(min_value))  # Values < vmin will use the min color
    
    contour = ax.contourf(X, Y, u_flatten, levels=shared_levels, cmap=cmap, extend='both')
    
    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$u$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    plt.show   
    
def compute_2d_vorticity(simulator, solution):
       
    vorticity = simulator.spatial_solver.compute_vorticity_ho(solution, 0.0)
    
    return vorticity

def plot_2d_vorticity_refined(simulator, vorticity):
    
    info_domain_ho = simulator.info_domain
    
    info_domain_ho.element_order[0] = 6
    info_domain_ho.element_order[1] = 6
    mesh_p =  Mesh2D(info_domain_ho, simulator.setup.point_type)
    
    #mesh = simulator.Mesh
    mesh = mesh_p
    
    num_nodes_plot = 10
    
    xi_refined = jnp.linspace(-1.0,1.0, num_nodes_plot)
    
    T_x = mesh.dG_x.polynomial_interpolation_matrix(xi_refined)
    T_y = mesh.dG_y.polynomial_interpolation_matrix(xi_refined)
    
    vorticity_semi = jnp.einsum('xymj,im->xyij', vorticity, T_x)
    vorticity_refined = jnp.einsum('xyin,jn->xyij', vorticity_semi, T_y)
    
    x_nodes_refined = jnp.repeat(mesh.faces_x[:-1],num_nodes_plot).reshape(-1,num_nodes_plot) + (xi_refined.reshape(1, - 1) + 1.0)/2.0 * mesh.dx_ele.reshape(-1, 1)
    y_nodes_refined = jnp.repeat(mesh.faces_y[:-1],num_nodes_plot).reshape(-1,num_nodes_plot) + (xi_refined.reshape(1, - 1) + 1.0)/2.0 * mesh.dy_ele.reshape(-1, 1)
    
    x = x_nodes_refined.flatten()
    y = y_nodes_refined.flatten()
    
    #x = simulator.Mesh.x_nodes_flatten
    #y = simulator.Mesh.y_nodes_flatten
    
    X, Y = np.meshgrid(x, y, indexing='ij')         # 2D grid
    
    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    vorticity_flatten   = vorticity_refined.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(4, 3))
        
    min_value = -10 #np.min(vorticity_flatten)
    max_value = 10 #np.max(vorticity_flatten) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/5)
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    # # Define positions and labels
    # xticks = [-1, 0, 1 - 1e-8]
    # xlabels = [r'$-1$', r'$0$', r'$1$']

    # yticks = [-1, 0, 1 - 1e-8]
    # ylabels = [r'$1$', r'$0$', r'$1$']
    
    shared_levels = np.linspace(min_value, max_value, 50)
    
    cmap = seaborn.cm.icefire
    #cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_over(cmap(max_value))   # Values > vmax will use the max color
    cmap.set_under(cmap(min_value))  # Values < vmin will use the min color
    
    contour = ax.contourf(X, Y, vorticity_flatten, levels=shared_levels, cmap=cmap, extend='both')
    
    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$\omega$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    plt.show
    
    #plt.savefig("diff_omega_t=0_p5.png", dpi=500, bbox_inches='tight')
    
def plot_2d_vorticity_refined_clean(simulator, vorticity):
    
    info_domain_ho = simulator.info_domain
    
    info_domain_ho.element_order[0] = 8
    info_domain_ho.element_order[1] = 8
    mesh_p =  Mesh2D(info_domain_ho, simulator.setup.point_type)
    
    #mesh = simulator.Mesh
    mesh = mesh_p
    
    num_nodes_plot = 10
    
    xi_refined = jnp.linspace(-1.0,1.0, num_nodes_plot)
    
    T_x = mesh.dG_x.polynomial_interpolation_matrix(xi_refined)
    T_y = mesh.dG_y.polynomial_interpolation_matrix(xi_refined)
    
    vorticity_semi = jnp.einsum('xymj,im->xyij', vorticity, T_x)
    vorticity_refined = jnp.einsum('xyin,jn->xyij', vorticity_semi, T_y)
    
    x_nodes_refined = jnp.repeat(mesh.faces_x[:-1],num_nodes_plot).reshape(-1,num_nodes_plot) + (xi_refined.reshape(1, - 1) + 1.0)/2.0 * mesh.dx_ele.reshape(-1, 1)
    y_nodes_refined = jnp.repeat(mesh.faces_y[:-1],num_nodes_plot).reshape(-1,num_nodes_plot) + (xi_refined.reshape(1, - 1) + 1.0)/2.0 * mesh.dy_ele.reshape(-1, 1)
    
    x = x_nodes_refined.flatten()
    y = y_nodes_refined.flatten()
    
    #x = simulator.Mesh.x_nodes_flatten
    #y = simulator.Mesh.y_nodes_flatten
    
    X, Y = np.meshgrid(x, y, indexing='ij')         # 2D grid
    
    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    vorticity_flatten   = vorticity_refined.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(3, 3))
        
    min_value = -12 #np.min(vorticity_flatten)
    max_value = 12 #np.max(vorticity_flatten) + 1e-8
    
    shared_levels = np.linspace(min_value, max_value, 100)
    
    cmap = seaborn.cm.icefire
    #cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_over(cmap(max_value))   # Values > vmax will use the max color
    cmap.set_under(cmap(min_value))  # Values < vmin will use the min color
    
    #contour = ax.contourf(X, Y, vorticity_flatten, levels=shared_levels, cmap=cmap, extend='both')
    ax.contourf(X, Y, vorticity_flatten, levels=shared_levels, cmap=cmap, extend='both')
    
    ax.axis('off') 
    
    fig.tight_layout() 
    plt.show
    
    plt.savefig("omega_p3p8_t=2.png", dpi=500, bbox_inches='tight',pad_inches=0)
    
def plot_2d_vorticity(simulator, solution):
    
    x = simulator.Mesh.x_nodes_flatten
    y = simulator.Mesh.y_nodes_flatten
    
    #X, Y = np.meshgrid(x, y, indexing='ij')         # 2D grid
    
    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    vorticity = simulator.spatial_solver.compute_vorticity(solution, 0.0)
    vorticity_flatten = vorticity.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    
    # clear repeated points
    tol = 1e-8
    x_unique_index = np.insert(np.diff(x) > tol, 0, True)
    y_unique_index = np.insert(np.diff(y) > tol, 0, True)
    x_unique = x[x_unique_index]
    y_unique = y[y_unique_index]
    
    # Find where consecutive x values are equal
    vorticity_new = vorticity_flatten.copy()
    
    group_start = 0
    for i in range(1, len(x)):
        if abs(x[i] - x[group_start]) > tol:
            # Compute mean of u[group_start:i] and assign
            vorticity_mean = np.mean(vorticity_flatten[group_start:i,:], axis=0)
            vorticity_new = vorticity_new.at[group_start:i,:].set(vorticity_mean)
            group_start = i
    
    group_start = 0
    for j in range(1, len(y)):
        if abs(y[j] - y[group_start]) > tol:
            # Compute mean of u[group_start:i] and assign
            vorticity_mean = np.mean(vorticity_flatten[:,group_start:j], axis=1)
            vorticity_new = vorticity_new.at[:,group_start:j].set(vorticity_mean[:,None])
            group_start = j
        
    vorticity_clean = vorticity_new[np.ix_(x_unique_index, y_unique_index)]
    
    X, Y = np.meshgrid(x_unique, y_unique, indexing='ij')

    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(4, 3))
        
    min_value = np.min(vorticity_clean)
    max_value = np.max(vorticity_clean) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/5)
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    shared_levels = np.linspace(min_value, max_value, 50)
    
    contour = ax.contourf(X, Y, vorticity_clean, levels=shared_levels, cmap="RdBu_r")
    
    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$\omega$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    
    plt.savefig("omega.png", dpi=500, bbox_inches='tight')
    plt.show
    
def plot_2d_vorticity_filtered(simulator, solution):
    
    # orginal data
    mesh = simulator.Mesh
    
    #vorticity = simulator.spatial_solver.compute_vorticity(solution, 0.0)
    
    # filtered mesh
    poly_order_x_f = 3
    poly_order_y_f = 3
    
    info_domain_f = simulator.info_domain
    info_domain_f.element_order[0] = poly_order_x_f
    info_domain_f.element_order[1] = poly_order_y_f
        
    mesh_f = Mesh2D(info_domain_f, simulator.setup.point_type)
    boundary_condition_f = simulator.boundary_condition
    boundary_condition_f.compute_boudary_coordinates(mesh_f)
    
    spatial_solver_f : SpatialSolver = DICT_SPATIAL_SOLVER[simulator.setup.eq_name](mesh_f, simulator.info_equ, simulator.fluid_properties, boundary_condition_f, simulator.numerical_setup)
    
    # construct filter
    dG_lo_x = NodalDiscontinuousGalerkin(mesh_f.poly_order_x, mesh.point_type )
    dG_lo_y = NodalDiscontinuousGalerkin(mesh_f.poly_order_x, mesh.point_type )
    filter_x : Filter = DICT_FILTERS['Legendre'](dG_lo_x, mesh.dG_x)
    filter_y : Filter = DICT_FILTERS['Legendre'](dG_lo_y, mesh.dG_y)
    
    solution_f_semi     = filter_x.apply_filtering_x(solution)
    solution_f          = filter_y.apply_filtering_y(solution_f_semi)
    
    #u   = solution_f[:,:,1,:,:]
    
    vorticity = spatial_solver_f.compute_vorticity(solution_f, 0.0)
    
    x_f = mesh_f.x_nodes_flatten
    y_f = mesh_f.y_nodes_flatten
    
    no_all_nodes_x = x_f.shape[0]
    no_all_nodes_y = y_f.shape[0]
    
    vorticity_flatten = vorticity.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    #u_flatten = u.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    
    X, Y = np.meshgrid(x_f, y_f, indexing='ij')

    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(4, 3))
        
    min_value = - 10.0      #.0#np.min(vorticity_flatten)
    max_value = 10.0        #0#np.max(vorticity_flatten) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/4)
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    shared_levels = np.linspace(min_value, max_value, 50)
    
    # Create a colormap and set over/under colors
    #cmap = plt.get_cmap('RdBu_r')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_over(cmap(max_value))   # Values > vmax will use the max color
    cmap.set_under(cmap(min_value))  # Values < vmin will use the min color
    
    contour = ax.contourf(X, Y, vorticity_flatten, levels=shared_levels, cmap=cmap, extend='both')
    
    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$\omega$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    
    plt.savefig("omega_p3_t=2_nn16.png", dpi=500, bbox_inches='tight')
    plt.show
    
def plot_2d_streamline(simulator, solution):
    
    # only works for p<=2
    
    # orginal data
    
    x = np.array(simulator.Mesh.x_nodes_flatten)
    y = np.array(simulator.Mesh.y_nodes_flatten)
    

    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    u   = np.array(solution[:,:,1,:,:])
    v   = np.array(solution[:,:,2,:,:])
    
    u_flatten   = u.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    v_flatten   = v.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    
    # clear repeated points
    tol = 1e-8
    x_unique_index = np.insert(np.diff(x) > tol, 0, True)
    y_unique_index = np.insert(np.diff(y) > tol, 0, True)
    x_unique = x[x_unique_index]
    y_unique = y[y_unique_index]
    
    # Find where consecutive x values are equal
    u_new = u_flatten.copy()
    v_new = v_flatten.copy()
    
    group_start = 0
    for i in range(1, len(x)):
        if abs(x[i] - x[group_start]) > tol:
            # Compute mean of u[group_start:i] and assign
            u_mean = np.mean(u_flatten[group_start:i,:], axis=0)
            v_mean = np.mean(v_flatten[group_start:i,:], axis=0)
            u_new[group_start:i,:] = u_mean
            v_new[group_start:i,:] = v_mean
            group_start = i
    
    group_start = 0
    for j in range(1, len(y)):
        if abs(y[j] - y[group_start]) > tol:
            # Compute mean of u[group_start:i] and assign
            u_mean = np.mean(u_flatten[:,group_start:j], axis=1)
            v_mean = np.mean(v_flatten[:,group_start:j], axis=1)
            u_new[:,group_start:j] = u_mean[:,None]
            v_new[:,group_start:j] = v_mean[:,None]
            group_start = j
        
    u_clean = u_new[np.ix_(x_unique_index, y_unique_index)]
    v_clean = v_new[np.ix_(x_unique_index, y_unique_index)]

    #X, Y = np.meshgrid(x_unique, y_unique, indexing='ij')         # row-major (matrix-style) indexing  not valid for streamplot
    X, Y = np.meshgrid(x_unique, y_unique, indexing='xy')

    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
    fontsize = 14
    plt.rcParams.update({
        'font.size': fontsize,
        'text.usetex': True,
        # 'font.family': 'cm',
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
    fig, ax = plt.subplots(figsize=(4, 3))
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    U = u_clean 
    V = v_clean
    
    # Compute speed (amplitude)
    velocity = np.sqrt(U**2 + V**2)
    
    min_value = np.min(velocity)
    max_value = np.max(velocity) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/5)
    
    strm = ax.streamplot(X, Y, U.T, V.T, color=velocity, cmap='viridis', arrowstyle='-', linewidth=1.0, density=2)  #'viridis'
    
    # Hide arrows by setting the arrow PatchCollection invisible
    #strm.arrows.set_visible(False)
    
    cbar = fig.colorbar(strm.lines, ticks=ticks)
    cbar.set_label(r'$\vert \bm{u} \vert$', fontsize=14)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    plt.show
      
def plot_2d_discontinuity(simulator, solution):
    
    # only works for p<=2
    
    # orginal data
    
    x = np.array(simulator.Mesh.x_nodes_flatten)
    y = np.array(simulator.Mesh.y_nodes_flatten)
    

    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    Q = simulator.spatial_solver.prim_to_cons_nodes(solution)
    
    rhou   = np.array(Q[:,:,1,:,:])
    rhov   = np.array(Q[:,:,2,:,:])
    
    # compute jumps
    rhou_jumps_x = np.zeros_like(rhou)
    rhou_jumps_y = np.zeros_like(rhou)
    rhov_jumps_x = np.zeros_like(rhov)
    rhov_jumps_y = np.zeros_like(rhov)
    
    # jumps across boundaries normal to y-direction
    rhou_jumps_y[  :,:-1,  :, -1] = np.abs(rhou[  :,:-1,  :, -1] - rhou[  :, 1:,  :,  0])
    rhou_jumps_y[  :, 1:,  :,  0] = rhou_jumps_y[  :,:-1,  :, -1]
    rhov_jumps_y[  :,:-1,  :, -1] = np.abs(rhov[  :,:-1,  :, -1] - rhov[  :, 1:,  :,  0])
    rhov_jumps_y[  :, 1:,  :,  0] = rhov_jumps_y[  :,:-1,  :, -1]
    # for periodic BC (y-direction)
    rhou_jumps_y[:, -1,:, -1]     = np.abs(rhou[:,-1,:,-1] - rhou[:,0,:,0])
    rhou_jumps_y[:,  0,:,  0]     = rhou_jumps_y[:, -1,:, -1]
    rhov_jumps_y[:, -1,:, -1]     = np.abs(rhov[:,-1,:,-1] - rhov[:,0,:,0])
    rhov_jumps_y[:,  0,:,  0]     = rhov_jumps_y[:, -1,:, -1]
    
    # jumps across boundaries normal to x-direction
    rhou_jumps_x[:-1,  :, -1,  :] = np.abs(rhou[:-1,  :, -1,  :] - rhou[ 1:,  :,  0,  :])
    rhou_jumps_x[ 1:,  :,  0,  :] = rhou_jumps_x[:-1,  :, -1,  :] 
    rhov_jumps_x[:-1,  :, -1,  :] = np.abs(rhov[:-1,  :, -1,  :] - rhov[ 1:,  :,  0,  :])
    rhov_jumps_x[ 1:,  :,  0,  :] = rhov_jumps_x[:-1,  :, -1,  :]
    # for periodic BC (x-direction)
    rhou_jumps_x[-1, :, -1, :]     = np.abs(rhou[-1,:,-1,:] - rhou[ 0, :, 0, :])
    rhou_jumps_x[ 0, :,  0, :]     = rhou_jumps_x[-1, :, -1, :]
    rhov_jumps_x[-1, :, -1, :]     = np.abs(rhov[-1,:,-1,:] - rhov[ 0, :, 0, :])
    rhov_jumps_x[ 0, :,  0, :]     = rhov_jumps_x[-1, :, -1, :]
    
    #rhou_jumps[5, 1, 2, 1] = 1.0
        
    rhou_jumps_x_flatten   = rhou_jumps_x.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    rhov_jumps_x_flatten   = rhov_jumps_x.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    rhou_jumps_y_flatten   = rhou_jumps_y.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    rhov_jumps_y_flatten   = rhov_jumps_y.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    
    jumps = np.stack([rhou_jumps_x_flatten,rhou_jumps_y_flatten,rhov_jumps_x_flatten,rhov_jumps_y_flatten])
    

    #X, Y = np.meshgrid(x_unique, y_unique, indexing='ij')         # row-major (matrix-style) indexing  not valid for streamplot
    X, Y = np.meshgrid(x, y, indexing='ij')

    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
    n_subplots = 4
    
    fontsize = 14
    plt.rcParams.update({
        'font.size': fontsize,
        'text.usetex': True,
        # 'font.family': 'cm',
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
    fig, ax = plt.subplots(2,2, figsize=(9, 7))
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    #dis_log = np.log(np.abs(jumps) + 1e-5)
    
    for i_fig in range(n_subplots):
        
        if i_fig == 0:
            i_ax1 = 0
            i_ax2 = 0
        elif i_fig == 1:
            i_ax1 = 0
            i_ax2 = 1
        elif i_fig == 2:
            i_ax1 = 1
            i_ax2 = 0
        elif i_fig == 3:
            i_ax1 = 1
            i_ax2 = 1
            
        # Compute levels for log scale
        #max_log = np.max(dis_log[i_fig])
        #min_log = np.min(dis_log[i_fig])
        max_value = np.max(jumps[i_fig])
        min_value = 0.0  #np.min(jumps[i_fig])
        #min_log = max_log - 4 
        shared_levels = np.linspace(min_value, max_value, 100)
        # Define the tick positions for the colorbar 
        ticks = np.linspace(min_value, max_value, 5) #np.arange(min_log, max_log, (max_log - 0.00001 - min_log)/5)
        
        cmap = plt.get_cmap("inferno").copy()  #"twilight"
        #cmap.set_over(cmap(1.0))   # Values > vmax will use the max color
        #cmap.set_under(cmap(0.0))  # Values < vmin will use the min color
        
        contour = ax[i_ax1, i_ax2].contourf(X, Y, jumps[i_fig], levels=shared_levels, cmap=cmap)  #, extend='max'
        
        # Add a single colorbar for all contours
        cbar = fig.colorbar(contour, ax=ax[i_ax1, i_ax2], pad=0.02, ticks=ticks)
        #cbar.set_label(rf'${cbar_labels[i_fig]}$', fontsize=14)
        cbar.set_ticks(ticks)  # Set the ticks on the colorbar)

        ax[i_ax1, i_ax2].set_xticks(xticks)
        ax[i_ax1, i_ax2].set_xticklabels(xlabels)
        ax[i_ax1, i_ax2].set_yticks(yticks)
        ax[i_ax1, i_ax2].set_yticklabels(ylabels)
        
        ax[i_ax1, i_ax2].set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
        
        if int(i_fig) == 0:
            ax[0,0].set_title(r'$\vert [ \rho u ]_x \vert_1$', fontsize=12, pad=10)
        elif int(i_fig) == 1:
            ax[0,1].set_title(r'$\vert [ \rho u ]_y \vert_1$', fontsize=12, pad=10)
        elif int(i_fig) == 2:
            ax[1,0].set_title(r'$\vert [ \rho v ]_x \vert_1$', fontsize=12, pad=10)
        elif int(i_fig) == 3:
            ax[1,1].set_title(r'$\vert [ \rho v ]_y \vert_1$', fontsize=12, pad=10)
    
    fig.tight_layout() 
    plt.show
    
    plt.savefig("jump1_p8-3.png", dpi=1000, bbox_inches='tight')

def compute_error_2d(simulator, solution):
    
    # compute the error on high-order nodes
    
    x_nodes_ho_flatten = simulator.Mesh.x_nodes_ho_flatten
    y_nodes_ho_flatten = simulator.Mesh.y_nodes_ho_flatten
    no_nodes_x = simulator.Mesh.no_nodes_x_ho
    no_nodes_y = simulator.Mesh.no_nodes_y_ho
    no_elements_x = simulator.Mesh.no_elements_x
    no_elements_y = simulator.Mesh.no_elements_y
    xi_ho_x = simulator.Mesh.dG_ho_x.xi
    xi_ho_y = simulator.Mesh.dG_ho_y.xi
    w_x = simulator.Mesh.dG_ho_x.w
    w_y = simulator.Mesh.dG_ho_y.w
    
    J = simulator.Mesh.J
    
    X_ho, Y_ho = jnp.meshgrid(x_nodes_ho_flatten, y_nodes_ho_flatten, indexing='ij')
    
    # Define the function
    #func_analy = lambda x, y: -jnp.sin(y) * jnp.cos(x) * jnp.exp(-0.2 * 1)  #- 2.0
    func_analy = lambda x, y: 2.0 + 0.1 * jnp.sin( jnp.pi*(x + y - 1.0))  #- 1.0
    #func_analy = lambda x, y: 2.0 + 0.1 * jnp.sin( jnp.pi*(x - 1.0))
    
    
    sol_ref_flatten = func_analy(X_ho,Y_ho)
    
    sol_ref = sol_ref_flatten.reshape(no_elements_x, no_nodes_x, no_elements_y, no_nodes_y)
    sol_ref = sol_ref.transpose(0, 2, 1, 3)
     
    # interpolate low-order solution to high-order nodes
    #T_x = simulator.Mesh.dG_x.polynomial_interpolation_matrix(xi_ho_x)  #(N_ho x N_lo)
    #T_y = simulator.Mesh.dG_y.polynomial_interpolation_matrix(xi_ho_y)
    
    #solution_semi_ho = jnp.einsum('xyvmn,lm->xyvln', solution, T_x)
    #solution_ho = jnp.einsum('xyvmn,ln->xyvml', solution_semi_ho, T_y)
    
    solution_ho = solution
    
    domain_size = 2.0 * 2.0 #2dcase
    
    error_nodes_ho = jnp.abs(solution_ho[:,:,0,:,:] - sol_ref)
    error_l1_ele_ho = J * jnp.einsum('ijkl,k,l->ij', error_nodes_ho, w_x, w_y)
    error_nodes_square = jnp.square(error_nodes_ho)
    error_ele_square = J * jnp.einsum('ijkl,k,l->ij', error_nodes_square, w_x, w_y)
    
    error_l1_ho = 1.0/domain_size*jnp.sum(error_l1_ele_ho)
    error_l2_ho = jnp.sqrt(1.0/domain_size*jnp.sum(error_ele_square))
    error_inf_ho = jnp.max(error_nodes_ho, axis=(0, 1, 2, 3))
    
    print('')
    print('l1_error_ho:', error_l1_ho)
    print('l2_error_ho:', error_l2_ho)  
    print('inf_error_ho:', error_inf_ho) 
    
#def plot_Ek(simulator, solution):
    
def compute_Ek_2d(simulator, solution):
    
    mesh = simulator.Mesh
    
    no_elements_x = mesh.no_elements_x
    #no_elements_y = simulator.Mesh.no_elements_y
    
    u   = np.array(solution[:,:,1,:,:]/solution[:,:,0,:,:])
    v   = np.array(solution[:,:,2,:,:]/solution[:,:,0,:,:])
    
    #N_uniform = 4097  # = (no_nodes_x_F - 1) * num_eles
    N_uniform = 1025  # = (no_nodes_x_F - 1) * num_eles
    
    no_nodes_x_F = 65 #257
    no_nodes_y_F = 65 #257
    dx = 2*np.pi/N_uniform
    dy = 2*np.pi/N_uniform
    
    # the total number of uniform points to FFT
    N_uniform = no_elements_x * (no_nodes_x_F - 1) + 1
    
    print(f"FFT_info:{N_uniform} points are used to take FFT.")
    
    xi_x_new = jnp.linspace(-1.0, 1.0, num=no_nodes_x_F)
    xi_y_new = jnp.linspace(-1.0, 1.0, num=no_nodes_x_F)
    T_x = mesh.dG_x.polynomial_interpolation_matrix(xi_x_new)
    T_y = mesh.dG_y.polynomial_interpolation_matrix(xi_y_new)
    u_new_F = jnp.einsum('xynm, in -> xyim', u, T_x)
    u_new_F = jnp.einsum('xynm, im -> xyni', u_new_F, T_y)
    v_new_F = jnp.einsum('xynm, in -> xyim', v, T_x)
    v_new_F = jnp.einsum('xynm, im -> xyni', v_new_F, T_y)
    
    x_nodes_F         = jnp.repeat(mesh.faces_x[:-1],no_nodes_x_F).reshape(-1,no_nodes_x_F) + (xi_x_new.reshape(1, - 1) + 1.0)/2.0 * mesh.dx_ele.reshape(-1, 1)
    y_nodes_F         = jnp.repeat(mesh.faces_y[:-1],no_nodes_y_F).reshape(-1,no_nodes_y_F) + (xi_y_new.reshape(1, - 1) + 1.0)/2.0 * mesh.dy_ele.reshape(-1, 1)
    
    x_nodes_F_flatten    = np.array(x_nodes_F.flatten())
    y_nodes_F_flatten    = np.array(y_nodes_F.flatten())
    
    no_all_nodes_x_F = x_nodes_F_flatten.shape[0]
    no_all_nodes_y_F = y_nodes_F_flatten.shape[0]
    
    u_flatten   = u_new_F.transpose(0, 2, 1, 3).reshape(no_all_nodes_x_F, no_all_nodes_y_F)
    v_flatten   = v_new_F.transpose(0, 2, 1, 3).reshape(no_all_nodes_x_F, no_all_nodes_y_F)
    
    # clear repeated points
    tol = 1e-10
    x_unique_index = np.insert(np.diff(x_nodes_F_flatten) > tol, 0, True)
    y_unique_index = np.insert(np.diff(y_nodes_F_flatten) > tol, 0, True)
    #x_unique = x_nodes_F_flatten[x_unique_index]
    #y_unique = y_nodes_F_flatten[y_unique_index]
    
    # Find where consecutive x values are equal
    u_new = u_flatten.copy()
    v_new = v_flatten.copy()
    
    group_start = 0
    for i in range(1, len(x_nodes_F_flatten)):
        if abs(x_nodes_F_flatten[i] - x_nodes_F_flatten[group_start]) > tol:
            # Compute mean of u[group_start:i] and assign
            u_mean = np.mean(u_flatten[group_start:i,:], axis=0)
            v_mean = np.mean(v_flatten[group_start:i,:], axis=0)
            u_new = u_new.at[group_start:i,:].set(u_mean)
            v_new = v_new.at[group_start:i,:].set(v_mean)
            group_start = i
    
    group_start = 0
    for j in range(1, len(y_nodes_F_flatten)):
        if abs(y_nodes_F_flatten[j] - y_nodes_F_flatten[group_start]) > tol:
            # Compute mean of u[group_start:i] and assign
            u_mean = np.mean(u_flatten[:,group_start:j], axis=1)
            v_mean = np.mean(v_flatten[:,group_start:j], axis=1)
            u_new = u_new.at[:,group_start:j].set(u_mean[:,None])
            v_new = v_new.at[:,group_start:j].set(v_mean[:,None])
            group_start = j
        
    u_clean = u_new[np.ix_(x_unique_index, y_unique_index)]
    v_clean = v_new[np.ix_(x_unique_index, y_unique_index)]
    
    u_hat = jnp.fft.fft2(u_clean) / N_uniform**2
    v_hat = jnp.fft.fft2(v_clean) / N_uniform**2
    
    E_hat = 0.5 * (jnp.abs(u_hat) **2 + jnp.abs(v_hat)**2)
    
    # Uniform Fourier grid
    kx = fftfreq(N_uniform, d = dx/(2*np.pi) )
    ky = fftfreq(N_uniform, d = dy/(2*np.pi) )
    Kx, Ky = np.meshgrid(kx, ky, indexing='ij')
    K = np.sqrt(Kx**2 + Ky**2)
    k_max = int(np.max(K))
    k_mag = np.arange(k_max + 1)
    
    E_k = np.zeros(k_max + 1)
    #fNyquist = np.pi/mesh.dx_node_min_global
    fNyquist = np.pi*(mesh.poly_order_x+1)/mesh.dx_ele[0]/2.0
    fNyquist = 100
    
    print("fNyquist:", fNyquist)
    
    K_flat = K.flatten()
    #print(K_flat)
    E_hat_flat = E_hat.flatten()
    
    for i in range(k_max + 1):
        mask = (K_flat >= i) & (K_flat < i + 1)
        E_k[i] = np.sum(E_hat_flat[mask])
        
    print('Computation finished!')
    
    #truncation
    maskf = k_mag < fNyquist
    k_mag = k_mag[maskf]
    E_k = E_k[maskf]
    
    # nonzero = (k_mag > 0) & (k_mag < fNyquist)
    # k_mag_nonzero = k_mag[nonzero]
    # E_k_nonzero = E_k[nonzero]
    
    # # Compute numerator and denominator
    # numerator = trapezoid(E_k_nonzero / k_mag_nonzero, k_mag_nonzero)
    # denominator = trapezoid(E_k_nonzero, k_mag_nonzero)

    # # integral length scale
    # L = numerator / denominator
    # tau_L = L/1.0000183654013663
    
    # print("integral length scale:", L)
    # print("integral time scale:", tau_L)

    E_kk_mag = np.stack((E_k, k_mag), axis=0)
    
    np.save("E_kk_mag_p2_t=2_true.npy", E_kk_mag)

    logK = np.log10(k_mag[1:])
    logE_k = np.log10(E_k[1:]+1e-16)
    
    # logK = np.log10(K_sorted[1:])
    # logE_k = np.log10(E_k_sorted[1:]+1e-16)
    
    # figure 2
    fig2, ax2 = plt.subplots(figsize=(4, 3))

    ax2.plot(logK, logE_k, color = "#5253E7", linewidth = 1.2, alpha=0.8)
    ax2.set(xlabel = r'$\log_{10}(k)$', ylabel = r'$\log_{10}(E)$')   #xscale='log',yscale='log' ,box_aspect = 1

    #plt.ylim(-0,-12)  # Sets the minimum of the y-axis to -2
    plt.xlim(0,1.75)
    plt.ylim(bottom=-8)

    fig2.tight_layout() 

    plt.show

def filter_solutions_1d(simulator, solution_array) -> jax.Array:
    
    # orginal data
    mesh = simulator.Mesh
    
    poly_order_x_f = 1
    
    info_domain_f = simulator.info_domain
    info_domain_f.element_order[0] = poly_order_x_f

    mesh_f = Mesh1D(info_domain_f, simulator.setup.point_type)
    
    # construct filter
    dG_lo_x = NodalDiscontinuousGalerkin(mesh_f.poly_order, mesh.point_type )
    filter_x : Filter = DICT_FILTERS['Legendre'](dG_lo_x, mesh.dG)
    
    solution_filtered_list           = []
    
    for t in range(len(solution_array)):
    
        solution_f    = filter_x.apply_filtering_x(solution_array[t])
        
        solution_filtered_list.append(solution_f)
        
    solution_filtered_array = jnp.stack(solution_filtered_list)
    
    return solution_filtered_array
    
def filter_solutions_2d(simulator, solution_array) -> jax.Array:
    
    # orginal data
    mesh = simulator.Mesh
    
    poly_order_x_f = 5
    poly_order_y_f = 5
    
    info_domain_f = simulator.info_domain
    info_domain_f.element_order[0] = poly_order_x_f
    info_domain_f.element_order[1] = poly_order_y_f
        
    mesh_f = Mesh2D(info_domain_f, simulator.setup.point_type)
    
    # construct filter
    dG_lo_x = NodalDiscontinuousGalerkin(mesh_f.poly_order_x, mesh.point_type )
    dG_lo_y = NodalDiscontinuousGalerkin(mesh_f.poly_order_x, mesh.point_type )
    filter_x : Filter = DICT_FILTERS['Legendre'](dG_lo_x, mesh.dG_x)
    filter_y : Filter = DICT_FILTERS['Legendre'](dG_lo_y, mesh.dG_y)
    
    solution_filtered_list           = []
    
    for t in range(len(solution_array)):
    
        solution_f_semi     = filter_x.apply_filtering_x(solution_array[t])
        solution_f          = filter_y.apply_filtering_y(solution_f_semi)
        
        solution_filtered_list.append(solution_f)
        
    solution_filtered_array = jnp.stack(solution_filtered_list)
    
    return solution_filtered_array

def plot_2d_gauss(simulator, solution):
    
    xi_x = simulator.Mesh.dG_x.xi
    xi_y = simulator.Mesh.dG_y.xi
    
    # Insert at the beginning (position 0)
    xi_x = np.insert(xi_x, 0, -1.0)
    xi_y = np.insert(xi_y, 0, -1.0)

    # Insert at the end (after the last index, i.e., position len(arr))
    xi_x = np.insert(xi_x, len(xi_x), 1.0)
    xi_y = np.insert(xi_y, len(xi_y), 1.0)
    
    x_nodes            = jnp.repeat(simulator.Mesh.faces_x[:-1],simulator.Mesh.no_nodes_x+2).reshape(-1,simulator.Mesh.no_nodes_x+2) + (xi_x.reshape(1, - 1) + 1.0)/2.0 * simulator.Mesh.dx_ele.reshape(-1, 1)
    y_nodes            = jnp.repeat(simulator.Mesh.faces_y[:-1],simulator.Mesh.no_nodes_y+2).reshape(-1,simulator.Mesh.no_nodes_y+2) + (xi_y.reshape(1, - 1) + 1.0)/2.0 * simulator.Mesh.dy_ele.reshape(-1, 1)
    x_nodes_flatten    = x_nodes.flatten()
    y_nodes_flatten    = y_nodes.flatten()
    
    # print(xi_x)
    # print(x_nodes_flatten)
    
    # interpolate low-order solution to high-order nodes
    T_x = simulator.Mesh.dG_x.polynomial_interpolation_matrix(xi_x)  #(N_ho x N_lo)
    T_y = simulator.Mesh.dG_y.polynomial_interpolation_matrix(xi_y)
    
    solution_semi = jnp.einsum('xyvmn,lm->xyvln', solution, T_x)
    solution_gauss = jnp.einsum('xyvmn,ln->xyvml', solution_semi, T_y)
    
    x = x_nodes_flatten
    y = y_nodes_flatten
    
    X, Y = np.meshgrid(x, y, indexing='ij')         # 2D grid
    
    # ref
    #func_analy = lambda x, y: 2.0 + 0.1 * jnp.sin( jnp.pi*(x + y - 1.0))
    #sol_ref_flatten = func_analy(X,Y)
    #sol_ref = sol_ref_flatten.reshape(simulator.Mesh.no_elements_x, simulator.Mesh.no_nodes_x, simulator.Mesh.no_elements_y, simulator.Mesh.no_nodes_y)
    #sol_ref = sol_ref.transpose(0, 2, 1, 3)
    #sol_ref_
    

    no_all_nodes_x = x.shape[0]
    no_all_nodes_y = y.shape[0]
    
    rho = solution_gauss[:,:,0,:,:]
    u   = solution_gauss[:,:,1,:,:]/rho
    v   = solution_gauss[:,:,2,:,:]/rho
    p   = solution_gauss[:,:,3,:,:] #- 1 * 1 / (1.4 * 0.05**2)
    
    rho_flatten = rho.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    u_flatten   = u.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    v_flatten   = v.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    p_flatten   = p.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y) 
    
    #rho_error_flatten = rho_flatten - sol_ref_flatten
    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(4, 3))
        
    min_value = np.min(u_flatten)
    max_value = np.max(u_flatten) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/5)
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    # # Define positions and labels
    # xticks = [-1, 0, 1 - 1e-8]
    # xlabels = [r'$-1$', r'$0$', r'$1$']

    # yticks = [-1, 0, 1 - 1e-8]
    # ylabels = [r'$1$', r'$0$', r'$1$']
    
    shared_levels = np.linspace(min_value, max_value, 50)
    
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_over(cmap(max_value))   # Values > vmax will use the max color
    cmap.set_under(cmap(min_value))  # Values < vmin will use the min color
    
    contour = ax.contourf(X, Y, u_flatten, levels=shared_levels, cmap=cmap, extend='both')
    
    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$u$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    plt.show
    
def plot_2d_vorticity_filtered_gauss(simulator, solution):
    
    # orginal data
    mesh = simulator.Mesh
    
    #vorticity = simulator.spatial_solver.compute_vorticity(solution, 0.0)
    
    # filtered mesh
    poly_order_x_f = 2
    poly_order_y_f = 2
    
    info_domain_f = simulator.info_domain
    info_domain_f.element_order[0] = poly_order_x_f
    info_domain_f.element_order[1] = poly_order_y_f
        
    mesh_f = Mesh2D(info_domain_f, simulator.setup.point_type)
    boundary_condition_f = simulator.boundary_condition
    boundary_condition_f.compute_boudary_coordinates(mesh_f)
    
    spatial_solver_f : SpatialSolver = DICT_SPATIAL_SOLVER[simulator.setup.eq_name](mesh_f, simulator.info_equ, simulator.fluid_properties, boundary_condition_f, simulator.numerical_setup)
    
    # construct filter
    dG_lo_x = NodalDiscontinuousGalerkin(mesh_f.poly_order_x, mesh.point_type )
    dG_lo_y = NodalDiscontinuousGalerkin(mesh_f.poly_order_x, mesh.point_type )
    filter_x : Filter = DICT_FILTERS['Legendre'](dG_lo_x, mesh.dG_x)
    filter_y : Filter = DICT_FILTERS['Legendre'](dG_lo_y, mesh.dG_y)
    
    solution_f_semi     = filter_x.apply_filtering_x(solution)
    solution_f          = filter_y.apply_filtering_y(solution_f_semi)
    
    #u   = solution_f[:,:,1,:,:]
    
    vorticity = spatial_solver_f.compute_vorticity(solution_f, 0.0)
    
    # 
    xi_x = mesh_f.dG_x.xi
    xi_y = mesh_f.dG_y.xi
    
    # Insert at the beginning (position 0)
    xi_x = np.insert(xi_x, 0, -1.0)
    xi_y = np.insert(xi_y, 0, -1.0)

    # Insert at the end (after the last index, i.e., position len(arr))
    xi_x = np.insert(xi_x, len(xi_x), 1.0)
    xi_y = np.insert(xi_y, len(xi_y), 1.0)
    
    x_nodes            = jnp.repeat(mesh_f.faces_x[:-1],mesh_f.no_nodes_x+2).reshape(-1,mesh_f.no_nodes_x+2) + (xi_x.reshape(1, - 1) + 1.0)/2.0 * mesh_f.dx_ele.reshape(-1, 1)
    y_nodes            = jnp.repeat(mesh_f.faces_y[:-1],mesh_f.no_nodes_y+2).reshape(-1,mesh_f.no_nodes_y+2) + (xi_y.reshape(1, - 1) + 1.0)/2.0 * mesh_f.dy_ele.reshape(-1, 1)
    x_nodes_flatten    = x_nodes.flatten()
    y_nodes_flatten    = y_nodes.flatten()
    
    x_f = x_nodes_flatten 
    y_f = y_nodes_flatten 
    
    no_all_nodes_x = x_f.shape[0]
    no_all_nodes_y = y_f.shape[0]
    
    # interpolate low-order solution to high-order nodes
    T_x = mesh_f.dG_x.polynomial_interpolation_matrix(xi_x)  #(N_ho x N_lo)
    T_y = mesh_f.dG_y.polynomial_interpolation_matrix(xi_y)
    
    vorticity_semi = jnp.einsum('xymn,lm->xyln', vorticity, T_x)
    vorticity_gauss = jnp.einsum('xymn,ln->xyml', vorticity_semi, T_y)
    
    vorticity_flatten = vorticity_gauss.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    #u_flatten = u.transpose(0, 2, 1, 3).reshape(no_all_nodes_x, no_all_nodes_y)
    
    X, Y = np.meshgrid(x_f, y_f, indexing='ij')

    
    print("====================================")
    print("!      Ploting the x-t figure      !")
    print("====================================")
    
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
    fig, ax = plt.subplots(figsize=(4, 3))
        
    min_value = - 10.0      #.0#np.min(vorticity_flatten)
    max_value = 10.0        #0#np.max(vorticity_flatten) + 1e-8
    
    # Define the tick positions for the colorbar 
    ticks = np.arange(min_value, max_value, (max_value - 1e-8 - min_value)/4)
    
    # Define positions and labels
    xticks = [0, np.pi, 2*np.pi- 1e-8]
    xlabels = [r'$0$', r'$\pi$', r'$2\pi$']

    yticks = [0, np.pi, 2*np.pi- 1e-8]
    ylabels = [r'$0$', r'$\pi$', r'$2\pi$']
    
    shared_levels = np.linspace(min_value, max_value, 50)
    
    # Create a colormap and set over/under colors
    #cmap = plt.get_cmap('RdBu_r')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_over(cmap(max_value))   # Values > vmax will use the max color
    cmap.set_under(cmap(min_value))  # Values < vmin will use the min color
    
    contour = ax.contourf(X, Y, vorticity_flatten, levels=shared_levels, cmap=cmap, extend='both')
    
    # Add a single colorbar for all contours
    cbar = fig.colorbar(contour, ax=ax, pad=0.02, ticks=ticks)
    cbar.set_label(r'$\omega$', fontsize=14)  # Add label for colorbar
    cbar.set_ticks(ticks)  # Set the ticks on the colorbar)
    
    ax.set(xlabel = r'$x$', ylabel = r'$y$',box_aspect = 1)  #box_aspect=1
    
    plt.xticks(xticks, xlabels)
    plt.yticks(yticks, ylabels)
    
    fig.tight_layout() 
    
    plt.savefig("omega_p4-2_t=2.png", dpi=500, bbox_inches='tight')
    plt.show
       
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
