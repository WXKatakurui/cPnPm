# -*- coding: utf-8 -*-
"""
Created on Sat Dec 28 15:43:03 2024

@author: joker
"""

import jax
import jax.numpy as jnp
import numpy as np
import time

from functools import partial
from typing import List, Tuple, Union, Dict
from jaxtnf.read_setup_file import ReadSetupFile
from jaxtnf.info_domain import InfoDomain
from jaxtnf.info_equation import InfoEquation
from jaxtnf.boundary_condition import BoundaryCondition
from jaxtnf.initial_condition import InitialCondition
from jaxtnf.numerical_setup import NumericalSetup
from jaxtnf.Plot import Plot
#from jaxtnf.CheckError import CheckError
from jaxtnf.dgsem import Mesh1D, Mesh2D, NodalDiscontinuousGalerkin
from jaxtnf.GeneralFunctions import DGStepByRK3  #,DGStepByRK3_NN
from jaxtnf.filter import LegendreGaussFilter
from jaxtnf.fluid_properties import FluidProperties
from jaxtnf.time_integrators import DICT_TIME_INTEGRATOR
from jaxtnf.time_integrators.time_integrator import TimeIntegrator
from jaxtnf.spatial_solvers import DICT_SPATIAL_SOLVER
from jaxtnf.spatial_solvers.spatial_solver import SpatialSolver
from jaxtnf.basis_functions.filters.filter import Filter
from jaxtnf.basis_functions.filters import DICT_FILTERS


# Machine Learning
import pickle
import haiku as hk
from jaxtnf.MachineLearning import parabolic_mlp,normalize,denormalize,normalize1,denormalize1,cnn_batch


class DGsolver:
    
    def __init__(self, setup: ReadSetupFile) -> None:

        
        print(r' __________________________________________________________________________')
        print(r'|                                                                          |')
        print(r'|                 ______  __              ____________    _________        |')                              
        print(r'|                /  ___ \/ /\            /____   /_/\/\  /  ______/\       |')
        print(r'|               /  / _ \ \/ /   ______   \___/  /\_\/\/ /  /______\/       |')
        print(r'|        __    /  / /_\ \  /   /_____/\     /  / /\ \ \/  ______/\         |')
        print(r'|       / /\__/  /_/__/ /  \   \_____\/    /  / /  \ \/  /\_____\/         |')                          
        print(r'|      /________/\/__/_/ /\ \             /__/ /    \___/ /                |')
        print(r'|      \________\/   \_\/\_\/             \__\/      \__\/                 |')
        print(r'|                                                                          |')
        print(r'|                                                  JAX-The North Fish      |')
        print(r'|__________________________________________________________________________|')
        
        print('\n  Initializing...')
        
        self.setup       = setup
        
        # Specify the precision of simulation x64 or x32 (x64 by default)
        jax.config.update("jax_enable_x64", self.setup.numerical_method_setup["Output"]["if_double_precision_compute"])
        
        # Set Epslion in Class
        self.eps    = jnp.finfo(jnp.float64).eps if self.setup.numerical_method_setup["Output"]["if_double_precision_compute"] else jnp.finfo(jnp.float32).eps
        
        #  non-dimensionalization of equations
        #  to be continue
        
        self.info_domain = InfoDomain(
            dim                 = setup.n_dim,
            nx                  = setup.n_x,
            ny                  = setup.n_y,
            nz                  = setup.n_z,
            px                  = setup.order_x,
            py                  = setup.order_y,
            pz                  = setup.order_z,
            domain_size         = setup.domain_size
        )
        
        self.info_equ = InfoEquation(
            eq_name             = setup.eq_name,
            dim                 = setup.n_dim,
            n_eq                = setup.n_eq,
            var_type            = setup.var_type,
            forcing             = setup.forcing,
            variables           = setup.variables,
        )
        
        self.fluid_properties = FluidProperties(
            fluid_parameters    = setup.fluid_properties
        )
        
        self.boundary_condition = BoundaryCondition(    
            info_domain             = self.info_domain,
            info_equ                = self.info_equ,
            boundary_types          = setup.boundary_types,
            dirichlet_functions     = setup.dirichlet_functions,
        )
        
        self.initial_condition = InitialCondition(
            initial_condition   = setup.Initial_conditions,
            variables           = self.info_equ.variables
        )
        
        # NumericalSetup
        self.numerical_setup = NumericalSetup(
            eq_name            = self.info_equ.eq_name,
            time_integrator    = setup.time_integrator,
            dt                 = setup.dt,
            n_time_steps       = setup.n_time_steps,
            riemann_solver     = setup.riemann_solver,
            riemann_solver_v   = setup.viscid_flux
        )
        
        
        # Output
        self.screen_print_interval_steps = self.setup.screen_print_interval_steps
        
        # plot
        self.plot = Plot(
            info_domain         = self.info_domain,
            info_equ            = self.info_equ,
            num_nodes_plot      = setup.num_nodes_plot,
            skip_num_steps_plot = setup.skip_num_steps_plot,
            num_snap_plot       = setup.num_snap_plot            
        )
        
        # Initialize the mesh and attached spatial solver
        if self.info_domain.dim == 1:
            self.Mesh = Mesh1D(self.info_domain, setup.point_type)
        elif self.info_domain.dim == 2:
            self.Mesh = Mesh2D(self.info_domain, setup.point_type)
            
        # 2D
        #self.boundary_condition.compute_boudary_coordinates(self.Mesh)
            
        # Initilize spatial solver
        print('       Initializing spatial solver...')
        self.spatial_solver : SpatialSolver = DICT_SPATIAL_SOLVER[setup.eq_name](self.Mesh, self.info_equ, self.fluid_properties, self.boundary_condition, self.numerical_setup)
        
        # Initialize time integrator
        print('       Initializing time integrator...')
        self.time_integrator : TimeIntegrator = DICT_TIME_INTEGRATOR[self.numerical_setup.time_integrator](self.spatial_solver)
        
        print('  Initialization successful!')

    def Simulation(self):
        
        self.Initialization()
        
        self.Advance()
        
        
    def Initialization(self):
        
        # Initialize the mesh and storage
        if self.info_domain.dim == 1:
            self.Mesh = Mesh1D(self.info_domain, self.info_equ, self.numerical_setup)
        elif self.info_domain.dim == 2:
            None
        
        # Initial condition (1D)
        for n in range(self.info_equ.n_eq):
            for i in range(self.info_domain.number_of_elements[0]):
                x = self.Mesh.elements[i].AffineMap(self.Mesh.elements[i].dG.xi)

                self.Mesh.elements[i].Q = self.Mesh.elements[i].Q.at[:,n].set(eval(self.initial_condition.expression[n]))
        
        # Save the initial solution for plotting       
        i_snap = 0
        self.plot.SaveSnapshots( self.Mesh, i_snap )
        
        self.tn = 0.0
        
        # CheckError
        self.check_error = CheckError(
            if_check_error    = self.setup.if_check_error,
            type_ref_solution = self.setup.type_ref_solution,
            numerical_setup   = self.numerical_setup,
            mesh              = self.Mesh,
            analytic_solution = self.setup.analytic_solution,
            n_eq              = self.info_equ.n_eq
        )
        
        # initial error (should be epsilon)
        self.check_error.update_error(0) if self.check_error.if_check_error == True else None
        
    def Advance(self):
        
        start_time = time.time() 
        for n in range(1,self.numerical_setup.n_time_steps + 1):
            self.tn = self.tn + self.numerical_setup.dt
            
            DGStepByRK3(self.tn, self.numerical_setup.dt, self.Mesh) if self.numerical_setup.time_integrator == "RK3" else print("Do not advance!!!")
            
            print(f"STEP: {n:05d}",' | ',f"TIME: {self.tn:.5f}") if jnp.mod(n,self.screen_print_interval_steps)==0 else None
            
            i_snap = int((n-1)/self.plot.skip_num_steps_plot) + 1
            if jnp.mod(n,self.plot.skip_num_steps_plot) == 0 and n != 0:
                self.plot.t_snap = self.plot.t_snap.at[i_snap].set(self.tn)
                self.plot.SaveSnapshots( self.Mesh, i_snap)
                
            self.check_error.update_error(n) if self.check_error.if_check_error == True else None
                
        end_time = time.time()
        execution_time = end_time - start_time  # Calculate elapsed time
        print(f"Iteration Time: {execution_time:.5f} seconds")
        
    def assign_initial_condition_1d(self):
        
        print("\n  Imposing initial condition ... ")
        
        sol_ini = jnp.ones((self.Mesh.no_elements, self.info_equ.n_eq, self.Mesh.no_nodes))
        
        for v in range(self.info_equ.n_eq):
            if type(self.initial_condition.expression[v]) == str:
                # read the initial condition flowfield file
                if self.initial_condition.expression[v] == 'file':
                    filename = f"initial_condition_{v}.npy"
                    sol_ini_tmp = jnp.load(filename)
                    no_elements_x_ini_file  = sol_ini_tmp.shape[0]
                    poly_order_x_ini_file   = sol_ini_tmp.shape[1] - 1
                    print ("\n The x polynomial order of initial condition file is lower than needed! \n ===> Check the initial condition file or the poly_order setting.")   if poly_order_x_ini_file < self.Mesh.poly_order   else None
                    print ("\n The number of x elements of initial condition file is smaller than needed! \n ===> Check the initial condition file or the n_ele setting.")    if no_elements_x_ini_file < self.Mesh.no_elements else None
                    if poly_order_x_ini_file == self.Mesh.poly_order:
                        sol_ini = sol_ini.at[:,v,:].set(sol_ini_tmp)
                    elif poly_order_x_ini_file > self.Mesh.poly_order:
                        print("\n A high-order initial condition is given!")
                        # construct filter
                        dG_ho_x = NodalDiscontinuousGalerkin(poly_order_x_ini_file, self.Mesh.point_type )
                        self.filter_x : Filter = DICT_FILTERS['Legendre'](self.Mesh.dG_x, dG_ho_x)
                        
                        sol_ini = sol_ini.at[:,v,:]    = self.filter_x.apply_filtering_x_var(sol_ini_tmp)
                # lambda function
                else: 
                    
                    # modified
                    print("\n Analytic initial condition is given!")
                    print("\n Using over-integration to eveluate the Legendre coefficients.")
                    
                    sol_ini_ho = jnp.ones((self.Mesh.no_elements, self.info_equ.n_eq, self.Mesh.no_nodes_ho))
                    
                    self.filter_x : Filter = DICT_FILTERS['Legendre'](self.Mesh.dG, self.Mesh.dG_ho)
                    
                    x = self.Mesh.x_nodes_ho_flatten
                    sol_ini_ho_fun      = eval(self.initial_condition.expression[v])
                    sol_ini_ho          = sol_ini_ho_fun.reshape(self.Mesh.no_elements, self.Mesh.no_nodes_ho)
                    
                    sol_ini_f       = self.filter_x.apply_filtering_x_var(sol_ini_ho)
                    sol_ini         = sol_ini.at[:,v,:].set(sol_ini_f)
                
            elif type(self.initial_condition.expression[v]) == float:
                sol_ini = sol_ini.at[:,v,:].set(self.initial_condition.expression[v])
                
        
        #Compute CFL number
        # if self.info_equ.var_type =="primitive":
        #     primi = sol_ini
        # elif self.info_equ.var_type =="conservative":
        #     primi = self.spatial_solver.cons_to_prim_nodes(sol_ini)
            
        # rho = primi[:,0,:]
        # u   = primi[:,1,:]
        # p   = primi[:,2,:]
        # #mu  = self.fluid_properties.dynamic_viscosity
        # c   = jnp.sqrt(self.fluid_properties.specific_heat_ratio * p/rho)
            
        # #u = sol_ini[:,1,:]/sol_ini[:,0,:]
        # #mu  = self.fluid_properties.dynamic_viscosity
        # #c = self.fluid_properties.wave_speed
        # lambda_x_max = jnp.max(jnp.abs(u)+c)
        # c_mean = jnp.mean(c)
        # print(c_mean)
        # dx_node_min_global = self.Mesh.dx_node_min_global
        # dx_node_max_global = self.Mesh.dx_node_max_global
        # dx = jnp.min(self.Mesh.dx_ele)
        # dt = self.numerical_setup.dt
        # CFL_a = lambda_x_max * dt / dx_node_min_global
        # CFL_a2 = lambda_x_max * dt / dx * (2 * self.Mesh.poly_order + 1)
        # #CFL_a = jnp.maximum(CFL_a_x, CFL_a_y)
        # #CFL_d = 4.0 * mu * dt/jnp.square(dx_node_min_global)
        
        # linear advection
        u   = sol_ini[:,0,:]
        
        lambda_x_max = jnp.max(jnp.abs(u))
        dx_node_min_global = self.Mesh.dx_node_min_global
        dx_node_max_global = self.Mesh.dx_node_max_global
        dx = jnp.min(self.Mesh.dx_ele)
        dt = self.numerical_setup.dt
        CFL_a2 = lambda_x_max * dt / dx * (2 * self.Mesh.poly_order + 1)
        
        
        
        print('\n  Setup Information:') 
        print('\n')
        print(r' __________________________________________________________________________')
        print(r'|                                                                          |')
        print(r'|                            Mesh information                              |')
        print(r'|__________________________________________________________________________|')
        

        print(f'\n             Number of elements: ({self.Mesh.no_elements}) ')
        print(f'       Element polynomial order: ({self.Mesh.poly_order}) ')
        print(f'             Minimum of delta x: {dx_node_min_global} ')
        #(f'             Minimum of delta y: {dy_node_min_global} ')
        print(f'             Maximum of delta x: {dx_node_max_global} ')
        print(f'           Number of time steps: {self.numerical_setup.n_time_steps} ')
        print(f'              Time step size dt: {self.numerical_setup.dt} ')
        #print(f'           Advection CFL number: {CFL_a:.3f} ')
        print(f'           Advection CFL number: {CFL_a2:.3f} ')
        #print(f'             Maximum wave speed: {dtdx:.3f} ')
        #print(f'           Diffusion CFL number: {CFL_d:.3f} ')
        
        return sol_ini
        
    def assign_initial_condition(self):
        
        print("\n  Imposing initial condition ... ")
        
        sol_ini = jnp.ones((self.Mesh.no_elements_x, self.Mesh.no_elements_y, self.info_equ.n_eq, self.Mesh.no_nodes_x, self.Mesh.no_nodes_y))
        
        for v in range(self.info_equ.n_eq):
            if type(self.initial_condition.expression[v]) == str:
                # read the initial condition flowfield file
                if self.initial_condition.expression[v] == 'file':
                    filename = f"initial_condition_{v}.npy"
                    sol_ini_tmp = jnp.load(filename)
                    no_elements_x_ini_file  = sol_ini_tmp.shape[0]
                    no_elements_y_ini_file  = sol_ini_tmp.shape[1]
                    poly_order_x_ini_file   = sol_ini_tmp.shape[2] - 1
                    poly_order_y_ini_file   = sol_ini_tmp.shape[3] - 1
                    print ("\n The x polynomial order of initial condition file is lower than needed! \n ===> Check the initial condition file or the poly_order setting.")   if poly_order_x_ini_file < self.Mesh.poly_order_x   else None
                    print ("\n The y polynomial order of initial condition file is lower than needed! \n ===> Check the initial condition file or the poly_order setting.")   if poly_order_y_ini_file < self.Mesh.poly_order_y   else None
                    print ("\n The number of x elements of initial condition file is smaller than needed! \n ===> Check the initial condition file or the n_ele setting.")    if no_elements_x_ini_file < self.Mesh.no_elements_x else None
                    print ("\n The number of y elements of initial condition file is smaller than needed! \n ===> Check the initial condition file or the n_ele setting.")    if no_elements_y_ini_file < self.Mesh.no_elements_y else None
                    if poly_order_x_ini_file == self.Mesh.poly_order_x and poly_order_y_ini_file == self.Mesh.poly_order_y:
                        sol_ini = sol_ini.at[:,:,v,:,:].set(sol_ini_tmp)
                    elif poly_order_x_ini_file > self.Mesh.poly_order_x or poly_order_y_ini_file > self.Mesh.poly_order_y:
                        print("\n A high-order initial condition is given!")
                        # construct filter
                        dG_ho_x = NodalDiscontinuousGalerkin(poly_order_x_ini_file, self.Mesh.point_type )
                        dG_ho_y = NodalDiscontinuousGalerkin(poly_order_y_ini_file, self.Mesh.point_type )
                        self.filter_x : Filter = DICT_FILTERS['Legendre'](self.Mesh.dG_x, dG_ho_x)
                        self.filter_y : Filter = DICT_FILTERS['Legendre'](self.Mesh.dG_y, dG_ho_y)
                        
                        sol_ini_semi    = self.filter_x.apply_filtering_x_var(sol_ini_tmp)
                        sol_ini_f       = self.filter_y.apply_filtering_y_var(sol_ini_semi)
                        sol_ini = sol_ini.at[:,:,v,:,:].set(sol_ini_f)
                # lambda function
                else: 
                    
                    # modified
                    print("\n Analytic initial condition is given!")
                    print("\n Using over-integration to eveluate the Legendre coefficients.")
                    
                    sol_ini_ho = jnp.ones((self.Mesh.no_elements_x, self.Mesh.no_elements_y, self.info_equ.n_eq, self.Mesh.no_nodes_x_ho, self.Mesh.no_nodes_y_ho))
                    
                    self.filter_x : Filter = DICT_FILTERS['Legendre'](self.Mesh.dG_x, self.Mesh.dG_ho_x)
                    self.filter_y : Filter = DICT_FILTERS['Legendre'](self.Mesh.dG_y, self.Mesh.dG_ho_y)
                    
                    self.X_ho, self.Y_ho = jnp.meshgrid(self.Mesh.x_nodes_ho_flatten, self.Mesh.y_nodes_ho_flatten, indexing='ij')
                    sol_ini_ho_fun      = eval(self.initial_condition.expression[v])
                    sol_ini_ho_flatten  = sol_ini_ho_fun(self.X_ho, self.Y_ho)
                    sol_ini_ho          = sol_ini_ho_flatten.reshape(self.Mesh.no_elements_x, self.Mesh.no_nodes_x_ho, self.Mesh.no_elements_y, self.Mesh.no_nodes_y_ho)
                    sol_ini_ho          = sol_ini_ho.transpose(0, 2, 1, 3)
                    
                    sol_ini_semi    = self.filter_x.apply_filtering_x_var(sol_ini_ho)
                    sol_ini_f       = self.filter_y.apply_filtering_y_var(sol_ini_semi)
                    sol_ini         = sol_ini.at[:,:,v,:,:].set(sol_ini_f)
                    
                    
                    # # original
                    # X, Y = jnp.meshgrid(self.Mesh.x_nodes_flatten, self.Mesh.y_nodes_flatten, indexing='ij')
                    # sol_ini_fun = eval(self.initial_condition.expression[v])
                    # sol_ini_flatten = sol_ini_fun(X, Y)
                    # sol_ini_reshape = sol_ini_flatten.reshape(self.Mesh.no_elements_x, self.Mesh.no_nodes_x, self.Mesh.no_elements_y, self.Mesh.no_nodes_y)
                    # sol_ini = sol_ini.at[:,:,v,:,:].set(sol_ini_reshape.transpose(0, 2, 1, 3))    
                
            elif type(self.initial_condition.expression[v]) == float:
                sol_ini = sol_ini.at[:,:,v,:,:].set(self.initial_condition.expression[v])
                    
        #Compute CFL number
        if self.info_equ.var_type =="primitive":
            primi = sol_ini
        elif self.info_equ.var_type =="conservative":
            primi = self.spatial_solver.cons_to_prim_nodes(sol_ini)
            
        rho = primi[:,:,0,:,:]
        u   = primi[:,:,1,:,:]
        v   = primi[:,:,2,:,:]
        p   = jnp.power(rho, 1.4) / (1.4 * 0.5 ** 2 )
        #p   = primi[:,:,3,:,:]
        #mu  = self.fluid_properties.dynamic_viscosity
        c   = jnp.sqrt(self.fluid_properties.specific_heat_ratio * p/rho)
        lambda_x_max = jnp.max(jnp.abs(u)+c)
        lambda_y_max = jnp.max(jnp.abs(v)+c)
        #print(jnp.min(c))
        dx = jnp.min(self.Mesh.dx_ele)
        dy = jnp.min(self.Mesh.dy_ele)
        dx_node_min_global = self.Mesh.dx_node_min_global
        dy_node_min_global = self.Mesh.dy_node_min_global
        dx_node_max_global = self.Mesh.dx_node_max_global
        dt = self.numerical_setup.dt
        CFL_a_x = lambda_x_max * dt / dx_node_min_global
        CFL_a_y = lambda_y_max * dt / dy_node_min_global
        CFL_a = jnp.maximum(CFL_a_x, CFL_a_y)
        CFL_a_x2 = lambda_x_max * dt / dx * (2 * self.Mesh.poly_order_x + 1)
        CFL_a_y2 = lambda_y_max * dt / dy * (2 * self.Mesh.poly_order_y + 1)
        CFL_a_2 = jnp.maximum(CFL_a_x2, CFL_a_y2)
        
        #CFL_d = 4 * mu * dt/jnp.square(dx_node_min_global)
        
        
        
        print('\n  Setup Information:') 
        print('\n')
        print(r' __________________________________________________________________________')
        print(r'|                                                                          |')
        print(r'|                            Mesh information                              |')
        print(r'|__________________________________________________________________________|')
        

        print(f'\n             Number of elements: ({self.Mesh.no_elements_x},{self.Mesh.no_elements_y}) ')
        print(f'       Element polynomial order: ({self.Mesh.poly_order_x},{self.Mesh.poly_order_y}) ')
        print(f'             Minimum of delta x: {dx_node_min_global} ')
        print(f'             Minimum of delta y: {dy_node_min_global} ')
        print(f'             Maximum of delta x: {dx_node_max_global} ')
        print(f'           Number of time steps: {self.numerical_setup.n_time_steps} ')
        print(f'              Time step size dt: {self.numerical_setup.dt} ')
        print(f'           Advection CFL number: {CFL_a:.3f} ')
        print(f'           Advection CFL number: {CFL_a_2:.3f} ')
        #print(f'             Maximum wave speed: {dtdx:.3f} ')
        #print(f'           Diffusion CFL number: {CFL_d:.3f} ')
        
        return sol_ini
    
    #@partial(jax.jit, static_argnums=(2,3,4,5,6,7))
    
    def _forward_simulation_1d(self, 
                                  sol_ini:            jax.Array,
                                  n_steps:            int, 
                                  t_start:            float, 
                                  output_freq:        int = 1, 
                                  ml_parameters_dict: Union[Dict, None] = None,
                                  ml_networks_dict:   Union[Dict, None] = None
                            ) -> Tuple[jax.Array, jax.Array]:
        
        #self.Mesh.info_equ.eq_para = self.Mesh.info_equ.eq_para.at[:].set(eq_para)
        
        # # Extract the MLP and its parameters
        # mlp_v = ml_networks_dict.get("s_nn_v", None) if ml_networks_dict is not None else None
        # mlp_f = ml_networks_dict.get("s_nn_f", None) if ml_networks_dict is not None else None
        # #cnn = ml_networks_dict.get("s_nn", None) if ml_networks_dict is not None else None
        # params_v = ml_parameters_dict.get("s_nn_v", None) if ml_parameters_dict is not None else None
        # params_f = ml_parameters_dict.get("s_nn_f", None) if ml_parameters_dict is not None else None
        
        # params_nn_v   = params_v.get("params_nn")
        # params_norm_v = params_v.get("params_norm")
        # params_nn_f   = params_f.get("params_nn")
        # params_norm_f = params_f.get("params_norm")
        
        # mlp         = ml_networks_dict.get("s_nn", None) if ml_networks_dict is not None else None
        # params      = ml_parameters_dict.get("s_nn", None) if ml_parameters_dict is not None else None
        # params_nn   = params.get("params_nn")
        # params_norm = params.get("params_norm")
        # mlp_apply_jit = jax.jit(mlp.apply)
        
            
        Q = sol_ini
            
        solution_list           = [Q]
                
        time_list       = [t_start]
        self.current_time    = t_start
        
        #W_ref = jnp.load("./solution_p8-3_1-6s.npy")
        #Q_ref_all = jnp.load("./Q_p8-3_1-6s.npy") 
        
        
        print(r' __________________________________________________________________________')
        print(r'|                                                                          |')
        print(r'|                          Start to time marching                          |')
        print(r'|__________________________________________________________________________|')
        
        #start_time = time.time()  # Record start time
        
        dt = self.numerical_setup.dt
        

 
        # Time marching
        for step in range(1, n_steps + 1):
            
            if step == 2:
                start_time = time.time()  # Record start time
            
            # time integrator
            Q = self.time_integrator.taketimestep(self.current_time, dt, Q)
            
            self.current_time += dt
            
            print(f"STEP: {step:05d}",' | ',f"TIME: {self.current_time:.5f}") if step % self.screen_print_interval_steps == 0 else None
            
            # Append output
            if step % output_freq == 0:
                #print("\n Save a snapshot")
                #W = self.spatial_solver.cons_to_prim_nodes(Q)
                solution_list.append(Q)
                time_list.append(self.current_time)
                
        solution_array = jnp.stack(solution_list)
        time_array    = jnp.stack(time_list)
                
        end_time = time.time()  # Record end time
        
        #Output computation time
        print(f"\n Total computation time: {end_time - start_time:.6f} seconds")
        print(f"Computation time per step: {(end_time - start_time)/n_steps:.6f} seconds \n")
        
        compiled = (jax.jit(self.time_integrator.taketimestep).lower(self.current_time, dt, Q).compile())
        
        analysis = compiled.cost_analysis()
        
        print("FLOPs per call:", analysis["flops"])
            
        return solution_array, time_array
    
    def _forward_simulation_2d(self, 
                                  sol_ini:            jax.Array,
                                  n_steps:            int, 
                                  t_start:            float, 
                                  output_freq:        int = 1, 
                                  ml_parameters_dict: Union[Dict, None] = None,
                                  ml_networks_dict:   Union[Dict, None] = None
                            ) -> Tuple[jax.Array, jax.Array]:
        
        #self.Mesh.info_equ.eq_para = self.Mesh.info_equ.eq_para.at[:].set(eq_para)
        
        # # Extract the MLP and its parameters
        # mlp_v = ml_networks_dict.get("s_nn_v", None) if ml_networks_dict is not None else None
        # mlp_f = ml_networks_dict.get("s_nn_f", None) if ml_networks_dict is not None else None
        # #cnn = ml_networks_dict.get("s_nn", None) if ml_networks_dict is not None else None
        # params_v = ml_parameters_dict.get("s_nn_v", None) if ml_parameters_dict is not None else None
        # params_f = ml_parameters_dict.get("s_nn_f", None) if ml_parameters_dict is not None else None
        
        # params_nn_v   = params_v.get("params_nn")
        # params_norm_v = params_v.get("params_norm")
        # params_nn_f   = params_f.get("params_nn")
        # params_norm_f = params_f.get("params_norm")
        
        # mlp         = ml_networks_dict.get("s_nn", None) if ml_networks_dict is not None else None
        # params      = ml_parameters_dict.get("s_nn", None) if ml_parameters_dict is not None else None
        # params_nn   = params.get("params_nn")
        # params_norm = params.get("params_norm")
        # mlp_apply_jit = jax.jit(mlp.apply)
        
        
        
        if self.info_equ.var_type =="primitive":
            primi   = sol_ini
            Q       = self.spatial_solver.prim_to_cons_nodes(primi)
        elif self.info_equ.var_type =="conservative":
            primi   = self.spatial_solver.cons_to_prim_nodes(sol_ini)
            Q       = sol_ini
            
        solution_list           = [Q]
                
        time_list       = [t_start]
        self.current_time    = t_start
        
        #W_ref = jnp.load("./solution_p8-3_1-6s.npy")
        #Q_ref_all = jnp.load("./Q_p8-3_1-6s.npy") 
        
        
        #print(r' __________________________________________________________________________')
        #print(r'|                                                                          |')
        #print(r'|                          Start to time marching                          |')
        #print(r'|__________________________________________________________________________|')
        
        start_time = time.time()  # Record start time
        
        dt = self.numerical_setup.dt
 
        # Time marching
        for step in range(1, n_steps + 1):
            
            #print(step)
            
            
            
            # compute correction_NN (nodal)(MLP)
            # n_eqs_input     = 2
            # input_nn = normalize(Q[:,:,1:n_eqs_input+1,:,:].reshape(-1, n_eqs_input * self.Mesh.no_nodes_x * self.Mesh.no_nodes_y),params["normalization"])
            # S_nn_normalized = mlp.apply(params, input_nn)
            # S_nn = denormalize(S_nn_normalized,params["normalization"])
            # S_nn_nodal = S_nn.reshape(self.Mesh.no_elements_x, self.Mesh.no_elements_y, n_eqs_input, self.Mesh.no_nodes_x, self.Mesh.no_nodes_y)
            
            # # compute correction_NN (nodal)(CNN)
            # n_eqs_input     = 3
            # Q_cnn = self.Mesh.inputforcnn(Q)
            # input_nn = normalize(Q_cnn[:,:,1:n_eqs_input+1,:,:],params["normalization"])
            # S_nn_normalized = cnn_batch(cnn, params, input_nn)
            # S_nn_nodal = denormalize(S_nn_normalized, params["normalization"])
            
            # # compute correction_NN (nodal)(MLP_new)
            # n_eqs_input     = 2
            # #Q_cnn = self.Mesh.inputforcnn(Q)
            # input_nn = normalize(Q[:,:,1:n_eqs_input+1,:,:].reshape(-1, n_eqs_input * self.Mesh.no_nodes_x * self.Mesh.no_nodes_y),params_norm)
            # #S_nn_normalized = mlp.apply(params,rng, input_nn)
            # #rng = jax.random.PRNGKey(42)
            # S_nn_normalized = mlp.apply(params_nn,input_nn)
            # S_nn = denormalize(S_nn_normalized,params_norm)
            # S_nn_nodal = S_nn.reshape(self.Mesh.no_elements_x, self.Mesh.no_elements_y, n_eqs_input, self.Mesh.no_nodes_x, self.Mesh.no_nodes_y)
            
            # # compute correction_NN (nodal)(MLPs v and f)
            # n_eqs_input     = 4
            # Q_jumps = self.Mesh.compute_interface_jumps(Q)
            # input_nn_v = normalize( Q[:,:,:,:,:].reshape(-1, n_eqs_input * self.Mesh.no_nodes_x * self.Mesh.no_nodes_y ), params_norm_v)
            # input_nn_f = normalize( Q_jumps[:,:,:,:,:].reshape(-1, n_eqs_input * 16 ), params_norm_f)
            # S_nn_normalized_v = mlp_v.apply(params_nn_v,input_nn_v)
            # S_nn_normalized_f = mlp_f.apply(params_nn_f,input_nn_f)
            # S_nn_v = denormalize(S_nn_normalized_v,params_norm_v)
            # S_nn_f = denormalize(S_nn_normalized_f,params_norm_f)
            # S_nn_nodal_v = S_nn_v.reshape(self.Mesh.no_elements_x, self.Mesh.no_elements_y, n_eqs_input, self.Mesh.no_nodes_x, self.Mesh.no_nodes_y)
            # S_nn_nodal_f = self.Mesh.reshape_face_values(S_nn_f)
            # S_nn_nodal  = S_nn_nodal_v + S_nn_nodal_f
            
            #Q_old = Q
            
            # time integrator
            Q = self.time_integrator.taketimestep(self.current_time, dt, Q)
            
            # delta Q
            #delta_Q = (Q - Q_old)/dt
            #delta_Q = Q - Q_old
            
            # #compute correction_NN (nodal)(MLP_new)
            # n_eqs_input     = 4
            # Q_cnn = self.Mesh.inputforcnn(delta_Q)
            # input_nn = normalize(Q_cnn[:,:,0:n_eqs_input+0,:,:].reshape(-1, n_eqs_input * (self.Mesh.no_nodes_x + 2) * (self.Mesh.no_nodes_y+2)),params_norm)
            # #S_nn_normalized = mlp.apply(params,rng, input_nn)
            # #rng = jax.random.PRNGKey(42)
            # #S_nn_normalized = mlp.apply(params_nn,input_nn)
            # S_nn_normalized = mlp_apply_jit(params_nn,input_nn)
            # S_nn = denormalize(S_nn_normalized,params_norm)
            # S_nn_nodal = S_nn.reshape(self.Mesh.no_elements_x, self.Mesh.no_elements_y, n_eqs_input, self.Mesh.no_nodes_x, self.Mesh.no_nodes_y)
            
            
            # # compute correction_NN (nodal)(MLP)
            # n_eqs_input     = 4
            # input_nn = normalize(delta_Q[:,:,0:n_eqs_input+0,:,:].reshape(-1, n_eqs_input * self.Mesh.no_nodes_x * self.Mesh.no_nodes_y),params["normalization"])
            # S_nn_normalized = mlp.apply(params, input_nn)
            # S_nn = denormalize(S_nn_normalized,params["normalization"])
            # S_nn_nodal = S_nn.reshape(self.Mesh.no_elements_x, self.Mesh.no_elements_y, n_eqs_input, self.Mesh.no_nodes_x, self.Mesh.no_nodes_y)
            
            #np.save("S_p3_t=1.npy", np.array(S_nn_nodal * dt))
            
            # add correction
            #Q = Q.at[:,:,0:n_eqs_input+0,:,:].add(S_nn_nodal)
            
            #Q_ref = Q_ref_all[step]
            #Q = Q.at[:,:,3,:,:].set(Q_ref[:,:,3,:,:])
            #Q = Q.at[:,:,3,:,:].set(Q_ref[:,:,3,:,:]) 
            
            self.current_time += dt
            
            print(f"STEP: {step:05d}",' | ',f"TIME: {self.current_time:.5f}") if step % self.screen_print_interval_steps == 0 else None
            
            # Append output
            if step % output_freq == 0:
                #print("\n Save a snapshot")
                #W = self.spatial_solver.cons_to_prim_nodes(Q)
                solution_list.append(Q)
                time_list.append(self.current_time)
                
        solution_array = jnp.stack(solution_list)
        time_array    = jnp.stack(time_list)
                
        end_time = time.time()  # Record end time
        
        #Output computation time
        print(f"\n Total computation time: {end_time - start_time:.6f} seconds")
        print(f"Computation time per step: {(end_time - start_time)/n_steps:.6f} seconds \n")
        
        
        compiled = (jax.jit(self.time_integrator.taketimestep).lower(self.current_time, dt, Q).compile())
        
        analysis = compiled.cost_analysis()
        
        print("FLOPs per call:", analysis["flops"])
            
        return solution_array, time_array #, solution_filtered_array, force_term_array 
    
    def forward_simulation_2d(self, 
                                  sol_ini_batch:      jax.Array,
                                  n_steps:            int, 
                                  t_start_batch:      jax.Array, 
                                  output_freq:        int = 1, 
                                  ml_parameters_dict: Union[Dict, None] = None,
                                  ml_networks_dict:   Union[Dict, None] = None
                            ) -> Tuple[jax.Array, jax.Array]:
        
        """Vectorized version of the _forward_simulation_1d() method."""
        
        assert sol_ini_batch.shape[0] == t_start_batch.shape[0], (
            f"Batch sizes do not match: sol_ini_batch has batch size {sol_ini_batch.shape[0]}, "
            f"but t_start_batch has batch size {t_start_batch.shape[0]}."
        )
        
        return jax.vmap(self._forward_simulation_1d, in_axes=(0,None,0,None,None,None), out_axes=(0,0))(
            sol_ini_batch, n_steps, t_start_batch, output_freq, ml_parameters_dict, ml_networks_dict)
    
    def compute_exact_projected_solution(self, n_steps):
        
        t = 0.0
        
        x = self.Mesh.x_nodes_ho_flatten
        
        dt = self.numerical_setup.dt
        
        solution_list = []
        
        for nt in range(n_steps):
            
            print(t)
        
            sol_ho  = jnp.ones((self.Mesh.no_elements, self.info_equ.n_eq, self.Mesh.no_nodes_ho))
            sol     = jnp.ones((self.Mesh.no_elements, self.info_equ.n_eq, self.Mesh.no_nodes))
        
            self.filter_x : Filter = DICT_FILTERS['Legendre'](self.Mesh.dG, self.Mesh.dG_ho)
        
            exact_solution = "jnp.sin(2*jnp.pi*( x - t )) + 1.5"
        
            
            
            for v in range(1):
                sol_ho_fun      = eval(exact_solution)
                sol_ho          = sol_ho_fun.reshape(self.Mesh.no_elements, self.Mesh.no_nodes_ho)
        
                sol_f       = self.filter_x.apply_filtering_x_var(sol_ho)
                sol         = sol.at[:,v,:].set(sol_f)
            
            solution_list.append(sol)
            
            t = t + dt
            
        solution_array = jnp.stack(solution_list)
        
        return solution_array
            
            
        
        
                
        
        
        
        

        
        

        
