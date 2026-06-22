#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  3 15:16:27 2024

@author: joker
"""

from typing import Union, Dict
import json 
import jax.numpy as jnp

# Define a class for input
class ReadSetupFile:
    
    def __init__(self, case_setup : Union[str, Dict], numerical_method_setup : Union[str, Dict]) -> None:

        if type(case_setup) == str:
            self.case_setup = json.load(open(case_setup, 'r'))
        elif type(case_setup) == dict:
            self.case_setup = case_setup
            
        if type(numerical_method_setup) == str:
            self.numerical_method_setup = json.load(open(numerical_method_setup, 'r'))
        elif type(numerical_method_setup) == dict:
            self.numerical_method_setup = numerical_method_setup
        
        # CaseInfo
        self.case_name  = self.case_setup["CaseInfo"]["case_name"]
        self.eq_name    = self.case_setup["CaseInfo"]["eq_name"]
        self.n_dim      = self.case_setup["CaseInfo"]["n_dimension"]
        self.n_eq       = self.case_setup["CaseInfo"]["n_eq"]
        self.var_type   = self.case_setup["CaseInfo"]["variables_list"]
        self.end_time   = self.case_setup["CaseInfo"]["end_time"]
        # if self.n_eq != len(self.variables):
        #     print("CASE SETUP ERROR : n_eq dismatchs with variables_list! Number of variables is set equal to n_eq")
        #     self.variables = self.variables[0:self.n_eq] 
        # else:
        #     None
        
        #self.variables_prim = ["rho","u","v","p"]  
        self.variables_prim = ["rho","u","v"] 
        #self.variables_cons = ["rho","rhou","rhov","rhoe"]
        self.variables_cons = ["rho","rhou","rhov"]
        
        if self.var_type == "primitive":
            self.variables = self.variables_prim
        elif self.var_type == "conservative":
            self.variables = self.variables_cons
        elif self.var_type == "u":
            self.variables = ["u"]
            
        # Elements
        self.n_x = self.numerical_method_setup["Spacial_discretization"]["x"]["n_ele"]
        self.n_y = self.numerical_method_setup["Spacial_discretization"]["y"]["n_ele"]
        self.n_z = self.numerical_method_setup["Spacial_discretization"]["z"]["n_ele"]
        self.point_type = self.numerical_method_setup["Spacial_discretization"]["point_type"]
        self.n_ele_xyz = jnp.array([self.n_x, self.n_y, self.n_z])
        
        # Polynomial order of elements
        self.order_x = self.numerical_method_setup["Spacial_discretization"]["x"]["poly_order"]
        self.order_y = self.numerical_method_setup["Spacial_discretization"]["y"]["poly_order"]
        self.order_z = self.numerical_method_setup["Spacial_discretization"]["z"]["poly_order"]     
        self.order_xyz = jnp.array([self.order_x, self.order_y, self.order_z])
        
        # Domain
        self.dim = sum([1 if n > 0 else 0 for n in self.n_ele_xyz])
        print("CASE SETUP ERROR : Dimension setting dismatchs with domain setting!")if self.dim != self.n_dim else None
        self.domain_size = { "x": self.case_setup["Spatio-temporal_Domain"]["Space"]["x"],
                             "y": self.case_setup["Spatio-temporal_Domain"]["Space"]["y"],
                             "z": self.case_setup["Spatio-temporal_Domain"]["Space"]["z"] }
        
        # axis active
        self.active_axis            = []
        self.inactive_axis          = []
        self.active_axis_indices    = []
        self.inactive_axis_indices  = []
        for i, axis in enumerate(["x", "y", "z"]):
            self.active_axis.append( axis )        if self.n_ele_xyz[i] > 0  else None
            self.inactive_axis.append( axis )      if self.n_ele_xyz[i] == 0 else None
            self.active_axis_indices.append( i )   if self.n_ele_xyz[i] > 0  else None
            self.inactive_axis_indices.append( i ) if self.n_ele_xyz[i] == 0 else None
            self.order_xyz[i] == 0            if self.n_ele_xyz[i] == 0 else None  #For the inactive axis, the polynomial order is set to 0 by default.
            
        # Boundary condition types   -   Symmetric, Periodic, Wall, Dirichlet, Neumann, Inactive
        self.boundaries = ["left", "right", "front", "back", "bottom", "top"]
        self.boundary_types = {}
        for variable in self.variables:
            self.boundary_types[variable] = self.case_setup["Boundary_condition"][variable]["types"]
        
        # boundaries active
        self.active_boundaries            = []
        self.inactive_boundaries          = []
        self.active_boundaries_indices    = []
        self.inactive_boundaries_indices  = []
        for i,boundary in enumerate(self.boundaries):
            self.active_boundaries.append( boundary )       if self.n_ele_xyz[i // 2] > 0  else None
            self.inactive_boundaries.append( boundary )     if self.n_ele_xyz[i // 2] == 0 else None
            self.active_boundaries_indices.append( i )      if self.n_ele_xyz[i // 2] > 0 else None
            self.inactive_boundaries_indices.append( i )    if self.n_ele_xyz[i // 2] == 0 else None 
        
        # check the consistency of space_discretization and boundary conditions
        '''
        for i in self.inactive_boundaries_indices:
            if self.boundary_types[self.boundaries[i]] != "inactive" :
                Txt = "\n CASE SETUP ERROR : Inconsistent setting! Boundary conditions are changed consistent with space discretization."
                print(Txt)
                self.boundary_types[self.boundaries[i]] = "inactive" 
            else:
                None
        '''
        
        self.dirichlet_functions ={}
        for variable in self.variables:
            self.dirichlet_functions[variable] = {}
            for boundary in self.boundaries:
                self.dirichlet_functions[variable][boundary] = {}
                
                # Dirichlet 
                if "dirichlet" in self.boundary_types[variable][boundary]:
                    if "dirichlet" in self.case_setup["Boundary_condition"][variable].keys():
                        Dirichlet_functions = self.case_setup["Boundary_condition"][variable]["dirichlet"][boundary]
                        self.dirichlet_functions[variable][boundary] = Dirichlet_functions
                    else:
                        print(f"\nCASE SETUP ERROR : Missing dirichlet condition for {variable}!")
                else:
                    self.dirichlet_functions[variable][boundary] = 0.0  # to be modified

        
        # initial condition
        self.Initial_conditions = {}
        if "Initial_condition" in self.case_setup.keys():
            for variable in self.variables:
                if variable in self.case_setup["Initial_condition"].keys():
                    self.Initial_conditions[variable] = self.case_setup["Initial_condition"][variable]
                else:
                    print(f"\nCASE SETUP ERROR : Missing initial condition  for {variable}!")
                    print(f"====> Please set initial condition for {variable}.")
        
        # equation parameters
        self.fluid_properties = {}
        if "fluid_properties" in self.case_setup.keys():
            match self.eq_name:
                case "wave":
                    if "wave_speed" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["wave_speed"] = self.case_setup["fluid_properties"]["wave_speed"]
                    else:
                        print("\n CASE SETUP ERROR : wave_speed is not identified!")
                        print("\n ====> wave_speed is set to 1.0 by default!")
                        self.fluid_properties["Wave_speed"] = 1.0
                    if "dynamic_viscosity" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["dynamic_viscosity"] = self.case_setup["fluid_properties"]["dynamic_viscosity"]
                    else:
                        print("\n CASE SETUP ERROR : dynamic_viscosity is not identified!")
                        print("\n ====> dynamic_viscosity is set to 0.0 by default!")
                        self.fluid_properties["dynamic_viscosity"] = 0.0
                case "burgers":
                    if "dynamic_viscosity" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["dynamic_viscosity"] = self.case_setup["fluid_properties"]["dynamic_viscosity"]
                    else:
                        print("\n CASE SETUP ERROR : dynamic_viscosity is not identified!")
                        print("\n ====> dynamic_viscosity is set to 0.0 by default!")
                        self.eq_parameters["dynamic_viscosity"] = 0.0
                case "euler":
                    # equation_of_state
                    if "equation_of_state" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["equation_of_state"] = self.case_setup["fluid_properties"]["equation_of_state"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : equation_of_state is not identified!")
                        
                    # specific_heat_ratio
                    if "specific_heat_ratio" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["specific_heat_ratio"] = self.case_setup["fluid_properties"]["specific_heat_ratio"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : specific_heat_ratio is not identified!")
                        
                    # specific_heat_ratio
                    if "specific_gas_constant" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["specific_gas_constant"] = self.case_setup["fluid_properties"]["specific_gas_constant"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : specific_gas_constant is not identified!")
                        
                case "ns":
                    # equation_of_state
                    if "equation_of_state" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["equation_of_state"] = self.case_setup["fluid_properties"]["equation_of_state"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : equation_of_state is not identified!")
                    
                    # dynamic_viscosity
                    if "dynamic_viscosity" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["dynamic_viscosity"] = self.case_setup["fluid_properties"]["dynamic_viscosity"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : dynamic_viscosity is not identified!")
                        
                    # bulk_viscosity
                    if "bulk_viscosity" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["bulk_viscosity"] = self.case_setup["fluid_properties"]["bulk_viscosity"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : bulk_viscosity is not identified!")
                        
                    # prandtl_number
                    if "prandtl_number" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["prandtl_number"] = self.case_setup["fluid_properties"]["prandtl_number"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : prandtl_number is not identified!")
                        
                    # specific_heat_ratio
                    if "specific_heat_ratio" in self.case_setup["fluid_properties"].keys():
                        self.fluid_properties["specific_heat_ratio"] = self.case_setup["fluid_properties"]["specific_heat_ratio"]
                    else:
                        raise ValueError("\n CASE SETUP ERROR : specific_heat_ratio is not identified!")
                        
                        
        else:
            print("\n CASE SETUP ERROR : Missing fluid_properties setting!")
            
        # numerical setup
        if "Time_integration" in self.numerical_method_setup.keys():
            self.time_integrator= self.numerical_method_setup["Time_integration"]["scheme"]     
            self.dt             = self.numerical_method_setup["Time_integration"]["dt"]  
            self.n_time_steps   = self.numerical_method_setup["Time_integration"]["n_time_steps"]
            
        self.riemann_solver = self.numerical_method_setup["Convective_fluxes"]["riemann_solver"]
        self.viscid_flux = self.numerical_method_setup["Dissipative_fluxes"]["scheme"]
        
        # foring terms (alwalys added using conservative variables)
        self.forcing = {}
        # for variable in self.variables:
        #     self.forcing[variable] = (self.case_setup["Forcing_terms"][variable])
        
        for variable in self.variables_cons:
           self.forcing[variable] = (self.case_setup["Forcing_terms"][variable])
            
        # postprocessing setting
        # plot
        self.if_plot = self.numerical_method_setup["Postprocess"]["Plot"]["if_plot"]
        if self.if_plot == True:
            self.num_nodes_plot = self.numerical_method_setup["Postprocess"]["Plot"]["num_nodes_plot"]
            self.skip_num_steps_plot = self.numerical_method_setup["Postprocess"]["Plot"]["skip_num_steps_plot"]
            self.num_snap_plot = int(self.n_time_steps/self.skip_num_steps_plot + 1)
        
        # check error
        self.if_check_error = self.numerical_method_setup["Postprocess"]["Check_error"]["if_check_error"]
        self.analytic_solution = []
        if self.if_check_error == True:
            self.type_ref_solution = self.numerical_method_setup["Postprocess"]["Check_error"]["ref_solution"]
            # analytic solution
            if self.type_ref_solution == "analytic":
                self.analytic_solution.append(self.numerical_method_setup["Postprocess"]["Check_error"]["analytic_sol"][variable])
            
            
        self.numerical_method_setup["Output"]["if_double_precision_compute"] = True if not "if_double_precision_compute" in self.numerical_method_setup["Output"].keys() else self.numerical_method_setup["Output"]["if_double_precision_compute"]
        self.numerical_method_setup["Output"]["if_double_precision_output"] = True if not "if_double_precision_output" in self.numerical_method_setup["Output"].keys() else self.numerical_method_setup["Output"]["if_double_precision_output"]
            
        # screen
        self.screen_print_interval_steps = self.numerical_method_setup["Output"]["Screen"]["screen_print_interval_steps"]
        
        # save
        self.save_interval_steps = self.numerical_method_setup["Output"]["Savesolution"]["save_interval_steps"]
        self.save_gradients = self.numerical_method_setup["Output"]["Savesolution"]["save_gradients"]
        
        
#Setup = ReadSetupFile("linearadvection.json", "numerical_setup.json")
        
        
        
