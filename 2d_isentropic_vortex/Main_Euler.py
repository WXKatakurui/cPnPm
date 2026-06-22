#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct  2 16:59:12 2024

@author: joker
"""

import jax
import jax.numpy as jnp
import numpy as np
import jaxtnf.Postprocessing as Postprocessing
from jaxtnf.read_setup_file import ReadSetupFile
from jaxtnf.dg_solver import DGsolver
from jaxtnf.CheckError import CheckError

# ML 
from flax import serialization
import haiku as hk
import pickle
from jaxtnf.MachineLearning import parabolic_mlp, mlp_with_resblocks, mlp_with_resblocks_v, mlp_with_resblocks_f

# Setup
Setup = ReadSetupFile("isentropic_vortex_p.json", "numerical_setup.json")

# Initialize 
Simulator = DGsolver( Setup )
sol_ini = Simulator.assign_initial_condition()

# forward simulation
n_time_steps    = Simulator.numerical_setup.n_time_steps

solution_array, time_array = Simulator._forward_simulation_2d( sol_ini, n_time_steps, 0.0, 50, None, None)

solution_r_semi = Simulator.spatial_solver.reconstructor.reconstruct_high_order_solution_y(solution_array[-1,:,:,0:1,:,:])
solution_r      = Simulator.spatial_solver.reconstructor.reconstruct_high_order_solution_x(solution_r_semi[:,:,0:1,:,:])

Postprocessing.compute_error_2d(Simulator, solution_r)

