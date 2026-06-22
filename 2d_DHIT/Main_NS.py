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
Setup = ReadSetupFile("2dDHIT_Q.json", "numerical_setup.json")

# Initialize 
Simulator = DGsolver( Setup )
sol_ini = Simulator.assign_initial_condition()

# forward simulation
n_time_steps    = Simulator.numerical_setup.n_time_steps


solution_array, time_array = Simulator._forward_simulation_2d( sol_ini, n_time_steps, 0.0, 1, None, None)


solution_r_semi = Simulator.spatial_solver.reconstructor.reconstruct_high_order_solution_y(solution_array[-1,:,:,:,:,:])
solution_r      = Simulator.spatial_solver.reconstructor.reconstruct_high_order_solution_x(solution_r_semi[:,:,:,:,:])

vorticity = Postprocessing.compute_2d_vorticity(Simulator, solution_r)

Postprocessing.plot_2d_vorticity_refined(Simulator, vorticity)

## for save the simulation results

# solution_list_r = []
# for n in range(2501):
#     solution_r_semi = Simulator.spatial_solver.reconstructor.reconstruct_high_order_solution_y(solution_array[n,:,:,:,:,:])
#     solution_r      = Simulator.spatial_solver.reconstructor.reconstruct_high_order_solution_x(solution_r_semi[:,:,:,:,:])
#     solution_list_r.append(solution_r)
# solution_array_r = jnp.stack(solution_list_r)

# np.save("Q_p2p6_t=0-5.npy", np.array(solution_array_r))
