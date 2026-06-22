# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 22:35:33 2025

@author: joker
"""

from typing import Dict
#import jax.numpy as jnp

class FluidProperties:
    
    def __init__(self, fluid_parameters:Dict)-> None:
        
        # wave-propagation
        #self.wave_speed             = fluid_parameters.get("wave_speed")
        
        # specify the equation of state(EOS)
        self.equation_of_state      = fluid_parameters.get("equation_of_state")
        
        # basic parameters for both Euler and NS equations
        self.specific_heat_ratio    = fluid_parameters.get("specific_heat_ratio")
        #print(self.specific_heat_ratio)
        self.specific_gas_constant  = fluid_parameters.get("specific_gas_constant")  # not used
        
        #additional parameters for NS equations only (invalid for Euler)
        # self.dynamic_viscosity      = fluid_parameters.get("dynamic_viscosity")
        # #print(fluid_parameters["bulk_viscosity"])
        # if fluid_parameters["bulk_viscosity"] == "Stokes":
        #     self.bulk_viscosity = -2/3 * self.dynamic_viscosity
        # elif type(fluid_parameters["bulk_viscosity"]) == float:
        #     self.bulk_viscosity         = fluid_parameters.get("bulk_viscosity")
        # else:
        #     None
        
        # self.prandtl_number         = fluid_parameters.get("prandtl_number")
        # self.thermal_conductivity   = self.specific_heat_ratio * self.dynamic_viscosity / ( self.specific_heat_ratio - 1.0 ) / self.prandtl_number
        
        
        
    
