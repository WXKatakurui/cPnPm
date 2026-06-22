# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 18:48:28 2025

@author: joker
"""

from jaxtnf.time_integrators.euler import Euler1
from jaxtnf.time_integrators.RK3 import RungeKutta3
from jaxtnf.time_integrators.RK4 import RungeKutta4

DICT_TIME_INTEGRATOR = {
    'Euler' : Euler1,
    'RK3'   : RungeKutta3,
    'RK4'   : RungeKutta4,
}