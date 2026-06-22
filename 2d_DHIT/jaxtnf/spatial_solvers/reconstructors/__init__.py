# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 19:27:32 2025

@author: joker
"""

from jaxtnf.spatial_solvers.reconstructors.projection import Projection_Reconstructor
from jaxtnf.spatial_solvers.reconstructors.projection_ls import Projection_Reconstructor_LS
from jaxtnf.spatial_solvers.reconstructors.projection_ls_2d import Projection_Reconstructor_LS_2D

#from jaxtnf.spatial_solvers.riemann_solvers.roe import RoeSolver


# Dictionary mapping Riemann solver names to their classes
DICT_RECONSTRUCTORS = {
    "projection"            :     Projection_Reconstructor,
    "projection_ls"         :     Projection_Reconstructor_LS,
    "projection_ls_2d"      :     Projection_Reconstructor_LS_2D,
}

#     "roe"                   :     RoeSolver,