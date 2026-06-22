# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 19:27:32 2025

@author: joker
"""

from jaxtnf.spatial_solvers.riemann_solvers.upwind import UpwindWave
from jaxtnf.spatial_solvers.riemann_solvers.upwind import UpwindBurgers
from jaxtnf.spatial_solvers.riemann_solvers.upwind import UpwindEuler
from jaxtnf.spatial_solvers.riemann_solvers.roe import Roe, Roe_isen
from jaxtnf.spatial_solvers.riemann_solvers.central import Central
from jaxtnf.spatial_solvers.riemann_solvers.laxfriedrichs import LaxFriedrichsWave, LaxFriedrichsBurgers, LaxFriedrichs, LaxFriedrichs_old, LaxFriedrichs_isen
from jaxtnf.spatial_solvers.riemann_solvers.rusanov import Rusanov
from jaxtnf.spatial_solvers.riemann_solvers.rusanov_LD import Rusanov_LD
#from jaxtnf.spatial_solvers.riemann_solvers.roe import RoeSolver


# Dictionary mapping Riemann solver names to their classes
DICT_RIEMANN_SOLVER = {
    "upwind_wave"           :     UpwindWave,
    "upwind_burgers"        :     UpwindBurgers,
    "upwind"                :     UpwindWave,
    "laxfriedrichs_wave"    :     LaxFriedrichsWave,
    "laxfriedrichs_burgers" :     LaxFriedrichsBurgers,
    "laxfriedrichs"         :     LaxFriedrichs_isen,
    "roe"                   :     Roe_isen,
    "central"               :     Central,
    "rusanov"               :     Rusanov,
    "rusanov_LD"            :     Rusanov_LD,

}

#     "roe"                   :     RoeSolver,