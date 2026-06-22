# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 19:27:32 2025

@author: joker
"""

from jaxtnf.spatial_solvers.wave_lgl import Wave_LGL
from jaxtnf.spatial_solvers.burgers import Burgers
from jaxtnf.spatial_solvers.euler import Euler
from jaxtnf.spatial_solvers.euler_lgl import Euler_LGL
from jaxtnf.spatial_solvers.euler_lgl_isen import Euler_LGL_ISEN
from jaxtnf.spatial_solvers.euler_lgl_r import Euler_LGL_R
from jaxtnf.spatial_solvers.euler_lgl_r_isen import Euler_LGL_R_ISEN
from jaxtnf.spatial_solvers.euler_lgl_r_ho_p import Euler_LGL_R_HO_P
from jaxtnf.spatial_solvers.euler_lgs import Euler_LGS
from jaxtnf.spatial_solvers.euler_lg import Euler_LG
from jaxtnf.spatial_solvers.euler_lgl_1d import Euler_LGL_1D
from jaxtnf.spatial_solvers.ns_lgl import NS_LGL
#from jaxtnf.spatial_solvers.ns_lgl_r import NS_LGL_R
from jaxtnf.spatial_solvers.ns_lg import NS_LG
from jaxtnf.spatial_solvers.ns_lgs import NS_LGS
# from jaxtnf.spatial_solvers.ns import NavierStokes

DICT_SPATIAL_SOLVER = {
    'wave'      : Wave_LGL,
    'burgers'   : Burgers,
    'euler'     : Euler_LGL_R_ISEN,
    'ns'        : NS_LGL
}

    # 'euler': Euler,
    # 'ns': NavierStokes,