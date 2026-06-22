# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 14:54:44 2025

@author: joker
"""

from jaxtnf.basis_functions.legendre_gauss_lobatto import LegendreGaussLobatto
from jaxtnf.basis_functions.legendre_gauss import LegendreGauss

DICT_BASIS_FUNCTIONS = {
    'Gauss-Lobatto' : LegendreGaussLobatto,
    'Gauss'         : LegendreGauss,
}