# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 23:10:23 2025

@author: joker
"""

from abc import ABC, abstractmethod

class EquationOfState(ABC):
    @abstractmethod
    def compute_pressure(self, rho, e):
        pass

