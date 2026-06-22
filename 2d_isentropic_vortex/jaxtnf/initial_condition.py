# -*- coding: utf-8 -*-
"""
Created on Sun Dec 29 16:13:39 2024

@author: joker
"""

from typing import Dict, List

class InitialCondition:
    
    def __init__(self, initial_condition: Dict, variables: List) -> None :
        self.variables = variables
        self.expression = []
        
        # transfer the Dict to a List
        for variable in self.variables:
            self.expression.append( initial_condition[variable] )
            
        
        
        