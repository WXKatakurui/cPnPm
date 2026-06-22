#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 21 14:44:03 2025

@author: joker
"""

import jax
import jax.numpy as jnp
import haiku as hk
import optax
import pickle

# Generate a list of layer sizes following a parabolic distribution
def generate_parabolic_layer_sizes(n_layers, max_neurons, input_size, output_size):

    mid = max(n_layers - 1, 1) / 2  # Middle index (avoiding division by zero)
    
    delta_neuros_max = max_neurons - input_size
    
    print('Max_neurons must be >= input_size!') if delta_neuros_max < 0 else None
    
    hidden_sizes = [
        int(delta_neuros_max * (1 - (abs(i - mid) / mid) ** 2)) + input_size for i in range(n_layers)
    ]
    
    return hidden_sizes

# MLP Model
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super(MLPRegressor, self).__init__()
        layers = []
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        layers.append(nn.ReLU())
        
        for i in range(len(hidden_sizes-1)):
            layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i+1]))
            layers.append(nn.ReLU())
        
        layers.append(nn.Linear(hidden_sizes[-1], output_size))
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.layers(x)

def residual_block(x, hidden_size: int):
    """Basic residual block with two linear layers and a skip connection."""
    # Save the input for the skip connection
    residual = x
    
    # First linear layer
    h = hk.Linear(hidden_size)(x)
    h = jax.nn.relu(h)
    #h = jax.nn.tanh(h)
    
    # Second linear layer (no activation)
    h = hk.Linear(hidden_size)(h)
    
    # Skip connection: Add input to output
    return residual + h  # Note: Dimensions must match!

def mlp_with_resblocks(x):
    # Initial projection (if input size != hidden_size)
    x = hk.Linear(128)(x)
    
    # Add residual blocks
    x = residual_block(x, hidden_size=128)
    x = residual_block(x, hidden_size=128)
    x = residual_block(x, hidden_size=128)
    x = residual_block(x, hidden_size=128)
    #x = residual_block(x, hidden_size=18)
    
    # Final output layer
    return hk.Linear(32)(x)  # Example output size

def normalize(X, norm_info):
    # Retrieve stored normalization values
    x_mean, delta_x = norm_info["mean_x"], norm_info["delta_x"] 
    X_scaled = 2*(X - x_mean) / delta_x 
    return X_scaled

#[0,1]
def normalize1(X,norm_info):
    # Retrieve stored normalization values
    x_mean, delta_x = norm_info["mean_x"], norm_info["delta_x"]
    X_scaled = (X - x_mean) / delta_x + 0.5
    return X_scaled

def denormalize(Y_scaled, norm_info):
    # Retrieve stored normalization values
    y_mean, delta_y = norm_info["mean_y"], norm_info["delta_y"]

    # Reverse normalization
    Y_original = Y_scaled*delta_y/2 + y_mean

    return Y_original 

#[0,1]
def denormalize1(Y_scaled, norm_info):
    # Retrieve stored normalization values
    y_mean, delta_y = norm_info["mean_y"], norm_info["delta_y"]

    # Reverse normalization
    Y_original = (Y_scaled - 0.5)*delta_y + y_mean

    return Y_original 
                
