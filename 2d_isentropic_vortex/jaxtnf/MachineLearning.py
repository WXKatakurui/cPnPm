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
    
    hidden_layer_sizes = [
        int(delta_neuros_max * (1 - (abs(i - mid) / mid) ** 2)) + input_size for i in range(n_layers)
    ]
    
    return hidden_layer_sizes

# Define an MLP with a parabolic distribution of neurons, dynamically based on the number of layers.
def parabolic_mlp(x, n_layers, max_neurons, input_size, output_size):

    # Generate layer sizes based on the parabolic distribution
    layer_sizes = generate_parabolic_layer_sizes(n_layers, max_neurons, input_size, output_size)
    

    # Define the MLP with dynamic layer sizes
    layers = []
    # Input layer (no activation function)
    #layers.append(hk.Linear(layer_sizes[0]))
    
    # Hidden layers
    for i in range(n_layers - 1):
        layers.append(hk.Linear(layer_sizes[i]))
        layers.append(jax.nn.relu)  # Activation function   jax.nn.sigmoid

    # Output layer (no activation function)
    layers.append(hk.Linear(layer_sizes[-1]))

    # Sequential model
    net = hk.Sequential(layers)
    return net(x)

def residual_block(x, hidden_size: int):  #, is_training: bool, dropout_rate: float = 0.1
    """Basic residual block with two linear layers and a skip connection."""
    # Save the input for the skip connection
    residual = x
    
    # First linear layer
    h = hk.Linear(hidden_size)(x)
    h = jax.nn.relu(h)
    #h = hk.dropout(hk.next_rng_key(), dropout_rate, h) if is_training else h
    
    h = hk.Linear(hidden_size)(x)
    h = jax.nn.relu(h)
    #h = hk.dropout(hk.next_rng_key(), dropout_rate, h) if is_training else h
    #
    # Second linear layer (no activation)
    h = hk.Linear(hidden_size)(h)
    
    # Skip connection: Add input to output
    return residual + h  # Note: Dimensions must match!


def mlp_with_resblocks(x): #is_training: bool = True
    # Initial projection (if input size != hidden_size)
    x = hk.Linear(64)(x)
    
    for _ in range(4):
        x = residual_block(x, hidden_size=64)
    
    # Final output layer
    return hk.Linear(64)(x)  # Example output size

def mlp_with_resblocks_v(x): # for volume terms
    # Initial projection (if input size != hidden_size)
    x = hk.Linear(64)(x)
    
    for _ in range(4):
        x = residual_block(x, hidden_size=64)
    
    # Final output layer
    return hk.Linear(64)(x)  # Example output size

def mlp_with_resblocks_f(x): # for surface terms
    # Initial projection (if input size != hidden_size)
    x = hk.Linear(64)(x)
    
    for _ in range(4):
        x = residual_block(x, hidden_size=64)
    
    # Final output layer
    return hk.Linear(48)(x)  # Example output size

def cnn_ml(x): # (3, 6, 6)
    x = jnp.transpose(x, (1, 2, 0))  # (6, 6, 3)

    # Step 1: (6,6,3) → (5,5,32)
    x = hk.Conv2D(output_channels=32, kernel_shape=2, stride=1, padding="VALID", name="conv1")(x)
    x = jax.nn.relu(x)

    # Step 2: (5,5,16) → (4,4,32)
    x = hk.Conv2D(output_channels=16, kernel_shape=2, stride=1, padding="VALID", name="conv2")(x)
    x = jax.nn.relu(x)

    # Step 4: (4,4,16) → (4,4,3)
    x = hk.Conv2D(output_channels=3, kernel_shape=1, stride=1, padding="SAME", name="conv_final")(x)

    # Final output: (H, W, C) → (C, H, W)
    x = jnp.transpose(x, (2, 0, 1))  # (3, 4, 4)
    return x

def cnn_batch(cnn, params, input_array):
    # vmaps over axis 0 (x), then axis 0 again (y)
    return jax.vmap(
        jax.vmap(lambda single_input: cnn.apply(params, single_input), in_axes=0),
        in_axes=0
    )(input_array)
    
@jax.jit
def normalize(X, norm_info):
    # Retrieve stored normalization values
    x_mean, delta_x = norm_info["mean_x"], norm_info["delta_x"] 
    X_scaled = 2*(X - x_mean) / delta_x 
    return X_scaled

#[0,1]
@jax.jit
def normalize1(X,norm_info):
    # Retrieve stored normalization values
    x_mean, delta_x = norm_info["mean_x"], norm_info["delta_x"]
    X_scaled = (X - x_mean) / delta_x + 0.5
    return X_scaled

@jax.jit
def denormalize(Y_scaled, norm_info):
    # Retrieve stored normalization values
    y_mean, delta_y = norm_info["mean_y"], norm_info["delta_y"]
    #print(Y_scaled.shape)

    # Reverse normalization
    Y_original = Y_scaled * delta_y/2 + y_mean
    
    
    return Y_original 

#[0,1]
@jax.jit
def denormalize1(Y_scaled, norm_info):
    # Retrieve stored normalization values
    y_mean, delta_y = norm_info["mean_y"], norm_info["delta_y"]

    # Reverse normalization
    Y_original = (Y_scaled - 0.5)*delta_y + y_mean

    return Y_original 
                
