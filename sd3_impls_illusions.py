### Impls of the SD3 core diffusion model and VAE

import math
import re

import einops
from safetensors import safe_open
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import numpy as np
import torch.nn as nn

from dit_embedder import ControlNetEmbedder
from sd3_mmditx_illusions import MMDiTX
from typing import Tuple

'''
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy
'''

from sd3_helpers import augment_latent, merge_latents, apply_highpass, apply_lowpass


#################################################################################################
### Samplers
#################################################################################################


def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    return x[(...,) + (None,) * dims_to_append]


def to_d(x, sigma, denoised):
    """Converts a denoiser output to a Karras ODE derivative."""
    return (x - denoised) / append_dims(sigma, x.ndim)


@torch.no_grad()
@torch.autocast("cuda", dtype=torch.float16)
def sample_euler(
    model,
    x,
    conditioning_a,
    conditioning_b,
    sigmas,
    method,
    method_param,
    illusion_type,
    illusion_param,
    extra_args=None,
    SD3Inferencer=None,
    SD3LatentFormat=None):
    """Implements Algorithm 2 (Euler steps) from Karras et al. (2022)."""
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])

    latent_history = []


    for i in tqdm(range(len(sigmas) - 1)):
        sigma_hat = sigmas[i]

        # Process orientation A
        extra_args["cond"] = conditioning_a
        features_a = model(x, sigma_hat * s_in, **extra_args)
        if (i % 10 == 0):
            latent_history.append(features_a.detach().clone())
        
        # Process orientation B
        extra_args["cond"] = conditioning_b

        # Hybrid Image Illusions
        if method == "frequency":

            kernel_size = math.ceil(illusion_param * 5) # Five times the base sigma avoids edge fragments. See GuassionPlot for more info
            features_a = apply_highpass(features_a, sigma=illusion_param, kernel_size=kernel_size)
            features_b = model(x, sigma_hat * s_in, **extra_args)
            features_b = apply_lowpass(features_b, sigma=illusion_param, kernel_size=kernel_size)


        # Augmented Image Illusions
        else:
            x_transformed = augment_latent(
                latent=x,
                illusion=illusion_type,
                illusion_param=illusion_param
            )
            features_b = model(x_transformed, sigma_hat * s_in, **extra_args)
            features_b = augment_latent(
                latent=features_b,
                illusion=-illusion_type,
                illusion_param=illusion_param
            )
        
        #latent_history.append(features_b.detach().clone())

        # Handle alternating method parameter
        if method == "alternate":
            method_param = i
        
        # Merge outputs
        denoised = merge_latents(
            denoised_a=features_a, 
            denoised_b=features_b,
            method=method, 
            method_param=method_param,
        )

        d = to_d(x, sigma_hat, denoised)
        dt = sigmas[i + 1] - sigma_hat
        # Euler method
        x = x + d * dt
    return x, latent_history

@torch.no_grad()
@torch.autocast("cuda", dtype=torch.float16)
def sample_dpmpp_2m(
    model,
    x,
    conditioning_a,
    conditioning_b,
    sigmas,
    method,
    method_param,
    illusion_type,
    illusion_param,
    extra_args=None,
    SD3Inferencer=None,
    SD3LatentFormat=None):
    """
    DPM-Solver++(2M) that creates true orientation-dependent illusions.
    The key is to make the same latent space naturally decode to different 
    interpretations based on orientation, rather than averaging two separate images.
    
    Args:
        model: The diffusion model
        noise: Initial noise latent
        conditioning_a: Conditioning for primary orientation
        conditioning_b: Conditioning for flipped orientation
        sigmas: Noise schedule
        flip_fn: Function to flip latents
        guidance_scale: Classifier-free guidance scale
        illusion_strength: How strongly to enforce orientation-dependent features
        extra_args: Additional arguments for the model
    """

    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
        
    old_denoised = None
    latent_history = []

    for i in tqdm(range(len(sigmas) - 1)):
        
        # Process orientation A
        extra_args["cond"] = conditioning_a
        features_a = model(x, sigmas[i] * s_in, **extra_args)
        if (i % 10 == 0):
            latent_history.append(features_a.detach().clone())
        
        # Process orientation B
        extra_args["cond"] = conditioning_b

        # Hybrid Image Illusions
        if method == "frequency":

            kernel_size = math.ceil(illusion_param * 5) # Five times the base sigma avoids edge fragments. See GuassionPlot for more info
            features_a = apply_highpass(features_a, sigma=illusion_param, kernel_size=kernel_size)
            features_b = model(x, sigmas[i] * s_in, **extra_args)
            features_b = apply_lowpass(features_b, sigma=illusion_param, kernel_size=kernel_size)


        # Augmented Image Illusions
        else:
            x_transformed = augment_latent(
                latent=x,
                illusion=illusion_type,
                illusion_param=illusion_param
            )
            features_b = model(x_transformed, sigmas[i] * s_in, **extra_args)
            features_b = augment_latent(
                latent=features_b,
                illusion=-illusion_type,
                illusion_param=illusion_param
            )
        
        #latent_history.append(features_b.detach().clone())

        # Handle alternating method parameter
        if method == "alternate":
            method_param = i
        
        # Merge outputs
        denoised = merge_latents(
            denoised_a=features_a, 
            denoised_b=features_b,
            method=method, 
            method_param=method_param,
        )
        
        # Calculate timesteps
        t, t_next = t_fn(sigmas[i]), t_fn(sigmas[i + 1])
        h = t_next - t

        # Update latents
        if old_denoised is None or sigmas[i + 1] == 0:
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised
        else:
            h_last = t - t_fn(sigmas[i - 1])
            r = h_last / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised_d
        
        old_denoised = denoised
    
    return x, latent_history