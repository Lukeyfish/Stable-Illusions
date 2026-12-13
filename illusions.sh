#!/bin/bash
# Script to run sd3_infer_illusions.py with predefined arguments

# Define variables
PROMPT_A="prompts/prompt_a.txt"
#INIT_IMAGE_A="input_images/HR.png"
PROMPT_B="prompts/prompt_b.txt"
#INIT_IMAGE_B="input_images/DNN.png"
MODEL="models/models/sd3.5_medium.safetensors"
#MODEL="models/sd3.5_large.safetensors"
#VAE="models/extracted_vae.safetensors"
STEPS=40            # Number of steps to be used
CFG=7.5             # Classifier free guidance scale
VERBOSE="True"      # Verbose (for debugging)
DENOISE=1.0         # Number of denoising steps (1.0 is all, 0.0 is none)
SCHEDULER="sigmoid"  # Sigma scheduler, (linear, quadratic, cosine, sigmoid, logarithmic, custom)

ILLUSION_TYPE="scramble"   # 90, 180, 270, auxetic, hybrid, scramble, puzzle
ILLUSION_PARAM="4"  # Special paramater for altering illusion
                    # Auxetic Squares: Param is number of square divisions, must be factor of 128 to avoid edge errors. Default = 4
                    # Hybrid: Param is sigma value controlling high frequency detail amount. Default = 2
                    
METHOD="confidence_adaptive"       # Method for latent combination (mean, alternate, spatial_attention, channel_attention, dual_attention, frequency)

METHOD_PARAM="0.5"  # Specific param required depending on method:
#     mean:       (Closer to PROMPT_A) 0.0 <<<<<<< 0.5 (default) >>>>>>> 1.0 (closer to PROMPT_B)

# CLOSE=A, FAR=B
# A small sigma => low freq is easier to see
# B larger sigma => high freq easier to see

SEEDTYPE="fixed"    # rand, roll, or fixed for replication
SEED=42
SKIPLAYERCFG="True" # if True, potentially better struture and anatomy coherency from SD3.5-Medium

#SAMPLER="dpmpp_2m"
SAMPLER="euler"

# Resolution of > 1MP works best, can go down to 256x256. (HEIGHT x WIDTH > 1,000,000(1MP))
# 1024, 1152, 1440
HEIGHT=1024
WIDTH=1024



#SHIFT=4.5

# DEBUG ONLY, SKIPS TOKENIZER LOADING FOR FASTER MODEL LOADING
LOAD_TOKENIZERS=True
#    

#    --init_image_a "$INIT_IMAGE_A" \
#    --init_image_b "$INIT_IMAGE_B" \

# Run the Python script with the arguments
python3 sd3_infer_illusions.py \
    --prompt_a "$PROMPT_A" \
    --prompt_b "$PROMPT_B" \
    --model "$MODEL" \
    --seed_type "$SEEDTYPE" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --sampler "$SAMPLER" \
    --cfg "$CFG" \
    --denoise "$DENOISE" \
    --skip_layer_cfg "$SKIPLAYERCFG" \
    --verbose "$VERBOSE" \
    --method "$METHOD" \
    --method_param "$METHOD_PARAM" \
    --scheduler "$SCHEDULER" \
    --illusion_type "$ILLUSION_TYPE" \
    --illusion_param "$ILLUSION_PARAM" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --load_tokenizers "$LOAD_TOKENIZERS" \
    --vae "$VAE" \
#    --shift "$SHIFT" \