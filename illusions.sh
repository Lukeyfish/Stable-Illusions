#!/bin/bash
# Script to run sd3_infer_illusions.py with predefined arguments

# Define variables
PROMPT_A="prompts/prompt_a.txt"
INIT_IMAGE_A="input_images/JAMES_CROPPED.jpg"
PROMPT_B="prompts/prompt_b.txt"
INIT_IMAGE_B="input_images/EMMY_CROPPED.jpg"
MODEL="models/sd3.5_medium.safetensors"
STEPS=30            # Number of steps to be used
CFG=7.5             # Classifier free guidance scale
VERBOSE="True"      # Verbose (for debugging)
DENOISE=1.0         # Number of denoising steps (1.0 is all, 0.0 is none)
SCHEDULER="linear"  # Sigma scheduler, (linear, quadratic, cosine, sigmoid, logarithmic, custom)

ILLUSION_TYPE="1"   # 90°, 180°, 270°, 1 for flip, 2 for auxetic squares
ILLUSION_PARAM="3"  # Paramater for altering illusion (Auxetic Squares(default=4), Hybrid(default=2))
METHOD="frequency"       # Method for latent combination (mean, alternate, spatial_attention, channel_attention, dual_attention, frequency)

METHOD_PARAM="0.8"  # Specific param required depending on method, value excluded if not needed:
#     mean:       (Closer to PROMPT_A) 0.0 <<<<<<< 0.5 (default) >>>>>>> 1.0 (closer to PROMPT_B)

# CLOSE=A, FAR=B
# A small sigma => low freq is easier to see
# B larger sigma => high freq easier to see

SEEDTYPE="fixed"    # rand, roll, or fixed for replication
SEED=23
SKIPLAYERCFG="True" # if True, potentially better struture and anatomy coherency from SD3.5-Medium

    #--init_image_a "$INIT_IMAGE_A" \
    #--init_image_b "$INIT_IMAGE_B" \

# Run the Python script with the arguments
python3 sd3_infer_illusions.py \
    --prompt_a "$PROMPT_A" \
    --prompt_b "$PROMPT_B" \
    --model "$MODEL" \
    --seed_type "$SEEDTYPE" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --cfg "$CFG" \
    --denoise "$DENOISE" \
    --skip_layer_cfg "$SKIPLAYERCFG" \
    --verbose "$VERBOSE" \
    --method "$METHOD" \
    --method_param "$METHOD_PARAM" \
    --scheduler "$SCHEDULER" \
    --illusion_type "$ILLUSION_TYPE" \
    --illusion_param "$ILLUSION_PARAM" \