import torch
from PIL import Image
import numpy as np
from safetensors import safe_open

# Assuming the VAE class and related functions are already defined in the provided code
from sd3_infer_illusions import VAE, SD3LatentFormat

from sd3_helpers import augment_latent, apply_highpass, apply_lowpass, calculate_clip_score

import matplotlib.pyplot as plt

import clip


# Constants
VAE_MODEL_PATH = "models/sd3.5_medium.safetensors"  # Path to your VAE model
#VAE_MODEL_PATH = "models/diffusion_pytorch_model.safetensors"  # Path to your VAE model

IMAGE_PATH_1 = "input_images/redpanda.jpg"  # Path to the input image
IMAGE_PATH_2 = "input_images/duck.png"
OUTPUT_IMAGE_PATH = "input_images/redpanda_VAE_flipped.jpg"  # Path to save the output image

def load_vae(model_path):
    """Load the VAE model from the given path."""
    vae = VAE(model_path, dtype=torch.float16)
    return vae

def vae_encode_image(vae, image):
    """Encode an image into a latent representation using the VAE."""

    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    image_np = np.array(image).astype(np.float32) / 255.0
    image_np = np.moveaxis(image_np, 2, 0)
    batch_images = np.expand_dims(image_np, axis=0).repeat(1, axis=0)
    image_torch = torch.from_numpy(batch_images).cuda()
    image_torch = 2.0 * image_torch - 1.0  # Normalize to [-1, 1]
    
    vae.model = vae.model.cuda()
    latent = vae.model.encode(image_torch)
    #vae.model = vae.model.cpu()
    
    return latent

def vae_decode_latent(vae, latent):
    """Decode a latent representation back into an image using the VAE."""
    latent = latent.detach()
    vae.model = vae.model.cuda()
    image = vae.model.decode(latent)
    image = image.float()
    vae.model = vae.model.cpu()
    
    image = torch.clamp((image + 1.0) / 2.0, min=0.0, max=1.0)[0]
    decoded_np = 255.0 * np.moveaxis(image.cpu().numpy(), 0, 2)
    decoded_np = decoded_np.astype(np.uint8)
   # out_image = Image.fromarray(decoded_np)
    
    return decoded_np


def main():
    # Load the VAE model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, clip_preprocess = clip.load('ViT-B/32')

    image = Image.open(IMAGE_PATH_1).convert("RGB")

    preprocessed_image = clip_preprocess(image).unsqueeze(0).to(device)  # Add batch dimension and move to device

    # Encode the image
    with torch.no_grad():
        image_features = clip_model.encode_image(preprocessed_image)
        image_features /= image_features.norm(dim=-1, keepdim=True)  # Normalize

    # Prepare the text
    text_prompt = "a photo of a red panda"
    text_tokens = clip.tokenize([text_prompt]).to(device)  # Tokenize and move to device

    # Encode the text
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)  # Normalize

    # Calculate the CLIP score (cosine similarity)
    clip_score = torch.matmul(image_features, text_features.T).item()

    print(f"CLIP Score: {clip_score}")

    breakpoint()
    
    vae = load_vae(VAE_MODEL_PATH)
    
    # Encode the input image into a latent representation
    latent_vae = vae_encode_image(vae, IMAGE_PATH_1).half().cuda()
    latent_vae2 = vae_encode_image(vae, IMAGE_PATH_2).half().cuda()

    low_pass = apply_lowpass(latent_vae, 4, 40)
    high_pass = apply_highpass(latent_vae2, 4, 40)

    low_output_image = vae_decode_latent(vae, low_pass)
    high_output_image = vae_decode_latent(vae, high_pass)

    breakpoint()

    # Combine the images
    image = np.clip(low_output_image + high_output_image, 0, 255).astype(np.uint8)
    out_image = Image.fromarray(image)

    out_image.save("visuals/hybrid/combined.png")

    #print(f"Image saved to {OUTPUT_IMAGE_PATH}")

if __name__ == "__main__":
    main()