import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
import clip
import os
import datetime
import re
import torch.nn.functional as F
import numpy as np
import json
import math
from scipy.ndimage import map_coordinates


def calculate_clip_score(sample, prompt, clip_model, preprocess):
    """
    Calculate the CLIP score between an image and a text prompt.
    
    Args:
        image_path (str): Path to the image file
        prompt (str): Text prompt to compare against
        clip_model: Pre-loaded CLIP model (clip_g or clip_l)
        preprocess: CLIP model's preprocessing transform
    
    Returns:
        float: CLIP similarity score between the image and text
    """
    
        # Preprocess the image and tokenize the text
    image_input = preprocess(sample).unsqueeze(0)
    text_input = clip.tokenize([prompt])
    
    # Move the inputs to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_input = image_input.to(device)
    text_input = text_input.to(device)
    clip_model = clip_model.to(device)
    
    # Generate embeddings for the image and text
    with torch.no_grad():
        image_features = clip_model.encode_image(image_input)
        text_features = clip_model.encode_text(text_input)
    
    # Normalize the features
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    
    # Calculate the cosine similarity to get the CLIP score
    clip_score = torch.matmul(image_features, text_features.T).item()
    
    return clip_score


def save_parameters_to_file(out_dir, params_dict):
    """
    Save all parameters to a text file in the output directory.
    
    Args:
        out_dir (str): Output directory path
        params_dict (dict): Dictionary of parameters from locals()
    """
    
    
    # Create parameters log file path
    params_file = os.path.join(out_dir, "parameters.txt")
    
    # Filter out internal variables and None values
    filtered_params = {
        k: str(v) if v is not None else "None"
        for k, v in params_dict.items()
        if not k.startswith('_') and k != 'kwargs' and k != 'out_dir'
    }
    
    # Write parameters to file
    with open(params_file, "w") as f:
        # Write timestamp header
        f.write(f"Generation Parameters - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n\n")
        
        # Write each parameter
        for key, value in sorted(filtered_params.items()):
            f.write(f"{key}: {value}\n")
            
    return params_file

def sanitize_filename(text):
    return re.sub(r"[^\w\-\.]+", "_", text)

def generate_outdir_name(prompts, steps, cfg):
    prompt_part = sanitize_filename(prompts[0])[:30] + sanitize_filename(prompts[1])[:30]  # Limit prompt part for readability
    timestamp = datetime.datetime.now().strftime("_%Y-%m-%dT%H-%M-%S")
    return os.path.join(f"{prompt_part}_s{steps}_cfg{cfg}{timestamp}")

def generate_filename(out_dir, prompts, step):
    prompt_part = sanitize_filename(prompts[0])[:30] + sanitize_filename(prompts[1])[:30]
    return os.path.join(out_dir, f"{prompt_part}_{step:06d}.png")

def merge_latents(denoised_a, denoised_b, method="mean", method_param=0.5):
    """
    Merge denoised outputs using various methods
    
    Args:
        denoised_a: First orientation output
        denoised_b: Second orientation output
        method: Merging strategy
        **kwargs: Additional arguments for specific methods
    """
    if method == "mean":
        weighted_mean = method_param
        denoised = ((1 - weighted_mean) * denoised_a) + (weighted_mean * denoised_b)
        return denoised
    
    elif method == "features":
        # Find shared and orientation-dependent features
        shared_features = (denoised_a + denoised_b) / 2
        orientation_features_a = denoised_a - shared_features
        orientation_features_b = denoised_b - shared_features
        
        # Create orientation-dependent denoised result
        denoised = shared_features + method_param * (orientation_features_a - orientation_features_b)

        return denoised
    
    elif method == "alternate":
        iteration = method_param
        return denoised_a if iteration % 2 == 0 else denoised_b

    elif method == "channel_attention":
        attention = torch.sigmoid(
            F.adaptive_avg_pool2d(denoised_a, 1) + 
            F.adaptive_avg_pool2d(denoised_b, 1)
        )
        return attention * denoised_a + (1 - attention) * denoised_b
    
    elif method == "spatial_attention":
        # Compute spatial attention maps
        a_pool = torch.mean(denoised_a, dim=1, keepdim=True)
        b_pool = torch.mean(denoised_b, dim=1, keepdim=True)
        
        attention = torch.sigmoid(torch.cat([a_pool, b_pool], dim=1))
        attention = F.softmax(attention, dim=1)
        
        return attention[:, 0:1] * denoised_a + attention[:, 1:2] * denoised_b
    
    elif method == "dual_attention":
        # Channel attention 
        channel_attn = torch.sigmoid(
            F.adaptive_avg_pool2d(denoised_a, 1) +
            F.adaptive_avg_pool2d(denoised_b, 1)
        )
        
        # Spatial attention
        max_pool = torch.max(denoised_a + denoised_b, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(denoised_a + denoised_b, dim=1, keepdim=True)
        spatial_attn = torch.sigmoid(max_pool + avg_pool)
        
        # Combine both attentions
        result = channel_attn * spatial_attn * denoised_a + (1 - channel_attn * spatial_attn) * denoised_b
        return result
    
    elif method == "weighted_dual_attention":
        # Channel attention 

        # Channel attention
        channel_attn_a = torch.sigmoid(F.adaptive_avg_pool2d(denoised_a, 1))
        channel_attn_b = torch.sigmoid(F.adaptive_avg_pool2d(denoised_b, 1))
        
        # Spatial attention
        max_pool = torch.max(denoised_a + denoised_b, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(denoised_a + denoised_b, dim=1, keepdim=True)
        spatial_attn = torch.sigmoid(max_pool + avg_pool)

        # Combine channel and spatial attention
        attention_a = channel_attn_a * spatial_attn
        attention_b = channel_attn_b * spatial_attn
        
        # Combine both attentions
        denoised = (((1-method_param) + 0.5) * attention_a * denoised_a) + ((method_param + 0.5) * attention_b * denoised_b)
        return denoised
    

    
    
    elif method == "pyramid_attention":
        """
        Multi-scale attention using different pooling sizes
        """
        # Multiple scales of pooling
        attn_1 = F.adaptive_avg_pool2d(denoised_a + denoised_b, 1)
        attn_2 = F.adaptive_avg_pool2d(denoised_a + denoised_b, 2)
        attn_4 = F.adaptive_avg_pool2d(denoised_a + denoised_b, 4)
        
        # Upsample all to original size
        attn_2 = F.interpolate(attn_2, size=denoised_a.shape[2:])
        attn_4 = F.interpolate(attn_4, size=denoised_a.shape[2:])
        
        # Combine multi-scale attention
        attention = torch.sigmoid(attn_1 + attn_2 + attn_4)
        
        return attention * denoised_a + (1 - attention) * denoised_b

        
    elif method == "interpolation":
        alpha = method_param
        # Spherical linear interpolation using vector_norm
        dot_product = (denoised_a * denoised_b).sum(dim=(1, 2, 3), keepdim=True)
        denoised_a_norm = torch.linalg.vector_norm(denoised_a, dim=(1, 2, 3), keepdim=True)
        denoised_b_norm = torch.linalg.vector_norm(denoised_b, dim=(1, 2, 3), keepdim=True)
        
        # Normalize vectors before computing angle
        denoised_a_normalized = denoised_a / (denoised_a_norm + 1e-8)
        denoised_b_normalized = denoised_b / (denoised_b_norm + 1e-8)
        cos_omega = (denoised_a_normalized * denoised_b_normalized).sum(dim=(1, 2, 3), keepdim=True).clamp(-1, 1)
        omega = torch.acos(cos_omega)
        sin_omega = torch.sin(omega)
        
        # Handle case where vectors are nearly parallel
        if sin_omega.abs().item() < 1e-6:
            return alpha * denoised_a + (1 - alpha) * denoised_b
            
        return (torch.sin((1 - alpha) * omega) / sin_omega) * denoised_a + \
               (torch.sin(alpha * omega) / sin_omega) * denoised_b

    
    elif method == "frequency":
        """
        Merge high and low frequency components with proper balancing.
        balance: Controls relative strength of high vs low frequencies (0.5 = equal)
        """
        # Normalize the amplitudes
        high_freq = denoised_a / (denoised_a.std() + 1e-8)
        low_freq = denoised_b / (denoised_b.std() + 1e-8)
        
        # Merge with balancing
        #merged = denoised_a + denoised_b
        merged = (1 - method_param) * high_freq + method_param * low_freq
        
        return merged

    else:
        raise ValueError(f"Unknown combination method: {method}")

def compute_entropy(x):
    # Flatten spatial dimensions
    x_flat = x.view(x.shape[0], x.shape[1], -1)  # Shape: [1, 16, 128*128]
    
    # Compute probability distribution
    prob = torch.softmax(x_flat, dim=-1)
    
    # Compute entropy
    entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=-1, keepdim=True)  # Shape: [1, 16, 1]
    return entropy.unsqueeze(-1)  # Shape: [1, 16, 1, 1]


def normalize_features(x):
    mean = torch.mean(x, dim=[2, 3], keepdim=True)
    std = torch.std(x, dim=[2, 3], keepdim=True)
    return (x - mean) / (std + 1e-8)
    
def rotate_image_tiles(img, num_divisions=4, inverse=False):
    """
    Loads an image, splits it into tiles, rotates them in a checkered pattern, and saves the result.
    
    Args:
        img(PIL image): input image to be rotated
        num_divisions (int): Number of divisions in both x and y directions
        inverse (bool): If True, reverses the rotation direction pattern
    """
 
    
    # Calculate tile dimensions
    tile_size = 1024 // num_divisions
    
    # Create new image for output
    output_img = Image.new(img.mode, img.size)
    
    # Process each tile
    for x in range(num_divisions):
        for y in range(num_divisions):
            # Extract tile
            left = x * tile_size
            top = y * tile_size
            right = left + tile_size
            bottom = top + tile_size
            
            tile = img.crop((left, top, right, bottom))
            
            # Rotate based on position
            if (x + y) % 2 == 0:
                tile = tile.rotate(-90 if inverse else 90)
            else:
                tile = tile.rotate(90 if inverse else -90)
            
            # Place rotated tile back
            output_img.paste(tile, (left, top))
    
    return output_img

    
def rotate_latent_tiles(latent, inverse=False, num_divisions=4):
        
        batch_size, channels, height, width = latent.shape
        tile_size = width // num_divisions
        tiles_x = width // tile_size
        tiles_y = height // tile_size
        
        output = torch.zeros_like(latent)
        
        for b in range(batch_size):
            for x in range(tiles_x):
                for y in range(tiles_y):
                    tile = latent[b:b+1, :, y*tile_size:(y+1)*tile_size, x*tile_size:(x+1)*tile_size]
                    

                    # Flips tiles depending on needed orientation
                    if (x + y) % 2 == 0:
                        tile = tile.rot90(-1 if inverse else 1, [2, 3])
                    else:
                        tile = tile.rot90(1 if inverse else -1, [2, 3])
                    
                    output[b:b+1, :, y*tile_size:(y+1)*tile_size, x*tile_size:(x+1)*tile_size] = tile
        
        return output

def scramble_latent_tiles(latent, num_divisions=4, mapping_file="tile_mapping.json", inverse=False, provided_mapping=None):
    """
    Divides an latent into NxN grid and randomly places the tiles.
    Can use a provided mapping or generate a new one, and can reverse the process.
    
    Args:
        latent (torch.Tensor): Input latent tensor of shape [batch_size, channels, height, width]
        num_divisions (int): Number of divisions for both height and width (N in NxN grid)
        mapping_file (str): File to save/load the tile mapping
        inverse (bool): If True, reverses the scrambling process
        provided_mapping (dict): Optional predefined mapping to use instead of generating random one
        
    Returns:
        torch.Tensor: Scrambled or unscrambled latent
        dict: The mapping used for the transformation
    """
    batch_size, channels, height, width = latent.shape
    tile_size = width // num_divisions
    total_tiles = num_divisions * num_divisions
    
    # Create output tensor
    output = torch.zeros_like(latent)
    
    # Generate or load mapping
    if inverse and os.path.exists(mapping_file):
        with open(mapping_file, 'r') as f:
            mapping = json.load(f)
        # Invert the mapping for reverse process
        mapping = {int(v): int(k) for k, v in mapping.items()}
    elif provided_mapping is not None:
        mapping = provided_mapping
    else:
        # Generate random mapping
        positions = list(range(total_tiles))
        np.random.shuffle(positions)
        mapping = {i: pos for i, pos in enumerate(positions)}
        # Save mapping to file
        with open(mapping_file, 'w') as f:
            json.dump(mapping, f)
    
    # Process each tile
    for b in range(batch_size):
        for tile_idx in range(total_tiles):
            # Calculate current tile position
            curr_y = (tile_idx // num_divisions) * tile_size
            curr_x = (tile_idx % num_divisions) * tile_size
            
            # Calculate target position from mapping
            target_idx = mapping[tile_idx]
            target_y = (target_idx // num_divisions) * tile_size
            target_x = (target_idx % num_divisions) * tile_size
            
            # Extract and place tile
            if inverse:
                # When reversing, we take from target and place in current
                tile = latent[b:b+1, :, 
                           target_y:target_y+tile_size, 
                           target_x:target_x+tile_size]
                output[b:b+1, :, 
                      curr_y:curr_y+tile_size, 
                      curr_x:curr_x+tile_size] = tile
            else:
                # When scrambling, we take from current and place in target
                tile = latent[b:b+1, :, 
                           curr_y:curr_y+tile_size, 
                           curr_x:curr_x+tile_size]
                output[b:b+1, :, 
                      target_y:target_y+tile_size, 
                      target_x:target_x+tile_size] = tile
    
    return output, mapping



def gaussian_blur_3d(x: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    """
    Apply Gaussian blur to latent tensors of shape [B, C, H, W].
    Blur is applied spatially (HxW) for each channel.
    No resolution-based scaling.
    """
    # Ensure kernel size is odd
    kernel_size = kernel_size + (1 - kernel_size % 2)
    
    # Create 1D Gaussian kernel
    coords = torch.arange(kernel_size, device=x.device).float() - (kernel_size - 1) / 2
    gaussian = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d = gaussian / (gaussian.sum() + 1e-6)  # Normalize and add epsilon         # MAYBE REMOVE?
        
    # Create 2D kernel
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size)
    kernel_2d = kernel_2d.to(dtype=x.dtype, device=x.device)
    
    # Pad the input
    pad_size = kernel_size // 2
    padded = F.pad(x, (pad_size, pad_size, pad_size, pad_size), mode='reflect')
    
    # Apply to all channels at once
    # This handles all 16 channels in parallel
    return F.conv2d(padded, kernel_2d.repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])

def apply_lowpass(x: torch.Tensor, sigma: float = 4.0, kernel_size: int = 33) -> torch.Tensor:
    """Apply low-pass filter to input tensor."""
    return gaussian_blur_3d(x, kernel_size, sigma)

def apply_highpass(x: torch.Tensor, sigma: float = 1.5, kernel_size: int = 33) -> torch.Tensor:
    """Apply high-pass filter to input tensor."""
    blurred = gaussian_blur_3d(x, kernel_size, sigma)
    return x - blurred

def ripple_effect(tensor, amplitude=20, wavelength=50, reverse=False):
    """
    Apply a ripple effect to a tensor of shape [1, 16, 128, 128] along the spatial dimensions.
    
    Args:
        tensor (torch.Tensor): Input tensor of shape [1, 16, 128, 128]
        amplitude (float): Amplitude of the ripple
        wavelength (float): Wavelength of the ripple
        reverse (bool): If True, applies the inverse ripple effect
    
    Returns:
        torch.Tensor: Transformed tensor of the same shape
    """
    device = tensor.device
    batch_size, channels, height, width = tensor.shape
    
    # Create coordinate grids
    y, x = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing='ij'
    )
    
    # Calculate displacement
    if reverse:
        amplitude = -amplitude  # Invert the amplitude for reverse effect
        
    x_ripple = x + amplitude * torch.sin(2 * torch.pi * y / wavelength)
    y_ripple = y + amplitude * torch.sin(2 * torch.pi * x / wavelength)
    
    # Normalize coordinates to [-1, 1] range for grid_sample
    x_ripple = 2 * (x_ripple / (width - 1)) - 1
    y_ripple = 2 * (y_ripple / (height - 1)) - 1
    
    # Stack coordinates into sampling grid
    grid = torch.stack([x_ripple, y_ripple], dim=-1)
    grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1)
    
    # Process each channel independently
    output = []
    for c in range(channels):
        channel_data = tensor[:, c:c+1]  # Keep batch dimension
        transformed = F.grid_sample(
            channel_data, 
            grid,
            mode='bilinear',
            padding_mode='reflection',
            align_corners=True
        )
        output.append(transformed)
    
    # Combine all channels
    return torch.cat(output, dim=1)

def create_circle_mask(size, radius_ratio, device='cuda'):
    """Create a circular mask tensor."""
    center = size // 2
    radius = int(min(size, size) * radius_ratio)
    #print(f"radius: {radius}, center: {center}")
    
    y, x = torch.meshgrid(torch.arange(size, device=device, dtype=torch.float32), 
                         torch.arange(size, device=device, dtype=torch.float32),
                         indexing='ij')
    
    dist_from_center = torch.sqrt((x - center) ** 2 + (y - center) ** 2)
    mask = (dist_from_center <= radius).float()
    
    return mask, radius, center

def apply_circle_effect(tensor, radius_ratio, reverse=False):
    """
    Apply circular rotation effect to a tensor of shape [1, 16, 128, 128].
    
    Args:
        tensor (torch.Tensor): Input tensor of shape [1, 16, 128, 128] on GPU
        radius_ratio (float): Ratio of radius to minimum dimension
        reverse (bool): If True, applies the reverse transformation
        
    Returns:
        torch.Tensor: Transformed tensor of same shape on GPU
    """
    assert tensor.shape[-1] == tensor.shape[-2], "Height and width must be equal"
    batch_size, channels, height, width = tensor.shape
    
    # Create the circular mask
    mask, radius, center = create_circle_mask(height, radius_ratio, tensor.device)
    
    # Expand mask for broadcasting
    mask = mask.unsqueeze(0).unsqueeze(0)  # Shape: [1, 1, H, W]
    
    # Create result tensor
    result = tensor.clone()
    
    # Calculate rotation angle (180 degrees if not reverse, -180 if reverse)
    angle = -math.pi if not reverse else math.pi
    
    # Create rotation matrix
    cos_theta = torch.cos(torch.tensor(angle, device=tensor.device, dtype=torch.float32))
    sin_theta = torch.sin(torch.tensor(angle, device=tensor.device, dtype=torch.float32))
    rotation_matrix = torch.tensor([
        [cos_theta, -sin_theta],
        [sin_theta, cos_theta]
    ], device=tensor.device, dtype=torch.float32)
    
    # Create coordinate grid
    y, x = torch.meshgrid(
        torch.arange(height, device=tensor.device, dtype=torch.float32),
        torch.arange(width, device=tensor.device, dtype=torch.float32),
        indexing='ij'
    )
    
    # Center coordinates
    x = x - center
    y = y - center
    
    # Apply rotation
    coords = torch.stack([x, y], dim=-1)  # [H, W, 2]
    rotated_coords = torch.matmul(coords.view(-1, 2), rotation_matrix)
    rotated_coords = rotated_coords.view(height, width, 2)
    
    # Move coordinates back
    rotated_x = rotated_coords[..., 0] + center
    rotated_y = rotated_coords[..., 1] + center
    
    # Create sampling grid for grid_sample
    grid_x = (rotated_x / (width - 1)) * 2 - 1
    grid_y = (rotated_y / (height - 1)) * 2 - 1
    grid = torch.stack([grid_x, grid_y], dim=-1)
    
    # Apply transformation channel-wise
    for c in range(channels):
        channel_data = tensor[:, c:c+1]
        rotated_channel = torch.nn.functional.grid_sample(
            channel_data,
            grid.unsqueeze(0),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )
        result[:, c:c+1] = torch.where(mask > 0, rotated_channel, tensor[:, c:c+1])
    
    return result
    
def augment_latent(latent: torch.Tensor, illusion: int = 0, illusion_param: int = 4) -> torch.Tensor:
    """
    Flips or rotates a latent tensor based on the specified illusion type.
    
    Args:
        latent (torch.Tensor): Input tensor of shape [batch_size, channels, height, width]
        illusion (int): Augmentation type 
            - 0, 90, 180, -90, -180, or -270 is rotation
            - 1 is for auxetic rotating squares
    
    Returns:
        torch.Tensor: Flipped/rotated tensor with same shape as input
    
    Example:
        For a tensor of shape [1, 16, 128, 128]:
        - Vertical/horizontal flips will operate on the 128x128 spatial dimensions
        - Rotations preserve the batch and channel dimensions
    """

    mapping = {0: 15, 1: 14, 2: 13, 3: 12, 4: 11, 5: 10, 6: 9, 7: 8,
                     8: 7, 9: 6, 10: 5, 11: 4, 12: 3, 13: 2, 14: 1, 15: 0}
    # Verify input has 4 dimensions
    if len(latent.shape) != 4:
        raise ValueError(f"Expected 4D tensor [batch, channels, height, width], got shape {latent.shape}")
    
    # Auxetic Rotating Squares
    elif illusion == 1:
        return rotate_latent_tiles(latent=latent, inverse=False, num_divisions=illusion_param)
    elif illusion == -1:
        return rotate_latent_tiles(latent=latent, inverse=True, num_divisions=illusion_param)
    
    # Random Tile Mixing
    elif illusion == 2:
        return scramble_latent_tiles(latent=latent, num_divisions=illusion_param, inverse=False, provided_mapping=mapping)
    elif illusion == -2:
        return scramble_latent_tiles(latent=latent, num_divisions=illusion_param, inverse=True, provided_mapping=mapping)
    
    # Ripple Effet
    elif illusion == 3:
        return ripple_effect(latent, reverse=False)
    elif illusion == -3:
        return ripple_effect(latent, reverse=True)
    
    # Inner Circle Rotation:
    elif illusion == 4:
        return apply_circle_effect(latent, illusion_param, False)
    elif illusion == -4:
        return apply_circle_effect(latent, illusion_param, True)

    # Rotations
    if illusion in {0, 180, -180}:
        return torch.rot90(latent, k=abs(illusion) // 90, dims=(2, 3))  # Rotate 0, 180
    elif illusion in {90, -270}:
        return torch.rot90(latent, k=1, dims=(2, 3))  # Rotate counter-clockwise
    elif illusion in {270, -90}:
        return torch.rot90(latent, k=3, dims=(2, 3))  # Rotate clockwise
    
    # Handle arbitrary rotation values
    else:
        # Round to nearest 90 illusions
        rounded_illusion = round(illusion / 90) * 90
        if rounded_illusion == 360 or rounded_illusion == -360:
            rounded_illusion = 0
        print(f"Warning: Illusion {illusion} rounded to {rounded_illusion}")
        return augment_latent(latent, rounded_illusion)
    

def augment_image(image, augmentation: int = 0, augmentation_param: int = 4):
    """
    Flips or rotates an image (PIL Image or tensor) based on the specified augmentation type.
    
    Args:
        image: Input image (PIL Image or tensor of shape [batch_size, channels, height, width])
        augmentation (int): Augmentation type 
            - 0, 90, 180, -90, -180, or -270 is rotation
            - 1 is for auxetic rotating squares
        augmentation_param (int): Parameter for auxetic rotating squares (number of divisions)
    
    Returns:
        Augmented image (same type as input)
    """
    # Convert PIL Image to tensor if necessary
    if isinstance(image, Image.Image):
        #image = F.to_tensor(image).unsqueeze(0)  # Add batch dimension
        image = pil_to_tensor(image).unsqueeze(0)
        is_pil = True
    else:
        is_pil = False

    # Verify input has 4 dimensions (batch, channels, height, width)
    if len(image.shape) != 4:
        raise ValueError(f"Expected 4D tensor [batch, channels, height, width], got shape {image.shape}")
    
    # Auxetic Rotating Squares
    if augmentation == 1:
        augmented_image = rotate_image_tiles(image=image, inverse=False, num_divisions=augmentation_param)
    elif augmentation == -1:
        augmented_image = rotate_image_tiles(image=image, inverse=True, num_divisions=augmentation_param)
        
    # Rotations
    elif augmentation in {0, 180, -180}:
        augmented_image = torch.rot90(image, k=abs(augmentation) // 90, dims=(2, 3))  # Rotate 0, 180
    elif augmentation in {90, -270}:
        augmented_image = torch.rot90(image, k=1, dims=(2, 3))  # Rotate counter-clockwise
    elif augmentation in {270, -90}:
        augmented_image = torch.rot90(image, k=3, dims=(2, 3))  # Rotate clockwise
    
    # Handle arbitrary rotation values
    else:
        # Round to nearest 90 augmentations
        rounded_augmentation = round(augmentation / 90) * 90
        if rounded_augmentation == 360 or rounded_augmentation == -360:
            rounded_augmentation = 0
        print(f"Warning: Augmentation {augmentation} rounded to {rounded_augmentation}")
        augmented_image = augment_image(image, rounded_augmentation)

    # Convert back to PIL Image if input was a PIL Image
    if is_pil:
        #augmented_image = F.to_pil_image(augmented_image.squeeze(0))  # Remove batch dimension
        augmented_image = to_pil_image(augmented_image.squeeze(0))

    return augmented_image