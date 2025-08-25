from PIL import Image, ImageOps, ImageDraw
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import pil_to_tensor, to_pil_image



# Load the image
image = Image.open('input_images/redpanda.jpg').convert('RGB')
image = image.resize((128, 128))
image_np = np.array(image)
height, width = image_np.shape[:2]

# Helper function to display images
def show_image(img, title='Image'):
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.savefig(f"visuals/distortions/{title}.png")

# 1. Swirling Effect
def swirl_effect(image, strength=5, radius=150):
    center_x, center_y = width // 2, height // 2
    
    y, x = np.indices((height, width))
    x_offset = x - center_x
    y_offset = y - center_y

    distance = np.sqrt(x_offset**2 + y_offset**2)
    angle = np.arctan2(y_offset, x_offset)
    
    # Apply swirl inside radius
    mask = distance < radius
    swirl_strength = strength * (radius - distance) / radius
    angle[mask] += swirl_strength[mask]
    
    new_x = center_x + distance * np.cos(angle)
    new_y = center_y + distance * np.sin(angle)
    
    # Map coordinates
    new_coords = np.array([new_y.flatten(), new_x.flatten()])
    swirled = np.zeros_like(image)
    for i in range(3):  # For each color channel
        swirled[..., i] = map_coordinates(image[..., i], new_coords, order=1, mode='reflect').reshape((height, width))
    
    return Image.fromarray(swirled)

# 2. Inverting Colors
def invert_colors(image):
    return ImageOps.invert(image)

# 3. Pinching/Bulging Effect
def pinch_bulge_effect(image, strength=0.5, radius=150):
    center_x, center_y = width // 2, height // 2

    y, x = np.indices((height, width))
    x_offset = x - center_x
    y_offset = y - center_y
    distance = np.sqrt(x_offset**2 + y_offset**2)
    
    # Normalize distance
    r = distance / radius
    r = np.clip(r, 0, 1)
    
    # Apply pinch/bulge transformation
    factor = np.where(r < 1, r**(1 - strength), 1)
    new_x = center_x + factor * x_offset
    new_y = center_y + factor * y_offset
    
    # Map coordinates
    new_coords = np.array([new_y.flatten(), new_x.flatten()])
    distorted = np.zeros_like(image)
    for i in range(3):
        distorted[..., i] = map_coordinates(image[..., i], new_coords, order=1, mode='reflect').reshape((height, width))
    
    return Image.fromarray(distorted)

# 4. Perspective Warp
def perspective_warp(image, coeffs):
    return image.transform((width, height), Image.PERSPECTIVE, coeffs, Image.BICUBIC)

# 5. Shearing
def shear_image(image, shear_factor=0.2):
    matrix = (1, shear_factor, 0, 0, 1, 0)
    return image.transform((width, height), Image.AFFINE, matrix, resample=Image.BICUBIC)

# 6. Auxetic Transformation (Simple)
def auxetic_transform(image, factor=0.3):
    y, x = np.indices((height, width))
    aux_x = x + factor * np.sin(2 * np.pi * y / 50)
    aux_y = y + factor * np.sin(2 * np.pi * x / 50)
    
    new_coords = np.array([aux_y.flatten(), aux_x.flatten()])
    auxetic = np.zeros_like(image)
    for i in range(3):
        auxetic[..., i] = map_coordinates(image[..., i], new_coords, order=1, mode='reflect').reshape((height, width))
    
    return Image.fromarray(auxetic)

# 7. Wave Distortion
def wave_distortion(image, amplitude=20, wavelength=50):
    y, x = np.indices((height, width))
    x_wave = x + amplitude * np.sin(2 * np.pi * y / wavelength)
    
    new_coords = np.array([y.flatten(), x_wave.flatten()])
    waved = np.zeros_like(image)
    for i in range(3):
        waved[..., i] = map_coordinates(image[..., i], new_coords, order=1, mode='reflect').reshape((height, width))
    
    return Image.fromarray(waved)

# 8. Spherical Projection
def spherical_projection(image):
    center_x, center_y = width / 2, height / 2
    max_radius = min(center_x, center_y)

    y, x = np.indices((height, width))
    x_offset = (x - center_x) / max_radius
    y_offset = (y - center_y) / max_radius

    r = np.sqrt(x_offset**2 + y_offset**2)
    theta = np.arctan2(y_offset, x_offset)

    r_new = r**0.5  # Compress distances to project onto a sphere

    new_x = center_x + r_new * max_radius * np.cos(theta)
    new_y = center_y + r_new * max_radius * np.sin(theta)

    new_coords = np.array([new_y.flatten(), new_x.flatten()])
    spherical = np.zeros_like(image)
    for i in range(3):
        spherical[..., i] = map_coordinates(image[..., i], new_coords, order=1, mode='reflect').reshape((height, width))
    
    return Image.fromarray(spherical)

# 9. Ripple Effect
def ripple_effect(image, amplitude=20, wavelength=50):
    y, x = np.indices((height, width))
    x_ripple = x + amplitude * np.sin(2 * np.pi * y / wavelength)
    y_ripple = y + amplitude * np.sin(2 * np.pi * x / wavelength)
    
    new_coords = np.array([y_ripple.flatten(), x_ripple.flatten()])
    rippled = np.zeros_like(image)
    for i in range(3):
        rippled[..., i] = map_coordinates(image[..., i], new_coords, order=1, mode='reflect').reshape((height, width))
    
    return Image.fromarray(rippled)

# 10. Polar Coordinates Transform
def polar_transform(image):
    center_x, center_y = width / 2, height / 2
    max_radius = np.sqrt(center_x**2 + center_y**2)

    y, x = np.indices((height, width))
    x_offset = x - center_x
    y_offset = y - center_y

    r = np.sqrt(x_offset**2 + y_offset**2)
    theta = np.arctan2(y_offset, x_offset)

    r_normalized = (r / max_radius) * (height - 1)
    theta_normalized = ((theta + np.pi) / (2 * np.pi)) * (width - 1)

    new_coords = np.array([r_normalized.flatten(), theta_normalized.flatten()])
    polar = np.zeros_like(image)
    for i in range(3):
        polar[..., i] = map_coordinates(image[..., i], new_coords, order=1, mode='reflect').reshape((height, width))
    
    return Image.fromarray(polar)


# 11. Inner Circle Spin
def inner_circle_spin(image, radius_ratio):
    center_x, center_y = width // 2, height // 2
    
    radius = int(min(center_x, center_y) * radius_ratio) - 1


    mask = Image.new('L', (width, height), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse((center_x - radius, center_y - radius, center_x + radius, center_y + radius), fill=255)

    circle_region = Image.composite(image, Image.new('RGB', (width, height)), mask)
    circle_cropped = circle_region.crop((center_x - radius, center_y - radius, center_x + radius, center_y + radius))
    circle_rotated = circle_cropped.rotate(180)

    result = image.copy()
    result.paste(circle_rotated, (center_x - radius, center_y - radius), mask.crop((center_x - radius, center_y - radius, center_x + radius, center_y + radius)))
    return result

# 12. Vertical Skew
def vertical_skew(image, skew_factor=0.5):
    matrix = [1, 0.5, 0, 0, 0.5, 0]
    return image.transform((width, height), Image.AFFINE, matrix, resample=Image.BICUBIC)

def create_swirl_grid(image_shape, strength, radius):
    """
    Create a grid for the swirl effect.
    
    Args:
        image_shape (tuple): Shape of the image (H, W).
        strength (float): Strength of the swirl effect.
        radius (float): Radius of the swirl effect.
    
    Returns:
        torch.Tensor: Grid for the swirl effect.
    """
    H, W = image_shape
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W))
    y, x = y.float(), x.float()
    
    # Dynamically calculate the center of the image
    center = torch.tensor([W // 2, H // 2], dtype=torch.float32).to(y.device)
    
    y -= center[1]  # Subtract y-coordinate of the center
    x -= center[0]  # Subtract x-coordinate of the center
    
    distance = torch.sqrt(x**2 + y**2)
    angle = torch.atan2(y, x)
    
    # Apply swirl effect
    swirl = strength * torch.exp(-distance / radius)
    new_angle = angle + swirl
    
    # Convert back to Cartesian coordinates
    new_x = distance * torch.cos(new_angle) + center[0]
    new_y = distance * torch.sin(new_angle) + center[1]
    
    # Normalize to [-1, 1] for grid_sample
    grid_x = 2.0 * new_x / (W - 1) - 1.0
    grid_y = 2.0 * new_y / (H - 1) - 1.0
    
    grid = torch.stack((grid_x, grid_y), dim=-1)
    return grid.unsqueeze(0)  # Add batch dimension

def apply_swirl(image_np, strength, radius):
    """
    Apply a swirl effect to a NumPy array and return a PIL Image.
    
    Args:
        image_np (numpy.ndarray): Input image of shape [3, H, W].
        strength (float): Strength of the swirl effect.
        radius (float): Radius of the swirl effect.
    
    Returns:
        PIL.Image: Swirled image.
    """
    # Convert the NumPy array to a PyTorch tensor and normalize to [0, 1]
    image_tensor = torch.from_numpy(image_np).float() / 255.0  # Convert to float and normalize
    image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
    _, C, H, W = image_tensor.shape
    
    # Create the swirl grid
    grid = create_swirl_grid((H, W), strength, radius)
    
    # Apply the swirl effect channel-wise
    swirled_image = F.grid_sample(image_tensor, grid, mode='bilinear', padding_mode='border', align_corners=True)
    
    # Remove the batch dimension and convert back to [0, 255] range
    swirled_image = swirled_image.squeeze(0)  # Remove batch dimension
    swirled_image = (swirled_image * 255.0).byte()  # Convert back to [0, 255] range and to uint8


    swirled_image = swirled_image.permute(2, 0, 1)
    
    # Convert to PIL Image
    swirled_image_pil = to_pil_image(swirled_image)
    
    return swirled_image_pil

def perspective_transform(image_np, perspective_matrix):
    """
    Apply a perspective transformation to an image represented as a numpy array.

    Args:
        image_np (np.ndarray): Input image as a numpy array of shape [height, width, channels].
        perspective_matrix (np.ndarray): 3x3 perspective transformation matrix.

    Returns:
        np.ndarray: Transformed image as a numpy array.
    """
    # Convert the image to a PyTorch tensor
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    # Convert the perspective matrix to a PyTorch tensor
    perspective_matrix = torch.tensor(perspective_matrix, dtype=torch.float32)

    # Get the image dimensions
    _, _, height, width = image_tensor.shape

    # Create a grid of coordinates for the image
    grid = F.affine_grid(torch.eye(2, 3).unsqueeze(0), image_tensor.size(), align_corners=False)
    grid = grid.squeeze(0)  # Remove batch dimension

    # Convert grid to homogeneous coordinates (x, y, 1)
    ones = torch.ones((height, width, 1), dtype=torch.float32)
    homogeneous_grid = torch.cat([grid, ones], dim=-1)  # Shape: [H, W, 3]

    # Apply the perspective transformation
    transformed_grid = torch.matmul(homogeneous_grid, perspective_matrix.t())  # Shape: [H, W, 3]

    # Normalize by the last coordinate (w) to get (x/w, y/w, 1)
    transformed_grid = transformed_grid / transformed_grid[..., 2:3]

    # Discard the last coordinate to get (x, y)
    transformed_grid = transformed_grid[..., :2]

    # Reshape the grid to match the expected input for F.grid_sample
    transformed_grid = transformed_grid.unsqueeze(0)  # Add batch dimension

    # Apply the transformation using grid_sample
    transformed_tensor = F.grid_sample(image_tensor, transformed_grid, align_corners=False)

    # Convert the tensor back to a numpy array
    transformed_image_np = transformed_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    transformed_image_np = (transformed_image_np * 255).astype(np.uint8)

    return transformed_image_np


# Apply Effects
swirled_image = swirl_effect(image_np, strength=4, radius=60)
inverted_image = invert_colors(image)
bulged_image = pinch_bulge_effect(image_np, strength=0.3, radius=500)  # Negative for bulging
perspective_image = perspective_warp(image, [1, 0.2, -0.001, 0, 1, 0.2, 0.001, 0])
sheared_image = shear_image(image, shear_factor=0.2)
auxetic_image = auxetic_transform(image_np, factor=10)
waved_image = wave_distortion(image_np, amplitude=80, wavelength=300)
spherical_image = spherical_projection(image_np)
rippled_image = ripple_effect(image_np)
polar_image = polar_transform(image_np)
inner_circle_image = inner_circle_spin(image, radius_ratio=1)
skewed_image = vertical_skew(image)

perspective_matrix = np.array([
    [1.0, 0, 0.0],
    [0, 1.0, 0.0],
    [0.5, 0.5, 1.0]
], dtype=np.float32)

skew_imag = perspective_transform(image_np, perspective_matrix)
show_image(skew_imag, title="SKEW")


# Display Results
show_image(swirled_image, title='Swirled Effect')
show_image(inverted_image, title='Inverted Colors')
show_image(bulged_image, title='PinchingBulging Effect')
show_image(perspective_image, title='Perspective Warp')
show_image(sheared_image, title='Shearing Effect')
show_image(auxetic_image, title='Auxetic Transformation')
show_image(waved_image, title='Wave Distortion')
show_image(spherical_image, title='Spherical Projection')
show_image(rippled_image, title='Ripple Effect')
show_image(polar_image, title='Polar Coordinates Transform')
show_image(inner_circle_image, title='Inner Circle Spin')
show_image(skewed_image, title='Vertical Skew')

