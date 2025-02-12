from PIL import Image, ImageOps, ImageDraw
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import matplotlib.pyplot as plt


# Load the image
image = Image.open('input_images/pop_art.png').convert('RGB')
#image = image.resize((128, 128))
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
    print(f"radius: {radius}, center: {center_x}")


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
    matrix = [1, 0, 0, 0.5, 1, -250]
    return image.transform((width, height), Image.AFFINE, matrix, resample=Image.BICUBIC)


# Apply Effects
swirled_image = swirl_effect(image_np, strength=2, radius=100)
inverted_image = invert_colors(image)
bulged_image = pinch_bulge_effect(image_np, strength=0.3, radius=100)  # Negative for bulging
perspective_image = perspective_warp(image, [1, 0.2, -0.001, 0, 1, 0.2, 0.001, 0])
sheared_image = shear_image(image, shear_factor=0.2)
auxetic_image = auxetic_transform(image_np, factor=10)
waved_image = wave_distortion(image_np, amplitude=80, wavelength=300)
spherical_image = spherical_projection(image_np)
rippled_image = ripple_effect(image_np)
polar_image = polar_transform(image_np)
inner_circle_image = inner_circle_spin(image, radius_ratio=1)
skewed_image = vertical_skew(image)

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

