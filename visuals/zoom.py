import numpy as np
import imageio
from PIL import Image, ImageFilter
import os

def create_zoom_effect_gif(input_image_path, output_gif_path, duration=3, frames_per_transition=30, zoom_percentage=90):
    """
    Create a GIF with a zoom effect that:
    1. Shows the original image for 'duration' seconds
    2. Gradually zooms out to 'zoom_percentage'% of original size
    3. Pauses at zoomed out state for 'duration' seconds
    4. Gradually zooms back in to original size
    5. Loops the animation
    
    The background during zoom transitions will be transparent.
    Improved to prevent tearing artifacts at small sizes.
    
    Args:
        input_image_path (str): Path to the input image
        output_gif_path (str): Path to save the output GIF
        duration (int): Duration in seconds to show static images
        frames_per_transition (int): Number of frames for zoom transitions
        zoom_percentage (int): Target zoom percentage (90 means zoom out to 90% of original size)
    """
    # Load the image
    original_img = Image.open(input_image_path)
    
    # Convert to RGBA if it's not already (to support transparency)
    if original_img.mode != 'RGBA':
        img = original_img.convert('RGBA')
    else:
        img = original_img.copy()
    
    width, height = img.size
    
    # Calculate zoom factors
    zoom_factor = zoom_percentage / 100.0
    
    # Create list to store frames
    frames = []
    
    # Frame rate (fps)
    fps = 10
    
    # Step 1: Add original image for 'duration' seconds
    for _ in range(duration * fps):
        frames.append(np.array(img))
    
    # Step 2: Gradually zoom out
    for i in range(frames_per_transition):
        # Calculate current zoom factor with smoother curve
        # Using a cubic easing function to make transitions smoother
        progress = i / frames_per_transition
        current_zoom = 1.0 - (1.0 - zoom_factor) * (progress * progress * (3 - 2 * progress))
        
        # Calculate new dimensions with float precision
        new_width = max(1, int(width * current_zoom))
        new_height = max(1, int(height * current_zoom))
        
        # Apply slight blur for very small sizes to prevent aliasing
        temp_img = img
        if current_zoom < 0.3:
            # Apply progressively stronger blur as the image gets smaller
            blur_radius = min(2.0, (0.3 - current_zoom) * 3.0)
            temp_img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        # Resize the image with high quality settings
        resized_img = temp_img.resize((new_width, new_height), Image.LANCZOS)
        
        # Create a new transparent image with original dimensions
        result_img = Image.new("RGBA", (width, height), color=(0, 0, 0, 0))  # Transparent background
        
        # Paste the resized image in the center
        paste_x = (width - new_width) // 2
        paste_y = (height - new_height) // 2
        result_img.paste(resized_img, (paste_x, paste_y), resized_img)
        
        frames.append(np.array(result_img))
    
    # Step 3: Stay at zoomed out state for 'duration' seconds
    for _ in range(duration * fps):
        frames.append(frames[-1])
    
    # Step 4: Gradually zoom back in
    for i in range(frames_per_transition):
        # Calculate current zoom factor with smoother curve
        progress = i / frames_per_transition
        current_zoom = zoom_factor + (1.0 - zoom_factor) * (progress * progress * (3 - 2 * progress))
        
        # Calculate new dimensions with float precision
        new_width = max(1, int(width * current_zoom))
        new_height = max(1, int(height * current_zoom))
        
        # Apply slight blur for very small sizes to prevent aliasing
        temp_img = img
        if current_zoom < 0.3:
            # Apply progressively stronger blur as the image gets smaller
            blur_radius = min(2.0, (0.3 - current_zoom) * 3.0)
            temp_img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        # Resize the image with high quality settings
        resized_img = temp_img.resize((new_width, new_height), Image.LANCZOS)
        
        # Create a new transparent image with original dimensions
        result_img = Image.new("RGBA", (width, height), color=(0, 0, 0, 0))  # Transparent background
        
        # Paste the resized image in the center
        paste_x = (width - new_width) // 2
        paste_y = (height - new_height) // 2
        result_img.paste(resized_img, (paste_x, paste_y), resized_img)
        
        frames.append(np.array(result_img))
    
    # Save the frames as a GIF
    imageio.mimsave(output_gif_path, frames, fps=fps, loop=0, transparency=0)
    print(f"GIF saved as {output_gif_path}")

# Example usage
if __name__ == "__main__":
    
    current_dir = os.getcwd()
    print(current_dir)
    create_zoom_effect_gif(
        input_image_path="/home/lukeyfish/projects/SD3.5/outputs/sd3.5_medium/OLD/oil_painting_style_a_flower_aroil_painting_style_abraham_lin_s30_cfg4.0_2025-01-24T01-45-22/oil_painting_style_a_flower_aroil_painting_style_abraham_lin_000001.png",
        output_gif_path="zoom_gif.gif",
        duration=3,
        frames_per_transition=30,
        zoom_percentage=10
    )
    