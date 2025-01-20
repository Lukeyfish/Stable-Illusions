from PIL import Image
import numpy as np

def rotate_image_tiles(image_path, output_path, num_divisions=4, inverse=False):
    """
    Loads an image, splits it into tiles, rotates them in a checkered pattern, and saves the result.
    
    Args:
        image_path (str): Path to the input image
        output_path (str): Path where the processed image will be saved
        num_divisions (int): Number of divisions in both x and y directions
        inverse (bool): If True, reverses the rotation direction pattern
    """
    # Load and ensure image is 1024x1024
    img = Image.open(image_path)
    img = img.resize((1024, 1024))
    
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
    
    # Save the result
    output_img.save(output_path)
    return output_img

def main():
    # Example usage
    input_path = "input_images/EMMY_CROPPED.jpg"  # Replace with your image path
    output_path = "output_image.jpg"
    
    try:
        rotated_img = rotate_image_tiles(input_path, output_path, num_divisions=4)
        print(f"Successfully processed image and saved to {output_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()