from PIL import Image, ImageDraw
from math import sin, cos, radians
import os
from image_auxetic_animator import get_most_recent_folder, get_image_file

def inner_circle_spin(image, radius_ratio, angle):
    width, height = image.size
    center_x, center_y = width // 2, height // 2
    
    radius = int(min(center_x, center_y) * radius_ratio) - 1
    mask = Image.new('L', (width, height), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.ellipse((center_x - radius, center_y - radius, center_x + radius, center_y + radius), fill=255)
    circle_region = Image.composite(image, Image.new('RGB', (width, height)), mask)
    circle_cropped = circle_region.crop((center_x - radius, center_y - radius, center_x + radius, center_y + radius))
    circle_rotated = circle_cropped.rotate(angle)
    result = image.copy()
    result.paste(circle_rotated, (center_x - radius, center_y - radius), mask.crop((center_x - radius, center_y - radius, center_x + radius, center_y + radius)))
    return result

def create_animated_gif(image_path, radius_ratio, output_gif_path, frames_per_second=30):
    image = Image.open(image_path)
    width, height = image.size
    frames = []
    
    # Generate frames for the rotation
    for i in range(0, 181, 2):  # Rotate from 0 to 180 degrees in steps of 2
        angle = i
        frame = inner_circle_spin(image, radius_ratio, angle)
        frames.append(frame)
    
    # Pause at 180 degrees
    for _ in range(frames_per_second * 3):  # 3 second pause
        frames.append(frames[-1])
    
    # Generate frames for the rotation back to 0 degrees
    for i in range(180, -1, -2):  # Rotate back from 180 to 0 degrees in steps of 2
        angle = i
        frame = inner_circle_spin(image, radius_ratio, angle)
        frames.append(frame)
    
    # Pause at 0 degrees
    for _ in range(frames_per_second * 3):  # 3 second pause
        frames.append(frames[-1])
    
    # Save as animated GIF
    frames[0].save(output_gif_path, save_all=True, append_images=frames[1:], loop=0, duration=1000//frames_per_second)

def main():
    base_path = "outputs/sd3.5_medium/circle"
    most_recent_folder = get_most_recent_folder(base_path)
    image_path = get_image_file(most_recent_folder)
    create_animated_gif(
                        image_path=image_path,
                        radius_ratio=0.8,
                        output_gif_path="animations/circle/test.gif"
                        )


if __name__ == "__main__":
    main()
