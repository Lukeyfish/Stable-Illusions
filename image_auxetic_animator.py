import os
import glob
from PIL import Image
import math
import numpy as np
from PIL import ImageDraw

class ImageAnimator:
    def __init__(self, image_path, num_divisions=4, frames_per_rotation=30, flip_dir=1):
        self.image = Image.open(image_path).convert('RGBA')
        self.num_divisions = num_divisions
        self.frames_per_rotation = frames_per_rotation
        self.flip_dir = flip_dir

    def _rotate_tile(self, tile, angle):
        expanded_tile = Image.new('RGBA', (tile.width * 2, tile.height * 2), (0, 0, 0, 0))
        expanded_tile.paste(tile, (tile.width // 2, tile.height // 2))
        rotated_tile = expanded_tile.rotate(angle, expand=False)
        x = (rotated_tile.width - tile.width) // 2
        y = (rotated_tile.height - tile.height) // 2
        return rotated_tile.crop((x, y, x + tile.width, y + tile.height))

    def _process_image_tiles(self, progress):
        width, height = self.image.size

        tile_size = ((width//8)//self.num_divisions) * 8
        #tile_size = width // self.num_divisions
        tiles_x = width // tile_size
        tiles_y = height // tile_size
        output = Image.new('RGBA', (width, height), (0, 0, 0, 0))

        for x in range(tiles_x):
            for y in range(tiles_y):
                box = (x * tile_size, y * tile_size, (x + 1) * tile_size, (y + 1) * tile_size)
                tile = self.image.crop(box)
                background = Image.new('RGB', (tile_size, tile_size), (0, 0, 0, 0))
                angle = progress * 90 * self.flip_dir

                if (x + y) % 2 == 0:
                    rotated_tile = self._rotate_tile(tile, angle)
                else:
                    rotated_tile = self._rotate_tile(tile, -angle)

                combined_tile = Image.alpha_composite(background.convert('RGBA'), rotated_tile)
                output.paste(combined_tile, box)

        return output

    def animate_rotation(self):
        frames = []
        for i in range(self.frames_per_rotation + 1):
            progress = i / self.frames_per_rotation
            eased_progress = math.sin(progress * math.pi / 2)
            frame = self._process_image_tiles(eased_progress)
            frames.append(frame)

        pause_frame = [frames[-1]] * 50
        for i in range(self.frames_per_rotation + 1):
            progress = i / self.frames_per_rotation
            eased_progress = math.sin((1 - progress) * math.pi / 2)
            frame = self._process_image_tiles(eased_progress)
            frames.append(frame)

        return frames[:self.frames_per_rotation + 1] + pause_frame + frames[self.frames_per_rotation + 1:]

    def save_animation(self, output_path, frame_duration=50, pause_duration=2000):
        frames = self.animate_rotation()
        pause_frames = pause_duration // frame_duration
        start_pause = [frames[0]] * pause_frames
        end_pause = [frames[-1]] * pause_frames
        all_frames = start_pause + frames + end_pause
        all_frames[0].save(
            output_path,
            save_all=True,
            append_images=all_frames[1:],
            duration=frame_duration,
            loop=0,
            optimize=False
        )

def get_most_recent_folder(base_path):
    folders = [os.path.join(base_path, d) for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    most_recent_folder = max(folders, key=os.path.getmtime)
    return most_recent_folder

def get_image_file(folder_path):
    image_files = glob.glob(os.path.join(folder_path, "*000001.png"))
    if not image_files:
        raise FileNotFoundError(f"No file ending in '000001.png' found in {folder_path}.")
    return image_files[0]

def main():
    base_path = "outputs/sd3.5_medium/auxetic"
    most_recent_folder = get_most_recent_folder(base_path)
    image_path = get_image_file(most_recent_folder)

    processor = ImageAnimator(image_path, 4, 30, 1)
    processor.save_animation("animations/circle/coffee_cat_2.gif", 50)


if __name__ == "__main__":
    main()
