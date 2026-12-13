#!/usr/bin/env python3
"""
scramble_image_tiles.py

Applies (or inverts) a tile scramble mapping to an image in pixel space,
mirroring exactly how scramble_latent_tiles works on latent tensors.
"""

import json
import os
import numpy as np
from PIL import Image

#################################################################################################
### Settings — edit these
#################################################################################################

INPUT_IMAGE   = "outputs/sd3.5_medium/scramble/an_oil_painting_of_a_rubiks_cuan_oil_painting_of_a_busy_city_s40_cfg4.0_2026-04-03T09-33-24/an_oil_painting_of_a_rubiks_cuan_oil_painting_of_a_busy_city_000001.png"
OUTPUT_IMAGE  = "scramble.png"
NUM_DIVISIONS = 4
MAPPING_FILE  = "outputs/sd3.5_medium/scramble/an_oil_painting_of_a_rubiks_cuan_oil_painting_of_a_busy_city_s40_cfg4.0_2026-04-03T09-33-24/tile_mapping.json"
INVERSE       = False   # Set to True to unscramble

#################################################################################################

def scramble_image_tiles(
    image: Image.Image,
    num_divisions: int = 4,
    mapping_file: str = "tile_mapping.json",
    inverse: bool = False,
    provided_mapping: dict = None,
) -> tuple[Image.Image, dict]:
    width, height = image.size

    tile_w = width // num_divisions
    tile_h = height // num_divisions
    total_tiles = num_divisions * num_divisions

    if tile_w == 0 or tile_h == 0:
        raise ValueError(
            f"num_divisions={num_divisions} is too large for image size {width}x{height}. "
            f"Max num_divisions is {min(width, height)}."
        )

    img_array = np.array(image)
    output_array = np.zeros_like(img_array)

    # ── Resolve mapping ────────────────────────────────────────────────────────
    if provided_mapping is not None:
        mapping = {int(k): int(v) for k, v in provided_mapping.items()}

    elif os.path.exists(mapping_file):
        with open(mapping_file, "r") as f:
            raw = json.load(f)
        mapping = {int(k): int(v) for k, v in raw.items()}

    else:
        positions = list(range(total_tiles))
        np.random.shuffle(positions)
        mapping = {i: pos for i, pos in enumerate(positions)}
        with open(mapping_file, "w") as f:
            json.dump(mapping, f, indent=2)
        print(f"Mapping saved to '{mapping_file}'")

    # ── Apply mapping ──────────────────────────────────────────────────────────
    if inverse:
        mapping = {v: k for k, v in mapping.items()}

    for tile_idx in range(total_tiles):
        src_row = tile_idx // num_divisions
        src_col = tile_idx % num_divisions
        src_y   = src_row * tile_h
        src_x   = src_col * tile_w

        dst_idx = mapping[tile_idx]
        dst_row = dst_idx // num_divisions
        dst_col = dst_idx % num_divisions
        dst_y   = dst_row * tile_h
        dst_x   = dst_col * tile_w

        tile = img_array[src_y:src_y + tile_h, src_x:src_x + tile_w]
        output_array[dst_y:dst_y + tile_h, dst_x:dst_x + tile_w] = tile

    return Image.fromarray(output_array), mapping


if __name__ == "__main__":
    image = Image.open(INPUT_IMAGE).convert("RGB")
    print(f"Input:  {INPUT_IMAGE}  ({image.width}x{image.height})")
    print(f"Mode:   {'inverse (unscramble)' if INVERSE else 'scramble'}")
    print(f"Grid:   {NUM_DIVISIONS}x{NUM_DIVISIONS}  "
          f"→ tile size {image.width // NUM_DIVISIONS}x{image.height // NUM_DIVISIONS}px")

    output_image, mapping = scramble_image_tiles(
        image=image,
        num_divisions=NUM_DIVISIONS,
        mapping_file=MAPPING_FILE,
        inverse=INVERSE,
    )

    output_image.save(OUTPUT_IMAGE)
    print(f"Output: {OUTPUT_IMAGE}")