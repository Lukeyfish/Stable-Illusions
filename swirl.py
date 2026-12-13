import torch
from PIL import Image
import torchvision.transforms.functional as TF


def swirl_pixel(
    image: torch.Tensor,
    strength: float = 3.0,
    radius: float = 0.5,
    reverse: bool = False,
) -> torch.Tensor:
    """
    Apply a swirl/twirl warp directly in pixel space.

    Matches the latent-space version exactly, but operates on pixel
    coordinates.  The Gaussian falloff uses the same normalised
    distance metric so `strength` and `radius` have the same meaning
    regardless of image resolution.

    Args:
        image:    [B, C, H, W]  – any dtype, float recommended
        strength: radians of rotation at the centre (positive = CCW)
        radius:   Gaussian σ as a fraction of the image half-width
        reverse:  if True, negate the angle (undo a forward swirl)

    Returns:
        Warped tensor, same shape and dtype as `image`.
        Border pixels are filled with reflection padding.
    """
    device = image.device
    B, C, H, W = image.shape

    # Image centre in pixel coordinates
    cx = (W - 1) / 2.0
    cy = (H - 1) / 2.0

    # σ in pixels – mirrors `radius` fraction of the half-width used
    # in the latent version (where half-width = 1.0 in normalised space)
    sigma = radius * cx  # e.g. radius=0.5, W=256  →  σ=63.75 px

    # Build a pixel-coordinate grid  [H, W]
    ys = torch.arange(H, dtype=torch.float32, device=device)
    xs = torch.arange(W, dtype=torch.float32, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    # Offset from centre
    dx = grid_x - cx   # [H, W]
    dy = grid_y - cy   # [H, W]
    dist2 = dx ** 2 + dy ** 2

    # Gaussian rotation angle – same formula as latent version
    angle = strength * torch.exp(-dist2 / (2 * sigma ** 2))
    if reverse:
        angle = -angle

    # For each destination pixel (gx, gy), find the source pixel
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    src_x = cos_a * dx - sin_a * dy + cx   # [H, W]
    src_y = sin_a * dx + cos_a * dy + cy   # [H, W]

    # ── Reflection padding helper ──────────────────────────────────────
    def reflect_coord(c: torch.Tensor, size: int) -> torch.Tensor:
        """Fold c into [0, size-1] with reflect-101 (border not doubled)."""
        c = c.abs()
        period = 2 * (size - 1)
        c = torch.fmod(c, period)
        over = c > (size - 1)
        c[over] = period - c[over]
        return c.clamp(0, size - 1)

    # ── Bilinear interpolation ─────────────────────────────────────────
    # Floor / ceil neighbours
    x0 = src_x.floor().long()
    y0 = src_y.floor().long()
    x1 = x0 + 1
    y1 = y0 + 1

    # Fractional weights
    wx1 = (src_x - x0.float()).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    wy1 = (src_y - y0.float()).unsqueeze(0).unsqueeze(0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1

    # Reflect all four neighbour indices into valid range
    x0r = reflect_coord(x0.float(), W).long()
    x1r = reflect_coord(x1.float(), W).long()
    y0r = reflect_coord(y0.float(), H).long()
    y1r = reflect_coord(y1.float(), H).long()

    # Gather pixel values  [B, C, H, W] at each of the four corners
    def gather(yr, xr):
        idx = (yr * W + xr).unsqueeze(0).unsqueeze(0).expand(B, C, -1, -1)
        flat = image.reshape(B, C, H * W)
        return flat.gather(2, idx.reshape(B, C, H * W)).reshape(B, C, H, W)  # reshape back

    i00 = gather(y0r, x0r)
    i10 = gather(y0r, x1r)
    i01 = gather(y1r, x0r)
    i11 = gather(y1r, x1r)

    # Bilinear blend
    result = (wy0 * (wx0 * i00 + wx1 * i10) +
              wy1 * (wx0 * i01 + wx1 * i11))

    return result

# Load
img = Image.open("outputs/sd3.5_medium/swirl/an_oil_painting_of_a_chairan_oil_painting_of_an_old_man_s40_cfg4.0_2026-03-31T16-25-04/an_oil_painting_of_a_chairan_oil_painting_of_an_old_man_000001.png").convert("RGB")
tensor = TF.to_tensor(img).unsqueeze(0)  # [1, 3, H, W], values in [0, 1]

# Swirl
swirled = swirl_pixel(tensor, strength=2, radius=0.5, reverse=False)

# Save
swirled = swirled.clamp(0, 1).squeeze(0)
out = TF.to_pil_image(swirled)
out.save("unswirled_7.png")