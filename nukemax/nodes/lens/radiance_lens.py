# PORTED FROM: radiance (third_party/radiance) by FXTD Studios
# Ported from radiance (GPL-3.0, https://github.com/fxtdstudios/radiance), file nodes/vfx/optics.py
# (RadianceLensDistortion). Same licence as this pack; notice kept in NOTICE.md / CREDITS.md.
# Brown-Conrady radial model, closed-form invert with the +-1e-6 singularity clamp, bicubic grid_sample
# with align_corners=True and the R=U, G=V ST-map are unchanged; radiance's chunking helpers are replaced
# by a plain per-chunk loop on the image's device. Checked against the original in tests/test_l9400_batch_a2.py.
# NKD LensDistort was NOT used: that checkout has no LICENSE file (NEEDS_OWNER in the L9.400 plan).
"""Lens Distortion (L9.400 batch A): apply / remove k1,k2 radial distortion, plus an ST-map."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs

_CHUNK = 8


def distortion_grid(H, W, k1, k2, scale, center_x, center_y, invert, device="cpu"):
    """(1,H,W,2) grid_sample grid in [-1,1] (align_corners=True)."""
    dtype = torch.float32
    y, x = torch.meshgrid(torch.linspace(-1, 1, H, device=device, dtype=dtype),
                          torch.linspace(-1, 1, W, device=device, dtype=dtype), indexing="ij")
    cx, cy = center_x * 2.0 - 1.0, center_y * 2.0 - 1.0
    center = torch.tensor([cx, cy], device=device, dtype=dtype)
    grid = torch.stack((x - cx, y - cy), dim=-1).unsqueeze(0)
    r2 = grid[..., 0] ** 2 + grid[..., 1] ** 2
    denom = 1.0 + k1 * r2 + k2 * (r2 ** 2)
    if invert:
        tiny = torch.where(denom < 0, torch.full_like(denom, -1e-6), torch.full_like(denom, 1e-6))
        denom = torch.where(denom.abs() < 1e-6, tiny, denom)
        factor = (1.0 / max(scale, 1e-6)) / denom
    else:
        factor = denom * scale
    return grid * factor.unsqueeze(-1) + center


def lens_distort(image, k1, k2, scale, center_x, center_y, padding_mode, invert):
    B, H, W, C = image.shape
    grid = distortion_grid(H, W, k1, k2, scale, center_x, center_y, invert, image.device)
    outs = []
    for a in range(0, B, _CHUNK):
        x = image[a:a + _CHUNK].to(torch.float32).permute(0, 3, 1, 2)
        y = F.grid_sample(x, grid.expand(x.shape[0], -1, -1, -1), mode="bicubic",
                          padding_mode=padding_mode, align_corners=True)
        outs.append(y.permute(0, 2, 3, 1))
    st = (grid * 0.5 + 0.5).clamp(0.0, 1.0)
    st = torch.cat([st, torch.zeros_like(st[..., :1])], dim=-1).expand(B, -1, -1, -1).contiguous()
    return torch.cat(outs, 0).contiguous(), st


@resilient
class LensDistortion:
    DESCRIPTION = ("Apply or remove Brown-Conrady radial lens distortion (k1 barrel/pincushion, k2 corners) about "
                   "an optical centre; also outputs the ST-map (R=U, G=V) for NukeMax STMap Apply / Nuke STMap.")
    CATEGORY = "NukeMax/Transform"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "st_map")
    OUTPUT_TOOLTIPS = (
        "Distorted (or undistorted, when invert is on) image.",
        "ST-map: R=U, G=V normalised sample coordinates, B=0; wire to STMap Apply to reuse the warp.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image or sequence to distort / undistort (resample only, any encoding)."}),
            "k1": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.005, "tooltip": "Primary radial term: <0 barrel, >0 pincushion."}),
            "k2": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.005, "tooltip": "Secondary radial term; mostly affects the corners."}),
            "scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.0, "step": 0.01, "tooltip": "Uniform scale after distortion; use it to crop black borders."}),
            "center_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Optical centre X (0.5 = image centre)."}),
            "center_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Optical centre Y (0.5 = image centre)."}),
            "padding_mode": (["zeros", "reflection", "border"], {"default": "zeros", "tooltip": "Outside fill: zeros = black, reflection = mirrored, border = edge clamp."}),
            "invert": ("BOOLEAN", {"default": False, "tooltip": "Undistort a plate with the closed-form inverse (singular points clamped)."}),
        }}

    def execute(self, image, k1, k2, scale, center_x, center_y, padding_mode, invert):
        require_image_bhwc(image)
        return lens_distort(image, float(k1), float(k2), float(scale), float(center_x), float(center_y),
                            padding_mode, bool(invert))


NODE_CLASS_MAPPINGS = {"NukeMax_LensDistortion": LensDistortion}
NODE_DISPLAY_NAME_MAPPINGS = {"NukeMax_LensDistortion": "Lens Distortion (NukeMax)"}
