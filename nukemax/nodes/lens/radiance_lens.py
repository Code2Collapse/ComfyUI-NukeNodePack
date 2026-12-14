# PORTED FROM: radiance (third_party/radiance) by FXTD Studios
# Ported from radiance (GPL-3.0, https://github.com/fxtdstudios/radiance), file nodes/vfx/optics.py
# (RadianceLensDistortion). Same licence as this pack; notice kept in NOTICE.md / CREDITS.md.
# Brown-Conrady radial model, closed-form invert with the +-1e-6 singularity clamp, bicubic grid_sample
# with align_corners=True and the R=U, G=V ST-map are unchanged; radiance's chunking helpers are replaced
# by a plain per-chunk loop on the image's device. Checked against the original in tests/test_l9400_batch_a2.py.
# L7.11 slice 10: tangential p1/p2 (Brown-Conrady / OpenCV textbook terms), anamorphic squeeze and overscan are
# written here from the published formula, not ported from any third-party file.
# NKD LensDistort was NOT used: that checkout has no LICENSE file (NEEDS_OWNER in the L9.400 plan).
"""Lens Distortion (L9.400 batch A): apply / remove k1,k2 radial distortion, plus an ST-map."""
from __future__ import annotations

from ..._interrupt_check import check as _c2c_check_interrupt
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


def distortion_grid_ext(H, W, k1, k2, scale, center_x, center_y, invert, p1=0.0, p2=0.0, squeeze=1.0,
                        pad_x=0, pad_y=0, device="cpu"):
    """Extended grid: tangential p1/p2, anamorphic squeeze (model evaluated in desqueezed space) and an overscan
    canvas of (H + 2*pad_y, W + 2*pad_x) whose coordinates stay in units of the original frame."""
    dtype = torch.float32
    ex = 2.0 * pad_x / max(W - 1, 1)
    ey = 2.0 * pad_y / max(H - 1, 1)
    y, x = torch.meshgrid(torch.linspace(-1 - ey, 1 + ey, H + 2 * pad_y, device=device, dtype=dtype),
                          torch.linspace(-1 - ex, 1 + ex, W + 2 * pad_x, device=device, dtype=dtype),
                          indexing="ij")
    cx, cy = center_x * 2.0 - 1.0, center_y * 2.0 - 1.0
    sq = max(float(squeeze), 1e-6)
    gx = (x - cx) * sq
    gy = y - cy
    r2 = gx * gx + gy * gy
    denom = 1.0 + k1 * r2 + k2 * (r2 ** 2)
    tx = 2.0 * p1 * gx * gy + p2 * (r2 + 2.0 * gx * gx)
    ty = p1 * (r2 + 2.0 * gy * gy) + 2.0 * p2 * gx * gy
    if invert:
        tiny = torch.where(denom < 0, torch.full_like(denom, -1e-6), torch.full_like(denom, 1e-6))
        denom = torch.where(denom.abs() < 1e-6, tiny, denom)
        inv = 1.0 / max(scale, 1e-6)
        ox, oy = (gx - tx) / denom * inv, (gy - ty) / denom * inv
    else:
        ox, oy = (gx * denom + tx) * scale, (gy * denom + ty) * scale
    return torch.stack((ox / sq + cx, oy + cy), dim=-1).unsqueeze(0)


def lens_distort(image, k1, k2, scale, center_x, center_y, padding_mode, invert, p1=0.0, p2=0.0, squeeze=1.0,
                 overscan=0.0):
    B, H, W, C = image.shape
    pad_x, pad_y = int(round(W * float(overscan))), int(round(H * float(overscan)))
    if p1 == 0.0 and p2 == 0.0 and squeeze == 1.0 and pad_x == 0 and pad_y == 0:
        grid = distortion_grid(H, W, k1, k2, scale, center_x, center_y, invert, image.device)
    else:
        grid = distortion_grid_ext(H, W, k1, k2, scale, center_x, center_y, invert, p1, p2, squeeze, pad_x, pad_y,
                                   image.device)
    outs = []
    for a in range(0, B, _CHUNK):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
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
        }, "optional": {
            # L7.11 slice 10, appended (defaults = output unchanged)
            "p1": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.001,
                   "tooltip": "Tangential (decentering) term p1: lens tilted about the horizontal axis."}),
            "p2": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.001,
                   "tooltip": "Tangential (decentering) term p2: lens tilted about the vertical axis."}),
            "anamorphic_squeeze": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01,
                                   "tooltip": "Anamorphic squeeze (2.0 = 2x scope): the distortion model runs in "
                                              "desqueezed space, so radial terms stretch horizontally."}),
            "overscan": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01,
                         "tooltip": "Extra canvas on every side as a fraction of width/height (0.1 = +10%), so "
                                    "pixels pushed outside the frame are kept. Image and ST-map grow together."}),
        }}

    def execute(self, image, k1, k2, scale, center_x, center_y, padding_mode, invert, p1=0.0, p2=0.0,
                anamorphic_squeeze=1.0, overscan=0.0):
        require_image_bhwc(image)
        return lens_distort(image, float(k1), float(k2), float(scale), float(center_x), float(center_y),
                            padding_mode, bool(invert), float(p1), float(p2), float(anamorphic_squeeze),
                            float(overscan))


NODE_CLASS_MAPPINGS = {"NukeMax_LensDistortion": LensDistortion}
NODE_DISPLAY_NAME_MAPPINGS = {"NukeMax_LensDistortion": "Lens Distortion (NukeMax)"}
