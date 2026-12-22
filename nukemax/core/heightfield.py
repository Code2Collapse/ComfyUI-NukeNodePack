"""Screen-space height-field passes from a depth map (L9.450 #10, EXPERIMENTAL, C2C original code).

Both functions treat the depth map as a height field seen from the camera: the nearest depth is the highest point,
the farthest is the ground. Frame convention matches core.shading.shade_lambert_phong: x right, y down (image rows),
z toward the viewer; `light_dir` is the vector TOWARD the light.

This is a 2.5D approximation (no geometry behind what the camera sees), meant for compositing mattes - the
shadow a subject casts on the plate and a contact/ambient-occlusion pass - not a renderer.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from .._interrupt_check import check as _c2c_check_interrupt


def _check_depth(depth: torch.Tensor, who: str) -> None:
    if not isinstance(depth, torch.Tensor) or depth.dim() != 4 or depth.shape[1] != 1:
        shape = tuple(depth.shape) if isinstance(depth, torch.Tensor) else type(depth).__name__
        raise ValueError(f"{who}: expected a depth map of shape (batch, 1, height, width), got {shape}.")


def _heights_px(depth: torch.Tensor, height_scale: float) -> torch.Tensor:
    """Per-frame normalised height (nearest = 1, farthest = 0) in pixels of the longer side."""
    d = depth.to(torch.float32)
    B = d.shape[0]
    flat = d.reshape(B, -1)
    dmin = flat.min(dim=1).values.view(B, 1, 1, 1)
    dmax = flat.max(dim=1).values.view(B, 1, 1, 1)
    span = dmax - dmin
    h = torch.where(span > 1e-8, (dmax - d) / span.clamp_min(1e-8), torch.zeros_like(d))
    return h * (float(height_scale) * max(d.shape[-2], d.shape[-1]))


def _base_grid(H: int, W: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    return xx, yy


def _sample(h: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear sample of h (B,1,H,W) at pixel coords; returns (values, inside-mask)."""
    B, _, H, W = h.shape
    gx = xs / max(W - 1, 1) * 2.0 - 1.0
    gy = ys / max(H - 1, 1) * 2.0 - 1.0
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
    v = F.grid_sample(h, grid, mode="bilinear", padding_mode="border", align_corners=True)
    inside = ((xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)).to(h.dtype)
    return v, inside.view(1, 1, H, W)


def heightfield_shadow(depth: torch.Tensor, light_dir, height_scale: float = 0.1, softness: float = 0.02,
                       steps: int = 32) -> torch.Tensor:
    """Cast-shadow matte (B,H,W) in [0,1], 1 = in shadow, by marching from each pixel toward the light."""
    _check_depth(depth, "heightfield_shadow")
    B, _, H, W = depth.shape
    lx, ly, lz = (float(c) for c in light_dir)
    lxy = math.hypot(lx, ly)
    if lxy < 1e-6 or float(height_scale) <= 0.0:
        return torch.zeros(B, H, W, device=depth.device, dtype=torch.float32)
    lz = max(lz, 1e-3)
    h = _heights_px(depth, height_scale)
    xx, yy = _base_grid(H, W, depth.device)
    ux, uy = lx / lxy, ly / lxy
    step_len = max(H, W) / float(max(int(steps), 1))
    rise = step_len * lz / lxy
    soft_px = float(softness) * max(H, W)
    shadow = torch.zeros_like(h)
    for k in range(1, int(steps) + 1):
        _c2c_check_interrupt()
        hs, inside = _sample(h, xx + ux * step_len * k, yy + uy * step_len * k)
        above = hs - (h + rise * k)
        occ = (above / soft_px).clamp(0.0, 1.0) if soft_px > 1e-6 else (above > 0).to(h.dtype)
        shadow = torch.maximum(shadow, occ * inside)
    return shadow.squeeze(1).contiguous()


def directional_ao(depth: torch.Tensor, light_dir=None, height_scale: float = 0.1, radius: float = 0.05,
                   bias: float = 0.5, directions: int = 8, steps: int = 8) -> torch.Tensor:
    """Horizon-based ambient occlusion (B,H,W) in [0,1], 1 = open sky.

    Each of `directions` azimuths contributes sin(horizon angle); with a light, azimuths facing it are weighted by
    1 + bias*cos(angle to the light) so occluders between the surface and the key darken more (bias 0 = plain AO).
    """
    _check_depth(depth, "directional_ao")
    B, _, H, W = depth.shape
    h = _heights_px(depth, height_scale)
    xx, yy = _base_grid(H, W, depth.device)
    r_px = max(float(radius) * max(H, W), 1.0)
    az_light = None
    if light_dir is not None:
        lx, ly = float(light_dir[0]), float(light_dir[1])
        if math.hypot(lx, ly) > 1e-6:
            az_light = math.atan2(ly, lx)
    num = torch.zeros_like(h)
    den = 0.0
    for k in range(int(directions)):
        _c2c_check_interrupt()
        az = 2.0 * math.pi * k / int(directions)
        w = 1.0 + float(bias) * math.cos(az - az_light) if az_light is not None else 1.0
        dx, dy = math.cos(az), math.sin(az)
        horizon = torch.zeros_like(h)
        for s in range(1, int(steps) + 1):
            dist = r_px * s / int(steps)
            hs, inside = _sample(h, xx + dx * dist, yy + dy * dist)
            ang = torch.atan2(hs - h, torch.full_like(h, dist)) * inside
            horizon = torch.maximum(horizon, ang)
        num = num + w * torch.sin(horizon.clamp(0.0, math.pi / 2))
        den += w
    return (1.0 - num / max(den, 1e-8)).clamp(0.0, 1.0).squeeze(1).contiguous()
