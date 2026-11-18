"""Lambertian + Blinn-Phong shading on tensor maps."""
from __future__ import annotations

import math
from typing import Iterable

import torch

from ..types import LightRig, Light


def _normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / v.norm(dim=1, keepdim=True).clamp_min(eps)


def shade_lambert_phong(
    albedo: torch.Tensor,     # (B,3,H,W) linear
    normal: torch.Tensor,     # (B,3,H,W) in [-1,1]
    depth: torch.Tensor,      # (B,1,H,W)
    rig: LightRig,
    roughness: torch.Tensor | None = None,  # (B,1,H,W) in [0,1]
    view_dir: tuple[float, float, float] = (0.0, 0.0, 1.0),
    fov_deg: float = 50.0,
) -> torch.Tensor:
    """Returns (B,3,H,W) linear RGB.

    Reconstructs world-ish positions from depth + a pinhole camera with
    the given vertical FOV. This is approximate (the depth model's units
    are not necessarily metric) but consistent for relighting.
    """
    B, _, H, W = albedo.shape
    device, dtype = albedo.device, albedo.dtype
    n = _normalize(normal)
    # Camera pinhole: x,y in image plane, z = depth.
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device, dtype=dtype),
        torch.linspace(-1, 1, W, device=device, dtype=dtype),
        indexing="ij",
    )
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    z = depth.clamp_min(1e-4)
    x = xx.unsqueeze(0).unsqueeze(0) * z / f
    y = yy.unsqueeze(0).unsqueeze(0) * z / f
    pos = torch.cat([x, y, z], dim=1)  # (B,3,H,W)
    v = torch.tensor(view_dir, device=device, dtype=dtype).view(1, 3, 1, 1).expand_as(pos)
    v = _normalize(v)
    out = torch.zeros_like(albedo)
    # Ambient
    amb = torch.tensor(rig.ambient, device=device, dtype=dtype).view(1, 3, 1, 1)
    out = out + albedo * amb
    if roughness is None:
        roughness = torch.full((B, 1, H, W), 0.5, device=device, dtype=dtype)
    spec_power = (2.0 / (roughness.clamp(0.05, 1.0) ** 2 + 1e-4))  # GGX-ish
    for L in rig.lights:
        col = torch.tensor(L.color, device=device, dtype=dtype).view(1, 3, 1, 1) * float(L.intensity)
        if L.type == "directional":
            ldir = -torch.tensor(L.direction, device=device, dtype=dtype).view(1, 3, 1, 1)
            ldir = _normalize(ldir.expand_as(pos))
            atten = 1.0
        else:
            lpos = torch.tensor(L.position, device=device, dtype=dtype).view(1, 3, 1, 1)
            d = lpos - pos
            dist = d.norm(dim=1, keepdim=True).clamp_min(1e-4)
            ldir = d / dist
            atten = 1.0 / (dist ** float(L.falloff)).clamp_min(1e-6)
        ndotl = (n * ldir).sum(dim=1, keepdim=True).clamp_min(0)
        diffuse = albedo * col * ndotl * atten
        h = _normalize(ldir + v)
        ndoth = (n * h).sum(dim=1, keepdim=True).clamp_min(0)
        specular = col * (ndoth ** spec_power) * (1.0 - roughness) * atten
        out = out + diffuse + specular
    return out


def equirect_sample(env_map: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """env_map: (B,3,H,W) equirectangular; dirs: (B,3,H,W) unit world dirs.
    Returns (B,3,H,W) sampled radiance.
    """
    import torch.nn.functional as F
    x, y, z = dirs.unbind(dim=1)
    theta = torch.atan2(x, z)                 # azimuth in [-pi,pi]
    phi = torch.asin(y.clamp(-1, 1))           # elevation in [-pi/2,pi/2]
    u = theta / math.pi                         # [-1,1]
    v = -phi / (math.pi * 0.5)                  # [-1,1] (top of image = +y)
    grid = torch.stack([u, v], dim=-1)
    return F.grid_sample(env_map, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _sh9_basis(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Real spherical-harmonic basis, bands 0-2 (9 terms), stacked on a new last axis."""
    return torch.stack([
        torch.full_like(x, 0.282095),
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3.0 * z * z - 1.0),
        1.092548 * x * z, 0.546274 * (x * x - y * y),
    ], dim=-1)


def environment_irradiance(env: torch.Tensor, normal: torch.Tensor, rotation_deg: float = 0.0) -> torch.Tensor:
    """L7.63: diffuse irradiance E(n) from an equirectangular environment, by Ramamoorthi & Hanrahan's 9-term
    spherical-harmonic approximation (2001), for every normal of a (B,3,H,W) normal map.

    env: (B or 1, Hp, Wp, 3) linear radiance, the layout HDR 360 Generate writes (centre column = the direction toward
    the camera; a chrome-ball photo unwrapped with projection Mirror_Ball lands in exactly this frame).
    normal: the shader's camera frame - x right, y DOWN (image rows), z toward the camera.
    Returns (B,3,H,W) irradiance; the Lambertian radiance is albedo * E / pi."""
    B = normal.shape[0]
    device, dtype = normal.device, normal.dtype
    e = env.to(device=device, dtype=dtype)
    if e.dim() == 3:
        e = e.unsqueeze(0)
    Hp, Wp = int(e.shape[1]), int(e.shape[2])
    u = (torch.arange(Wp, device=device, dtype=dtype) + 0.5) / Wp
    v = (torch.arange(Hp, device=device, dtype=dtype) + 0.5) / Hp
    theta = (u - 0.5) * 2.0 * math.pi + math.radians(rotation_deg)
    phi = (0.5 - v) * math.pi
    ph, th = torch.meshgrid(phi, theta, indexing="ij")
    # HDR 360 Generate's direction for this pixel, then into the shader frame: the unwrapped ball is the scene as
    # seen from the subject (mirror of the camera's left/right), and the shader's y points down.
    X, Y, Z = torch.cos(ph) * torch.sin(th), torch.sin(ph), torch.cos(ph) * torch.cos(th)
    basis = _sh9_basis(-X, -Y, Z)                                   # (Hp, Wp, 9)
    d_omega = (2.0 * math.pi / Wp) * (math.pi / Hp) * torch.cos(ph)  # solid angle per pixel
    w = basis * d_omega[..., None]
    L = torch.einsum("bhwc,hwk->bkc", e[..., :3], w)                 # (Be, 9, 3)
    a = torch.tensor([math.pi] + [2.0 * math.pi / 3.0] * 3 + [math.pi / 4.0] * 5, device=device, dtype=dtype)
    L = L * a[None, :, None]
    if L.shape[0] == 1 and B > 1:
        L = L.expand(B, -1, -1)
    n = _normalize(normal)
    Yn = _sh9_basis(n[:, 0], n[:, 1], n[:, 2])                       # (B, H, W, 9)
    E = torch.einsum("bhwk,bkc->bchw", Yn, L[:B])
    return E.clamp_min(0.0)
