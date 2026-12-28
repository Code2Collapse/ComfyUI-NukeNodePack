# PORTED FROM: nuke-nodes-comfyui (third_party/nuke-nodes-comfyui) by Sumit Chatterjee
# Licence: MIT - direct copy authorised by owner; attribution retained.
"""The viewed result of a frame (gain, gamma, channel, mask tint) and the scene-linear readout: one code path for the
Viewer and for Viewer Pro's "Apply view to output" (L7.66)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

CHANNELS = (
    "rgba", "rgb", "red", "green", "blue", "alpha", "luminance",
    "matte",            # L9.39: alpha as a red overlay on the picture (Nuke's M)
)
_LUMA709 = (0.2126, 0.7152, 0.0722)


def bake_view(image: torch.Tensor, channel: str, gamma: float, gain: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Gain, then gamma, on every channel (alpha too), then the channel view, then ``mask`` as a red tint. Not clipped."""
    img = image

    safe_gamma = max(float(gamma), 0.1)
    x = img * float(gain)
    # HDR-safe gamma: x^(1/g) above zero, values at or below zero pass through (no clamp - linear float)
    img_processed = torch.where(x > 0, x.clamp(min=0) ** (1.0 / safe_gamma), x) if safe_gamma != 1.0 else x

    if img_processed.shape[3] >= 4:
        r = img_processed[..., 0:1]
        g = img_processed[..., 1:2]
        b = img_processed[..., 2:3]
        a = img_processed[..., 3:4]
    else:
        r = img_processed[..., 0:1]
        g = (
            img_processed[..., 1:2]
            if img_processed.shape[3] > 1
            else torch.zeros_like(r)
        )
        b = (
            img_processed[..., 2:3]
            if img_processed.shape[3] > 2
            else torch.zeros_like(r)
        )
        a = torch.ones_like(r)

    if channel == "rgba":
        if img_processed.shape[3] >= 4:
            result = img_processed
        else:
            result = torch.cat(
                [img_processed, torch.ones_like(img_processed[..., :1])],
                dim=-1,
            )
    elif channel == "rgb":
        result = torch.cat([r, g, b], dim=-1)
    elif channel == "red":
        result = torch.cat([r, r, r], dim=-1)
    elif channel == "green":
        result = torch.cat([g, g, g], dim=-1)
    elif channel == "blue":
        result = torch.cat([b, b, b], dim=-1)
    elif channel == "alpha":
        result = torch.cat([a, a, a], dim=-1)
    elif channel == "luminance":
        lum = _LUMA709[0] * r + _LUMA709[1] * g + _LUMA709[2] * b
        result = torch.cat([lum, lum, lum], dim=-1)
    elif channel == "matte":
        k = (1.0 - a.clamp(0, 1)) * 0.5        # where alpha is 0, half red
        result = torch.cat([r * (1 - k) + k, g * (1 - k), b * (1 - k)], dim=-1)
    else:
        result = img_processed

    if mask is not None:
        m = mask.unsqueeze(-1) if mask.dim() == 3 else mask[..., :1]
        m = m.to(device=result.device, dtype=result.dtype)
        if m.shape[1:3] != result.shape[1:3]:
            m = F.interpolate(
                m.permute(0, 3, 1, 2),
                size=result.shape[1:3],
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)
        if m.shape[0] != result.shape[0]:
            if m.shape[0] == 1:
                m = m.expand(result.shape[0], *m.shape[1:])
            else:
                raise ValueError(
                    f"mask has {m.shape[0]} frames but image has {result.shape[0]}"
                )
        overlay_color = torch.tensor(
            [1.0, 0.0, 0.0], device=result.device, dtype=result.dtype
        ).view(1, 1, 1, 3)
        result = torch.cat([result[..., :3] + m * overlay_color * 0.3, result[..., 3:]], dim=-1)
    return result.contiguous()


def readout_text(image: torch.Tensor, px, py, radius, frame) -> str:
    """Scene-linear float readout of the input frame (no gain/gamma/clip)."""
    b, h, w, c = image.shape
    if b == 0 or h == 0 or w == 0:
        return "empty image"
    fi = min(max(int(frame), 0), b - 1)
    names = list("RGBA"[:c]) if c <= 4 else [f"c{i}" for i in range(c)]
    img = image[fi].detach().float()
    px, py, r = int(px), int(py), max(int(radius), 0)
    if px >= 0 and py >= 0:
        if px >= w or py >= h:
            return f"frame {fi}: probe {px},{py} is outside the {w}x{h} frame"
        if r == 0:
            v = img[py, px].cpu().tolist()
            vals = "  ".join(f"{n}={x:.6g}" for n, x in zip(names, v))
            return f"frame {fi} pixel {px},{py}: {vals}"
        x0, x1 = max(px - r, 0), min(px + r + 1, w)
        y0, y1 = max(py - r, 0), min(py + r + 1, h)
        region = img[y0:y1, x0:x1]
        where = f"frame {fi} box x{x0}-{x1 - 1} y{y0}-{y1 - 1} ({(x1 - x0) * (y1 - y0)} px)"
    else:
        region = img
        where = f"frame {fi} full {w}x{h}"
    flat = region.reshape(-1, c)
    mn, mean, mx = flat.min(0).values.tolist(), flat.mean(0).tolist(), flat.max(0).values.tolist()
    rows = "\n".join(f"  {n}: min {a:.6g}  mean {m:.6g}  max {z:.6g}" for n, a, m, z in zip(names, mn, mean, mx))
    return f"{where}\n{rows}"
