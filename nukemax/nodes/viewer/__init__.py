# PORTED FROM: nuke-nodes-comfyui (third_party/nuke-nodes-comfyui) by Sumit Chatterjee
# Licence: MIT — direct copy authorised by owner; attribution retained.
"""Nuke-style viewer — processes the frame and previews it on the node."""
from __future__ import annotations

import logging
import os
import random

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

#: How many frames of a sequence get a preview thumbnail. A 200-frame render
#: would otherwise write 200 PNGs per queue just to fill a 200px-wide widget.
MAX_PREVIEW_FRAMES = 8

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs


_CHANNEL_LABELS = (
    "rgba", "rgb", "red", "green", "blue", "alpha", "luminance",
    "matte",            # L9.39: alpha as a red overlay on the picture (Nuke's M)
)
_LUMA709 = (0.2126, 0.7152, 0.0722)


@resilient
class NukeMax_Viewer:
    DESCRIPTION = ("Preview an IMAGE with Nuke-style channel isolation (R G B A L, M = matte overlay), gain, gamma and "
                   "an optional mask overlay. An output node: it runs and shows the frame with nothing after it. The "
                   "IMAGE output carries the viewed result in linear float (alpha kept for rgba); only the preview "
                   "is clipped for display.")
    CATEGORY = "NukeMax/Viewer"
    OUTPUT_NODE = True
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "readout")
    OUTPUT_TOOLTIPS = (
        "Image with the viewer channel, gain, gamma, and mask overlay applied; pass to downstream nodes or inspect directly.",
        "Scene-linear float readout of the INPUT (before gain/gamma/channel): the probe pixel or probe box when "
        "probe_x/probe_y are set, otherwise whole-frame min/mean/max per channel. Unclipped, unlike the 8-bit preview.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image batch to view and preview."}),
                "channel": (
                    _CHANNEL_LABELS,
                    {"default": "rgba", "tooltip": "Channel view mode: rgba, rgb, individual R/G/B/A planes, Rec.709 luminance, or matte (red overlay on transparent areas)."},
                ),
                "gamma": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.1, "tooltip": "Viewer gamma applied as x^(1/gamma) after gain. Raising it brightens midtones; lowering it darkens them."},
                ),
                "gain": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "tooltip": "Linear multiplier applied to the image before gamma. Raising it brightens the view; lowering it dims it."},
                ),
                "show_overlay": ("BOOLEAN", {"default": False, "tooltip": "When enabled and a mask is connected, tint masked pixels red in the viewer output and preview."}),
                "overlay_text": ("STRING", {"default": "", "tooltip": "Optional text note displayed beneath the channel readout in the viewer widget."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask overlaid in red when show_overlay is enabled."}),
                # L7.11 appended: scene-linear pixel readout (the on-node probe reads the clipped 8-bit preview)
                "probe_x": ("INT", {"default": -1, "min": -1, "max": 16384, "tooltip": "Probe column in pixels (0 = left). -1 = off: the readout reports whole-frame stats."}),
                "probe_y": ("INT", {"default": -1, "min": -1, "max": 16384, "tooltip": "Probe row in pixels (0 = top). -1 = off."}),
                "probe_radius": ("INT", {"default": 0, "min": 0, "max": 512, "tooltip": "0 reads one pixel; N reads the (2N+1) square around it (clipped to the frame) and reports min/mean/max."}),
                "probe_frame": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Frame of the batch the readout reads (clamped to the last frame)."}),
            },
        }

    def execute(
        self,
        image,
        channel,
        gamma,
        gain,
        show_overlay,
        overlay_text,
        mask=None,
        probe_x=-1,
        probe_y=-1,
        probe_radius=0,
        probe_frame=0,
    ):
        require_image_bhwc(image)
        readout = _readout(image, probe_x, probe_y, probe_radius, probe_frame)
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

        if mask is not None and show_overlay:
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

        channel_line = (
            f"channel={channel}  gamma={gamma:.2f}  gain={gain:.2f}  "
            f"channels: rgba, rgb, red, green, blue, alpha, luminance"
        )
        ui_text = channel_line
        if overlay_text.strip():
            ui_text = f"{channel_line}\n{overlay_text.strip()}"
        if int(probe_x) >= 0 and int(probe_y) >= 0:
            ui_text = f"{ui_text}\n{readout}"

        result = result.contiguous()
        return {
            "ui": {"text": [ui_text], "images": _write_previews(result)},
            "result": (result, readout),
        }


def _readout(image: torch.Tensor, px, py, radius, frame) -> str:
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


def _write_previews(result: torch.Tensor) -> list:
    """Write display-referred PNGs to ComfyUI's temp dir for the on-node viewer.

    Returns the `ui.images` entries the frontend needs. Never raises: a preview
    that cannot be written must not fail a render that otherwise succeeded, so
    a failure comes back as an empty list and the widget says why.
    """
    try:
        import folder_paths
        from PIL import Image
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        logger.info("[NukeMax] Viewer preview unavailable: %s", exc)
        return []

    try:
        out_dir = folder_paths.get_temp_directory()
        os.makedirs(out_dir, exist_ok=True)
        # A fresh prefix per run: the browser caches /view aggressively, and a
        # stable name shows the PREVIOUS render after a parameter change.
        prefix = f"nukemax_viewer_{random.randint(0, 0xFFFFFFFF):08x}"
        frames = result[:MAX_PREVIEW_FRAMES]
        entries = []
        for i in range(frames.shape[0]):
            _c2c_check_interrupt()
            arr = (frames[i].detach().float().cpu().numpy() * 255.0).clip(0, 255)    # display: clipped here only
            rgba = arr.shape[-1] >= 4
            img = Image.fromarray(arr[..., :4 if rgba else 3].astype(np.uint8), mode="RGBA" if rgba else "RGB")
            name = f"{prefix}_{i:03d}.png"
            img.save(os.path.join(out_dir, name), compress_level=4)
            entries.append({"filename": name, "subfolder": "", "type": "temp"})
        return entries
    except Exception as exc:  # noqa: BLE001
        logger.info("[NukeMax] Viewer preview could not be written: %s", exc)
        return []


from .viewer_pro import NukeMax_ViewerPro  # noqa: E402 - L9.80 slice 7a (Rev 3 Part 19.12)
from ..._interrupt_check import check as _c2c_check_interrupt

NODE_CLASS_MAPPINGS = {
    "NukeMax_Viewer": NukeMax_Viewer,          # legacy: its output carries the viewed adjustment (documented)
    "NukeMax_ViewerPro": NukeMax_ViewerPro,    # view only: the output is the input unless Apply is pressed
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_Viewer": "Viewer (NukeMax)",
    "NukeMax_ViewerPro": "NukeMax Viewer Pro",
}
