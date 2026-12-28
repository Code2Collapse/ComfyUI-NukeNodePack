# PORTED FROM: nuke-nodes-comfyui (third_party/nuke-nodes-comfyui) by Sumit Chatterjee
# Licence: MIT — direct copy authorised by owner; attribution retained.
"""Nuke-style viewer — processes the frame and previews it on the node."""
from __future__ import annotations

import logging
import os
import random

import torch

logger = logging.getLogger(__name__)

#: How many frames of a sequence get a preview thumbnail. A 200-frame render
#: would otherwise write 200 PNGs per queue just to fill a 200px-wide widget.
MAX_PREVIEW_FRAMES = 8

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs


from ._view_ops import CHANNELS as _CHANNEL_LABELS, bake_view, readout_text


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
        readout = readout_text(image, probe_x, probe_y, probe_radius, probe_frame)
        result = bake_view(image, channel, gamma, gain, mask if show_overlay else None)

        channel_line = (
            f"channel={channel}  gamma={gamma:.2f}  gain={gain:.2f}  "
            f"channels: rgba, rgb, red, green, blue, alpha, luminance"
        )
        ui_text = channel_line
        if overlay_text.strip():
            ui_text = f"{channel_line}\n{overlay_text.strip()}"
        if int(probe_x) >= 0 and int(probe_y) >= 0:
            ui_text = f"{ui_text}\n{readout}"

        return {
            "ui": {"text": [ui_text], "images": _write_previews(result)},
            "result": (result, readout),
        }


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
    "NukeMax_ViewerPro": NukeMax_ViewerPro,    # view only: the output is the input unless Apply is pressed
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_ViewerPro": "NukeMax Viewer Pro",
}

# L7.66 (owner D0.48): Viewer Pro does this node's job. The old node leaves the menu as soon as web/nukemax_legacy_ids.json
# carries its row (saved workflows then switch over); until then it stays, so nothing can go missing.
from ...legacy_ids import BY_OLD as _MERGED  # noqa: E402

if "NukeMax_Viewer" not in _MERGED:
    NODE_CLASS_MAPPINGS["NukeMax_Viewer"] = NukeMax_Viewer
    NODE_DISPLAY_NAME_MAPPINGS["NukeMax_Viewer"] = "Viewer (NukeMax)"
