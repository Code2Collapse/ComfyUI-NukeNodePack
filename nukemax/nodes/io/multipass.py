# PORTED FROM: nuke-nodes-comfyui (third_party/nuke-nodes-comfyui) by Sumit Chatterjee
# Licence: MIT — direct copy authorised by owner; attribution retained.
"""Multi-pass EXR read and shuffle nodes."""
from __future__ import annotations

import logging
import os

import torch

from ...types.nuke_passes import NukePasses
from ...utils.resilience import resilient
from ...utils.sumit_io import file_change_token, resolve_sequence_path
from ...utils.sumit_multipass import (
    format_pass_list,
    pass_to_image,
    passes_to_torch,
    pick_beauty_image,
    read_all_passes,
)
from ..._is_changed_util import hash_args_and_kwargs

logger = logging.getLogger(__name__)


@resilient
class NukeMax_ReadMultiPass:
    DESCRIPTION = "Load all EXR layers into a NUKE_PASSES bundle plus a beauty IMAGE preview and pass list."
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("NUKE_PASSES", "IMAGE", "STRING")
    RETURN_NAMES = ("passes", "beauty", "pass_list")
    OUTPUT_TOOLTIPS = (
        "All EXR layers bundled as NUKE_PASSES; connect to Shuffle Pass or EXR Sequence Save.",
        "Beauty RGB/RGBA image extracted from the EXR; connect to Color, Merge, or Viewer nodes.",
        "Formatted text listing every pass name, channel count, and value range; connect to text display nodes.",
    )

    @classmethod
    def IS_CHANGED(cls, file_path="", frame=1, load_as_sequence=True, **kwargs):
        if not file_path:
            return ""
        actual_path = resolve_sequence_path(
            file_path, frame, load_as_sequence=load_as_sequence
        )
        return file_change_token(actual_path)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "placeholder": "Path to EXR (supports %04d / #### patterns)",
                        "tooltip": "Filesystem path to the EXR file (supports %04d or #### sequence patterns when load_as_sequence is enabled).",
                    },
                ),
                "frame": (
                    "INT",
                    {"default": 1, "min": -999999, "max": 999999, "step": 1, "tooltip": "Frame number substituted into %04d or #### patterns when load_as_sequence is enabled. Raising or lowering it selects a different frame."},
                ),
            },
            "optional": {
                "load_as_sequence": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Expand %04d / #### patterns using the frame input",
                    },
                ),
                "print_pass_list": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Print the pass list to the console when executed",
                    },
                ),
            },
        }

    def execute(
        self,
        file_path,
        frame,
        load_as_sequence=True,
        print_pass_list=True,
    ):
        if not file_path:
            # fail loudly (dossier P0): a silent black 512x512 frame flowed on into renders unnoticed
            raise ValueError("Read Multi-Pass: no file path. Enter the path of a multi-layer EXR (or a sequence).")

        actual_path = resolve_sequence_path(
            file_path, frame, load_as_sequence=load_as_sequence
        )

        if not os.path.exists(actual_path):
            raise FileNotFoundError(f"Read Multi-Pass: file not found: {actual_path}. Check the path and the frame number.")

        logger.info("[NukeMax_ReadMultiPass] Loading: %s", actual_path)

        try:
            passes_np, channel_names = read_all_passes(actual_path)
        except Exception as exc:
            raise RuntimeError(f"Read Multi-Pass: could not read {actual_path}: {exc}") from exc

        passes = passes_to_torch(passes_np)
        bundle = NukePasses(
            passes=passes,
            channel_names=tuple(channel_names),
            source_path=actual_path,
        )

        pass_list_str = format_pass_list(passes, channel_names)
        if print_pass_list:
            logger.info(
                "[NukeMax_ReadMultiPass] ===== Passes in %s =====",
                os.path.basename(actual_path),
            )
            logger.info(pass_list_str)
            logger.info("[NukeMax_ReadMultiPass] =============================================")

        beauty = pick_beauty_image(passes)
        return (bundle, beauty, pass_list_str)


@resilient
class NukeMax_ShufflePass:
    DESCRIPTION = "Extract one named pass from a NUKE_PASSES bundle as a standard IMAGE."
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    OUTPUT_TOOLTIPS = (
        "Extracted pass formatted as a 3- or 4-channel image; connect to Merge, Color, Filter, or Viewer nodes.",
        "Summary of the extracted pass dimensions, channels, and min/max value range; connect to text inspection nodes.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # L9.91: also CustomNodePacks' Load Video (C2C) exr_passes - a LAZY bundle of every EXR layer over the
                # loaded frames (protocol c2c_type "C2C_EXR_PASSES"; checked by that field, never by class)
                "passes": ("NUKE_PASSES,C2C_EXR_PASSES", {
                    "tooltip": "Read MultiPass's bundle (one frame), or Load Video (C2C)'s exr_passes (every "
                               "loaded frame of the layer)."}),
                "pass_name": (
                    "STRING",
                    {
                        "default": "RGBA",
                        "multiline": False,
                        "placeholder": "e.g. RGBA, diffuse, N, Z, crypto00",
                        "tooltip": "Name of the layer or pass to extract from the passes bundle.",
                    },
                ),
            },
            "optional": {
                "channel_mode": (
                    ["auto", "rgb", "rgba", "single_to_rgb"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "How to convert the pass to a 3/4-channel IMAGE:\n"
                            "  auto: 1ch->gray, 2ch->pad, 3/4ch->as-is, 5+->first 4\n"
                            "  rgb: force 3 channels\n"
                            "  rgba: force 4 channels (add alpha=1)\n"
                            "  single_to_rgb: always treat as grayscale"
                        ),
                    },
                ),
                "on_missing": (
                    ["black", "error"],
                    {
                        "default": "black",
                        "tooltip": "If the named pass is not found: return black or raise",
                    },
                ),
            },
        }

    def execute(self, passes, pass_name, channel_mode="auto", on_missing="black"):
        if getattr(passes, "c2c_type", None) == "C2C_EXR_PASSES":
            return self._from_c2c(passes, pass_name, channel_mode, on_missing)
        if not isinstance(passes, NukePasses) or not passes.passes:
            msg = "Empty passes bundle"
            logger.warning("[NukeMax_ShufflePass] %s", msg)
            return (torch.zeros((1, 512, 512, 3)), msg)

        name = pass_name.strip()
        pass_dict = passes.passes

        if name not in pass_dict:
            available = ", ".join(pass_dict.keys())
            msg = f"Pass '{name}' not found. Available: {available}"
            logger.warning("[NukeMax_ShufflePass] %s", msg)
            if on_missing == "error":
                raise ValueError(msg)
            first = next(iter(pass_dict.values()))
            H, W = first.shape[:2]
            return (torch.zeros((1, H, W, 3)), msg)

        arr = pass_dict[name]
        img = pass_to_image(arr, mode=channel_mode)

        C = arr.shape[-1]
        H, W = arr.shape[:2]
        info = (
            f"Pass '{name}': {C}ch, {W}x{H}, "
            f"range [{arr.min():.3f}, {arr.max():.3f}]"
        )
        logger.info("[NukeMax_ShufflePass] %s", info)

        return (img, info)

    @staticmethod
    def _from_c2c(passes, pass_name, channel_mode="auto", on_missing="black"):
        """Load Video (C2C)'s lazy C2C_EXR_PASSES (L9.91): the named layer for every loaded frame, as an IMAGE batch.
        Layer names are matched case-insensitively ("RGBA" finds "rgba"). Values stay raw (float, unclamped)."""
        name = str(pass_name or "").strip()
        layers = list(passes.layers())
        match = name if name in layers else next((k for k in layers if k.lower() == name.lower()), None)
        if match is None:
            msg = f"Pass '{name}' not found. Available: {', '.join(layers) or 'none (the source is not an EXR)'}"
            logger.warning("[NukeMax_ShufflePass] %s", msg)
            if on_missing == "error":
                raise ValueError(msg)
            n = max(1, len(passes))
            return (torch.zeros((n, 64, 64, 3)), msg)
        arr = torch.from_numpy(passes.read(match)).float()          # [N, H, W, 3 or 4]
        if channel_mode == "single_to_rgb":
            img = arr[..., :1].repeat(1, 1, 1, 3)
        elif channel_mode == "rgb":
            img = arr[..., :3]
        elif channel_mode == "rgba":
            img = arr if arr.shape[-1] == 4 else torch.cat([arr[..., :3], torch.ones_like(arr[..., :1])], dim=-1)
        else:
            img = arr
        info = (f"Pass '{match}' ({passes.kind(match)}): {img.shape[0]} frames, {img.shape[-1]}ch, "
                f"{img.shape[2]}x{img.shape[1]}, range [{float(arr.min()):.3f}, {float(arr.max()):.3f}]")
        logger.info("[NukeMax_ShufflePass] %s", info)
        return (img, info)


NODE_CLASS_MAPPINGS = {
    "NukeMax_ReadMultiPass": NukeMax_ReadMultiPass,
    "NukeMax_ShufflePass": NukeMax_ShufflePass,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_ReadMultiPass": "Read MultiPass (NukeMax)",
    "NukeMax_ShufflePass": "Shuffle Pass (NukeMax)",
}
