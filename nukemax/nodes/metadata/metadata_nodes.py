"""
Metadata / routing nodes (C2C):
  - MetadataWriterMEC: Write a JSON sidecar next to image outputs.
  - FrameRangeRouterMEC: Slice a video batch to a sub-range.
  - ShotMetadataNodeMEC: Read a shot.json descriptor from disk.
"""
from __future__ import annotations

import json
import logging
import os

import torch
from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ...core import shot_context as SC

logger = logging.getLogger("MEC.Metadata")


@resilient
class MetadataWriterMEC:
    """Write an arbitrary JSON sidecar to disk and pass IMAGE through."""


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Image batch to pass through unchanged."}),
                "sidecar_path": ("STRING", {"default": "", "tooltip": "Filesystem path of the JSON sidecar to write."}),
                "metadata_json": ("STRING", {"default": "{}", "multiline": True, "tooltip": "JSON object to write into the sidecar."}),
            },
            "optional": {
                "merge_existing": ("BOOLEAN", {"default": False, "tooltip": "If true, merge over an existing sidecar instead of overwriting."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "written_path")
    OUTPUT_TOOLTIPS = ("Pass-through image batch.", "Forward-slash path of the written sidecar.")
    FUNCTION = "write"
    OUTPUT_NODE = True
    CATEGORY = "C2C/Metadata"
    DESCRIPTION = "Write a JSON sidecar; pass the image through."

    def write(self, image: torch.Tensor, sidecar_path: str, metadata_json: str, merge_existing: bool = False):
        require_image_bhwc(image)
        if not sidecar_path:
            raise ValueError("sidecar_path is required.")
        try:
            payload = json.loads(metadata_json) if metadata_json.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"metadata_json is not valid JSON: {exc}") from exc
        if merge_existing and os.path.isfile(sidecar_path):
            try:
                with open(sidecar_path, "r", encoding="utf-8") as fh:
                    existing = json.load(fh)
                if isinstance(existing, dict) and isinstance(payload, dict):
                    existing.update(payload)
                    payload = existing
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("[MEC] could not merge existing sidecar (%s); overwriting.", exc)
        os.makedirs(os.path.dirname(os.path.abspath(sidecar_path)) or ".", exist_ok=True)
        with open(sidecar_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return (image, sidecar_path.replace("\\", "/"))


@resilient
class FrameRangeRouterMEC:
    """Slice a video batch (IMAGE/MASK) by frame index range.

    ``start`` is inclusive, ``end`` is exclusive. Negative values index from
    the end (Python slice semantics). Step controls stride.
    """


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Image batch to slice."}),
                "start": ("INT", {"default": 0, "min": -100000, "max": 100000, "tooltip": "Inclusive start frame index; negatives index from the end."}),
                "end": ("INT", {"default": -1, "min": -100000, "max": 100000, "tooltip": "Exclusive end frame index; -1 means to the end of the batch."}),
                "step": ("INT", {"default": 1, "min": 1, "max": 1000, "tooltip": "Frame stride."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional companion mask sliced with the same range/step."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT")
    RETURN_NAMES = ("images", "mask", "frame_count")
    OUTPUT_TOOLTIPS = ("Sliced image batch.", "Sliced mask batch (zeros if no mask provided).", "Number of frames in the output batch.")
    FUNCTION = "route"
    CATEGORY = "C2C/Metadata"
    DESCRIPTION = "Slice a video batch by [start:end:step]."

    def route(
        self, images: torch.Tensor, start: int, end: int, step: int,
        mask: torch.Tensor | None = None,
    ):
        require_image_bhwc(images, "images")
        B = images.shape[0]
        # Translate negative end "-1" → "to the end" (B), like a sentinel.
        if end == -1:
            end = B
        s = max(min(start if start >= 0 else max(B + start, 0), B), 0)
        e = max(min(end if end >= 0 else max(B + end, 0), B), 0)
        if e < s:
            s, e = e, s
        out_imgs = images[s:e:step]
        if mask is not None:
            mb = mask.shape[0]
            ee = min(e, mb)
            ss = min(s, mb)
            out_mask = mask[ss:ee:step]
        else:
            out_mask = torch.zeros((out_imgs.shape[0], out_imgs.shape[1], out_imgs.shape[2]), dtype=images.dtype)
        return (out_imgs, out_mask, int(out_imgs.shape[0]))


@resilient
class ShotMetadataNodeMEC:
    """Read a shot.json descriptor from disk and surface common fields."""


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        path = str(kwargs.get("shot_json_path") or "")       # an edited shot.json must be read again
        try:
            st = os.stat(path)
            stamp = f"{st.st_mtime_ns}:{st.st_size}"
        except (OSError, ValueError):
            stamp = "missing"
        return hash_args_and_kwargs(stamp, **kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"shot_json_path": ("STRING", {"default": "", "tooltip": "Filesystem path to a shot.json descriptor file."})},
            "optional": {
                "resolution_preset": (SC.RESOLUTION_CHOICES, {"default": SC.FROM_FILE, "tooltip": "Shot resolution: "
                                      "the file's width/height (or resolution / format), or a preset that overrides it."}),
                "fps_preset": (SC.FPS_CHOICES, {"default": SC.FROM_FILE, "tooltip": "Shot frame rate: the file's fps, "
                               "or an exact preset (23.976 = 24000/1001) that overrides it, also on the fps output."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT", "INT", "FLOAT", "STRING", "STRING", "STRING", "INT", "INT",
                    "STRING")
    RETURN_NAMES = ("show", "shot", "task", "frame_in", "frame_out", "fps", "raw_json", "project", "sequence", "width",
                    "height", "shot_context")
    OUTPUT_TOOLTIPS = ("Show name from the descriptor.", "Shot name from the descriptor.", "Task name from the descriptor.", "First frame of the shot.", "Last frame of the shot.", "Frame rate of the shot.", "Raw shot JSON re-serialized for downstream nodes.",
                       "Project name (the file's project, else its show).", "Sequence name from the descriptor.",
                       "Shot width (preset or file; 0 = unknown).", "Shot height (preset or file; 0 = unknown).",
                       "Normalised shot context JSON; connect to NukeMax Handoff shot_context.")
    FUNCTION = "read"
    CATEGORY = "C2C/Metadata"
    DESCRIPTION = "Read a shot.json descriptor; missing fields return empty defaults."

    def read(self, shot_json_path: str, resolution_preset: str = SC.FROM_FILE, fps_preset: str = SC.FROM_FILE):
        if not shot_json_path or not os.path.isfile(shot_json_path):
            raise FileNotFoundError(f"shot json not found: {shot_json_path!r}")
        with open(shot_json_path, "r", encoding="utf-8") as fh:
            try:
                data = json.load(fh)
            except ValueError as exc:                        # broken / empty JSON, or not UTF-8 text
                raise ValueError(f"{shot_json_path!r} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{shot_json_path!r} did not contain a JSON object.")
        ctx = SC.build(data, resolution_preset, fps_preset, source=repr(shot_json_path))
        fps = float(ctx["fps"]) if ctx.get("fps_source") == "preset" else (
            SC.rate(data, repr(shot_json_path))[0] if data.get("fps") else 24.0)   # text "0" stays 0.0, as before
        return (
            str(data.get("show", "")),
            str(data.get("shot", "")),
            str(data.get("task", "")),
            SC.whole(data, "frame_in", repr(shot_json_path)),
            SC.whole(data, "frame_out", repr(shot_json_path)),
            fps,
            json.dumps(data, indent=2),
            ctx.get("project", ""),
            ctx.get("sequence", ""),
            int(ctx.get("width", 0)),
            int(ctx.get("height", 0)),
            json.dumps(ctx, indent=2),
        )


NODE_CLASS_MAPPINGS = {
    "MetadataWriterMEC": MetadataWriterMEC,
    "FrameRangeRouterMEC": FrameRangeRouterMEC,
    "ShotMetadataNodeMEC": ShotMetadataNodeMEC,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MetadataWriterMEC": "Metadata Writer (C2C)",
    "FrameRangeRouterMEC": "Frame Range Router (C2C)",
    "ShotMetadataNodeMEC": "Shot Metadata Reader (C2C)",
}