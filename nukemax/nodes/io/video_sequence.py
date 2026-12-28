# PORTED FROM: ComfyUI-ACES-IO (third_party/ComfyUI-ACES-IO) by Bishoy Samaan
# Licence: MIT — direct copy authorised by owner; attribution retained.
"""Load video files (MOV/MP4/MXF/…) as IMAGE batches via PyAV."""
from __future__ import annotations

import os

import numpy as np
import torch

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._interrupt_check import check as _c2c_check_interrupt
from ...utils.ocio_convert import apply_colorspace_convert


@resilient
class NukeMax_VideoSequenceLoad:
    DESCRIPTION = "Load frames from a video file (ProRes, H.264, DNxHD, etc.) as an IMAGE batch via PyAV."
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("image", "frame_count", "first_frame", "last_frame")
    OUTPUT_TOOLTIPS = (
        "Decoded video frames as an RGB float32 image batch; connect to comp, color, tracking, or Viewer nodes.",
        "Total number of frames returned in the batch; connect to frame-count or schedule nodes.",
        "Zero-based index of the first loaded frame; connect to metadata or range nodes.",
        "Zero-based index of the last loaded frame; connect to metadata or range nodes.",
    )

    @classmethod
    def IS_CHANGED(cls, file_path="", **kwargs):
        path = os.path.expanduser((file_path or "").strip())
        if not path or not os.path.isfile(path):
            return ("missing", path)
        st = os.stat(path)
        return hash_args_and_kwargs(path=path, mtime_ns=st.st_mtime_ns, size=st.st_size, **kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "", "multiline": False, "tooltip": "Filesystem path to the video file (MOV, MP4, MXF, etc.) to decode."}),
                "frame_mode": (("all", "range"), {"default": "all", "tooltip": "Whether to load every frame in the video (all) or slice between first_frame and last_frame (range)."}),
            },
            "optional": {
                "first_frame": ("INT", {"default": 0, "min": 0, "max": 999_999, "tooltip": "Inclusive 0-based start frame when frame_mode is 'range'. Raising it skips earlier frames."}),
                "last_frame": ("INT", {"default": 0, "min": 0, "max": 999_999, "tooltip": "Inclusive 0-based end frame when frame_mode is 'range'. Raising it includes more frames."}),
                "ocio_input_colorspace": ("STRING", {"default": "",
                    "tooltip": "File colorspace; empty = no OCIO conversion on load."}),
                "ocio_output_colorspace": ("STRING", {"default": "",
                    "tooltip": "Working colorspace after load; empty = no conversion."}),
            },
        }

    def execute(
        self,
        file_path,
        frame_mode,
        first_frame=0,
        last_frame=0,
        ocio_input_colorspace="",
        ocio_output_colorspace="",
    ):
        try:
            import av
        except ImportError as exc:
            raise ImportError(
                "VideoSequenceLoad needs PyAV to decode video. Install with: pip install av"
            ) from exc

        path = os.path.expanduser((file_path or "").strip())
        if not path:
            raise ValueError("VideoSequenceLoad: file_path is empty.")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Video file not found: {path!r}")

        # L9.111: the range is applied DURING decode (frames outside it are never converted to float32, and
        # decoding stops after last_frame), the loop honours Stop, and the container is closed on any error.
        use_range = frame_mode == "range"
        lo, hi = int(first_frame), int(last_frame)
        frames_np = []
        total = 0
        container = av.open(path)
        try:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                _c2c_check_interrupt()
                total = idx + 1
                if use_range and idx > hi:
                    break
                if use_range and idx < lo:
                    continue
                arr = frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0
                frames_np.append(arr)
        finally:
            container.close()

        if total == 0:
            raise RuntimeError(f"VideoSequenceLoad: no frames decoded from {path!r}")

        if use_range:
            if not frames_np:
                if hi < lo:
                    raise ValueError(f"VideoSequenceLoad: last_frame ({hi}) is before first_frame ({lo}); "
                                     f"set last_frame >= first_frame.")
                raise ValueError(f"VideoSequenceLoad: first_frame ({lo}) is past the end of the clip "
                                 f"({total} frames, last index {total - 1}); lower first_frame.")
            first_idx = lo
            last_idx = lo + len(frames_np) - 1  # clamped to the frames really loaded
        else:
            first_idx = 0
            last_idx = len(frames_np) - 1

        tensor = torch.from_numpy(np.stack(frames_np, axis=0))
        tensor = apply_colorspace_convert(tensor, ocio_input_colorspace, ocio_output_colorspace)
        return (tensor, tensor.shape[0], first_idx, last_idx)


NODE_CLASS_MAPPINGS = {
    "NukeMax_VideoSequenceLoad": NukeMax_VideoSequenceLoad,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_VideoSequenceLoad": "Video Sequence Load (NukeMax)",
}

# L7.66 (owner D0.48): NukeMax Read does this node's job. It leaves the menu when web/nukemax_legacy_ids.json carries its
# row (saved workflows then switch over); until then it stays, so nothing can go missing.
from ...legacy_ids import BY_OLD as _MERGED  # noqa: E402

if "NukeMax_VideoSequenceLoad" in _MERGED:
    del NODE_CLASS_MAPPINGS["NukeMax_VideoSequenceLoad"], NODE_DISPLAY_NAME_MAPPINGS["NukeMax_VideoSequenceLoad"]
