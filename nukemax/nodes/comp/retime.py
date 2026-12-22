# Written from scratch (no source) for L7.11 slice 2: Nuke Retime / OFlow-style retime on a B = T batch.
# Motion mode reuses this pack's own flow code (nodes/flow _farneback_like_flow = pure-torch LK, or OpenCV
# Farneback when cv2 is present, and core/flow.backward_warp). No model weights are needed.
"""Retime (L7.11 slice 2)."""
from __future__ import annotations

import math

import torch

from ...core import flow as nflow
from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._interrupt_check import check as _c2c_check_interrupt

_MODES = ("nearest", "blend", "motion")
_TW_MAX_FRAMES = 100_000   # a mistyped last key must not ask for millions of frames
_LUMA = (0.2126, 0.7152, 0.0722)


def retime_positions(n: int, speed: float, start: int, end: int, reverse: bool) -> list[float]:
    """Source position (fractional frame index into the full clip) for each output frame.

    Nuke Retime: the input range [start, end] plays at `speed`; output length = (end - start) / speed + 1 frames
    (floor, at least 1). speed 1 = every frame once; 0.5 = twice as many frames; 2 = every other frame."""
    if n < 1:
        raise ValueError("Retime: the clip is empty.")
    if speed <= 0:
        raise ValueError(f"Retime: speed must be above 0, got {speed}. Use 'reverse' to play backwards.")
    s = start % n if start < 0 else start
    e = end % n if end < 0 else end
    if not (0 <= s < n and 0 <= e < n):
        raise ValueError(f"Retime: input range {start}..{end} is outside the clip (frames 0..{n - 1}).")
    if e < s:
        raise ValueError(f"Retime: input_end ({e}) is before input_start ({s}). Swap them, or use 'reverse'.")
    span = float(e - s)
    count = int(math.floor(span / float(speed) + 1e-6)) + 1
    pos = [min(s + t * float(speed), float(e)) for t in range(count)]
    if reverse:
        pos = [float(e) - (p - s) for p in pos]
    return pos


def parse_timewarp_curve(text: str) -> list[tuple[float, float]]:
    """Nuke TimeWarp lookup curve as text: 'out:src, out:src, ...' (output frame -> input frame), sorted by out.
    Separators: comma, semicolon or newline. Empty text -> []."""
    keys = []
    for tok in str(text or "").replace(";", ",").replace(chr(10), ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"TimeWarp curve: key {tok!r} is not 'output_frame:input_frame' (e.g. '0:0, 24:12').")
        a, b = tok.split(":", 1)
        try:
            keys.append((float(a), float(b)))
        except ValueError:
            raise ValueError(f"TimeWarp curve: key {tok!r} has a non-number; write e.g. '0:0, 24:12'.") from None
        if not all(math.isfinite(v) for v in keys[-1]):
            raise ValueError(f"TimeWarp curve: key {tok!r} must use finite numbers; write e.g. '0:0, 24:12'.")
    keys.sort(key=lambda k: k[0])
    for i in range(1, len(keys)):
        if keys[i][0] == keys[i - 1][0]:
            raise ValueError(f"TimeWarp curve: output frame {keys[i][0]:g} is keyed twice.")
    return keys


def timewarp_positions(n: int, keys: list[tuple[float, float]]) -> list[float]:
    """Source position for output frames 0..last key (linear between keys, held before the first key)."""
    if n < 1:
        raise ValueError("Retime: the clip is empty.")
    if not keys:
        raise ValueError("TimeWarp curve: no keys.")
    last = int(math.floor(keys[-1][0] + 1e-6))
    if last < 0:
        raise ValueError("TimeWarp curve: the last output frame must be 0 or more.")
    if last >= _TW_MAX_FRAMES:
        raise ValueError(f"TimeWarp curve: the last key asks for {last + 1} output frames; the limit is "
                         f"{_TW_MAX_FRAMES}. Check the output frame of the last key.")
    pos = []
    for t in range(last + 1):
        if t <= keys[0][0]:
            v = keys[0][1]
        else:
            v = keys[-1][1]
            for (x0, y0), (x1, y1) in zip(keys, keys[1:]):
                if x0 <= t <= x1:
                    v = y0 + (y1 - y0) * (t - x0) / (x1 - x0)
                    break
        if not (0.0 <= v <= n - 1 + 1e-6):
            raise ValueError(f"TimeWarp curve: output frame {t} maps to input {v:g}, outside the clip (0..{n - 1}).")
        pos.append(min(max(v, 0.0), float(n - 1)))
    return pos


def _flow_pair(a_lum: torch.Tensor, b_lum: torch.Tensor):
    """(1,1,H,W) luminance pair -> (fwd a->b, bwd b->a), each (1,2,H,W) in pixels. OpenCV Farneback when cv2 is
    importable, else the pack's pure-torch LK (same choice as Compute Optical Flow 'auto')."""
    try:
        import cv2  # type: ignore
        import numpy as np  # noqa: F401
    except ImportError:
        cv2 = None
    if cv2 is not None:
        an = (a_lum[0, 0] * 255).clamp(0, 255).byte().cpu().numpy()
        bn = (b_lum[0, 0] * 255).clamp(0, 255).byte().cpu().numpy()
        f = cv2.calcOpticalFlowFarneback(an, bn, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        b = cv2.calcOpticalFlowFarneback(bn, an, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        cvt = lambda x: torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(a_lum.device, a_lum.dtype)  # noqa: E731
        return cvt(f), cvt(b), "opencv_farneback"
    from ..flow import _farneback_like_flow
    return _farneback_like_flow(a_lum, b_lum), _farneback_like_flow(b_lum, a_lum), "torch_lk"


def _lum(x_bhwc: torch.Tensor) -> torch.Tensor:
    x = x_bhwc[..., :3].float()
    if x.shape[-1] < 3:
        return x[..., :1].permute(0, 3, 1, 2)
    y = x[..., 0] * _LUMA[0] + x[..., 1] * _LUMA[1] + x[..., 2] * _LUMA[2]
    return y.unsqueeze(1)


def motion_interp(a: torch.Tensor, b: torch.Tensor, w: float, fwd: torch.Tensor, bwd: torch.Tensor) -> torch.Tensor:
    """Frame at time w in (0,1) between a (t=0) and b (t=1); a, b are (1,H,W,C).

    Direction (see memory flow-warp-direction): fwd = a->b, so a(x) ~ b(x + fwd(x)). Content at time w sits at
    I_w(x) ~ a(x - w*fwd(x)) ~ b(x - (1-w)*bwd(x)); backward_warp samples its input at x + flow, so a is warped
    with -w*fwd and b with -(1-w)*bwd, then the two are mixed by time distance. Uniform shift d: both terms give
    a(x - w*d) exactly (checked in tests/test_l711_slice2.py)."""
    ac = a.permute(0, 3, 1, 2).float()
    bc = b.permute(0, 3, 1, 2).float()
    wa = nflow.backward_warp(ac, -float(w) * fwd)
    wb = nflow.backward_warp(bc, -(1.0 - float(w)) * bwd)
    return ((1.0 - w) * wa + w * wb).permute(0, 2, 3, 1)


@resilient
class Retime:
    DESCRIPTION = ("Nuke Retime / OFlow on a clip (batch = frames): plays the input range at 'speed' (0.5 = slow "
                   "motion with twice the frames, 2 = twice as fast). In-between frames are picked (nearest), mixed "
                   "(blend) or optical-flow interpolated (motion: the pack's own flow, no model download). One "
                   "output frame is computed at a time; no full-clip flow cache.")
    CATEGORY = "NukeMax/Time"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "info")
    OUTPUT_TOOLTIPS = (
        "The re-timed clip (frame count from speed and range); connect to Write, Merge or a video saver.",
        "The mask re-timed the same way (empty when no mask was connected); connect to Merge or a mask input.",
        "Plain-English summary: frame counts, speed, mode and flow method used.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Clip to retime; batch index = frame."}),
            "speed": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01,
                      "tooltip": "Playback speed. 1 = unchanged, 0.5 = half speed (twice the frames), 2 = double "
                                 "speed (half the frames)."}),
            "mode": (list(_MODES), {"default": "blend",
                     "tooltip": "In-between frames: nearest = pick the closest frame; blend = linear mix of the two "
                                "neighbours; motion = optical-flow warp of both neighbours (slower, sharper)."}),
            "input_start": ("INT", {"default": 0, "min": -100000, "max": 100000, "step": 1,
                            "tooltip": "First input frame used (negative counts from the end)."}),
            "input_end": ("INT", {"default": -1, "min": -100000, "max": 100000, "step": 1,
                          "tooltip": "Last input frame used (-1 = the last frame)."}),
            "reverse": ("BOOLEAN", {"default": False, "tooltip": "Play the range backwards."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Optional mask clip, retimed with the same mapping (1 frame or as many as the image)."}),
            "timewarp_curve": ("STRING", {"default": "", "multiline": False,
                               "tooltip": "Optional Nuke TimeWarp curve 'output_frame:input_frame, ...' (e.g. "
                                          "'0:0, 24:12, 48:48' = slow then catch up). Linear between keys, fractional "
                                          "input frames use 'mode'. When set, speed / input range / reverse are "
                                          "ignored. Empty = normal Retime."}),
        }}

    def execute(self, image, speed, mode, input_start, input_end, reverse, mask=None, timewarp_curve=""):
        require_image_bhwc(image)
        if mode not in _MODES:
            raise ValueError(f"Retime: mode must be one of {', '.join(_MODES)}, got {mode!r}.")
        n, h, w = image.shape[:3]
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            if mask.shape[0] == 1 and n > 1:
                mask = mask.expand(n, -1, -1)
            if mask.shape[0] != n or mask.shape[1:3] != (h, w):
                raise ValueError(f"Retime: mask is {tuple(mask.shape)} but the image clip is {n}x{h}x{w} "
                                 "(frames x height x width). Give it 1 frame or the same frames and size.")
            mask = mask.to(image.device)
        tw_keys = parse_timewarp_curve(timewarp_curve)
        if tw_keys:
            pos = timewarp_positions(n, tw_keys)
        else:
            pos = retime_positions(n, float(speed), int(input_start), int(input_end), bool(reverse))
        outs, mouts = [], []
        method = "none"
        pair_key, pair = None, None                  # only the current neighbour pair's flow is kept
        for p in pos:
            _c2c_check_interrupt()
            lo = int(math.floor(p + 1e-9))
            fr = p - lo
            if fr < 1e-6 or lo + 1 >= n:
                outs.append(image[lo:lo + 1])
                if mask is not None:
                    mouts.append(mask[lo:lo + 1])
                continue
            if mode == "nearest":
                k = lo + 1 if fr >= 0.5 else lo
                outs.append(image[k:k + 1])
                if mask is not None:
                    mouts.append(mask[k:k + 1])
                continue
            a, b = image[lo:lo + 1], image[lo + 1:lo + 2]
            if mode == "blend":
                outs.append((a.float() * (1.0 - fr) + b.float() * fr).to(image.dtype))
                if mask is not None:
                    ma, mb = mask[lo:lo + 1], mask[lo + 1:lo + 2]
                    mouts.append((ma.float() * (1.0 - fr) + mb.float() * fr).to(mask.dtype))
                continue
            if pair_key != lo:
                fwd, bwd, method = _flow_pair(_lum(a), _lum(b))
                pair_key, pair = lo, (fwd, bwd)
            fwd, bwd = pair
            outs.append(motion_interp(a, b, fr, fwd, bwd).to(image.dtype))
            if mask is not None:
                ma = mask[lo:lo + 1].unsqueeze(-1)
                mb = mask[lo + 1:lo + 2].unsqueeze(-1)
                mouts.append(motion_interp(ma, mb, fr, fwd, bwd)[..., 0].clamp(0, 1).to(mask.dtype))
        out = torch.cat(outs, dim=0).contiguous()
        if mask is None:
            m = torch.zeros((out.shape[0], h, w), dtype=torch.float32, device=image.device)
        else:
            m = torch.cat(mouts, dim=0).contiguous()
        info = (f"Retime: {n} input frames, range {pos[0] if reverse else min(pos):g}..{max(pos):g}"
                f"{' reversed' if reverse else ''}, speed {float(speed):g} -> {out.shape[0]} output frames, "
                f"mode {mode}.")
        if tw_keys:
            info = (f"Retime (TimeWarp curve, {len(tw_keys)} keys): {n} input frames -> {out.shape[0]} output "
                    f"frames, input {min(pos):g}..{max(pos):g}, mode {mode}; speed/range/reverse ignored.")
        if mode == "motion":
            info += (f" Flow: {method} (built-in, no model download)." if method != "none"
                     else " No in-between frames were needed, so no flow was computed.")
        return (out, m, info)


NODE_CLASS_MAPPINGS = {"NukeMax_Retime": Retime}
NODE_DISPLAY_NAME_MAPPINGS = {"NukeMax_Retime": "Retime (NukeMax)"}
