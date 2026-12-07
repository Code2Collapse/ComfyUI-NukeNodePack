"""Shared Nuke-style per-knob keyframe curves (Transform, CornerPin). L7.28: moved out of essentials/__init__.py so
essentials2 no longer imports essentials at module level (one module failing no longer takes down the other).
Clean-room (L7.11 slices 16/17)."""
from __future__ import annotations

import json
import math


def _fmt(v):
    return f"{v:g}"


def _parse_keyframes(text, knobs, label, example, ranges=None):
    """Shared keyframe parser: JSON {knob: {frame: value}, "interpolation": ...} ->
    ({knob_index: [(frame, value), ...] sorted}, interpolation). Empty -> ({}, "linear").
    Frames and values must be finite. ``ranges`` (optional) maps knob -> (min, max): a keyed value outside it raises a
    ValueError naming the knob, the frame and the valid range (the widget's own limits)."""
    t = (text or "").strip()
    if not t:
        return {}, "linear"
    try:
        data = json.loads(t)
    except Exception as e:
        raise ValueError(f"{label} keyframes is not valid JSON ({e}). Example: {example}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{label} keyframes must be a JSON object of knob -> {{frame: value}}.")
    interp = str(data.pop("interpolation", "linear"))
    if interp not in ("linear", "smooth", "constant"):
        raise ValueError(f"{label} keyframes interpolation '{interp}' is not linear, smooth or constant.")
    curves = {}
    for k, v in data.items():
        if k not in knobs:
            raise ValueError(f"{label} keyframes: unknown knob '{k}'. Use one of {', '.join(knobs)}.")
        if not isinstance(v, dict) or not v:
            raise ValueError(f"{label} keyframes: '{k}' needs an object of frame -> value, e.g. {{\"0\": 1.0}}.")
        try:
            keys = sorted((float(f), float(val)) for f, val in v.items())
        except (TypeError, ValueError) as e:
            raise ValueError(f"{label} keyframes: '{k}' has a non-numeric frame or value ({e}).") from e
        lo_hi = (ranges or {}).get(k)
        for f, val in keys:
            if not math.isfinite(f):
                raise ValueError(f"{label} keyframes: '{k}' has a non-finite frame ({f}); frames are batch indices.")
            if not math.isfinite(val):
                raise ValueError(f"{label} keyframes: '{k}' at frame {_fmt(f)} is {val}; values must be finite"
                                 + (f" (valid range {_fmt(lo_hi[0])} .. {_fmt(lo_hi[1])})." if lo_hi else "."))
            if lo_hi and not (lo_hi[0] <= val <= lo_hi[1]):
                raise ValueError(f"{label} keyframes: '{k}' at frame {_fmt(f)} is {_fmt(val)}, outside the valid "
                                 f"range {_fmt(lo_hi[0])} .. {_fmt(lo_hi[1])} (the widget's limits).")
        curves[knobs.index(k)] = keys
    return curves, interp


def _eval_curve(keys, t, interp):
    """Value of a key list at (fractional) frame t; held before the first and after the last key."""
    if t <= keys[0][0]:
        return keys[0][1]
    if t >= keys[-1][0]:
        return keys[-1][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f0 <= t <= f1:
            if interp == "constant" or f1 == f0:
                return v0 if t < f1 else v1
            u = (t - f0) / (f1 - f0)
            if interp == "smooth":
                u = u * u * (3.0 - 2.0 * u)
            return v0 + (v1 - v0) * u
    return keys[-1][1]
