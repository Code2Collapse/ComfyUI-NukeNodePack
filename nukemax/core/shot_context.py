"""Shot context: resolution / frame-rate presets and one normalised shot record (L9.107, Rev 3 19.16).

The record is plain JSON so it travels on a STRING socket: Shot Metadata Reader (C2C) builds it from a shot.json,
NukeMax Handoff fills its shot facts from it. No new node; no new socket type.
"""
from __future__ import annotations

import json
import logging
import math
import re
from fractions import Fraction

logger = logging.getLogger("MEC.ShotContext")

SCHEMA = "nukemax.shot_context/1"
FROM_FILE = "from shot.json"

# name -> (width, height). Values are the published raster sizes of each format.
RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "HD 1920x1080": (1920, 1080),
    "HD 1280x720": (1280, 720),
    "UHD 3840x2160": (3840, 2160),
    "DCI 2K 2048x1080": (2048, 1080),
    "DCI 2K Scope 2048x858": (2048, 858),
    "DCI 2K Flat 1998x1080": (1998, 1080),
    "DCI 4K 4096x2160": (4096, 2160),
    "PAL 720x576": (720, 576),
    "NTSC 720x486": (720, 486),
    "Square 1024x1024": (1024, 1024),
    "Vertical HD 1080x1920": (1080, 1920),
}

# name -> exact rational rate.
FPS_PRESETS: dict[str, Fraction] = {
    "23.976": Fraction(24000, 1001),
    "24": Fraction(24),
    "25": Fraction(25),
    "29.97": Fraction(30000, 1001),
    "30": Fraction(30),
    "48": Fraction(48),
    "50": Fraction(50),
    "59.94": Fraction(60000, 1001),
    "60": Fraction(60),
}

RESOLUTION_CHOICES = [FROM_FILE] + list(RESOLUTION_PRESETS)
FPS_CHOICES = [FROM_FILE] + list(FPS_PRESETS)

TEXT_KEYS = ("project", "show", "sequence", "shot", "task", "artist", "notes")


def _show(v) -> str:
    r = repr(v)
    return r if len(r) <= 60 else r[:57] + "..."


def whole(data: dict, key: str, source: str) -> int:
    """A frame number; absent / null / empty = 0. Anything unreadable is refused, naming the field and the file."""
    v = data.get(key) or 0
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{source}: field {key!r} must be a whole number, got {_show(v)}") from exc


def rate(data: dict, source: str) -> tuple[float, Fraction | None]:
    """(fps, exact rate when written as "24000/1001"); absent / null / empty / 0 = 0.0, i.e. unknown."""
    v = data.get("fps") or 0
    try:
        if isinstance(v, str) and "/" in v:
            num, _, den = v.partition("/")
            fr = Fraction(int(num), int(den))
            return float(fr), fr
        return float(v), None
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"{source}: field 'fps' must be a number such as 24 or 23.976, or a rate such as "
                         f"\"24000/1001\", got {_show(v)}") from exc


_VERSION_TEXT = re.compile(r"(?<![a-z])(?:version|ver|v)[\s_.-]*([0-9]{1,9})(?![0-9a-z]|[.,][0-9])", re.IGNORECASE)


def _version(v, warn):
    """3, 3.0, "3", "v003", "comp_v012", "v003_final" -> the number. Anything else is left out with a warning:
    a wrong number is worse than none."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    n = None
    if isinstance(v, bool):
        pass
    elif isinstance(v, int):
        n = v
    elif isinstance(v, float):
        n = int(v) if v.is_integer() else None               # NaN / Infinity / 2.7 are not versions
    elif isinstance(v, str):
        t = v.strip()
        found = {int(t)} if re.fullmatch(r"[0-9]{1,9}", t) else {int(m) for m in _VERSION_TEXT.findall(t)}
        n = found.pop() if len(found) == 1 else None         # "v001_v002" is ambiguous
    if n is None or n < 0:
        warn(f"field 'version' {_show(v)} is not one whole version number (3 or \"v003\"); version left out")
        return None
    return n


def _size(v) -> int | None:
    """Pixels; 0 for absent / null / empty, None when it cannot be read as a whole number."""
    if v is None or v == "":
        return 0
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return None
    try:
        n = int(v)
        return n if n >= 0 and (isinstance(v, str) or n == v) else None
    except (ValueError, OverflowError):
        return None


def _resolution(data: dict, warn) -> tuple[int, int]:
    """width/height, or resolution "WxH" / [w, h], or format name of a preset; 0 = unknown (with the reason)."""
    w, h = _size(data.get("width")), _size(data.get("height"))
    for key, n in (("width", w), ("height", h)):
        if n is None:
            warn(f"field {key!r} must be a whole number of pixels, got {_show(data[key])}; ignored")
    if w and h:
        return w, h
    r = data.get("resolution")
    if r:
        pair = r.lower().split("x") if isinstance(r, str) else r
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = _size(pair[0]), _size(pair[1])
            if a and b:
                return a, b
        warn(f"field 'resolution' must be \"1920x1080\" or [1920, 1080], got {_show(r)}; ignored")
    fmt = data.get("format")
    if isinstance(fmt, str) and fmt in RESOLUTION_PRESETS:
        return RESOLUTION_PRESETS[fmt]
    if fmt:
        warn(f"field 'format' {_show(fmt)} is not a resolution preset name; no resolution taken from it")
    if w or h:
        warn(f"only {'width' if w else 'height'} is usable; both width and height are needed, resolution left out")
    return 0, 0


def build(data: dict, resolution_preset: str = FROM_FILE, fps_preset: str = FROM_FILE,
          source: str = "shot data") -> dict:
    """One normalised shot record. A preset other than FROM_FILE overrides the file's value.

    Unreadable frames / fps raise (they always did); an unreadable optional fact is left out, logged with ``source``
    and listed in ``warnings``."""
    if resolution_preset not in RESOLUTION_CHOICES:
        raise ValueError(f"unknown resolution_preset {resolution_preset!r}; choose one of {RESOLUTION_CHOICES}")
    if fps_preset not in FPS_CHOICES:
        raise ValueError(f"unknown fps_preset {fps_preset!r}; choose one of {FPS_CHOICES}")
    ctx: dict = {"schema": SCHEMA}
    warnings: list[str] = []
    for k in TEXT_KEYS:
        v = data.get(k)
        if v is not None and str(v).strip():
            ctx[k] = str(v)
    if "project" not in ctx and "show" in ctx:
        ctx["project"] = ctx["show"]
    w, h = RESOLUTION_PRESETS[resolution_preset] if resolution_preset != FROM_FILE else _resolution(data, warnings.append)
    if w > 0 and h > 0:
        ctx["width"], ctx["height"] = w, h
        ctx["resolution_source"] = "preset" if resolution_preset != FROM_FILE else "file"
    if fps_preset != FROM_FILE:
        fr = FPS_PRESETS[fps_preset]
        ctx["fps"], ctx["fps_rational"], ctx["fps_source"] = round(float(fr), 6), f"{fr.numerator}/{fr.denominator}", "preset"
    else:
        fps, exact = rate(data, source)
        if math.isfinite(fps) and fps > 0:
            ctx["fps"], ctx["fps_source"] = fps, "file"
            if exact is not None:
                ctx["fps_rational"] = f"{exact.numerator}/{exact.denominator}"
        elif fps:                                             # 0 / empty = unknown, not a rate
            warnings.append(f"field 'fps' {_show(data['fps'])} is not a usable rate; left out of the shot context")
    if all(data.get(k) not in (None, "") for k in ("frame_in", "frame_out")):
        ctx["frame_in"], ctx["frame_out"] = whole(data, "frame_in", source), whole(data, "frame_out", source)
    ver = _version(data.get("version"), warnings.append)
    if ver is not None:
        ctx["version"] = ver
    if warnings:
        ctx["warnings"] = warnings
        for w_ in warnings:
            logger.warning("[MEC] %s: %s", source, w_)
    return ctx


def parse(text) -> dict:
    """A shot context STRING -> dict; refuses anything that is not one (names the problem)."""
    if not text or not str(text).strip():
        return {}
    try:
        d = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"shot_context is not JSON ({exc}); connect Shot Metadata Reader (C2C) shot_context") from exc
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise ValueError(f"shot_context is not a {SCHEMA} record; connect Shot Metadata Reader (C2C) shot_context")
    return d
