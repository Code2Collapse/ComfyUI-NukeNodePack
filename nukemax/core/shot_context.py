"""Shot context: resolution / frame-rate presets and one normalised shot record (L9.107, Rev 3 19.16).

The record is plain JSON so it travels on a STRING socket: Shot Metadata Reader (C2C) builds it from a shot.json,
NukeMax Handoff fills its shot facts from it. No new node; no new socket type.
"""
from __future__ import annotations

import json
import re
from fractions import Fraction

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


def _int(v, default=0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _version(v):
    """3, "3", "v003" or "comp_v012" -> the number; None when there is none (never a made-up 0)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v)
    m = re.search(r"(\d+)\s*$", str(v or ""))
    return int(m.group(1)) if m else None


def _resolution(data: dict) -> tuple[int, int]:
    """width/height, or resolution "WxH" / [w, h], or format name of a preset; 0 = unknown."""
    w, h = _int(data.get("width")), _int(data.get("height"))
    if w > 0 and h > 0:
        return w, h
    r = data.get("resolution")
    if isinstance(r, (list, tuple)) and len(r) == 2:
        return _int(r[0]), _int(r[1])
    if isinstance(r, str) and "x" in r.lower():
        a, _, b = r.lower().partition("x")
        return _int(a.strip()), _int(b.strip())
    fmt = data.get("format")
    if isinstance(fmt, str) and fmt in RESOLUTION_PRESETS:
        return RESOLUTION_PRESETS[fmt]
    return 0, 0


def build(data: dict, resolution_preset: str = FROM_FILE, fps_preset: str = FROM_FILE) -> dict:
    """One normalised shot record. A preset other than FROM_FILE overrides the file's value."""
    if resolution_preset not in RESOLUTION_CHOICES:
        raise ValueError(f"unknown resolution_preset {resolution_preset!r}; choose one of {RESOLUTION_CHOICES}")
    if fps_preset not in FPS_CHOICES:
        raise ValueError(f"unknown fps_preset {fps_preset!r}; choose one of {FPS_CHOICES}")
    ctx: dict = {"schema": SCHEMA}
    for k in TEXT_KEYS:
        v = data.get(k)
        if v is not None and str(v).strip():
            ctx[k] = str(v)
    if "project" not in ctx and "show" in ctx:
        ctx["project"] = ctx["show"]
    w, h = RESOLUTION_PRESETS[resolution_preset] if resolution_preset != FROM_FILE else _resolution(data)
    if w > 0 and h > 0:
        ctx["width"], ctx["height"] = w, h
        ctx["resolution_source"] = "preset" if resolution_preset != FROM_FILE else "file"
    if fps_preset != FROM_FILE:
        fr = FPS_PRESETS[fps_preset]
        ctx["fps"], ctx["fps_rational"], ctx["fps_source"] = round(float(fr), 6), f"{fr.numerator}/{fr.denominator}", "preset"
    elif data.get("fps") and float(data["fps"]) > 0:          # 0 / empty = unknown, not a rate
        ctx["fps"], ctx["fps_source"] = float(data["fps"]), "file"
    fi, fo = data.get("frame_in"), data.get("frame_out")
    if fi not in (None, "") and fo not in (None, ""):
        ctx["frame_in"], ctx["frame_out"] = _int(fi), _int(fo)
    ver = _version(data.get("version"))
    if ver is not None:
        ctx["version"] = ver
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
