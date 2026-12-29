"""Parsers for Mocha Pro export formats.

Supported formats:
  - Mocha "Nuke Corner-Pin (.nk)" — embedded CornerPin2D blocks with
    `to1`..`to4` keyed via Nuke's `{{curve x1001 v v ...} {curve ...}}` syntax.
  - Mocha "Nuke Transform (.nk)" — Transform/Tracker4 with translate /
    rotate / scale / center keyframes.
  - Mocha "After Effects (.txt)" / generic ASCII corner pin: tab- or
    space-separated `frame x1 y1 x2 y2 x3 y3 x4 y4` rows.
  - Mocha "After Effects (.txt)" generic transform: `frame tx ty rot sx sy`.
  - Mocha "Shape Data (.nk)" — Roto/RotoPaint nodes with curves.
  - Mocha "Lens Calibration (.txt)" — key/value pairs with focal_length,
    distortion (k1,k2), principal point, etc.
  - Mocha project (.mocha) — zipped XML with project state.

Parsers are intentionally permissive. When a file is partially
recognised the parser returns whatever it could extract and leaves the
rest as None / empty so downstream nodes can still operate.
"""
from __future__ import annotations

import io
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Any, Iterable

import torch

from ...types import MochaTrack, MochaLens, MochaProject


# -----------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _floats(line: str) -> list[float]:
    return [float(s) for s in _NUMBER_RE.findall(line)]


def _read_text(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    # Most Mocha exports are ASCII; tolerate UTF-8 BOM.
    return raw.decode("utf-8-sig", errors="replace")


# -----------------------------------------------------------------------
# Nuke .nk curve parser
# -----------------------------------------------------------------------
# Nuke writes an animated channel as `{curve x1001 10 10.5 11 x1020 14}`: `xN` sets the frame of the next value, and a
# value without its own `x` comes one spacing after the last (the spacing of the two keys before it; 1 at the start).
# Checked against production scripts: `x1001 1.5 x1021 1.8 x1031 3 2.5 x1043 2` has 2.5 at 1041. Letters are
# interpolation and tangent flags (i, L, K, C, S, s0, t1 ...). A 2D knob is `{{curve ...} {curve ...}}`, `{10 {curve ...}}`
# or, when both axes are the same (scale), `{{curve ...}}`.
_CURVE_RE = re.compile(r"\{curve\b([^{}]*)\}")
_NUM = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_CURVE_TOKEN_RE = re.compile(rf"x({_NUM})|([A-Za-z]+(?:{_NUM})?)|({_NUM})")


class _NkKeys(dict):
    """{frame: value} with real Nuke frame numbers (a shot often starts at 1001)."""


def _parse_nk_curve(curve_text: str) -> dict[int, float]:
    """Return {frame: value} from a Nuke `{curve ...}` body."""
    body = re.sub(r"^\s*\{?\s*curve\b", "", curve_text).strip().rstrip("}")
    tokens = _CURVE_TOKEN_RE.findall(body)
    if not any(x for x, _flag, _v in tokens):
        nums = [float(v) for _x, _flag, v in tokens if v]
        if len(nums) == 1:
            return {0: nums[0]}
        # plain `frame value frame value` pairs (hand-written text; Nuke itself always writes x)
        return {int(round(nums[i])): nums[i + 1] for i in range(0, len(nums) - 1, 2)}
    out = _NkKeys()
    last: float | None = None
    step = 1.0
    explicit: float | None = None
    for x, _flag, v in tokens:
        if x:
            explicit = float(x)
        elif v:
            frame = explicit if explicit is not None else (last + step if last is not None else 0.0)
            if explicit is not None and last is not None and explicit > last:
                step = explicit - last
            explicit, last = None, frame
            out[int(round(frame))] = float(v)
    return out


def _nk_components(text: str) -> list[dict[int, float]]:
    """The components of a knob value `{...}`: one dict per number or curve. An expression is a clear error."""
    inner = text.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1]
    out: list[dict[int, float]] = []
    for m in re.finditer(rf"\{{curve\b[^{{}}]*\}}|\{{([^{{}}]*)\}}|({_NUM})(?![\w.])", inner):
        if m.group(0).startswith("{curve"):
            out.append(_parse_nk_curve(m.group(0)))
        elif m.group(2) is not None:
            out.append({0: float(m.group(2))})
        else:
            raise ValueError(f"the .nk value {{{m.group(1).strip()[:80]}}} is an expression, which cannot be read outside "
                             "Nuke. In Nuke, right-click the knob, choose Edit > Generate to bake it, then export again.")
    return out


def _parse_nk_2d_point(text: str) -> tuple[dict[int, float], dict[int, float]] | None:
    """Parse `{x y}` / `{{curve ...} {curve ...}}` -> (x_kf, y_kf); one component is used for both axes."""
    parts = _nk_components(text)
    if not parts or not all(parts[:2]):
        return None
    return (parts[0], parts[1] if len(parts) > 1 else parts[0])


def _rebase(kfs: Iterable[dict[int, float]]) -> list[dict[int, float]]:
    """Move Nuke frame numbers so the first keyed frame of the node is batch frame 0. A curve with one value is a
    constant and does not set the start."""
    kfs = list(kfs)
    starts = [min(d) for d in kfs if isinstance(d, _NkKeys) and len(d) > 1]
    f0 = min(starts) if starts else 0
    return [{f - f0: v for f, v in d.items()} if isinstance(d, _NkKeys) and len(d) > 1
            else ({0: next(iter(d.values()))} if isinstance(d, _NkKeys) and d else dict(d)) for d in kfs]


def _nk_node(text: str, *classes: str) -> str:
    """The body of the first node of one of ``classes``; the whole text when none is named (a pasted fragment)."""
    m = re.search(rf"^\s*(?:{'|'.join(classes)})\s*\{{", text, flags=re.M)
    if not m:
        return text
    depth = 1
    for i in range(m.end(), len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[m.end():i]
    return text[m.end():]


def _nk_static(text: str, key: str) -> str:
    m = re.search(rf"^\s*{key}\s+(\S+)\s*$", text, flags=re.M)
    return m.group(1).strip().lower() if m else ""


def _to_image_space(canvas_h: float) -> torch.Tensor:
    """Nuke pixels (origin bottom-left, pixel edges) -> image pixels (origin top-left, pixel centres)."""
    return torch.tensor([[1.0, 0.0, -0.5], [0.0, -1.0, canvas_h - 0.5], [0.0, 0.0, 1.0]], dtype=torch.float64)


def _homography(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src.tolist(), dst.tolist()):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    try:
        h = torch.linalg.solve(torch.tensor(rows, dtype=torch.float64), torch.tensor(rhs, dtype=torch.float64))
    except Exception as exc:  # noqa: BLE001 - three pins on one line / two equal pins
        raise ValueError("corner pin .nk: the four pins do not form a quad (two are equal or three are on a line)") from exc
    return torch.cat([h, torch.ones(1, dtype=torch.float64)]).reshape(3, 3)


def _resolve_keyframes(kf: dict[int, float], T: int) -> torch.Tensor:
    """Linearly interpolate keyframes onto frames 0..T-1."""
    if not kf:
        return torch.zeros(T)
    fs = sorted(kf.keys())
    vals = torch.tensor([kf[f] for f in fs], dtype=torch.float32)
    out = torch.zeros(T, dtype=torch.float32)
    for t in range(T):
        if t <= fs[0]:
            out[t] = vals[0]
        elif t >= fs[-1]:
            out[t] = vals[-1]
        else:
            # Find bracket
            for i in range(len(fs) - 1):
                if fs[i] <= t <= fs[i + 1]:
                    span = fs[i + 1] - fs[i]
                    a = (t - fs[i]) / max(span, 1)
                    out[t] = (1 - a) * vals[i] + a * vals[i + 1]
                    break
    return out


def _frame_range(*kf_dicts: dict[int, float], default: int = 1) -> int:
    last = 0
    for d in kf_dicts:
        if d:
            last = max(last, max(d.keys()))
    return max(last + 1, default)


# -----------------------------------------------------------------------
# Corner-pin parsers
# -----------------------------------------------------------------------
def parse_corner_pin(path: str, canvas_w: int, canvas_h: int, name: str = "mocha_cp") -> MochaTrack:
    """Auto-detect .nk vs .txt and return a MOCHA_TRACK (kind=corner_pin)."""
    text = _read_text(path)
    return parse_corner_pin_text(text, canvas_w, canvas_h, name, hint_nk=path.lower().endswith(".nk"))


def parse_corner_pin_text(text: str, canvas_w: int, canvas_h: int,
                          name: str = "mocha_cp", hint_nk: bool = False) -> MochaTrack:
    """Corner-pin parser that takes the export content directly as a string."""
    if hint_nk or "CornerPin2D" in text:
        return _parse_corner_pin_nk(text, canvas_w, canvas_h, name)
    # Mocha Pro's "Copy to Clipboard" produces the Adobe After Effects
    # "Keyframe Data" block — THE format users actually paste. Detect it
    # before the generic ASCII fallback (its rows are `frame x y`, which the
    # 9-number ASCII parser would reject).
    if "Keyframe Data" in text and re.search(r"^Effects\t", text, flags=re.M):
        return _parse_corner_pin_ae_keyframes(text, canvas_w, canvas_h, name)
    return _parse_corner_pin_ascii(text, canvas_w, canvas_h, name)


# ── Adobe After Effects "Keyframe Data" clipboard (Mocha: Copy to Clipboard) ──
#
#   Adobe After Effects 8.0 Keyframe Data
#   \t Units Per Second \t 23.976
#   \t Source Width \t 1920
#   \t Source Height \t 1080
#   ...
#   Effects \t Corner Pin #1 \t Upper Left #2
#   \t Frame \t X pixels \t Y pixels
#   \t 0 \t 100.5 \t 200.3
#   ...
#   End of Keyframe Data
#
# Two corner effects exist in the wild:
#   "Corner Pin"    → properties named Upper Left / Upper Right /
#                     Lower Left / Lower Right
#   "CC Power Pin"  → properties -0004 (TL), -0005 (TR), -0006 (BL), -0007 (BR)
# AE coordinates are image-space (origin top-left, Y down) — the same
# convention as MochaTrack, so no flip. Corner order maps to TL,TR,BR,BL.

_AE_CORNER_SLOTS = {
    # "Corner Pin" property names → MochaTrack corner index (TL,TR,BR,BL)
    "upper left": 0, "upper right": 1, "lower right": 2, "lower left": 3,
    # "CC Power Pin" numeric property ids
    "0004": 0, "0005": 1, "0007": 2, "0006": 3,
}


def _ae_header_dims(text: str) -> tuple[int | None, int | None]:
    w = h = None
    mw = re.search(r"Source Width\t([0-9.]+)", text)
    mh = re.search(r"Source Height\t([0-9.]+)", text)
    if mw:
        w = int(float(mw.group(1)))
    if mh:
        h = int(float(mh.group(1)))
    return w, h


def _parse_corner_pin_ae_keyframes(text: str, canvas_w: int, canvas_h: int,
                                   name: str) -> MochaTrack:
    # The clipboard block knows the true plate size — prefer it over widgets.
    src_w, src_h = _ae_header_dims(text)
    if src_w:
        canvas_w = src_w
    if src_h:
        canvas_h = src_h

    # Split into per-property sections at each "Effects\t<group>\t<property>" line.
    corners: dict[int, dict[int, tuple[float, float]]] = {}
    sections = re.split(r"^Effects\t", text, flags=re.M)[1:]
    for sec in sections:
        header, _, body = sec.partition("\n")
        prop = header.split("\t")[-1].strip().lower()
        slot = None
        for key, idx in _AE_CORNER_SLOTS.items():
            if key in prop:
                slot = idx
                break
        if slot is None:
            continue  # Rotation / Scale / Enable Expansion etc. — not a corner
        kf: dict[int, tuple[float, float]] = {}
        for line in body.splitlines():
            if line.strip().lower().startswith(("frame", "end of keyframe")):
                continue
            nums = _floats(line)
            if len(nums) >= 3:
                kf[int(nums[0])] = (nums[1], nums[2])
        if kf:
            corners[slot] = kf

    if len(corners) < 4:
        raise ValueError(
            "After Effects clipboard data found, but only %d of the 4 corner-pin "
            "properties were present. In Mocha choose Export → 'After Effects "
            "Corner Pin' (or CC Power Pin) → Copy to Clipboard, then paste the "
            "whole block." % len(corners)
        )

    frames = sorted({f for kf in corners.values() for f in kf})
    f0, f1 = frames[0], frames[-1]
    T = f1 - f0 + 1
    params = torch.zeros(T, 4, 2, dtype=torch.float32)
    for slot in range(4):
        kf = corners[slot]
        last = kf[min(kf)]
        for t in range(T):
            if (t + f0) in kf:
                last = kf[t + f0]
            params[t, slot, 0] = last[0]
            params[t, slot, 1] = last[1]
    return MochaTrack(
        kind="corner_pin", params=params,
        canvas_h=canvas_h, canvas_w=canvas_w, name=name,
    )


def _parse_corner_pin_nk(text: str, canvas_w: int, canvas_h: int, name: str) -> MochaTrack:
    """Nuke CornerPin2D -> corners TL, TR, BR, BL in image pixels. Nuke's pins run bottom-left, bottom-right, top-right,
    top-left with y up. When `from` is a full picture (it starts at 0,0) the picture's corners land on the `to` pins;
    any other `from` (pins placed on a feature of a reference frame) moves the whole canvas by from -> to."""
    text = _nk_node(text, "CornerPin2D")
    W, H = float(canvas_w), float(canvas_h)
    default = [(0.0, 0.0), (W, 0.0), (W, H), (0.0, H)]
    pins: dict[str, list[tuple[dict, dict]]] = {"to": [], "from": []}
    for side in ("to", "from"):
        for i in range(4):
            parsed = _block_2d(text, f"{side}{i + 1}")
            if parsed is None:
                if side == "to":
                    raise ValueError(f"corner pin .nk missing to{i + 1}")
                parsed = ({0: default[i][0]}, {0: default[i][1]})
            pins[side].append(parsed)
    if _nk_static(text, "invert") == "true":
        pins["to"], pins["from"] = pins["from"], pins["to"]
    flat = _rebase([d for side in ("to", "from") for pair in pins[side] for d in pair])
    T = _frame_range(*flat)
    vals = torch.stack([_resolve_keyframes(d, T) for d in flat], dim=1).double().reshape(T, 2, 4, 2)
    img = _to_image_space(H)
    params = torch.zeros(T, 4, 2, dtype=torch.float32)
    for t in range(T):
        to, frm = vals[t, 0], vals[t, 1]
        x1, y1 = float(frm[2, 0]), float(frm[2, 1])
        full = torch.tensor([[0.0, 0.0], [x1, 0.0], [x1, y1], [0.0, y1]], dtype=torch.float64)
        w, h = (x1, y1) if x1 > 1 and y1 > 1 and torch.allclose(frm, full, atol=1e-3) else (W, H)
        # centres of the picture's corner pixels, TL TR BR BL, in Nuke pixels
        rect = torch.tensor([[0.5, h - 0.5, 1], [w - 0.5, h - 0.5, 1], [w - 0.5, 0.5, 1], [0.5, 0.5, 1]], dtype=torch.float64)
        q = rect @ (img @ _homography(frm, to)).T
        params[t] = (q[:, :2] / q[:, 2:3]).float()
    return MochaTrack(
        kind="corner_pin", params=params,
        canvas_h=canvas_h, canvas_w=canvas_w, name=name,
    )


def _parse_corner_pin_ascii(text: str, canvas_w: int, canvas_h: int, name: str) -> MochaTrack:
    rows: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        nums = _floats(s)
        # Need at least 9 numbers: frame + 4 xy
        if len(nums) >= 9:
            rows.append(nums[:9])
    if not rows:
        raise ValueError("no corner-pin rows found in ASCII export")
    rows.sort(key=lambda r: r[0])
    T = int(rows[-1][0]) - int(rows[0][0]) + 1
    f0 = int(rows[0][0])
    params = torch.zeros(T, 4, 2, dtype=torch.float32)
    last = None
    by_frame = {int(r[0]) - f0: r[1:9] for r in rows}
    for t in range(T):
        if t in by_frame:
            last = by_frame[t]
        if last is None:
            last = rows[0][1:9]
        for i in range(4):
            params[t, i, 0] = last[i * 2]
            params[t, i, 1] = last[i * 2 + 1]
    return MochaTrack(
        kind="corner_pin", params=params,
        canvas_h=canvas_h, canvas_w=canvas_w, name=name,
    )


# -----------------------------------------------------------------------
# Transform parsers
# -----------------------------------------------------------------------
def parse_transform(path: str, canvas_w: int, canvas_h: int, name: str = "mocha_xf") -> MochaTrack:
    text = _read_text(path)
    return parse_transform_text(text, canvas_w, canvas_h, name, hint_nk=path.lower().endswith(".nk"))


def parse_transform_text(text: str, canvas_w: int, canvas_h: int,
                         name: str = "mocha_xf", hint_nk: bool = False) -> MochaTrack:
    """Transform parser that takes export content directly as a string."""
    if hint_nk or "Transform" in text or "Tracker4" in text:
        return _parse_transform_nk(text, canvas_w, canvas_h, name)
    return _parse_transform_ascii(text, canvas_w, canvas_h, name)


def _block_2d(text: str, key: str) -> tuple[dict, dict] | None:
    _NESTED1 = r"\{(?:[^{}]|\{[^{}]*\})*\}"
    m = re.search(rf"\b{key}\s*({_NESTED1})", text, flags=re.S)
    if not m:
        return None
    try:
        parsed = _parse_nk_2d_point(m.group(1))
    except ValueError as exc:
        raise ValueError(f"{key}: {exc}") from None
    if parsed is None:
        raise ValueError(f".nk export: could not read the value of {key}")
    return parsed


def _block_1d(text: str, key: str) -> dict[int, float] | None:
    m = re.search(rf"\b{key}\s+(.+)", text)
    if not m:
        return None
    val_text = m.group(1).strip()
    if val_text.startswith("{"):
        cm = _CURVE_RE.search(val_text)
        if cm:
            return _parse_nk_curve(cm.group(0))
        try:
            parts = _nk_components(val_text)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from None
        return parts[0] if parts else None
    nums = _floats(val_text)
    if nums:
        return {0: nums[0]}
    return None


def _parse_transform_nk(text: str, canvas_w: int, canvas_h: int, name: str) -> MochaTrack:
    text = _nk_node(text, "Transform", "TransformMasked", "Tracker4", "Tracker3")
    trans = _block_2d(text, "translate") or ({0: 0.0}, {0: 0.0})
    center = _block_2d(text, "center") or ({0: canvas_w * 0.5}, {0: canvas_h * 0.5})
    scale = _block_2d(text, "scale")
    if scale is None:
        sd = _block_1d(text, "scale") or {0: 1.0}
        scale = (sd, dict(sd))
    rot = _block_1d(text, "rotate") or {0: 0.0}

    all_kf = _rebase((trans[0], trans[1], scale[0], scale[1], center[0], center[1], rot))
    T = _frame_range(*all_kf)
    tx, ty, sx, sy, cx, cy, deg = (_resolve_keyframes(d, T).tolist() for d in all_kf)
    inverted = _nk_static(text, "invert") == "true" or _nk_static(text, "invert_matrix") == "true"
    img = _to_image_space(float(canvas_h))
    img_inv = torch.linalg.inv(img)

    params = torch.zeros(T, 6, dtype=torch.float32)
    for t in range(T):
        # Nuke: x' = R(angle) * S * (x - c) + c + t, y up and the angle counter-clockwise
        rad = math.radians(deg[t])
        a, b = sx[t] * math.cos(rad), -sy[t] * math.sin(rad)
        c, d = sx[t] * math.sin(rad), sy[t] * math.cos(rad)
        m = torch.tensor([[a, b, -a * cx[t] - b * cy[t] + cx[t] + tx[t]],
                          [c, d, -c * cx[t] - d * cy[t] + cy[t] + ty[t]], [0.0, 0.0, 1.0]], dtype=torch.float64)
        if inverted:
            if abs(a * d - b * c) < 1e-12:
                raise ValueError(f"transform .nk: scale is 0 on frame {t}, so the inverted transform does not exist")
            m = torch.linalg.inv(m)
        params[t] = (img @ m @ img_inv)[:2].reshape(6).float()
    return MochaTrack(
        kind="transform", params=params,
        canvas_h=canvas_h, canvas_w=canvas_w, name=name,
    )


def _parse_transform_ascii(text: str, canvas_w: int, canvas_h: int, name: str) -> MochaTrack:
    rows: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        nums = _floats(s)
        # frame tx ty rot sx sy  (Mocha "AE" generic transform export)
        if len(nums) >= 6:
            rows.append(nums[:6])
    if not rows:
        raise ValueError("no transform rows found in ASCII export")
    rows.sort(key=lambda r: r[0])
    f0 = int(rows[0][0])
    T = int(rows[-1][0]) - f0 + 1
    cx, cy = canvas_w * 0.5, canvas_h * 0.5
    params = torch.zeros(T, 6, dtype=torch.float32)
    by_frame = {int(r[0]) - f0: r[1:6] for r in rows}
    last = rows[0][1:6]
    for t in range(T):
        if t in by_frame:
            last = by_frame[t]
        tx, ty, deg, sx, sy = last
        rad = deg * 3.141592653589793 / 180.0
        import math
        a = sx * math.cos(rad)
        b = -sy * math.sin(rad)
        c = sx * math.sin(rad)
        d = sy * math.cos(rad)
        tx_full = -a * cx - b * cy + cx + tx
        ty_full = -c * cx - d * cy + cy + ty
        params[t] = torch.tensor([a, b, tx_full, c, d, ty_full])
    return MochaTrack(
        kind="transform", params=params,
        canvas_h=canvas_h, canvas_w=canvas_w, name=name,
    )


# -----------------------------------------------------------------------
# Shape parser (.nk Roto/RotoPaint)
# -----------------------------------------------------------------------
def parse_shape_nk(path: str, canvas_w: int, canvas_h: int) -> list[dict]:
    """Return a list of {points_per_frame: (T,N,2) tensor, name: str, closed: bool}.

    Permissive parse: walks each `Bezier { ... }` / `Shape { ... }` sub-block
    inside a Roto/RotoPaint node and pulls per-vertex point curves.
    """
    return parse_shape_text(_read_text(path), canvas_w, canvas_h)


def parse_shape_text(text: str, canvas_w: int, canvas_h: int) -> list[dict]:
    """Same as parse_shape_nk but reads the .nk content directly from a string
    (clipboard paste / upload payload)."""
    shapes: list[dict] = []
    # Find sub-blocks. A vertex looks like `point { {curve ...} {curve ...} }`.
    # We grep for these directly; ordering inside the file is the polygon order.
    # Group vertices by their containing `Bezier` / `Shape` block.
    # Match Bezier/Shape blocks, and also layer { points { } } style from Roto.
    block_re = re.compile(r"(?:Bezier|Shape|layer)\s*\{(.*?)\n\s*\}", flags=re.S)
    # point entries: point { {curve x} {curve y} } — one outer brace containing the two curves.
    _NESTED1 = r"\{(?:[^{}]|\{[^{}]*\})*\}"
    point_re = re.compile(rf"\bpoint\s*({_NESTED1})", flags=re.S)
    for bm in block_re.finditer(text):
        body = bm.group(1)
        verts = []
        for pm in point_re.finditer(body):
            parsed = _parse_nk_2d_point(pm.group(1))
            if parsed is not None:
                verts.append(parsed)
        if not verts:
            continue
        all_kf = _rebase([d for pair in verts for d in pair])
        verts = list(zip(all_kf[0::2], all_kf[1::2]))
        T = _frame_range(*all_kf)
        N = len(verts)
        pts = torch.zeros(T, N, 2, dtype=torch.float32)
        for i, (xk, yk) in enumerate(verts):
            pts[:, i, 0] = _resolve_keyframes(xk, T)
            pts[:, i, 1] = _resolve_keyframes(yk, T)
        shapes.append({
            "points_per_frame": pts,
            "name": f"shape_{len(shapes)}",
            "closed": True,
            "canvas_h": canvas_h, "canvas_w": canvas_w,
        })
    if not shapes:
        raise ValueError(
            "no Bezier/Shape blocks recognised in Mocha shape .nk export")
    return shapes


# -----------------------------------------------------------------------
# Lens parser
# -----------------------------------------------------------------------
_LENS_KEYS = {"fx", "fy", "focal_length", "focal_length_x", "focal_length_y", "cx", "cy", "principal_x", "principal_y",
              "k1", "k2", "p1", "p2", "distortion"}


def parse_lens(path: str, canvas_w: int, canvas_h: int) -> MochaLens:
    text = _read_text(path)
    kv: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # Accept both `key = value` and `key value` (space-separated)
        m = re.match(r"([A-Za-z_][\w_]*)\s*(?:[:=]\s*)?(.+)", s)
        if not m:
            continue
        nums = _floats(m.group(2))
        if nums:
            kv[m.group(1).lower()] = nums[0]
    if not kv.keys() & _LENS_KEYS:
        raise ValueError(
            "Mocha Import Lens: this file holds no lens values (k1, k2, p1, p2, focal_length, principal_x ...). Export "
            "the lens calibration text from Mocha Pro. A Nuke LensDistortion script is a different lens model and "
            "cannot be read here.")
    fx = kv.get("fx") or kv.get("focal_length_x") or kv.get("focal_length") or canvas_w
    fy = kv.get("fy") or kv.get("focal_length_y") or fx
    cx = kv.get("cx") or kv.get("principal_x") or canvas_w * 0.5
    cy = kv.get("cy") or kv.get("principal_y") or canvas_h * 0.5
    k1 = kv.get("k1") or kv.get("distortion") or 0.0
    k2 = kv.get("k2") or 0.0
    p1 = kv.get("p1") or 0.0
    p2 = kv.get("p2") or 0.0
    return MochaLens(
        fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy),
        k1=float(k1), k2=float(k2), p1=float(p1), p2=float(p2),
        canvas_h=canvas_h, canvas_w=canvas_w,
    )


# -----------------------------------------------------------------------
# .mocha project parser (zipped XML)
# -----------------------------------------------------------------------
def parse_mocha_project(path: str) -> MochaProject:
    """Best-effort parse of the zipped XML inside a .mocha project."""
    raw_xml = ""
    try:
        with zipfile.ZipFile(path, "r") as z:
            # Mocha typically stores the project XML as project.xml or
            # mochaproject.xml; pick the largest .xml entry to be safe.
            xml_entries = [n for n in z.namelist() if n.lower().endswith(".xml")]
            if not xml_entries:
                raise ValueError("no .xml inside .mocha archive")
            xml_entries.sort(key=lambda n: -z.getinfo(n).file_size)
            raw_xml = z.read(xml_entries[0]).decode("utf-8", errors="replace")
    except zipfile.BadZipFile:
        # Some Mocha exports are plain XML without a zip wrapper.
        raw_xml = _read_text(path)

    canvas_w = 0
    canvas_h = 0
    fps = 24.0
    layers: list[tuple[str, str]] = []
    try:
        root = ET.fromstring(raw_xml)
        # Try common attribute / element names.
        for el in root.iter():
            tag = el.tag.lower()
            if tag in ("clip", "project", "movie", "footage"):
                for k, v in el.attrib.items():
                    kl = k.lower()
                    if kl in ("width", "w"):
                        try: canvas_w = int(float(v))
                        except: pass
                    elif kl in ("height", "h"):
                        try: canvas_h = int(float(v))
                        except: pass
                    elif kl in ("fps", "framerate", "rate"):
                        try: fps = float(v)
                        except: pass
            if tag in ("layer", "track", "shape", "spline"):
                name = el.attrib.get("name") or el.attrib.get("title") or tag
                layers.append((name, tag))
    except ET.ParseError:
        pass

    return MochaProject(
        layers=tuple(layers),
        tracks=(),     # full reverse-engineering of project tracks is out of scope
        shapes=(),
        lens=None,
        canvas_h=canvas_h or 1080,
        canvas_w=canvas_w or 1920,
        fps=fps,
        raw_xml=raw_xml,
    )
