"""SVG <-> roto spline (L7.10). Pure Python, no third-party dependency.

Import: <path> (every command, absolute and relative: M L H V C S Q T A Z),
<polygon>, <polyline>, <rect> (incl. rx/ry), <circle>, <ellipse>, with
`transform` on the element and on its ancestor <g> elements. Quadratic segments
are raised to cubics exactly; elliptical arcs become cubic segments of at most
90 degrees each (SVG 1.1 implementation notes F.6). Each subpath is one shape.

Export: one <path> per frame, absolute cubic commands only, so any SVG editor
reads it; per-point feather and the frame index ride along as data-* attributes
and `read` restores them (frames > 1 are written display:none).

Written for this pack (no code ported).
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_CMD = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]")
_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
EXPORT_ID = "nm_roto_f"


# ----------------------------------------------------------------- affine 2x3

def _mul(m, n):
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D, a * E + c * F + e, b * E + d * F + f)


_ID = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _apply(m, p):
    return [m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5]]


def parse_transform(s: str):
    m = _ID
    for name, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", s or ""):
        v = [float(x) for x in _NUM.findall(args)]
        name = name.lower()
        if name == "matrix" and len(v) == 6:
            t = tuple(v)
        elif name == "translate" and v:
            t = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale" and v:
            t = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate" and v:
            r = math.radians(v[0]); c, s_ = math.cos(r), math.sin(r)
            t = (c, s_, -s_, c, 0, 0)
            if len(v) >= 3:
                t = _mul(_mul((1, 0, 0, 1, v[1], v[2]), t), (1, 0, 0, 1, -v[1], -v[2]))
        elif name == "skewx" and v:
            t = (1, 0, math.tan(math.radians(v[0])), 1, 0, 0)
        elif name == "skewy" and v:
            t = (1, math.tan(math.radians(v[0])), 0, 1, 0, 0)
        else:
            continue
        m = _mul(m, t)
    return m


# ----------------------------------------------------------------- path data

def _arc_to_cubics(p0, rx, ry, phi_deg, large, sweep, p1):
    """SVG elliptical arc -> list of cubic segments [(c1, c2, end)]."""
    x1, y1 = p0; x2, y2 = p1
    if (x1, y1) == (x2, y2):
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return [([x1, y1], [x2, y2], [x2, y2])]
    phi = math.radians(phi_deg % 360.0)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1:
        k = math.sqrt(lam); rx *= k; ry *= k
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if bool(large) == bool(sweep):
        co = -co
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx = cp * cxp - sp * cyp + (x1 + x2) / 2.0
    cy = sp * cxp + cp * cyp + (y1 + y2) / 2.0

    def ang(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    nseg = max(1, int(math.ceil(abs(dt) / (math.pi / 2) - 1e-9)))
    d = dt / nseg
    k = 4.0 / 3.0 * math.tan(d / 4.0)
    out = []

    def pt(t):
        x, y = rx * math.cos(t), ry * math.sin(t)
        return [cp * x - sp * y + cx, sp * x + cp * y + cy]

    def der(t):
        x, y = -rx * math.sin(t), ry * math.cos(t)
        return [cp * x - sp * y, sp * x + cp * y]

    for i in range(nseg):
        a, b = t1 + i * d, t1 + (i + 1) * d
        pa, pb, da, db = pt(a), pt(b), der(a), der(b)
        c1 = [pa[0] + k * da[0], pa[1] + k * da[1]]
        c2 = [pb[0] - k * db[0], pb[1] - k * db[1]]
        out.append((c1, c2, pb))
    out[-1] = (out[-1][0], out[-1][1], [x2, y2])   # land exactly on the end point
    return out


def parse_path_d(d: str):
    """Path data -> list of subpaths, each {"start": [x,y], "segs": [(c1,c2,p)], "closed": bool}."""
    toks = _TOKEN.findall(d or "")
    subs = []
    cur = [0.0, 0.0]
    start = [0.0, 0.0]
    sub = None
    last_c2 = None   # reflection source for S
    last_q = None    # reflection source for T
    i = 0
    cmd = None

    def nums(k):
        nonlocal i
        vals = []
        while len(vals) < k:
            if i >= len(toks) or _CMD.fullmatch(toks[i]):
                raise ValueError(f"SVG path: command {cmd!r} is missing numbers near token {i}.")
            vals.append(float(toks[i])); i += 1
        return vals

    def new_sub(p):
        nonlocal sub
        sub = {"start": list(p), "segs": [], "closed": False}
        subs.append(sub)

    while i < len(toks):
        if _CMD.fullmatch(toks[i]):
            cmd = toks[i]; i += 1
        elif cmd is None:
            raise ValueError("SVG path: data must start with a command (M).")
        rel = cmd.islower()
        C = cmd.upper()
        if C == "Z":
            if sub is not None:
                sub["closed"] = True
            cur = list(start)
            sub = None
            last_c2 = last_q = None
            continue
        if C == "M":
            x, y = nums(2)
            p = [cur[0] + x, cur[1] + y] if rel else [x, y]
            cur = p; start = list(p)
            new_sub(p)
            cmd = "l" if rel else "L"   # further pairs are implicit line-tos
            last_c2 = last_q = None
            continue
        if sub is None:
            new_sub(cur)
        if C in ("L", "H", "V"):
            if C == "L":
                x, y = nums(2); p = [cur[0] + x, cur[1] + y] if rel else [x, y]
            elif C == "H":
                (x,) = nums(1); p = [cur[0] + x if rel else x, cur[1]]
            else:
                (y,) = nums(1); p = [cur[0], cur[1] + y if rel else y]
            sub["segs"].append((list(cur), list(p), p)); cur = p
            last_c2 = last_q = None
        elif C == "C":
            v = nums(6)
            if rel:
                v = [v[0] + cur[0], v[1] + cur[1], v[2] + cur[0], v[3] + cur[1], v[4] + cur[0], v[5] + cur[1]]
            c1, c2, p = v[0:2], v[2:4], v[4:6]
            sub["segs"].append((c1, c2, p)); cur = p; last_c2 = c2; last_q = None
        elif C == "S":
            v = nums(4)
            if rel:
                v = [v[0] + cur[0], v[1] + cur[1], v[2] + cur[0], v[3] + cur[1]]
            c1 = [2 * cur[0] - last_c2[0], 2 * cur[1] - last_c2[1]] if last_c2 else list(cur)
            c2, p = v[0:2], v[2:4]
            sub["segs"].append((c1, c2, p)); cur = p; last_c2 = c2; last_q = None
        elif C in ("Q", "T"):
            if C == "Q":
                v = nums(4)
                if rel:
                    v = [v[0] + cur[0], v[1] + cur[1], v[2] + cur[0], v[3] + cur[1]]
                q, p = v[0:2], v[2:4]
            else:
                v = nums(2)
                p = [v[0] + cur[0], v[1] + cur[1]] if rel else v
                q = [2 * cur[0] - last_q[0], 2 * cur[1] - last_q[1]] if last_q else list(cur)
            c1 = [cur[0] + 2.0 / 3.0 * (q[0] - cur[0]), cur[1] + 2.0 / 3.0 * (q[1] - cur[1])]
            c2 = [p[0] + 2.0 / 3.0 * (q[0] - p[0]), p[1] + 2.0 / 3.0 * (q[1] - p[1])]
            sub["segs"].append((c1, c2, list(p))); cur = list(p); last_q = q; last_c2 = None
        elif C == "A":
            rx, ry, rot, la, sw, x, y = nums(7)
            p = [cur[0] + x, cur[1] + y] if rel else [x, y]
            for seg in _arc_to_cubics(cur, rx, ry, rot, la != 0, sw != 0, p):
                sub["segs"].append(seg)
            cur = p; last_c2 = last_q = None
    return [s for s in subs if s["segs"] or s["closed"]]


def _subpath_to_shape(sp, m, eps=1e-6):
    """Subpath -> {"points","in","out","closed"} after the affine m."""
    T = lambda p: _apply(m, p)  # noqa: E731
    pts, a_in, a_out = [T(sp["start"])], [T(sp["start"])], [T(sp["start"])]
    for c1, c2, p in sp["segs"]:
        a_out[-1] = T(c1)
        pts.append(T(p)); a_in.append(T(c2)); a_out.append(T(p))
    closed = bool(sp["closed"])
    if closed and len(pts) > 1 and math.dist(pts[0], pts[-1]) <= eps * max(1.0, abs(pts[0][0]) + abs(pts[0][1])):
        # a closed subpath whose last segment returns to the start: merge the duplicate end point
        a_in[0] = a_in[-1]
        pts.pop(); a_in.pop(); a_out.pop()
    return {"points": pts, "in": a_in, "out": a_out, "closed": closed}


def _ellipse_shape(cx, cy, rx, ry, m):
    k = 4.0 / 3.0 * (math.sqrt(2) - 1)
    P = [[cx + rx, cy], [cx, cy + ry], [cx - rx, cy], [cx, cy - ry]]
    TN = [[0, ry], [-rx, 0], [0, -ry], [rx, 0]]   # tangent direction * radius at each point
    pts, a_in, a_out = [], [], []
    for p, t in zip(P, TN):
        pts.append(_apply(m, p))
        a_out.append(_apply(m, [p[0] + k * t[0], p[1] + k * t[1]]))
        a_in.append(_apply(m, [p[0] - k * t[0], p[1] - k * t[1]]))
    return {"points": pts, "in": a_in, "out": a_out, "closed": True}


def _f(el, name, default=0.0):
    v = el.get(name)
    if v is None:
        return default
    mm = _NUM.match(v.strip())
    return float(mm.group(0)) if mm else default


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def read_svg(text: str):
    """SVG text -> (shapes, canvas (h, w) or None, viewbox origin (x, y)).

    Every shape: {"points","in","out","closed","feather" (list or None),
    "frame" (int or None), "id"}. Coordinates are in viewBox units with the
    viewBox origin moved to (0, 0).
    """
    if "<!ENTITY" in text:
        raise ValueError("SVG with an internal DTD / entities is not read (safety); save it without the DOCTYPE.")
    root = ET.fromstring(text)
    if _local(root.tag) != "svg":
        raise ValueError("Not an SVG document (the root element is not <svg>).")
    vb = [float(x) for x in _NUM.findall(root.get("viewBox", ""))]
    if len(vb) == 4 and vb[2] > 0 and vb[3] > 0:
        ox, oy, cw, ch = vb
    else:
        ox = oy = 0.0
        cw, ch = _f(root, "width", 0.0), _f(root, "height", 0.0)
    canvas = (int(round(ch)), int(round(cw))) if cw > 0 and ch > 0 else None
    shapes = []

    def walk(el, m):
        tag = _local(el.tag)
        if tag in ("defs", "clippath", "mask", "symbol", "marker", "pattern", "metadata", "title", "desc"):
            return
        m = _mul(m, parse_transform(el.get("transform", "")))
        got = []
        if tag == "path":
            for sp in parse_path_d(el.get("d", "")):
                got.append(_subpath_to_shape(sp, m))
        elif tag in ("polygon", "polyline"):
            v = [float(x) for x in _NUM.findall(el.get("points", ""))]
            pts = [_apply(m, [v[k], v[k + 1]]) for k in range(0, len(v) - 1, 2)]
            if pts:
                got.append({"points": pts, "in": [list(p) for p in pts], "out": [list(p) for p in pts],
                            "closed": tag == "polygon"})
        elif tag == "rect":
            x, y, w, h = _f(el, "x"), _f(el, "y"), _f(el, "width"), _f(el, "height")
            rx = el.get("rx"); ry = el.get("ry")
            rxv = _f(el, "rx") if rx is not None else (_f(el, "ry") if ry is not None else 0.0)
            ryv = _f(el, "ry") if ry is not None else rxv
            rxv, ryv = min(rxv, w / 2), min(ryv, h / 2)
            if w > 0 and h > 0:
                if rxv > 0 and ryv > 0:
                    d = (f"M{x + rxv},{y} H{x + w - rxv} A{rxv},{ryv} 0 0 1 {x + w},{y + ryv} V{y + h - ryv} "
                         f"A{rxv},{ryv} 0 0 1 {x + w - rxv},{y + h} H{x + rxv} A{rxv},{ryv} 0 0 1 {x},{y + h - ryv} "
                         f"V{y + ryv} A{rxv},{ryv} 0 0 1 {x + rxv},{y} Z")
                    for sp in parse_path_d(d):
                        got.append(_subpath_to_shape(sp, m))
                else:
                    pts = [_apply(m, p) for p in ([x, y], [x + w, y], [x + w, y + h], [x, y + h])]
                    got.append({"points": pts, "in": [list(p) for p in pts], "out": [list(p) for p in pts],
                                "closed": True})
        elif tag in ("circle", "ellipse"):
            cx, cy = _f(el, "cx"), _f(el, "cy")
            rx = _f(el, "r") if tag == "circle" else _f(el, "rx")
            ry = _f(el, "r") if tag == "circle" else _f(el, "ry")
            if rx > 0 and ry > 0:
                got.append(_ellipse_shape(cx, cy, rx, ry, m))
        feather = el.get("data-feather")
        frame = el.get("data-frame")
        for g in got:
            g["id"] = el.get("id", "")
            g["feather"] = [float(x) for x in _NUM.findall(feather)] if feather else None
            g["frame"] = int(frame) if frame and frame.strip().lstrip("-").isdigit() else None
            g["points"] = [[p[0] - ox, p[1] - oy] for p in g["points"]]
            g["in"] = [[p[0] - ox, p[1] - oy] for p in g["in"]]
            g["out"] = [[p[0] - ox, p[1] - oy] for p in g["out"]]
            shapes.append(g)
        for ch_ in list(el):
            walk(ch_, m)

    walk(root, _ID)
    return shapes, canvas, (ox, oy)


# ----------------------------------------------------------------- export

def _fmt(v: float) -> str:
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def frame_to_path_d(points, a_in, a_out, closed: bool) -> str:
    n = len(points)
    if n == 0:
        return ""
    P = lambda p: f"{_fmt(p[0])},{_fmt(p[1])}"  # noqa: E731
    parts = [f"M{P(points[0])}"]
    for i in range(1, n):
        parts.append(f"C{P(a_out[i - 1])} {P(a_in[i])} {P(points[i])}")
    if closed and n > 2:
        parts.append(f"C{P(a_out[n - 1])} {P(a_in[0])} {P(points[0])} Z")
    return " ".join(parts)


def roto_to_svg(points, a_in, a_out, feather, canvas_h: int, canvas_w: int, closed: bool,
                frames=None) -> str:
    """Per-frame lists (T x N x 2 etc.) -> SVG text. Frame 0 is visible; the
    other frames are display:none paths an editor keeps but does not draw."""
    T = len(points)
    frames = list(range(T)) if frames is None else list(frames)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_w}" height="{canvas_h}" '
        f'viewBox="0 0 {canvas_w} {canvas_h}" data-nm-roto="2">',
    ]
    for k in range(T):
        d = frame_to_path_d(points[k], a_in[k], a_out[k], closed)
        if not d:
            continue
        fe = ",".join(_fmt(float(v)) for v in feather[k])
        style = "fill:#ffffff;stroke:none" if closed else "fill:none;stroke:#ffffff"
        if k > 0:
            style += ";display:none"
        lines.append(f'  <path id="{EXPORT_ID}{frames[k]:04d}" data-frame="{frames[k]}" '
                     f'data-feather="{fe}" style="{style}" d="{d}"/>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def roto_shape_to_svg(roto) -> str:
    """ROTO_SHAPE -> SVG text (every frame)."""
    return roto_to_svg(roto.points.tolist(), roto.handles_in.tolist(), roto.handles_out.tolist(),
                       roto.feather.tolist(), int(roto.canvas_h), int(roto.canvas_w), bool(roto.closed))


def svg_to_editor_state(text: str, mode: str = "auto", shape_index: int = 0,
                        canvas_hw=None) -> dict:
    """SVG text -> the roto editor JSON state (dict) the Spline Editor parses.

    mode: "auto" (our own export -> every frame; anything else -> one shape),
          "single shape" (shape `shape_index`), "shapes as frames" (every shape
          is one frame, in document order or by data-frame).
    canvas_hw: (h, w) to scale the SVG canvas onto; None keeps the SVG's own.
    """
    shapes, canvas, _ = read_svg(text)
    if not shapes:
        raise ValueError("The SVG holds no path, polygon, polyline, rect, circle or ellipse to turn into a roto shape.")
    ours = [s for s in shapes if s["id"].startswith(EXPORT_ID) or s["frame"] is not None]
    if mode == "shapes as frames" or (mode == "auto" and ours and len(ours) == len(shapes) and len(shapes) > 1):
        chosen = sorted(shapes, key=lambda s: (s["frame"] is None, s["frame"] if s["frame"] is not None else 0))
    else:
        idx = int(shape_index)
        if idx < 0 or idx >= len(shapes):
            raise ValueError(f"The SVG has {len(shapes)} shape(s); shape index {idx} does not exist "
                             f"(use 0..{len(shapes) - 1}).")
        chosen = [shapes[idx]]
    if canvas is None:
        xs = [p[0] for s in chosen for p in s["points"]]
        ys = [p[1] for s in chosen for p in s["points"]]
        canvas = (max(8, int(math.ceil(max(ys) + 1))), max(8, int(math.ceil(max(xs) + 1))))
    sx = sy = 1.0
    if canvas_hw and canvas_hw[0] > 0 and canvas_hw[1] > 0:
        sy, sx = canvas_hw[0] / canvas[0], canvas_hw[1] / canvas[1]
        canvas = (int(canvas_hw[0]), int(canvas_hw[1]))
    S = lambda p: [p[0] * sx, p[1] * sy]  # noqa: E731
    frames = []
    for s in chosen:
        n = len(s["points"])
        fe = s["feather"] if s["feather"] and len(s["feather"]) == n else [0.0] * n
        frames.append({"points": [S(p) for p in s["points"]], "in": [S(p) for p in s["in"]],
                       "out": [S(p) for p in s["out"]], "feather": fe})
    return {"version": 2, "frames": frames, "closed": bool(chosen[0]["closed"]),
            "canvas": {"h": canvas[0], "w": canvas[1]}}
