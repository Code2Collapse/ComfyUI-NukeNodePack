# PORTED FROM: ComfyUI-NKD-Basic-Tools (third_party/ComfyUI-NKD-Basic-Tools-git) by Nekodificador
# Ported from ComfyUI-NKD-Basic-Tools (GPL-3.0, LICENSE file in the -git checkout), files color_core/oklab.py,
# color_core/mesh.py, color_core/lut.py, color_core/ryb.py and color_core/cube.py (the NKDColorWarp engine).
# Same licence as this pack. The arithmetic is unchanged (numpy, float64); only the module layout differs.
# Checked against the originals in tests/test_l9400_batch_c.py.
"""OKLab polar-mesh colour warp engine (L9.400 batch C): mesh -> 3D LUT bake, trilinear apply, .cube write."""
from __future__ import annotations

import numpy as np

# ── oklab.py ──
_M1 = np.array([  # linear sRGB -> LMS
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_M2 = np.array([  # LMS' -> OKLab
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def srgb_to_oklab(rgb):
    lms = srgb_to_linear(rgb) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_linear(lab):
    lms_ = np.asarray(lab, dtype=np.float64) @ _M2_INV.T
    return (lms_ ** 3) @ _M1_INV.T


def oklab_to_srgb(lab):
    return linear_to_srgb(oklab_to_linear(lab))


def oklab_to_oklch(lab):
    lab = np.asarray(lab, dtype=np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return np.stack([L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360.0], axis=-1)


def oklch_to_oklab(lch):
    lch = np.asarray(lch, dtype=np.float64)
    L, C, h = lch[..., 0], lch[..., 1], lch[..., 2]
    r = np.radians(h)
    return np.stack([L, C * np.cos(r), C * np.sin(r)], axis=-1)


# ── ryb.py (painter's RYB wheel anchors: display angle -> engine OKLCh hue) ──
RYB_ANCHORS = [(0.0, 29.2339), (60.0, 52.7757), (120.0, 109.7692), (180.0, 142.4953),
               (240.0, 264.0520), (300.0, 293.7740), (360.0, 389.2339)]


def display_to_hue(display, anchors=None):
    a = np.asarray(anchors if anchors is not None else RYB_ANCHORS, dtype=np.float64)
    return np.interp(np.asarray(display, dtype=np.float64) % 360.0, a[:, 0], a[:, 1]) % 360.0


# ── mesh.py ──
def identity(hue_segments=12, sat_rings=6, hues=None):
    return {"hue_segments": int(hue_segments), "sat_rings": int(sat_rings),
            "offsets": np.zeros((sat_rings + 1, hue_segments, 3), dtype=np.float64),
            "neutral": [0.0, 0.0], "hues": None if hues is None else [float(x) for x in hues]}


def constant(hue_segments=12, sat_rings=6, dh=0.0, ds=0.0, dl=0.0):
    m = identity(hue_segments, sat_rings)
    m["offsets"][:, :, 0] = dh
    m["offsets"][:, :, 1] = ds
    m["offsets"][:, :, 2] = dl
    return m


def to_dict(m):
    hues = m.get("hues")
    return {"hue_segments": m["hue_segments"], "sat_rings": m["sat_rings"],
            "offsets": np.asarray(m["offsets"]).tolist(),
            "neutral": [float(x) for x in m.get("neutral", [0.0, 0.0])],
            "hues": None if hues is None else [float(x) for x in hues]}


def from_dict(d):
    hues = d.get("hues")
    return {"hue_segments": int(d["hue_segments"]), "sat_rings": int(d["sat_rings"]),
            "offsets": np.asarray(d["offsets"], dtype=np.float64),
            "neutral": [float(x) for x in d.get("neutral", [0.0, 0.0])],
            "hues": None if hues is None else [float(x) for x in hues]}


def column_hues(m):
    h = m.get("hues")
    if h is None:
        S = m["hue_segments"]
        return np.arange(S, dtype=np.float64) * (360.0 / S)
    return np.asarray(h, dtype=np.float64)


def sample(m, hue_deg, sat_norm):
    """(dh, ds, dl) for hue (deg) and sat (0..1); cartesian displacement field on the unit chroma disc."""
    off = m["offsets"]
    R = m["sat_rings"]
    S = m["hue_segments"]
    hue = np.asarray(hue_deg, dtype=np.float64) % 360.0
    sat = np.clip(np.asarray(sat_norm, dtype=np.float64), 0.0, 1.0)
    rf = sat * R
    ri = np.clip(np.floor(rf).astype(int), 0, R - 1)
    rt = rf - ri
    hs = column_hues(m)
    hs_ext = np.append(hs, hs[0] + 360.0)
    h2 = (hue - hs[0]) % 360.0 + hs[0]
    sj = np.clip(np.searchsorted(hs_ext, h2, side="right") - 1, 0, S - 1)
    st = (h2 - hs_ext[sj]) / (hs_ext[sj + 1] - hs_ext[sj])
    sj1 = (sj + 1) % S

    def disp(rr, ss):
        base_sat = rr / R
        bh = np.radians(hs[ss])
        ang = bh + np.radians(off[rr, ss, 0])
        dsat = np.clip(base_sat + off[rr, ss, 1], 0.0, None)
        return (dsat * np.cos(ang) - base_sat * np.cos(bh), dsat * np.sin(ang) - base_sat * np.sin(bh))

    x00, y00 = disp(ri, sj)
    x01, y01 = disp(ri, sj1)
    x10, y10 = disp(ri + 1, sj)
    x11, y11 = disp(ri + 1, sj1)
    vx = (x00 * (1 - st) + x01 * st) * (1 - rt) + (x10 * (1 - st) + x11 * st) * rt
    vy = (y00 * (1 - st) + y01 * st) * (1 - rt) + (y10 * (1 - st) + y11 * st) * rt
    hr = np.radians(hue)
    ux = sat * np.cos(hr) + vx
    uy = sat * np.sin(hr) + vy
    sat2 = np.hypot(ux, uy)
    out_h = np.degrees(np.arctan2(uy, ux))
    dh = np.where(sat2 > 1e-12, ((out_h - hue + 180.0) % 360.0) - 180.0, 0.0)
    ds = sat2 - sat
    dl = ((off[ri, sj, 2] * (1 - st) + off[ri, sj1, 2] * st) * (1 - rt)
          + (off[ri + 1, sj, 2] * (1 - st) + off[ri + 1, sj1, 2] * st) * rt)
    return dh, ds, dl


# ── lut.py ──
C_REF = 0.35
_GAMUT_EPS = 1e-9
_GAMUT_ITERS = 22


def _compress_to_gamut(lab):
    lin = oklab_to_linear(lab)
    oog = np.any((lin < -_GAMUT_EPS) | (lin > 1 + _GAMUT_EPS), axis=-1)
    if not np.any(oog):
        return lab
    L = lab[..., 0][oog]
    a = lab[..., 1][oog]
    b = lab[..., 2][oog]
    lo = np.zeros_like(L)
    hi = np.ones_like(L)
    for _ in range(_GAMUT_ITERS):
        mid = 0.5 * (lo + hi)
        t = oklab_to_linear(np.stack([L, a * mid, b * mid], axis=-1))
        ok = np.all((t >= -_GAMUT_EPS) & (t <= 1 + _GAMUT_EPS), axis=-1)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    lab[..., 1][oog] = a * lo
    lab[..., 2][oog] = b * lo
    return lab


def bake(mesh_dict, size=33):
    g = np.linspace(0.0, 1.0, size)
    r, gr, b = np.meshgrid(g, g, g, indexing="ij")
    lch = oklab_to_oklch(srgb_to_oklab(np.stack([r, gr, b], axis=-1)))
    L, C, h = lch[..., 0], lch[..., 1], lch[..., 2]
    sat = C / C_REF
    dh, ds, dl = sample(mesh_dict, h, sat)
    h2 = (h + dh) % 360.0
    C2 = np.clip(sat + ds, 0.0, None) * C_REF
    L2 = np.clip(L + dl, 0.0, 1.0)
    lab2 = oklch_to_oklab(np.stack([L2, C2, h2], axis=-1))
    na, nb = mesh_dict.get("neutral", (0.0, 0.0))
    if na or nb:
        lab2[..., 1] += na
        lab2[..., 2] += nb
    lab2 = _compress_to_gamut(lab2)
    return np.clip(oklab_to_srgb(lab2), 0.0, 1.0)


def apply(lut, img):
    """Trilinear apply. lut: (N,N,N,3) red = axis 0; img (...,3) clipped to 0..1."""
    lut = np.asarray(lut, dtype=np.float64)
    N = lut.shape[0]
    img = np.clip(np.asarray(img, dtype=np.float64), 0.0, 1.0)
    p = img * (N - 1)
    i0 = np.clip(np.floor(p).astype(int), 0, N - 2)
    f = p - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]

    def g(dr, dg, db):
        return lut[r0 + dr, g0 + dg, b0 + db]

    c00 = g(0, 0, 0) * (1 - fr) + g(1, 0, 0) * fr
    c01 = g(0, 0, 1) * (1 - fr) + g(1, 0, 1) * fr
    c10 = g(0, 1, 0) * (1 - fr) + g(1, 1, 0) * fr
    c11 = g(0, 1, 1) * (1 - fr) + g(1, 1, 1) * fr
    c0 = c00 * (1 - fg) + c10 * fg
    c1 = c01 * (1 - fg) + c11 * fg
    return c0 * (1 - fb) + c1 * fb


# ── cube.py ──
def cube_text(lut, title="NukeMax Color Warp"):
    lut = np.asarray(lut, dtype=np.float64)
    N = lut.shape[0]
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {N}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0", ""]
    for bi in range(N):            # red fastest
        for gi in range(N):
            for ri in range(N):
                r, g, b = lut[ri, gi, bi]
                lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
    return "\n".join(lines) + "\n"


# The upstream default mesh: columns on the RYB wheel layout (12 display-uniform spokes).
DEFAULT_HUES = np.unwrap(display_to_hue(np.arange(12) * 30.0), period=360.0)
