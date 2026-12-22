# PORTED FROM: ComfyUI-ER-VFX-Nodepack (third_party/ComfyUI-ER-VFX-Nodepack) by Hector Gallego Fernandez (ER Academy)
# Ported from ComfyUI-ER-VFX-Nodepack (MIT, https://github.com/esperandoelrender/ComfyUI-ER-VFX-Nodepack, Copyright (c) 2026 Hector Gallego Fernandez (ER Academy)),
# files er_video_color_correct/__init__.py (hue matrix, Kelvin temperature gains, tone wheels of ERVideoColorCorrect)
# and er_combine/__init__.py (parse_layers / _blend_one / apply_combine of ERCombine). MIT notice kept in NOTICE.md.
# The upstream WebGL / canvas preview UI is NOT copied. Arithmetic is unchanged; ER's GPU hop is replaced by the
# tensors' own device. Checked against the originals in tests/test_l9400_batch_e.py.
"""ER-VFX colour controls (used by NukeMax_ColorCorrect) and the N-layer stack (used by NukeMax_Merge)."""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F
from ..._interrupt_check import check as _c2c_check_interrupt

DEFAULT_WHEELS = "[[0,0],[0,0],[0,0]]"


# ───────────────────────── er_video_color_correct ─────────────────────────
def hue_matrix(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return [
        [0.213 + 0.787 * c - 0.213 * s, 0.715 - 0.715 * c - 0.715 * s, 0.072 - 0.072 * c + 0.787 * s],
        [0.213 - 0.213 * c + 0.143 * s, 0.715 + 0.285 * c + 0.140 * s, 0.072 - 0.072 * c - 0.283 * s],
        [0.213 - 0.213 * c - 0.787 * s, 0.715 - 0.715 * c + 0.715 * s, 0.072 + 0.928 * c + 0.072 * s],
    ]


def _kelvin_rgb(kelvin):
    k = max(1000.0, min(40000.0, kelvin)) / 100.0
    if k <= 66:
        r = 255.0
        g = 99.4708025861 * math.log(k) - 161.1195681661
    else:
        r = 329.698727446 * ((k - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((k - 60.0) ** -0.0755148492)
    if k >= 66:
        b = 255.0
    elif k <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * math.log(k - 10.0) - 305.0447927307
    return [min(max(r, 0.0), 255.0) / 255.0, min(max(g, 0.0), 255.0) / 255.0, min(max(b, 0.0), 255.0) / 255.0]


def temperature_gains(kelvin):
    rgb = _kelvin_rgb(kelvin)
    ref = _kelvin_rgb(6500.0)
    g = [rgb[i] / max(ref[i], 1e-6) for i in range(3)]
    luma = g[0] * 0.2126 + g[1] * 0.7152 + g[2] * 0.0722
    return [v / max(luma, 1e-6) for v in g]


def _hsv_rgb(h_deg):
    h = ((h_deg % 360.0) + 360.0) % 360.0 / 60.0
    x = 1.0 - abs((h % 2.0) - 1.0)
    if h < 1:
        return [1.0, x, 0.0]
    if h < 2:
        return [x, 1.0, 0.0]
    if h < 3:
        return [0.0, 1.0, x]
    if h < 4:
        return [0.0, x, 1.0]
    if h < 5:
        return [x, 0.0, 1.0]
    return [1.0, 0.0, x]


def tint_gains(angle, radius):
    r, g, b = _hsv_rgb(angle)
    luma = r * 0.2126 + g * 0.7152 + b * 0.0722
    k = radius * 0.8
    return [1.0 + k * (r - luma), 1.0 + k * (g - luma), 1.0 + k * (b - luma)]


def parse_wheels(wheels):
    try:
        data = json.loads(wheels) if isinstance(wheels, str) else wheels
        assert len(data) == 3
        return [[float(w[0]), float(w[1])] for w in data]
    except Exception:  # noqa: BLE001 - ER: an unreadable widget = neutral wheels
        return [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]


def wheels_active(wheels):
    return any(abs(r) > 0.0 for _, r in parse_wheels(wheels))


def apply_hue(img, hue):
    mat = torch.tensor(hue_matrix(hue), dtype=img.dtype, device=img.device)
    return img @ mat.T


def apply_temperature(img, kelvin):
    return img * torch.tensor(temperature_gains(kelvin), dtype=img.dtype, device=img.device)


def wheels_factor(img, wheels):
    """ER shadows / midtones / highlights tint factor (multiply the RGB by it)."""
    ws_t, wm_t, wh_t = [torch.tensor(tint_gains(a, r), dtype=img.dtype, device=img.device)
                        for a, r in parse_wheels(wheels)]
    l = (img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722).clamp(0.0, 1.0).unsqueeze(-1)
    w_shadow = (1.0 - l) ** 2
    w_high = l ** 2
    w_mid = 1.0 - w_shadow - w_high
    return 1.0 + w_shadow * (ws_t - 1.0) + w_mid * (wm_t - 1.0) + w_high * (wh_t - 1.0)


# ───────────────────────── er_combine ─────────────────────────
MAX_LAYERS = 4
MODES = ["normal", "add", "screen", "multiply", "overlay", "soft light", "difference", "lighten", "darken"]
DEFAULT_LAYER = {"mode": "add", "opacity": 1.0}


def parse_layers(s):
    out = []
    try:
        data = json.loads(s or "{}")
        items = data.get("layers", []) if isinstance(data, dict) else []
        for it in items[:MAX_LAYERS]:
            d = dict(DEFAULT_LAYER)
            if isinstance(it, dict):
                if it.get("mode") in MODES:
                    d["mode"] = it["mode"]
                try:
                    d["opacity"] = min(1.0, max(0.0, float(it.get("opacity", 1.0))))
                except Exception:  # noqa: BLE001
                    pass
            out.append(d)
    except Exception:  # noqa: BLE001
        pass
    while len(out) < MAX_LAYERS:
        out.append(dict(DEFAULT_LAYER))
    return out


def _fit(layer, h, w):
    if layer.shape[1] == h and layer.shape[2] == w:
        return layer
    return F.interpolate(layer.movedim(-1, 1), size=(h, w), mode="bilinear", align_corners=False).movedim(1, -1)


def blend_one(base, layer, mode, opacity):
    rgb = layer[..., :3]
    a = layer[..., 3:4] * opacity if layer.shape[-1] >= 4 else torch.full_like(layer[..., :1], opacity)
    b, l = base, rgb
    if mode == "add":
        return torch.clamp(b + l * a, 0.0, 1.0)
    if mode == "normal":
        return l * a + b * (1.0 - a)
    if mode == "screen":
        f = 1.0 - (1.0 - b) * (1.0 - l)
    elif mode == "multiply":
        f = b * l
    elif mode == "overlay":
        f = torch.where(b <= 0.5, 2.0 * b * l, 1.0 - 2.0 * (1.0 - b) * (1.0 - l))
    elif mode == "soft light":
        d = torch.where(b <= 0.25, ((16.0 * b - 12.0) * b + 4.0) * b, torch.sqrt(b.clamp(min=0.0)))
        f = torch.where(l <= 0.5, b - (1.0 - 2.0 * l) * b * (1.0 - b), b + (2.0 * l - 1.0) * (d - b))
    elif mode == "difference":
        f = (b - l).abs()
    elif mode == "lighten":
        f = torch.maximum(b, l)
    elif mode == "darken":
        f = torch.minimum(b, l)
    else:
        f = l
    return torch.clamp(b + (f - b) * a, 0.0, 1.0)


def stack_layers(base_rgb, layers, params):
    """ER apply_combine on [B,H,W,3]: layers 1..N over the base, frame by frame (a short layer holds its last
    frame). Output preallocated, one frame in flight - no full-clip temporaries."""
    bsz, h, w = base_rgb.shape[0], base_rgb.shape[1], base_rgb.shape[2]
    out = torch.empty(bsz, h, w, 3, dtype=torch.float32, device=base_rgb.device)
    for bi in range(bsz):
        _c2c_check_interrupt()
        acc = base_rgb[bi:bi + 1, ..., :3].float()
        for li, layer in enumerate(layers):
            if layer is None:
                continue
            p = params[li]
            frame = _fit(layer[min(bi, layer.shape[0] - 1)].unsqueeze(0).to(acc.device).float(), h, w)
            acc = blend_one(acc, frame, p["mode"], p["opacity"])
        out[bi:bi + 1] = acc
    return out
