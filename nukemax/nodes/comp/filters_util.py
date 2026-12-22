# PORTED FROM: ComfyUI_Detonate (third_party/ComfyUI_Detonate) by ComfyUI_Detonate Contributors
# Ported from ComfyUI_Detonate (MIT, https://github.com/aTanguay/ComfyUI_Detonate), file
# nodes/compositing/zmerge.py (DetonateZMerge). MIT notice kept in NOTICE.md.
# PORTED FROM: ComfyUI-NKD-Basic-Tools (third_party/ComfyUI-NKD-Basic-Tools-git) by Nekodificador
# Ported from ComfyUI-NKD-Basic-Tools (GPL-3.0, LICENSE file in the -git checkout), files nkd_field_blur.py
# (NKDFieldBlur), nkd_path_blur.py (NKDPathBlur), blur_core.py and mask_core.py (_map_frames). Same licence.
# The upstream pin / stroke editor UI is NOT copied: pins and paths are plain JSON string widgets.
# Arithmetic is unchanged. Differences: ZMerge takes optional separate depth MASK inputs, can treat larger depth as
# closer, returns the merged depth as a MASK and raises (naming the fix) instead of silently returning A when no
# depth is found; the blurs run on the image's own device (no GPU hop) and apply the protect-mask per chunk.
# Checked against the originals in tests/test_l9400_batch_e.py.
"""Filters and utilities (L9.400 batch E): ZMerge, Field Blur, Path Blur."""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._interrupt_check import check as _c2c_check_interrupt

# ───────────────────────── Detonate: ZMerge ─────────────────────────


def extract_depth(image, depth_channel):
    """Detonate _extract_depth: channel index, or -1 = channel 4 (the fifth). None when absent."""
    c = image.shape[-1]
    if int(depth_channel) == -1:
        return image[..., 4:5] if c >= 5 else None
    if int(depth_channel) >= c:
        return None
    return image[..., int(depth_channel):int(depth_channel) + 1]


def _ensure_alpha(x):
    if x.shape[-1] == 3:
        return torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
    return x


def zmerge(image_a, image_b, depth_a, depth_b, depth_tolerance=0.001, antialias=True):
    """Detonate ZMerge core on matched [B,H,W,*] images and [B,H,W,1] depths (smaller = closer).

    Returns (rgba [B,H,W,4], depth [B,H,W,1])."""
    rgba_a = _ensure_alpha(image_a[..., :min(4, image_a.shape[-1])])
    rgba_b = _ensure_alpha(image_b[..., :min(4, image_b.shape[-1])])
    if antialias:
        mask_a = torch.sigmoid(-(depth_a - depth_b) / (depth_tolerance + 1e-7))
    else:
        mask_a = (depth_a < depth_b - depth_tolerance).float()
    rgba = rgba_a * mask_a + rgba_b * (1.0 - mask_a)
    return rgba, torch.minimum(depth_a, depth_b)


def _resize_hw(x, h, w):
    if x.shape[1] == h and x.shape[2] == w:
        return x
    return F.interpolate(x.permute(0, 3, 1, 2), size=(h, w), mode="bilinear",
                         align_corners=False).permute(0, 2, 3, 1)


def _mask_depth(mask, b, h, w):
    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
    m = _resize_hw(m.unsqueeze(-1).float(), h, w)
    if m.shape[0] < b:
        m = m[-1:].expand(b, -1, -1, -1) if m.shape[0] == 1 else torch.cat(
            [m, m[-1:].expand(b - m.shape[0], -1, -1, -1)], dim=0)
    return m[:b]


@resilient
class ZMerge:
    DESCRIPTION = ("Nuke ZMerge: merge two renders by depth - at every pixel the closer one wins. Depth comes from "
                   "a channel of each image (-1 = the fifth channel) or from the optional depth_a / depth_b masks. "
                   "Antialias gives a soft sigmoid edge over 'depth_tolerance'; off is a hard cut.")
    CATEGORY = "NukeMax/Merge"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "depth")
    OUTPUT_TOOLTIPS = ("RGBA merge in A's format (plus the depth as a fifth channel when output_depth is on).",
                       "The merged (closer) depth, in the convention of the inputs.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image_a": ("IMAGE", {"tooltip": "First render; its size and frame count set the output."}),
            "image_b": ("IMAGE", {"tooltip": "Second render (resized to A when the size differs)."}),
            "depth_channel_a": ("INT", {"default": -1, "min": -1, "max": 10, "step": 1,
                                "tooltip": "Channel of A that holds depth; -1 = the fifth channel. Ignored when "
                                           "depth_a is connected."}),
            "depth_channel_b": ("INT", {"default": -1, "min": -1, "max": 10, "step": 1,
                                "tooltip": "Channel of B that holds depth; -1 = the fifth channel. Ignored when "
                                           "depth_b is connected."}),
            "depth_tolerance": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 0.1, "step": 0.0001,
                                "tooltip": "Depth band of the soft edge (antialias) or the bias of the hard cut."}),
            "antialias": ("BOOLEAN", {"default": True, "tooltip": "Soft sigmoid edge instead of a hard cut."}),
            "output_depth": ("BOOLEAN", {"default": False,
                             "tooltip": "Also append the merged depth as a fifth image channel."}),
        }, "optional": {
            "depth_a": ("MASK", {"tooltip": "Depth of A as a mask (e.g. a depth pass). Overrides depth_channel_a."}),
            "depth_b": ("MASK", {"tooltip": "Depth of B as a mask. Overrides depth_channel_b."}),
            "larger_is_closer": ("BOOLEAN", {"default": False,
                                 "tooltip": "On for inverse-depth / disparity maps (MiDaS, Depth Anything): "
                                            "bright = near."}),
        }}

    def execute(self, image_a, image_b, depth_channel_a, depth_channel_b, depth_tolerance, antialias,
                output_depth, depth_a=None, depth_b=None, larger_is_closer=False):
        require_image_bhwc(image_a)
        require_image_bhwc(image_b)
        h, w = image_a.shape[1], image_a.shape[2]
        image_b = _resize_hw(image_b, h, w).to(image_a.dtype)
        b = min(image_a.shape[0], image_b.shape[0])
        image_a, image_b = image_a[:b], image_b[:b]
        za = _mask_depth(depth_a, b, h, w).to(image_a) if depth_a is not None else extract_depth(image_a,
                                                                                                 depth_channel_a)
        zb = _mask_depth(depth_b, b, h, w).to(image_a) if depth_b is not None else extract_depth(image_b,
                                                                                                 depth_channel_b)
        for z, side, ch in ((za, "A", depth_channel_a), (zb, "B", depth_channel_b)):
            if z is None:
                raise ValueError(f"ZMerge: no depth for {side} - channel {ch} is not in the image. Connect "
                                 f"depth_{side.lower()} (a depth MASK) or set depth_channel_{side.lower()} to a "
                                 "channel that exists.")
        sign = -1.0 if larger_is_closer else 1.0
        rgba, depth = zmerge(image_a, image_b, za * sign, zb * sign, float(depth_tolerance), bool(antialias))
        depth = depth * sign
        out = torch.cat([rgba, depth], dim=-1) if output_depth else rgba
        return (out.contiguous(), depth[..., 0].contiguous())


# ───────────────────────── NKD: blur core (blur_core.py, mask_core._map_frames) ─────────────────────────
_CHUNK_PIXELS = 32 << 20
_PYRAMID = (64, 16, 4, 1)
_LEVEL_FALLOFF = 1e-2
NEUTRAL_REACH = 0.25
_FIELD_SIZE = 256
_LEVELS = 6
_PATH_FIELD_SIZE = 512
_MIN_TAPS, _MAX_TAPS = 9, 33
DEFAULT_PINS = '{"v":1,"pins":[]}'
DEFAULT_PATHS = '{"v":1,"paths":[]}'


def _map_frames(fn, x):
    per_frame = x.shape[-1] * x.shape[-2]
    step = max(1, _CHUNK_PIXELS // max(1, per_frame))
    if x.shape[0] <= step:
        return fn(x)
    return torch.cat([fn(x[i:i + step]) for i in range(0, x.shape[0], step)], dim=0)


def parse_items(payload, key):
    if not payload:
        return []
    try:
        data = json.loads(payload)
    except Exception:  # noqa: BLE001 - a hand-edited widget renders as "nothing drawn"
        return []
    items = data.get(key) if isinstance(data, dict) else data
    return items if isinstance(items, list) else []


def splat_field(xy, vals, height, width):
    xy = xy.to(torch.float32)
    vals = vals.to(torch.float32).reshape(xy.shape[0], -1)
    out = torch.zeros(vals.shape[1] + 1, height * width, device=xy.device, dtype=torch.float32)
    x0, y0 = xy[:, 0].floor(), xy[:, 1].floor()
    fx, fy = xy[:, 0] - x0, xy[:, 1] - y0
    x0, y0 = x0.long(), y0.long()
    for dy in (0, 1):
        for dx in (0, 1):
            wgt = (fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy)
            xi = (x0 + dx).clamp(0, width - 1)
            yi = (y0 + dy).clamp(0, height - 1)
            src = torch.cat([vals * wgt[:, None], wgt[:, None]], dim=1).t().contiguous()
            out.index_add_(1, yi * width + xi, src)
    return out.reshape(-1, height, width)


def idw_field(pins, vals, height, width, power=2.0, reach=None):
    dev = pins.device
    gy, gx = torch.meshgrid(torch.linspace(0.0, 1.0, height, device=dev),
                            torch.linspace(0.0, 1.0, width, device=dev), indexing="ij")
    d2 = (gx[..., None] - pins[:, 0]) ** 2 + (gy[..., None] - pins[:, 1]) ** 2
    if reach is not None:
        d2 = d2 / (reach / NEUTRAL_REACH).clamp(min=1e-4) ** 2
    wgt = (d2 + 1e-9).pow(-power / 2.0)
    return (wgt * vals).sum(-1) / wgt.sum(-1)


def img_blur(x, radius, passes=3):
    """`passes` box passes per axis on [B,C,H,W], edge-replicated, no clamp."""
    if radius <= 0:
        return x
    c = x.shape[1]
    k = int(radius) | 1
    pad = k // 2
    box = torch.ones(c, 1, 1, k, device=x.device, dtype=x.dtype) / k
    box_v = box.transpose(2, 3).contiguous()

    def run(t):
        for kern, pads in ((box, (pad, pad, 0, 0)), (box_v, (0, 0, pad, pad))):
            for _ in range(passes):
                t = F.conv2d(F.pad(t, pads, mode="replicate"), kern, groups=c)
        return t

    return _map_frames(run, x)


def pyramid_blur_lerp(img, radius_px, levels=6, base=2.0):
    lvl = torch.log2(radius_px.clamp(min=0.0) / base + 1.0).clamp(0.0, levels - 1)
    out = torch.zeros_like(img)
    for k in range(levels):
        wgt = (1.0 - (lvl - k).abs()).clamp(0.0, 1.0)
        if float(wgt.max()) <= 0.0:
            continue
        level = img if k == 0 else img_blur(img, int(round(base * (2 ** k - 1))))
        out = out + level * wgt
    return out


def path_samples(paths, width, height):
    pos, val = [], []
    for p in paths:
        if not isinstance(p, dict):
            continue
        poly = np.asarray(p.get("poly") or [], dtype=np.float64).reshape(-1, 2)
        if len(poly) < 2:
            continue
        speed = abs(float(p.get("speed", 1.0)))
        if speed <= 0.0:
            continue
        sv = p.get("sv")
        sv = (np.maximum(0.0, np.asarray(sv, dtype=np.float64))
              if sv and len(sv) == len(poly) else np.ones(len(poly)))
        pts = poly * np.array([width, height], dtype=np.float64)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        total = float(seg.sum())
        if total < 1.0:
            continue
        t = np.linspace(0.0, total, int(total) + 1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        xy = np.stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])], axis=1)
        d = np.gradient(xy, axis=0)
        d /= (np.hypot(d[:, 0], d[:, 1]) + 1e-9)[:, None]
        spd = (speed * np.interp(t, cum, sv))[:, None]
        pos.append(xy)
        val.append(np.concatenate([d * spd, spd], axis=1))
    if not pos:
        return None, None
    return np.concatenate(pos), np.concatenate(val)


def flow_field(paths, height, width, spread, device=None):
    pos, val = path_samples(paths, width, height)
    if pos is None:
        return None
    device = device or torch.device("cpu")
    splat = splat_field(torch.from_numpy(pos).to(device), torch.from_numpy(val).to(device), height, width)
    num, den = splat[:3][None], splat[3:][None]
    radius = max(3, int(spread * max(height, width)))
    fine_n, fine_d = img_blur(num, radius), img_blur(den, radius)
    acc_n, acc_d, k = fine_n, fine_d, _LEVEL_FALLOFF
    up = dict(size=(height, width), mode="bilinear", align_corners=False)
    for size in _PYRAMID:
        if size >= min(height, width):
            continue
        r = max(1, size // 8)
        cn = img_blur(F.adaptive_avg_pool2d(num, size), r)
        cd = img_blur(F.adaptive_avg_pool2d(den, size), r)
        acc_n = acc_n + F.interpolate(cn, **up) * k
        acc_d = acc_d + F.interpolate(cd, **up) * k
        k *= _LEVEL_FALLOFF
    field = acc_n / (acc_d + 1e-12)
    vec = field[:, :2]
    direction = vec / (vec.norm(dim=1, keepdim=True) + 1e-9)
    speed = field[:, 2:3].clamp(min=0.0)
    yi = torch.from_numpy(pos[:, 1]).to(device).round().long().clamp(0, height - 1)
    xi = torch.from_numpy(pos[:, 0]).to(device).round().long().clamp(0, width - 1)
    ref = fine_d[0, 0][yi, xi].median()
    conf = (fine_d / (ref + 1e-12)).clamp(0.0, 1.0)
    conf = conf * conf * (3.0 - 2.0 * conf)
    return direction, speed, conf


def line_blur(img, flow_px, taps):
    b, c, h, w = img.shape
    dev, dt = img.device, img.dtype
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h, device=dev, dtype=dt),
                            torch.linspace(-1.0, 1.0, w, device=dev, dtype=dt), indexing="ij")
    base = torch.stack((xx, yy), dim=-1)[None]
    scale = torch.tensor([2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)], device=dev, dtype=dt)
    flow = flow_px.permute(0, 2, 3, 1) * scale
    taps = max(1, int(taps))
    if taps == 1:
        return img
    acc = torch.zeros_like(img)
    for k in range(taps):
        _c2c_check_interrupt()
        t = k / (taps - 1) - 0.5
        acc += F.grid_sample(img, base + t * flow, mode="bilinear", padding_mode="border", align_corners=True)
    return acc / taps


def _protect(out, src, m):
    return out if m is None else out * (1.0 - m) + src * m


def _mask_nchw(mask, b, h, w, device):
    if mask is None:
        return None
    m = mask.to(device=device, dtype=torch.float32)
    if m.dim() == 2:
        m = m.unsqueeze(0)
    m = m.unsqueeze(1)
    if m.shape[-2:] != (h, w):
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    if m.shape[0] != b:
        m = m[:1].expand(b, -1, -1, -1)
    return m


def _chunked(fn, image, m):
    """fn over [N,C,H,W] float32 chunks of the BHWC clip; the protect-mask is applied per chunk."""
    b, h, w, _ = image.shape
    step = max(1, _CHUNK_PIXELS // max(1, h * w))
    out = []
    for i in range(0, b, step):
        src = image[i:i + step].to(torch.float32).permute(0, 3, 1, 2)
        mm = None if m is None else m[i:i + step]
        out.append(_protect(fn(src), src, mm).permute(0, 2, 3, 1).to(image.dtype))
    return torch.cat(out, dim=0) if len(out) > 1 else out[0]


def apply_field_blur(image, pins, max_blur, mask=None, falloff=2.0):
    items = [p for p in parse_items(pins, "pins") if isinstance(p, dict)]
    if not items or max_blur <= 0:
        return image
    dev = image.device
    b, h, w, _ = image.shape
    xy = torch.tensor([[float(p.get("x", 0.5)), float(p.get("y", 0.5))] for p in items],
                      device=dev, dtype=torch.float32).clamp(0.0, 1.0)
    amt = torch.tensor([float(p.get("blur", 1.0)) for p in items], device=dev, dtype=torch.float32).clamp(0.0, 1.0)
    reach = torch.tensor([float(p.get("r", NEUTRAL_REACH)) for p in items],
                         device=dev, dtype=torch.float32).clamp(0.01, 4.0)
    radius = idw_field(xy, amt, min(_FIELD_SIZE, h), min(_FIELD_SIZE, w), power=max(0.1, float(falloff)),
                       reach=reach)
    radius = F.interpolate(radius[None, None] * float(max_blur), size=(h, w), mode="bilinear", align_corners=False)
    return _chunked(lambda t: pyramid_blur_lerp(t, radius, levels=_LEVELS), image, _mask_nchw(mask, b, h, w, dev))


def apply_path_blur(image, paths, strength, spread, mask=None):
    items = parse_items(paths, "paths")
    if not items or strength <= 0.0:
        return image
    dev = image.device
    b, h, w, _ = image.shape
    scale = _PATH_FIELD_SIZE / max(h, w)
    fh = max(8, min(h, int(round(h * scale)))) if scale < 1 else h
    fw = max(8, min(w, int(round(w * scale)))) if scale < 1 else w
    got = flow_field(items, fh, fw, spread, dev)
    if got is None:
        return image
    direction, speed, conf = got
    up = dict(size=(h, w), mode="bilinear", align_corners=False)
    direction = F.interpolate(direction, **up)
    direction = direction / (direction.norm(dim=1, keepdim=True) + 1e-9)
    amount = F.interpolate(speed * conf, **up) * float(strength)
    flow = direction * amount
    taps = max(_MIN_TAPS, min(_MAX_TAPS, int(float(amount.max())) | 1))
    return _chunked(lambda t: line_blur(t, flow.expand(t.shape[0], -1, -1, -1), taps), image,
                    _mask_nchw(mask, b, h, w, dev))


@resilient
class FieldBlur:
    DESCRIPTION = ("Field Blur: pins each carry a blur amount and the amount in between is interpolated (inverse "
                   "distance) - fake a shallow depth of field or push a background back without a depth map. "
                   'pins JSON: {"v":1,"pins":[{"x":0.5,"y":0.3,"blur":0,"r":0.25},{"x":0.5,"y":0.9,"blur":1}]} '
                   "with x / y in 0..1, blur 0..1 (fraction of max_blur) and optional reach r.")
    CATEGORY = "NukeMax/Filter"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("The image blurred by the interpolated per-pixel radius.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image or clip to blur (every frame gets the same field)."}),
            "pins": ("STRING", {"default": DEFAULT_PINS, "multiline": True,
                     "tooltip": 'JSON {"v":1,"pins":[{"x":0..1,"y":0..1,"blur":0..1,"r":0.25}]}. No pins = '
                                "unchanged."}),
            "max_blur": ("INT", {"default": 48, "min": 0, "max": 512,
                         "tooltip": "Pixels of blur a pin at blur=1 means."}),
            "falloff": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 8.0, "step": 0.1,
                        "tooltip": "Low = every pin blends across the frame; high = each pin holds its own area."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "White keeps the original image (protect a subject)."}),
        }}

    def execute(self, image, pins, max_blur, falloff, mask=None):
        require_image_bhwc(image)
        return (apply_field_blur(image, pins, max_blur, mask, falloff=falloff).contiguous(),)


@resilient
class PathBlur:
    DESCRIPTION = ("Path Blur: strokes say which way things move and every pixel smears along the direction the "
                   "nearest strokes imply (curved motion blur). Areas far from every stroke stay sharp. "
                   'paths JSON: {"v":1,"paths":[{"poly":[[0.1,0.5],[0.5,0.4],[0.9,0.5]],"speed":1}]} with '
                   "poly points in 0..1 and an optional per-point speed list 'sv'.")
    CATEGORY = "NukeMax/Filter"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("The image smeared along the stroke flow field.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image or clip to smear (every frame gets the same flow)."}),
            "paths": ("STRING", {"default": DEFAULT_PATHS, "multiline": True,
                      "tooltip": 'JSON {"v":1,"paths":[{"poly":[[x,y],...],"speed":1}]}. No paths = unchanged.'}),
            "strength": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 256.0, "step": 1.0,
                         "tooltip": "Pixels a pixel travels where a full-speed stroke passes."}),
            "spread": ("FLOAT", {"default": 0.15, "min": 0.02, "max": 1.0, "step": 0.01,
                       "tooltip": "Reach of each stroke as a fraction of the image."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "White keeps the original image (stop the background smearing over a "
                                         "subject)."}),
        }}

    def execute(self, image, paths, strength, spread, mask=None):
        require_image_bhwc(image)
        return (apply_path_blur(image, paths, strength, spread, mask).contiguous(),)


NODE_CLASS_MAPPINGS = {
    "NukeMax_ZMerge": ZMerge,
    "NukeMax_FieldBlur": FieldBlur,
    "NukeMax_PathBlur": PathBlur,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_ZMerge": "ZMerge (NukeMax)",
    "NukeMax_FieldBlur": "Field Blur (NukeMax)",
    "NukeMax_PathBlur": "Path Blur (NukeMax)",
}
