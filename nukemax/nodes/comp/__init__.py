"""Comp — everyday Nuke nodes that were missing, so a basic comp never needs a
round-trip to Nuke: Reformat, Crop, ColorCorrect, Clamp, Saturation, Glow,
Erode/Dilate.

All ops are pure-torch on [B,H,W,C] float 0..1 tensors (no extra deps).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._tensor_util import reflect_pad
from ..._interrupt_check import check as _c2c_check_interrupt

_LUMA = (0.2126, 0.7152, 0.0722)


def _bchw(img):
    if img.dim() == 3:
        img = img.unsqueeze(0)
    return img[..., :3].permute(0, 3, 1, 2).contiguous()


def _bhwc(x):
    return x.permute(0, 2, 3, 1).contiguous()


def _gauss_kernel(radius: int, device, dtype):
    sigma = max(0.5, radius / 2.0)
    xs = torch.arange(2 * radius + 1, device=device, dtype=dtype) - radius
    g = torch.exp(-(xs ** 2) / (2 * sigma * sigma))
    return g / g.sum()


def _blur(img_bhwc, radius: int):
    if radius < 1:
        return img_bhwc
    x = _bchw(img_bhwc)
    C = x.shape[1]
    k = _gauss_kernel(radius, x.device, x.dtype)
    kh = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    x = F.conv2d(reflect_pad(x, (radius, radius, 0, 0)), kh, groups=C)
    x = F.conv2d(reflect_pad(x, (0, 0, radius, radius)), kv, groups=C)
    return _bhwc(x)


# ── L7.11 slice 2: Nuke ColorCorrect shadows / midtones / highlights rows (written from scratch) ──
# Weighting (Nuke ColorCorrect "ranges" lookup, default curves from memory, UNVERIFIED against Foundry docs):
# on Rec.709 luminance L of the master-corrected image,
#   shadows    w_s = 1 - smoothstep(0, shadows_end, L)          (1 at black, 0 from shadows_end up)
#   highlights w_h = smoothstep(highlights_start, 1, L)         (0 below highlights_start, 1 from 1.0 up)
#   midtones   w_m = 1 - w_s - w_h, clamped >= 0, and the three renormalised to sum to 1.
# Each range runs Nuke's per-row order saturation -> contrast (pivot 0.18) -> gamma -> gain -> offset; the result
# is sum(w_r * row_r(x)). Identity rows give x back, and at defaults the stage is skipped (bit-identical).
_CC_RANGES = ("shadows", "midtones", "highlights")
_CC_ROW = (("saturation", 1.0, 0.0, 4.0), ("contrast", 1.0, 0.0, 4.0), ("gamma", 1.0, 0.01, 5.0),
           ("gain", 1.0, 0.0, 10.0), ("offset", 0.0, -1.0, 1.0))


def _cc_range_inputs():
    d = {}
    for r in _CC_RANGES:
        for k, dv, lo, hi in _CC_ROW:
            d[f"{r}_{k}"] = ("FLOAT", {"default": dv, "min": lo, "max": hi, "step": 0.005 if k == "offset" else 0.01,
                                       "tooltip": f"{r.capitalize()} row {k} (Nuke ColorCorrect). Default = off."})
    d["shadows_end"] = ("FLOAT", {"default": 0.09, "min": 0.001, "max": 1.0, "step": 0.005,
                                  "tooltip": "Luminance where the shadows range has fully faded out (Nuke lookup)."})
    d["highlights_start"] = ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.999, "step": 0.005,
                                       "tooltip": "Luminance where the highlights range starts fading in; full at 1.0."})
    # L7.11 slice 11, appended: editable range lookup curves (Nuke ColorCorrect "ranges" tab). Empty = the
    # built-in smoothstep curves above (bit-identical). Otherwise JSON control points [[luminance, weight], ...]
    # joined piecewise-linearly, held flat outside the first/last point; weights clamped to [0, 1].
    d["shadows_curve"] = ("STRING", {"default": "", "multiline": False,
                                     "tooltip": "Optional shadows weighting curve: JSON [[lum, weight], ...], e.g. "
                                                "[[0,1],[0.2,0]]. Empty = smoothstep to shadows_end."})
    d["highlights_curve"] = ("STRING", {"default": "", "multiline": False,
                                        "tooltip": "Optional highlights weighting curve: JSON [[lum, weight], ...], "
                                                   "e.g. [[0.4,0],[1,1]]. Empty = smoothstep from highlights_start."})
    return d


def _cc_parse_curve(text):
    """Parse a JSON control-point list; returns sorted [(x, y)] or None for empty. Raises ValueError if malformed."""
    if text is None or not str(text).strip():
        return None
    import json
    try:
        pts = json.loads(text)
        pts = sorted((float(p[0]), min(1.0, max(0.0, float(p[1])))) for p in pts)
    except (ValueError, TypeError, IndexError, KeyError) as e:
        raise ValueError(f"ColorCorrect range curve must be JSON [[lum, weight], ...]: {e}") from e
    if not pts:
        raise ValueError("ColorCorrect range curve needs at least one [lum, weight] point")
    return pts


def _cc_eval_curve(pts, lum):
    xs = torch.tensor([p[0] for p in pts], dtype=lum.dtype, device=lum.device)
    ys = torch.tensor([p[1] for p in pts], dtype=lum.dtype, device=lum.device)
    if len(pts) == 1:
        return torch.full_like(lum, float(ys[0]))
    x = lum.clamp(float(xs[0]), float(xs[-1]))
    i = torch.searchsorted(xs.contiguous(), x.contiguous(), right=True).clamp(1, len(pts) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    t = ((x - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0.0, 1.0)
    return y0 + (y1 - y0) * t


def _smoothstep(e0, e1, x):
    t = ((x - e0) / max(1e-6, e1 - e0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def cc_range_weights(lum, shadows_end=0.09, highlights_start=0.5, shadows_curve=None, highlights_curve=None):
    sc, hc = _cc_parse_curve(shadows_curve), _cc_parse_curve(highlights_curve)
    ws = 1.0 - _smoothstep(0.0, float(shadows_end), lum) if sc is None else _cc_eval_curve(sc, lum)
    wh = _smoothstep(float(highlights_start), 1.0, lum) if hc is None else _cc_eval_curve(hc, lum)
    wm = (1.0 - ws - wh).clamp(min=0.0)
    tot = (ws + wm + wh).clamp(min=1e-6)
    return ws / tot, wm / tot, wh / tot


def _cc_row(x, sat, con, gam, gain, off):
    if sat != 1.0:
        lum = (x[..., 0] * _LUMA[0] + x[..., 1] * _LUMA[1] + x[..., 2] * _LUMA[2]).unsqueeze(-1)
        x = lum + (x - lum) * sat
    if con != 1.0:
        x = (x - 0.18) * con + 0.18
    if gam != 1.0:
        x = torch.where(x > 0, x.clamp(min=0) ** (1.0 / gam), x)
    return x * gain + off


def _cc_apply_ranges(out, ranges):
    vals = {f"{r}_{k}": float(ranges.get(f"{r}_{k}", dv)) for r in _CC_RANGES for k, dv, _, _ in _CC_ROW}
    if all(vals[f"{r}_{k}"] == dv for r in _CC_RANGES for k, dv, _, _ in _CC_ROW):
        return out
    lum = out[..., 0] * _LUMA[0] + out[..., 1] * _LUMA[1] + out[..., 2] * _LUMA[2]
    ws = cc_range_weights(lum, ranges.get("shadows_end", 0.09), ranges.get("highlights_start", 0.5),
                          ranges.get("shadows_curve", ""), ranges.get("highlights_curve", ""))
    acc = torch.zeros_like(out)
    for r, w in zip(_CC_RANGES, ws):
        row = _cc_row(out, *(vals[f"{r}_{k}"] for k, _, _, _ in _CC_ROW))
        acc = acc + w.unsqueeze(-1) * row
    return acc


# Nuke Reformat "resize type" behaviour. The old node defaulted to a silent
# non-uniform stretch ("none") and hardcoded a 3-channel black canvas (alpha
# dropped, RGBA crashed). Now: distortion is explicit opt-in only, every other
# mode preserves the source aspect exactly, channels are preserved, and the
# target box can be driven by named cinema ratios or the input's own ratio.
_REFORMAT_RATIOS = {
    "1:1": 1.0, "4:3": 4 / 3, "3:2": 3 / 2, "16:9": 16 / 9,
    "1.85:1": 1.85, "1.9:1": 1.9, "1.95:1": 1.95, "2:1": 2.0,
    "2.35:1": 2.35, "2.39:1": 2.39,
}


@resilient
class Reformat:
    DESCRIPTION = ("Nuke-style Reformat: fit (letterbox), fill (crop), width, height, "
                   "or explicit distort. Never distorts unless 'distort' is selected. "
                   "Aspect presets (cinema ratios) or the input's own ratio can drive the target box.")
    CATEGORY = "NukeMax/Transform"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Reformatted image at the target resolution and aspect; connect to Merge, Color, or output nodes.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to resize or reformat."}),
            "width": ("INT", {"default": 1920, "min": 1, "max": 16384, "tooltip": "Target output width in pixels. Raising it outputs a wider frame; lowering it outputs a narrower frame."}),
            "height": ("INT", {"default": 1080, "min": 1, "max": 16384, "tooltip": "Target output height in pixels (overridden when aspect_preset is not 'off'). Raising it outputs a taller frame."}),
            "filter": (("bilinear", "bicubic", "nearest", "area"), {"default": "bilinear", "tooltip": "Resampling filter used when scaling the image to the target box."}),
            # Legacy values "none"/"fit"/"fill" still load from old workflows:
            # "none" is accepted as an alias of "distort" (that was its meaning).
            # "none" kept last so pre-rewrite workflows still validate; it is
            # the legacy name for distort.
            "fit_mode": (("fit", "fill", "width", "height", "distort", "none"), {"default": "fit",
                         "tooltip": "fit=letterbox (default, never distorts); fill=crop to fill; "
                                    "width/height=match that edge, pad/crop the other; "
                                    "distort=allow non-uniform scale (explicit opt-in)."}),
        }, "optional": {
            "aspect_preset": (("off", "from_input", "custom",
                               *_REFORMAT_RATIOS.keys()), {"default": "off",
                              "tooltip": "Overrides target height from width: named cinema ratio, "
                                         "the input's own ratio (from_input), or custom W:H below."}),
            "custom_ratio_w": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.001, "tooltip": "Width numerator of the custom aspect ratio when aspect_preset is 'custom'. Raising it makes the output wider relative to height."}),
            "custom_ratio_h": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.001, "tooltip": "Height denominator of the custom aspect ratio when aspect_preset is 'custom'. Raising it makes the output taller relative to width."}),
            "pad": (("black", "white", "transparent"), {"default": "black",
                    "tooltip": "Letterbox/pillarbox fill. 'transparent' outputs RGBA."}),
            "flip": ("BOOLEAN", {"default": False, "tooltip": "Mirror vertically (Nuke flip)."}),
            "flop": ("BOOLEAN", {"default": False, "tooltip": "Mirror horizontally (Nuke flop)."}),
            "turn": ("BOOLEAN", {"default": False, "tooltip": "Rotate 90° clockwise."}),
        }}

    def execute(self, image, width, height, filter, fit_mode,
                aspect_preset="off", custom_ratio_w=1.0, custom_ratio_h=1.0, pad="black",
                flip=False, flop=False, turn=False):
        require_image_bhwc(image)
        # Channel-preserving intake (module _bchw strips to RGB; Reformat must
        # carry alpha through so RGBA sources survive letterboxing).
        x = image.unsqueeze(0) if image.dim() == 3 else image
        x = x.permute(0, 3, 1, 2).contiguous()
        b, c, h0, w0 = x.shape
        tw, th = int(width), int(height)
        # Aspect presets drive the target box's height from its width so odd
        # sources (e.g. 4448x3840 = 1.158:1) are honoured exactly via
        # from_input instead of being forced toward a named ratio.
        if aspect_preset == "from_input":
            th = max(1, round(tw * h0 / w0))
        elif aspect_preset == "custom":
            th = max(1, round(tw * float(custom_ratio_h) / max(1e-6, float(custom_ratio_w))))
        elif aspect_preset in _REFORMAT_RATIOS:
            th = max(1, round(tw / _REFORMAT_RATIOS[aspect_preset]))
        mode = filter
        kw = {} if mode in ("nearest", "area") else {"align_corners": False}
        if fit_mode in ("distort", "none"):   # "none" = legacy alias, explicit stretch
            result = _bhwc(F.interpolate(x, size=(th, tw), mode=mode, **kw))
            if turn:
                result = torch.rot90(result, k=-1, dims=(1, 2))
            if flop:
                result = torch.flip(result, dims=(2,))
            if flip:
                result = torch.flip(result, dims=(1,))
            return (result,)
        # Uniform scale factor per mode; rendering is shared centre-placement
        # (pads on underflow, crops on overflow — exactly Nuke's Reformat).
        if fit_mode == "fill":
            s = max(tw / w0, th / h0)
        elif fit_mode == "width":
            s = tw / w0
        elif fit_mode == "height":
            s = th / h0
        else:                                  # "fit" (default)
            s = min(tw / w0, th / h0)
        rw, rh = max(1, round(w0 * s)), max(1, round(h0 * s))
        r = F.interpolate(x, size=(rh, rw), mode=mode, **kw)
        want_alpha = (pad == "transparent")
        cc = 4 if want_alpha else c
        out = torch.zeros(b, cc, th, tw, device=x.device, dtype=x.dtype)
        if pad == "white":
            out[:, :min(3, cc)] = 1.0
        if want_alpha and c < 4:
            r = torch.cat([r, torch.ones(b, 1, rh, rw, device=x.device, dtype=x.dtype)], dim=1)
        oy, ox = (th - rh) // 2, (tw - rw) // 2
        sy, sx = max(0, -oy), max(0, -ox)
        dy, dx = max(0, oy), max(0, ox)
        ch, cw = min(rh - sy, th - dy), min(rw - sx, tw - dx)
        out[:, :r.shape[1], dy:dy + ch, dx:dx + cw] = r[:, :, sy:sy + ch, sx:sx + cw]
        result = _bhwc(out)
        if turn:
            result = torch.rot90(result, k=-1, dims=(1, 2))
        if flop:
            result = torch.flip(result, dims=(2,))
        if flip:
            result = torch.flip(result, dims=(1,))
        return (result,)


@resilient
class Crop:
    DESCRIPTION = "Crop a rectangular region (x,y,width,height); optionally keep the canvas size (black outside) instead of shrinking."
    CATEGORY = "NukeMax/Transform"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Cropped (or black-masked canvas) image; connect to Transform, Merge, or output nodes.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to crop."}),
            "x": ("INT", {"default": 0, "min": 0, "max": 16384, "tooltip": "Left edge of the pixel crop box in pixels. Raising it moves the crop right."}),
            "y": ("INT", {"default": 0, "min": 0, "max": 16384, "tooltip": "Top edge of the pixel crop box in pixels. Raising it moves the crop down."}),
            "width": ("INT", {"default": 512, "min": 1, "max": 16384, "tooltip": "Width of the pixel crop box in pixels. Raising it includes more horizontal area."}),
            "height": ("INT", {"default": 512, "min": 1, "max": 16384, "tooltip": "Height of the pixel crop box in pixels. Raising it includes more vertical area."}),
            "keep_canvas": ("BOOLEAN", {"default": False,
                            "tooltip": "Keep original size and black out everything outside the box."}),
        }, "optional": {
            "use_normalized_crop": ("BOOLEAN", {"default": False,
                "tooltip": "When off (default), x/y/width/height are pixels (legacy)."}),
            "norm_left": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Normalized left crop bound (0=left edge, 1=right edge) when use_normalized_crop is on. Raising it crops more from the left."}),
            "norm_right": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Normalized right crop bound (0=left edge, 1=right edge) when use_normalized_crop is on. Lowering it crops more from the right."}),
            "norm_top": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Normalized top crop bound (0=top edge, 1=bottom edge) when use_normalized_crop is on. Raising it crops more from the top."}),
            "norm_bottom": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Normalized bottom crop bound (0=top edge, 1=bottom edge) when use_normalized_crop is on. Lowering it crops more from the bottom."}),
            "edge_softness": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.25, "step": 0.001,
                "tooltip": "Soft edge feather in normalised coords; 0 = hard crop (legacy)."}),
        }}

    def execute(self, image, x, y, width, height, keep_canvas,
                use_normalized_crop=False, norm_left=0.0, norm_right=1.0,
                norm_top=0.0, norm_bottom=1.0, edge_softness=0.0):
        require_image_bhwc(image)
        B, H, W, C = image.shape
        if use_normalized_crop:
            x0 = max(0, int(norm_left * W))
            x1 = min(W, int(norm_right * W))
            y0 = max(0, int(norm_top * H))
            y1 = min(H, int(norm_bottom * H))
            if edge_softness > 0:
                yy = torch.linspace(0, 1, H, device=image.device, dtype=image.dtype)
                xx = torch.linspace(0, 1, W, device=image.device, dtype=image.dtype)
                yg, xg = torch.meshgrid(yy, xx, indexing="ij")
                m = torch.ones(1, H, W, 1, device=image.device, dtype=image.dtype)
                s = float(edge_softness)
                m = m * ((xg - norm_left) / s).clamp(0, 1)
                m = m * ((norm_right - xg) / s).clamp(0, 1)
                m = m * ((yg - norm_top) / s).clamp(0, 1)
                m = m * ((norm_bottom - yg) / s).clamp(0, 1)
                return ((image * m).contiguous(),)
        else:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(W, x0 + int(width)), min(H, y0 + int(height))
        if x1 <= x0 or y1 <= y0:
            return (image,)
        if keep_canvas:
            out = torch.zeros_like(image)
            out[:, y0:y1, x0:x1, :] = image[:, y0:y1, x0:x1, :]
            return (out,)
        return (image[:, y0:y1, x0:x1, :].contiguous(),)


@resilient
class ColorCorrect:
    DESCRIPTION = "Nuke-style ColorCorrect: gain (multiply), offset (add), gamma, contrast (around mid-grey) and saturation, applied in that order."
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Color-corrected linear image with alpha preserved; connect to Grade, Merge, or Viewer nodes.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to color-correct (alpha passes through untouched)."}),
            "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Linear RGB multiplier applied first. Raising it brightens highlights and midtones; lowering it dims the image."}),
            "offset": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.005, "tooltip": "Constant added to RGB after gain. Raising it lifts overall brightness; lowering it darkens."}),
            "gamma": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 5.0, "step": 0.01, "tooltip": "Midtone gamma applied as x^(1/gamma) for positive values. Raising it brightens midtones; lowering it darkens them."}),
            "contrast": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Contrast multiplier around 0.5. Raising it separates brights and darks; lowering it flattens toward 0.5."}),
            "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Color saturation around Rec.709 luminance. Raising it intensifies colors; lowering it desaturates (0 = greyscale)."}),
        }, "optional": {
            # L9.400 batch E, appended (defaults = off, output unchanged): ER-VFX Video Color Correct controls (MIT).
            "temperature": ("FLOAT", {"default": 6500.0, "min": 1500.0, "max": 15000.0, "step": 50.0,
                            "tooltip": "White balance in Kelvin, luminance-compensated (ER). 6500 = off; lower = "
                                       "warmer, higher = cooler. Applied before gain."}),
            "hue": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.5,
                    "tooltip": "Hue rotation in degrees (ER / CSS hue-rotate matrix). 0 = off. Applied before gain."}),
            "tone_wheels": ("STRING", {"default": "[[0,0],[0,0],[0,0]]",
                            "tooltip": "Shadows / midtones / highlights tint as JSON [[angle,radius] x3] "
                                       "(angle in degrees, radius 0..1, ER colour wheels). All radius 0 = off. "
                                       "Applied last; no clamp."}),
            # L7.11 slice 2, appended (defaults = off, output bit-identical): Nuke ColorCorrect range rows.
            **_cc_range_inputs(),
        }}

    def execute(self, image, gain, offset, gamma, contrast, saturation, temperature=6500.0, hue=0.0,
                tone_wheels="[[0,0],[0,0],[0,0]]", **ranges):
        require_image_bhwc(image)
        img = image[..., :3]
        er_hue, er_temp = abs(float(hue)) > 1e-6, abs(float(temperature) - 6500.0) > 1e-3
        er_wheels = bool(tone_wheels) and tone_wheels != "[[0,0],[0,0],[0,0]]"
        if er_hue or er_temp or er_wheels:
            from . import _er_ports as er
            er_wheels = er_wheels and er.wheels_active(tone_wheels)
            if er_hue:
                img = er.apply_hue(img, float(hue))
            if er_temp:
                img = er.apply_temperature(img, float(temperature))
        out = img * float(gain) + float(offset)
        if gamma != 1.0:                            # values <= 0 pass through (as Grade)
            out = torch.where(out > 0, out.clamp(min=0) ** (1.0 / float(gamma)), out)
        if contrast != 1.0:
            out = (out - 0.5) * float(contrast) + 0.5
        if saturation != 1.0:
            lum = out[..., 0] * _LUMA[0] + out[..., 1] * _LUMA[1] + out[..., 2] * _LUMA[2]
            out = lum.unsqueeze(-1) + (out - lum.unsqueeze(-1)) * float(saturation)
        out = _cc_apply_ranges(out, ranges)        # no-op (same tensor) at defaults
        if er_wheels:
            out = out * er.wheels_factor(out, tone_wheels)
        rest = image[..., 3:]                       # L9.39: linear float, no clamp
        if rest.shape[-1]:
            out = torch.cat([out, rest], dim=-1)
        return (out.contiguous(),)


@resilient
class Clamp:
    DESCRIPTION = "Clamp pixel values into a [minimum, maximum] range."
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Image with pixel values clamped to [minimum, maximum]; connect to display, matte, or output nodes.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch whose channel values will be clamped."}),
            "minimum": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": "Lower clamp bound; values below this are raised to minimum. Raising it clips darker shadows."}),
            "maximum": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": "Upper clamp bound; values above this are capped at maximum. Lowering it clips bright highlights."}),
        }}

    def execute(self, image, minimum, maximum):
        require_image_bhwc(image)
        lo, hi = float(minimum), float(maximum)
        if hi < lo:
            lo, hi = hi, lo
        return (image.clamp(lo, hi).contiguous(),)


@resilient
class Saturation:
    DESCRIPTION = "Adjust saturation around Rec.709 luminance (0 = greyscale, 1 = unchanged, >1 = more saturated)."
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Image with adjusted RGB saturation and alpha preserved; connect to Grade, Merge, or output nodes.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch whose RGB saturation will be adjusted."}),
            "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Saturation multiplier around Rec.709 luminance. Raising it boosts color intensity; lowering it desaturates (0 = greyscale)."}),
        }}

    def execute(self, image, saturation):
        require_image_bhwc(image)
        img = image[..., :3]
        lum = img[..., 0] * _LUMA[0] + img[..., 1] * _LUMA[1] + img[..., 2] * _LUMA[2]
        out = lum.unsqueeze(-1) + (img - lum.unsqueeze(-1)) * float(saturation)
        rest = image[..., 3:]
        if rest.shape[-1]:
            out = torch.cat([out, rest], dim=-1)
        return (out.contiguous(),)


@resilient
class Glow:
    DESCRIPTION = "Bloom/Glow: isolate pixels above a brightness threshold, blur them, and add the halo back over the image."
    CATEGORY = "NukeMax/Filter"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "glow")
    OUTPUT_TOOLTIPS = ("Image with additive highlight bloom applied and alpha preserved (or the glow alone when output_mode = glow_only); connect to Merge, ToneMap, or Viewer nodes.",
                       "The glow effect alone (halo + halation, tint/mask applied, alpha preserved), always; Merge (plus) it back over a graded plate.")


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to add an additive bloom glow onto."}),
            "threshold": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1000.0, "step": 0.01, "tooltip": "Minimum luminance required to contribute to the glow. Raising it restricts glow to brighter highlights; lowering it lets midtones glow. Above 1 isolates HDR (scene-linear) highlights only."}),
            "size": ("INT", {"default": 12, "min": 1, "max": 256, "tooltip": "Glow radius in pixels."}),
            "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": "Multiplier on the blurred glow halo added back to the image. Raising it makes the glow brighter; 0 disables it."}),
        }, "optional": {
            "halation": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": "Film halation: a wide, tinted (red-orange) glow from light scattering off the film base. 0 = off (plain Glow, unchanged)."}),
            "halation_size": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 8.0, "step": 0.1, "tooltip": "Halation radius as a multiple of the glow size; halation spreads wider than the glow."}),
            "halation_tint_r": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Halation tint, red weight."}),
            "halation_tint_g": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Halation tint, green weight."}),
            "halation_tint_b": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Halation tint, blue weight."}),
            "tint_r": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Glow tint, red multiplier (1,1,1 = untinted, unchanged)."}),
            "tint_g": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Glow tint, green multiplier."}),
            "tint_b": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Glow tint, blue multiplier."}),
            "octaves": ("INT", {"default": 1, "min": 1, "max": 6, "tooltip": "Multi-octave glow: sum of blurs at size, 2x size, 4x size ... (radius capped at 1024). 1 = single blur (unchanged)."}),
            "octave_falloff": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Weight of each next octave relative to the previous one; weights are normalised so total energy stays at intensity."}),
            "output_mode": (["image", "glow_only"], {"default": "image", "tooltip": "image = plate + glow (unchanged); glow_only = the effect alone on the first output."}),
            "mask": ("MASK", {"tooltip": "Optional: only highlights inside the mask emit glow (the halo still spreads past the mask edge). Resized to the image when sizes differ."}),
        }}

    def execute(self, image, threshold, size, intensity, halation=0.0, halation_size=2.5,
                halation_tint_r=1.0, halation_tint_g=0.3, halation_tint_b=0.18, tint_r=1.0, tint_g=1.0, tint_b=1.0,
                octaves=1, octave_falloff=0.5, output_mode="image", mask=None):
        require_image_bhwc(image)
        mask_in = mask
        img = image[..., :3]
        lum = img[..., 0] * _LUMA[0] + img[..., 1] * _LUMA[1] + img[..., 2] * _LUMA[2]
        thr = float(threshold)
        # <= 1: unchanged soft knee over (1 - threshold). L7.11: above 1 the old denominator went to 1e-4 (a x10000
        # gain); HDR thresholds normalise by the threshold itself instead (8.0 at threshold 4.0 -> weight 1.0).
        denom = max(1e-4, 1.0 - thr) if thr <= 1.0 else thr
        mask = (lum.unsqueeze(-1) - thr).clamp(min=0.0) / denom
        bright = img * mask
        if mask_in is not None:
            # L7.11 s14: source mask gates which highlights emit; the blur still spreads past its edge.
            m = mask_in.to(device=img.device, dtype=img.dtype)
            if m.dim() == 2:
                m = m.unsqueeze(0)
            if m.shape[-2:] != img.shape[1:3]:
                m = F.interpolate(m.unsqueeze(1), size=img.shape[1:3], mode="bilinear", align_corners=False).squeeze(1)
            if m.shape[0] != img.shape[0]:
                m = m[:1].expand(img.shape[0], -1, -1) if m.shape[0] == 1 else m[torch.arange(img.shape[0]) % m.shape[0]]
            bright = bright * m.clamp(0.0, 1.0).unsqueeze(-1)
        n_oct = max(1, int(octaves))
        if n_oct == 1:
            halo = _blur(bright, int(size)) * float(intensity)
        else:
            # L7.11 s14: multi-octave bloom (radius doubles per octave, weights falloff^i normalised to sum 1).
            ws = [float(octave_falloff) ** i for i in range(n_oct)]
            tot = sum(ws) or 1.0
            acc = None
            for i, w in enumerate(ws):
                _c2c_check_interrupt()
                if w <= 0.0:
                    continue
                b = _blur(bright, min(1024, int(size) * (2 ** i))) * (w / tot)
                acc = b if acc is None else acc + b
            halo = acc * float(intensity)
        if (float(tint_r), float(tint_g), float(tint_b)) != (1.0, 1.0, 1.0):
            halo = halo * torch.tensor([float(tint_r), float(tint_g), float(tint_b)], device=img.device, dtype=img.dtype)
        glow = halo
        out = img + halo                 # additive bloom; linear float, no clamp
        if float(halation) > 0.0:
            # L7.11 slice 6: film halation = the same thresholded highlights, blurred wider, collapsed to luma and
            # tinted red-orange (light reflected back through the red-sensitive layer). Default tint after the
            # ER-VFX lens FX halation idea (MIT, Hector Gallego Fernandez); implementation written here.
            hl = bright[..., 0] * _LUMA[0] + bright[..., 1] * _LUMA[1] + bright[..., 2] * _LUMA[2]
            hrad = max(1, int(round(int(size) * float(halation_size))))
            hb = _blur(hl.unsqueeze(-1).expand(*hl.shape, 3).contiguous(), hrad)[..., :1]
            tint = torch.tensor([float(halation_tint_r), float(halation_tint_g), float(halation_tint_b)],
                                device=img.device, dtype=img.dtype)
            hterm = hb * tint * float(halation)
            out = out + hterm
            glow = glow + hterm
        rest = image[..., 3:]
        if rest.shape[-1]:
            glow = torch.cat([glow, rest], dim=-1)
            out = torch.cat([out, rest], dim=-1)
        if output_mode == "glow_only":
            out = glow
        return (out.contiguous(), glow.contiguous())


@resilient
class ErodeDilate:
    DESCRIPTION = "Morphological erode/dilate. Negative size erodes (shrinks bright/matte regions), positive dilates (grows them)."
    CATEGORY = "NukeMax/Filter"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Morphologically eroded or dilated image; connect to Blur, Merge, or Shuffle nodes.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to erode or dilate across all channels."}),
            "size": ("INT", {"default": 0, "min": -64, "max": 64,
                     "tooltip": "Pixels: negative = erode, positive = dilate, 0 = passthrough."}),
        }}

    def execute(self, image, size):
        require_image_bhwc(image)
        n = int(size)
        if n == 0:
            return (image.contiguous(),)
        k = 2 * abs(n) + 1
        x = image.permute(0, 3, 1, 2).contiguous()
        if n > 0:
            x = F.max_pool2d(x, kernel_size=k, stride=1, padding=abs(n))
        else:
            x = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=abs(n))
        return (x.permute(0, 2, 3, 1).contiguous(),)


NODE_CLASS_MAPPINGS = {
    "NukeMax_Reformat": Reformat,
    "NukeMax_Crop": Crop,
    "NukeMax_ColorCorrect": ColorCorrect,
    "NukeMax_Clamp": Clamp,
    "NukeMax_Saturation": Saturation,
    "NukeMax_Glow": Glow,
    "NukeMax_ErodeDilate": ErodeDilate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_Reformat": "Reformat (NukeMax)",
    "NukeMax_Crop": "Crop (NukeMax)",
    "NukeMax_ColorCorrect": "ColorCorrect (NukeMax)",
    "NukeMax_Clamp": "Clamp (NukeMax)",
    "NukeMax_Saturation": "Saturation (NukeMax)",
    "NukeMax_Glow": "Glow (NukeMax)",
    "NukeMax_ErodeDilate": "Erode/Dilate (NukeMax)",
}
# PAR round-trip (anamorphic ↔ square pixels) — guarded like every group.
try:
    from .pixel_aspect import (
        NODE_CLASS_MAPPINGS as _PAR_C,
        NODE_DISPLAY_NAME_MAPPINGS as _PAR_D,
    )
    NODE_CLASS_MAPPINGS.update(_PAR_C)
    NODE_DISPLAY_NAME_MAPPINGS.update(_PAR_D)
except Exception as _par_exc:  # pragma: no cover
    import logging as _lg
    _lg.getLogger("nukemax").warning("[NukeMax] pixel_aspect not registered: %s", _par_exc)
# L9.400 batch E: ZMerge (Detonate MIT), Field Blur / Path Blur (NKD-Basic-Tools GPL-3.0). Guarded so a failure
# never costs this family its nodes.
try:
    from .filters_util import NODE_CLASS_MAPPINGS as _l9400e_map, NODE_DISPLAY_NAME_MAPPINGS as _l9400e_names

    NODE_CLASS_MAPPINGS.update(_l9400e_map)
    NODE_DISPLAY_NAME_MAPPINGS.update(_l9400e_names)
except Exception as _l9400e_exc:  # noqa: BLE001
    import logging as _l9400e_log

    _l9400e_log.getLogger("nukemax").warning("[NukeMax] filters_util not loaded: %s", _l9400e_exc)
# L7.11 slice 1: Light Wrap (radiance GPL-3.0) and Time Offset (from scratch). Guarded like the blocks above.
try:
    from .wrap_time import NODE_CLASS_MAPPINGS as _l711_map, NODE_DISPLAY_NAME_MAPPINGS as _l711_names

    NODE_CLASS_MAPPINGS.update(_l711_map)
    NODE_DISPLAY_NAME_MAPPINGS.update(_l711_names)
except Exception as _l711_exc:  # noqa: BLE001
    import logging as _l711_log

    _l711_log.getLogger("nukemax").warning("[NukeMax] wrap_time not loaded: %s", _l711_exc)
# L7.11 slice 2: Retime (from scratch, on the pack's own flow code). Guarded like the blocks above.
try:
    from .retime import NODE_CLASS_MAPPINGS as _l711b_map, NODE_DISPLAY_NAME_MAPPINGS as _l711b_names

    NODE_CLASS_MAPPINGS.update(_l711b_map)
    NODE_DISPLAY_NAME_MAPPINGS.update(_l711b_names)
except Exception as _l711b_exc:  # noqa: BLE001
    import logging as _l711b_log

    _l711b_log.getLogger("nukemax").warning("[NukeMax] retime not loaded: %s", _l711b_exc)
