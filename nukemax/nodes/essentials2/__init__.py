"""Essentials 2 — more core Nuke daily-drivers (batch 2):

  Color:    Add, HueShift, Log2Lin, Posterize, ClipTest
  Keying:   Keyer (luma/channel range), Difference (vs clean plate), Despill
  Filter:   Defocus (disc bokeh), Soften
  Transform:CornerPin (4-corner perspective), Tile, Switch
  Generate: Noise, Radial, Rectangle

Pure-torch on [B,H,W,C] float 0..1 (cv2 used only for CornerPin, guarded),
matching the existing NukeMax node style (resilient, alpha-preserving, hashed).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._tensor_util import reflect_pad
from ..._tensor_util import check_frame_counts
from .._keyframes import _parse_keyframes, _eval_curve  # L7.11 slice 17 / L7.28: shared curves, own module
from ..._interrupt_check import check as _c2c_check_interrupt

try:
    import cv2
    import numpy as np
    _HAVE_CV2 = True
except Exception:  # noqa: BLE001
    _HAVE_CV2 = False

_LUMA = (0.2126, 0.7152, 0.0722)


def _split(image):
    rgb = image[..., :3]
    alpha = image[..., 3:4] if image.shape[-1] >= 4 else None
    return rgb, alpha


def _join(rgb, alpha):
    return torch.cat([rgb, alpha], dim=-1).contiguous() if alpha is not None else rgb.contiguous()


def _luma(rgb):
    return rgb[..., 0] * _LUMA[0] + rgb[..., 1] * _LUMA[1] + rgb[..., 2] * _LUMA[2]


def _hex(s, default=(0.0, 0.0, 0.0)):
    s = str(s).strip()
    try:
        if s.startswith("#"):
            s = s[1:]
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except Exception:  # noqa: BLE001
        return default


def _gauss(img_bhwc, radius):
    if radius < 1:
        return img_bhwc
    x = img_bhwc.permute(0, 3, 1, 2)
    Cc = x.shape[1]
    sigma = max(0.5, radius / 2.0)
    xs = torch.arange(2 * radius + 1, device=x.device, dtype=x.dtype) - radius
    k = torch.exp(-(xs ** 2) / (2 * sigma * sigma)); k = k / k.sum()
    kh = k.view(1, 1, 1, -1).repeat(Cc, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(Cc, 1, 1, 1)
    x = F.conv2d(reflect_pad(x, (radius, radius, 0, 0)), kh, groups=Cc)
    x = F.conv2d(reflect_pad(x, (0, 0, radius, radius)), kv, groups=Cc)
    return x.permute(0, 2, 3, 1)


def _rgb_to_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, _ = rgb.max(-1); mn, _ = rgb.min(-1)
    df = (mx - mn).clamp(min=1e-6)
    h = torch.zeros_like(mx)
    mask = mx == r
    h = torch.where(mask, ((g - b) / df) % 6, h)
    mask = mx == g
    h = torch.where(mask, ((b - r) / df) + 2, h)
    mask = mx == b
    h = torch.where(mask, ((r - g) / df) + 4, h)
    h = (h / 6.0) % 1.0
    s = torch.where(mx > 0, (mx - mn) / mx.clamp(min=1e-6), torch.zeros_like(mx))
    return torch.stack([h, s, mx], dim=-1)


def _hsv_to_rgb(hsv):
    h, s, v = hsv[..., 0] * 6.0, hsv[..., 1], hsv[..., 2]
    i = torch.floor(h)
    f = h - i
    p = v * (1 - s); q = v * (1 - s * f); t = v * (1 - s * (1 - f))
    i = (i % 6).long()
    r = torch.zeros_like(v); g = torch.zeros_like(v); b = torch.zeros_like(v)
    for idx, (rr, gg, bb) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = i == idx
        r = torch.where(m, rr, r); g = torch.where(m, gg, g); b = torch.where(m, bb, b)
    return torch.stack([r, g, b], dim=-1)


# ───────────────────────── Color ─────────────────────────
@resilient
class Add:
    DESCRIPTION = "Add a constant to RGB (per-channel optional). Lift."
    CATEGORY = "NukeMax/Color"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Image with per-channel additive offset applied and alpha preserved; connect to Grade, Merge, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        f = lambda tt: ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.005, "tooltip": tt})
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch whose RGB channels will be shifted by an additive constant (alpha is preserved)."}),
                             "value": f("Uniform additive offset added to all three RGB channels. Raising it brightens the whole image; lowering it darkens it."),
                             "red": f("Additional offset added to the red channel. Raising it warms toward red; lowering it shifts toward cyan."),
                             "green": f("Additional offset added to the green channel. Raising it shifts toward green; lowering it shifts toward magenta."),
                             "blue": f("Additional offset added to the blue channel. Raising it cools toward blue; lowering it shifts toward yellow.")}}
    def execute(self, image, value, red, green, blue):
        require_image_bhwc(image)
        rgb, a = _split(image)
        add = torch.tensor([red + value, green + value, blue + value], device=rgb.device, dtype=rgb.dtype)
        return (_join(rgb + add, a),)


@resilient
class HueShift:
    DESCRIPTION = "Rotate hue (degrees) and scale saturation/value (HSV)."
    CATEGORY = "NukeMax/Color"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Hue/saturation/value shifted image with alpha preserved; connect to Merge, Grade, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch whose RGB colors will be shifted in HSV space (alpha is preserved)."}),
                "hue_degrees": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Hue rotation angle in degrees. Raising or lowering it rotates colors around the color wheel."}),
                "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Saturation multiplier in HSV space. Raising it boosts color intensity; 0 makes the image greyscale."}),
                "value": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "Value (brightness) multiplier in HSV space. Raising it brightens colors; lowering it dims them."})}}
    def execute(self, image, hue_degrees, saturation, value):
        require_image_bhwc(image)
        rgb, a = _split(image)
        hsv = _rgb_to_hsv(rgb.clamp(min=0))
        hsv[..., 0] = (hsv[..., 0] + float(hue_degrees) / 360.0) % 1.0
        hsv[..., 1] = (hsv[..., 1] * float(saturation)).clamp(0, 1)
        hsv[..., 2] = (hsv[..., 2] * float(value)).clamp(min=0)
        return (_join(_hsv_to_rgb(hsv), a),)


@resilient
class Log2Lin:
    DESCRIPTION = ("Nuke Log2Lin: Kodak Cineon log <-> linear with black / white code values and film gamma "
                   "(0.002 density per code value). Defaults 95 / 685 / 0.6 are Cineon; code 1023 is about 13.5 "
                   "linear. Not clamped.")
    CATEGORY = "NukeMax/Color"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Image converted between Kodak Cineon log and scene-linear with alpha preserved; connect to Grade, Merge, or Write nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to convert between Kodak Cineon log and linear light (alpha is preserved)."}),
                "operation": (("log2lin", "lin2log"), {"default": "log2lin", "tooltip": "Direction: log2lin decodes Cineon log to linear; lin2log encodes linear back to Cineon log."}),
                "black": ("INT", {"default": 95, "min": 0, "max": 1023, "tooltip": "10-bit Cineon code value representing black (linear 0). Raising it crushes more shadows below black in log2lin; lowering it lifts blacks."}),
                "white": ("INT", {"default": 685, "min": 0, "max": 1023, "tooltip": "10-bit Cineon code value representing diffuse white (linear 1.0). Lowering it expands highlights brighter in log2lin; raising it dims linear output."}),
                "gamma": ("FLOAT", {"default": 0.6, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "Film gamma controlling code-value contrast (0.002/gamma decades per code). Raising it reduces contrast in log2lin; lowering it steepens the curve."})}}
    def execute(self, image, operation, black, white, gamma):
        require_image_bhwc(image)
        rgb, a = _split(image)
        bk, wt, g = float(black), float(white), max(1e-6, float(gamma))
        k = 0.002 / g                                     # decades of linear per code value
        off = 10.0 ** ((bk - wt) * k)                     # the black code's linear value before normalising
        x = rgb.double()
        if operation == "log2lin":
            out = (torch.pow(10.0, (1023.0 * x - wt) * k) - off) / (1.0 - off)
        else:
            # the log argument is floored where log10 is undefined, never the input (below-black survives)
            out = (wt + torch.log10((x * (1.0 - off) + off).clamp(min=1e-10)) / k) / 1023.0
        return (_join(out.to(rgb.dtype), a),)


@resilient
class Posterize:
    DESCRIPTION = "Quantise each channel to N levels (banding / cel-shade)."
    CATEGORY = "NukeMax/Color"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Quantized image with alpha preserved; connect to Merge, Filter, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to quantize per channel (alpha is preserved)."}), "levels": ("INT", {"default": 8, "min": 2, "max": 256, "tooltip": "Number of discrete tonal steps per channel. Lowering it creates stronger banding; raising it produces smoother gradients."})}}
    def execute(self, image, levels):
        require_image_bhwc(image)
        rgb, a = _split(image); n = max(2, int(levels))
        out = (torch.round(rgb * (n - 1)) / (n - 1)).clamp(0, 1)
        return (_join(out, a),)


@resilient
class ClipTest:
    DESCRIPTION = "Diagnostic: tint pixels below 'low' blue and above 'high' red (zebra over/under check)."
    CATEGORY = "NukeMax/Color"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Diagnostic image flagging under-low pixels in blue and over-high pixels in red; connect to Viewer.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to check for out-of-range luminance values."}),
                "low": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Lower luminance threshold; pixels at or below this are highlighted pure blue. Raising it flags darker shadows."}),
                "high": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Upper luminance threshold; pixels at or above this are highlighted pure red. Lowering it flags bright areas earlier."})}}
    def execute(self, image, low, high):
        require_image_bhwc(image)
        rgb, a = _split(image); lum = _luma(rgb).unsqueeze(-1)
        out = rgb.clone()
        under = (lum <= float(low)).expand_as(out)
        over = (lum >= float(high)).expand_as(out)
        blue = torch.tensor([0.0, 0.0, 1.0], device=rgb.device); red = torch.tensor([1.0, 0.0, 0.0], device=rgb.device)
        out = torch.where(under, blue, out); out = torch.where(over, red, out)
        return (_join(out, a),)


# ───────────────────────── Keying ─────────────────────────
@resilient
class Keyer:
    DESCRIPTION = "Luminance/channel keyer: build a matte from a value range with soft edges. Outputs the matte as RGB + alpha."
    CATEGORY = "NukeMax/Keying"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK"); RETURN_NAMES = ("image", "matte")
    OUTPUT_TOOLTIPS = (
        "Keyed matte replicated across RGB for previewing; connect to Viewer or Merge.",
        "Pulled alpha matte in [0,1]; connect to Premult, Keymix, or Merge mask.",
    )
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to pull a luminance or channel key from."}),
                "channel": (("luminance", "red", "green", "blue"), {"default": "luminance", "tooltip": "Channel or Rec.709 luminance used as the keying signal."}),
                "range_low": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Lower bound of the keyed value range. Raising it excludes darker pixels from the matte; lowering it includes more shadows."}),
                "range_high": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Upper bound of the keyed value range. Lowering it excludes brighter pixels; raising it includes more highlights."}),
                "softness": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Falloff width outside range_low and range_high. Raising it softens the matte transitions; lowering it makes the key harder."})},
                # L9.400: LinearMatting refine (radiance, GPL-3.0). Appended at the END; "off" = old output.
                "optional": {
                "refine": (("off", "guided filter"), {"default": "off", "tooltip": "Refine the pulled matte with a guided filter that follows the image's edges (radiance Linear Matting). off = the plain key."}),
                "refine_radius": ("INT", {"default": 12, "min": 0, "max": 128, "step": 1, "tooltip": "Guided-filter window radius and unknown-band width; neighbourhoods fully >=0.99 / <=0.01 stay solid. 0 keeps the key."}),
                "refine_eps": ("FLOAT", {"default": 1e-4, "min": 1e-6, "max": 1e-1, "step": 1e-6, "tooltip": "Guided-filter regularisation: small follows fine edges, large stays closer to a blurred key."})}}
    def execute(self, image, channel, range_low, range_high, softness, refine="off", refine_radius=12, refine_eps=1e-4):
        require_image_bhwc(image)
        rgb, _ = _split(image)
        src = {"red": rgb[..., 0], "green": rgb[..., 1], "blue": rgb[..., 2]}.get(channel, _luma(rgb))
        lo, hi, sf = float(range_low), float(range_high), max(1e-4, float(softness))
        up = ((src - (lo - sf)) / sf).clamp(0, 1)
        dn = (((hi + sf) - src) / sf).clamp(0, 1)
        matte = (up * dn).clamp(0, 1)
        if refine == "guided filter":
            matte = guided_matte(image, matte, int(refine_radius), float(refine_eps))
        img = matte.unsqueeze(-1).repeat(1, 1, 1, 3)
        return (img.contiguous(), matte.contiguous())


# PORTED FROM: radiance nodes/vfx/masking.py RadianceLinearMatting.apply (GPL-3.0,
# https://github.com/fxtdstudios/radiance; notice in NOTICE.md). Same guided filter (He et al., zero-padded
# separable box mean, channel-averaged) and trimap clamp; radiance chunking replaced by a per-frame loop.
# Checked against the original in tests/test_l9400_batch_a2.py.
def guided_matte(image, mask, radius, eps):
    B, H, W, C = image.shape
    r = radius * 2 + 1
    pad = r // 2

    def box(x):
        if r == 1:
            return x
        x = F.avg_pool2d(x, (1, r), stride=1, padding=(0, pad))
        return F.avg_pool2d(x, (r, 1), stride=1, padding=(pad, 0))

    single = mask.shape[0] == 1
    out = []
    for i in range(B):
        _c2c_check_interrupt()
        I = image[i:i + 1].to(torch.float32).permute(0, 3, 1, 2)
        p = (mask[:1] if single else mask[i:i + 1]).to(image.device, torch.float32).unsqueeze(1).clamp(0.0, 1.0)
        mean_I, mean_p = box(I), box(p)
        a = (box(I * p) - mean_I * mean_p) / (box(I * I) - mean_I * mean_I + eps)
        b = mean_p - a * mean_I
        q = (box(a) * I + box(b)).mean(dim=1, keepdim=True).clamp_(0.0, 1.0)
        if pad == 0:
            q = p.expand(q.shape)
        else:
            hi = F.max_pool2d(F.max_pool2d(p, (1, r), stride=1, padding=(0, pad)), (r, 1), stride=1, padding=(pad, 0))
            lo = -F.max_pool2d(-p, (1, r), stride=1, padding=(0, pad))
            lo = -F.max_pool2d(-lo, (r, 1), stride=1, padding=(pad, 0))
            q = torch.where(lo >= 0.99, 1.0, torch.where(hi <= 0.01, 0.0, q))
        out.append(q.squeeze(1))
    return torch.cat(out, 0)


@resilient
class Difference:
    DESCRIPTION = "Difference keyer: matte = where image differs from a clean plate (|img-plate|), with gain + threshold."
    CATEGORY = "NukeMax/Keying"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK"); RETURN_NAMES = ("image", "matte")
    OUTPUT_TOOLTIPS = (
        "Difference matte replicated across RGB for previewing; connect to Viewer or Merge.",
        "Difference alpha matte in [0,1]; connect to Premult, Keymix, or Merge mask.",
    )
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Foreground footage batch containing the subject to separate from the clean plate."}), "clean_plate": ("IMAGE", {"tooltip": "Clean background plate (auto-resized to image) subtracted to detect differences."}),
                "gain": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 32.0, "step": 0.1, "tooltip": "Multiplier applied to difference values above threshold. Raising it drives faint differences to solid white faster; lowering it softens the ramp."}),
                "threshold": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Minimum per-pixel RGB difference needed to enter the matte. Raising it suppresses noise and slight lighting shifts; lowering it picks up subtler differences."})},
                # L7.66: from Difference Matte, appended
                "optional": {
                "metric": (["max", "l2", "l1"], {"default": "max", "advanced": True, "tooltip": "max: the largest R / G / B difference, then gain. l2 / l1: the RMS / mean difference, then softness around threshold (gain is not used)."}),
                "softness": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.001, "advanced": True, "tooltip": "l2 / l1 only: half the width of the ramp around threshold. 0 = a hard edge."})}}
    def execute(self, image, clean_plate, gain, threshold, metric="max", softness=0.05):
        if metric != "max":
            from ..plate.plate_tools import DifferenceMatteMEC
            (matte,) = DifferenceMatteMEC().compute(image, clean_plate, metric, float(threshold), float(softness))
            return (matte.unsqueeze(-1).repeat(1, 1, 1, 3), matte)
        require_image_bhwc(image); require_image_bhwc(clean_plate)
        check_frame_counts(image.shape[0], clean_plate.shape[0], "image", "clean_plate")
        a = image[..., :3]; b = clean_plate[..., :3]
        if b.shape[1:3] != a.shape[1:3]:
            b = F.interpolate(b.permute(0, 3, 1, 2), size=a.shape[1:3], mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        diff = (a - b).abs().amax(-1)
        matte = ((diff - float(threshold)) * float(gain)).clamp(0, 1)
        img = matte.unsqueeze(-1).repeat(1, 1, 1, 3)
        return (img.contiguous(), matte.contiguous())


@resilient
class Despill:
    DESCRIPTION = ("Suppress green/blue screen spill: limit the screen channel to max (default) or average of the other two. "
                   "Optional: luminance respill (adds the removed spill back as grey, so skin does not go dark) and a spill-map output.")
    CATEGORY = "NukeMax/Keying"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK"); RETURN_NAMES = ("image", "spill_map")
    OUTPUT_TOOLTIPS = ("Spill-suppressed image with alpha preserved; connect to Premult, Merge, or Color nodes.",
                       "Amount of spill removed per pixel (0 = none, not clamped above 1 for HDR); use it to mask a respill grade.")
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch with green or blue screen spill to suppress (alpha is preserved)."}),
                "screen": (("green", "blue"), {"default": "green", "tooltip": "Screen color channel to clamp down toward the other two channels."}),
                "amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Strength of spill suppression. Raising it removes more green/blue cast; 0 leaves the image unchanged."})},
                "optional": {
                "limit": (("max", "average"), {"default": "max", "tooltip": "Limit for the screen channel: max of the other two (gentle, default) or their average (stronger, removes more spill)."}),
                "respill": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Add this fraction of the removed spill back to all three channels as luminance (0 = off, identical to before)."})}}
    def execute(self, image, screen, amount, limit="max", respill=0.0):
        require_image_bhwc(image)
        rgb, a = _split(image); out = rgb.clone()
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        amt = float(amount)
        ch = 1 if screen == "green" else 2
        o1, o2 = (r, b) if screen == "green" else (r, g)
        lim = torch.maximum(o1, o2) if limit != "average" else (o1 + o2) * 0.5
        src = rgb[..., ch]
        out[..., ch] = torch.where(src > lim, src + (lim - src) * amt, src)
        spill = (src - out[..., ch]).clamp(min=0.0)
        rs = float(respill)
        if rs > 0.0:
            out = out + (spill * rs).unsqueeze(-1)
        return (_join(out, a), spill.contiguous())


# ───────────────────────── Filter ─────────────────────────
@resilient
class Defocus:
    DESCRIPTION = "Disc-bokeh defocus blur (circular kernel) — softer, rounder out-of-focus than gaussian."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Disc-bokeh defocused image with alpha preserved; connect to Merge, Color, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to defocus with a circular disc kernel (alpha is preserved)."}), "size": ("INT", {"default": 8, "min": 1, "max": 128, "tooltip": "Disc bokeh radius in pixels. Raising it increases defocus blur and bokeh circle size; lowering it sharpens the image."})}}
    def execute(self, image, size):
        require_image_bhwc(image)
        r = int(size)
        if r >= _DEFOCUS_FFT_FROM:
            return (_defocus_fft(image, r),)
        return (_defocus_direct(image, r),)


_DEFOCUS_FFT_FROM = 16      # radius from which the FFT path is faster (size 128 on 1080p: 10.6 s direct, 0.19 s)


def _disc_kernel(r, device):
    ys, xs = torch.meshgrid(torch.arange(-r, r + 1, device=device), torch.arange(-r, r + 1, device=device),
                            indexing="ij")
    disc = ((xs.float() ** 2 + ys.float() ** 2) <= (r * r)).float()
    return disc / disc.sum()


def _defocus_direct(image, r):
    rgb, a = _split(image)
    x = rgb.permute(0, 3, 1, 2); C = x.shape[1]
    disc = _disc_kernel(r, x.device).to(dtype=x.dtype)   # A22 L9.137: kernel on the image device (was CPU-only)
    k = disc.view(1, 1, 2 * r + 1, 2 * r + 1).repeat(C, 1, 1, 1)
    x = F.conv2d(reflect_pad(x, (r, r, r, r)), k, groups=C)
    return _join(x.permute(0, 2, 3, 1), a)


def _defocus_fft(image, r):
    """The same disc blur by FFT (A22 L9.137): the disc is symmetric, so the circular convolution of the reflect-
    padded frame, cropped, equals the direct conv2d to float rounding."""
    rgb, a = _split(image)
    x = reflect_pad(rgb.permute(0, 3, 1, 2), (r, r, r, r)).float()
    Hp, Wp = x.shape[-2:]
    K = torch.fft.rfft2(_disc_kernel(r, x.device), s=(Hp, Wp))
    y = torch.fft.irfft2(torch.fft.rfft2(x) * K, s=(Hp, Wp))
    H, W = rgb.shape[1], rgb.shape[2]
    y = y[..., 2 * r:2 * r + H, 2 * r:2 * r + W].to(rgb.dtype)
    return _join(y.permute(0, 2, 3, 1), a)


@resilient
class Soften:
    DESCRIPTION = "Gentle gaussian soften (mix of blurred + original)."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Softened image blending original and blurred RGB with alpha preserved; connect to Merge or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to soften (alpha is preserved)."}), "size": ("INT", {"default": 3, "min": 1, "max": 64, "tooltip": "Gaussian blur radius in pixels. Raising it spreads the softening wider; lowering it keeps blur tighter."}),
                "amount": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Blend factor between original and blurred RGB. Raising it softens more; 0 leaves the image unchanged."})}}
    def execute(self, image, size, amount):
        require_image_bhwc(image)
        rgb, a = _split(image)
        out = rgb * (1 - float(amount)) + _gauss(rgb, int(size)) * float(amount)
        return (_join(out, a),)


# ───────────────────────── Transform ─────────────────────────
@resilient
class CornerPin:
    DESCRIPTION = "4-corner perspective pin: map the image corners to (x,y) destinations (normalised 0..1). Needs OpenCV."
    CATEGORY = "NukeMax/Transform"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Perspective-warped image mapped to the four destination corners; connect to Merge or Keymix.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        p = lambda d, tt: ("FLOAT", {"default": d, "min": -2.0, "max": 3.0, "step": 0.005, "tooltip": tt})
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to warp into the four destination corners."}),
                "to1_x": p(0.0, "Normalized X coordinate of the top-left destination corner (0=left, 1=right). Raising it moves corner 1 right."),
                "to1_y": p(0.0, "Normalized Y coordinate of the top-left destination corner (0=top, 1=bottom). Raising it moves corner 1 down."),
                "to2_x": p(1.0, "Normalized X coordinate of the top-right destination corner (0=left, 1=right). Raising it moves corner 2 right."),
                "to2_y": p(0.0, "Normalized Y coordinate of the top-right destination corner (0=top, 1=bottom). Raising it moves corner 2 down."),
                "to3_x": p(1.0, "Normalized X coordinate of the bottom-right destination corner (0=left, 1=right). Raising it moves corner 3 right."),
                "to3_y": p(1.0, "Normalized Y coordinate of the bottom-right destination corner (0=top, 1=bottom). Raising it moves corner 3 down."),
                "to4_x": p(0.0, "Normalized X coordinate of the bottom-left destination corner (0=left, 1=right). Raising it moves corner 4 right."),
                "to4_y": p(1.0, "Normalized Y coordinate of the bottom-left destination corner (0=top, 1=bottom). Raising it moves corner 4 down.")},
                # L7.11 slice 5, appended
                "optional": {
                "from1_x": p(0.0, "Normalized X of the top-left SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "from1_y": p(0.0, "Normalized Y of the top-left SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "from2_x": p(1.0, "Normalized X of the top-right SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "from2_y": p(0.0, "Normalized Y of the top-right SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "from3_x": p(1.0, "Normalized X of the bottom-right SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "from3_y": p(1.0, "Normalized Y of the bottom-right SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "from4_x": p(0.0, "Normalized X of the bottom-left SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "from4_y": p(1.0, "Normalized Y of the bottom-left SOURCE corner (Nuke CornerPin2D 'from'). The quad these four corners mark is pinned onto the 'to' corners; the defaults are the image corners."),
                "invert": ("BOOLEAN", {"default": False, "tooltip": "Apply the inverse pin (to -> from): un-pins a pinned plate, e.g. to paint on it flat."}),
                "filter": (("linear", "nearest", "cubic", "lanczos4"), {"default": "linear", "tooltip": "Resampling filter: linear (the old result), nearest (no filtering), cubic (sharper), lanczos4 (sharpest, can ring)."}),
                # L7.11 slice 17, appended: animated corners (Nuke per-knob keyframes) over the batch
                "keyframes": ("STRING", {"default": "", "multiline": True,
                              "tooltip": 'Animated corners per batch frame (empty = static, unchanged). JSON per knob: '
                                         '{"to1_x": {"0": 0.0, "24": 0.2}, "to3_y": {"0": 1.0, "24": 0.8}}. '
                                         'Knobs: to1_x..to4_y, from1_x..from4_y (normalised). Frames are batch '
                                         'indices; values between keys are interpolated, held outside. Optional '
                                         '"interpolation": "linear" | "smooth" | "constant". Knobs without keys '
                                         'use the widget value.'}),
                }}
    def execute(self, image, to1_x, to1_y, to2_x, to2_y, to3_x, to3_y, to4_x, to4_y,
                from1_x=0.0, from1_y=0.0, from2_x=1.0, from2_y=0.0, from3_x=1.0, from3_y=1.0,
                from4_x=0.0, from4_y=1.0, invert=False, filter="linear", keyframes=""):
        require_image_bhwc(image)
        if not _HAVE_CV2:
            # A22 L9.137: this returned the input unchanged without a word
            raise RuntimeError("Corner Pin needs opencv-python: pip install opencv-python, then restart ComfyUI.")
        B, H, W, C = image.shape
        params = (to1_x, to1_y, to2_x, to2_y, to3_x, to3_y, to4_x, to4_y,
                  from1_x, from1_y, from2_x, from2_y, from3_x, from3_y, from4_x, from4_y)
        curves, interp = _parse_keyframes(keyframes, _CORNERPIN_KNOBS, "CornerPin", '{"to1_x": {"0": 0.0, "24": 0.2}}')
        flags = {"nearest": cv2.INTER_NEAREST, "cubic": cv2.INTER_CUBIC,
                 "lanczos4": cv2.INTER_LANCZOS4}.get(str(filter), cv2.INTER_LINEAR)
        if curves:
            out = []
            for i in range(B):
                _c2c_check_interrupt()
                v = [_eval_curve(curves[k], float(i), interp) if k in curves else params[k] for k in range(16)]
                bad = _cornerpin_degenerate(W, H, v)
                if bad:
                    raise ValueError(f"CornerPin keyframes: frame {i}: the {bad} quad is degenerate (three corners "
                                     "in a line or zero area), so no perspective maps it. Move a corner key.")
                M = _cornerpin_matrix(W, H, v, invert)
                arr = np.ascontiguousarray(image[i].detach().cpu().float().numpy())
                w = cv2.warpPerspective(arr, M, (W, H), flags=flags, borderValue=0)
                out.append(torch.from_numpy(w.reshape(H, W, -1)))
            return (torch.stack(out, 0).to(image.device),)
        src = np.float32([[from1_x * W, from1_y * H], [from2_x * W, from2_y * H],
                          [from3_x * W, from3_y * H], [from4_x * W, from4_y * H]])
        dst = np.float32([[to1_x * W, to1_y * H], [to2_x * W, to2_y * H],
                          [to3_x * W, to3_y * H], [to4_x * W, to4_y * H]])
        bad = _cornerpin_degenerate(W, H, [float(t) for t in params])
        if bad:
            # L7.28: a degenerate static quad used to give a singular matrix and a silent flat/black frame. It now
            # raises too (no valid quad changes: its result stays bit-identical).
            raise ValueError(f"CornerPin: the {bad} quad is degenerate (three corners in a line or zero area), so "
                             "no perspective maps it. Move a corner.")
        if invert:
            src, dst = dst, src
        M = cv2.getPerspectiveTransform(src, dst)
        flags = {"nearest": cv2.INTER_NEAREST, "cubic": cv2.INTER_CUBIC,
                 "lanczos4": cv2.INTER_LANCZOS4}.get(str(filter), cv2.INTER_LINEAR)
        out = []
        for i in range(B):
            # L9.80 slice 6 (HDR audit): float32 in, float32 out - the old uint8 hop clipped to 0..1 and to 256 levels
            _c2c_check_interrupt()
            arr = np.ascontiguousarray(image[i].detach().cpu().float().numpy())
            w = cv2.warpPerspective(arr, M, (W, H), flags=flags, borderValue=0)
            out.append(torch.from_numpy(w.reshape(H, W, -1)))
        return (torch.stack(out, 0).to(image.device),)


_CORNERPIN_KNOBS = ("to1_x", "to1_y", "to2_x", "to2_y", "to3_x", "to3_y", "to4_x", "to4_y",
                    "from1_x", "from1_y", "from2_x", "from2_y", "from3_x", "from3_y", "from4_x", "from4_y")


def _cornerpin_degenerate(W, H, v, rel_eps=1e-6):
    """'to' / 'from' when that quad (16 knob values, _CORNERPIN_KNOBS order) has three collinear corners or zero area
    (cv2.getPerspectiveTransform is then singular), else ''. Tolerance is relative to the frame area."""
    eps = rel_eps * float(W) * float(H)
    for name, off in (("to", 0), ("from", 8)):
        pts = [(v[off + 2 * j] * W, v[off + 2 * j + 1] * H) for j in range(4)]
        for a in range(4):
            p0, p1, p2 = pts[a], pts[(a + 1) % 4], pts[(a + 2) % 4]
            if abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])) <= eps:
                return name
    return ""


def _cornerpin_matrix(W, H, v, invert):
    """Perspective matrix for 16 knob values in _CORNERPIN_KNOBS order (same maths as the static path)."""
    dst = np.float32([[v[0] * W, v[1] * H], [v[2] * W, v[3] * H], [v[4] * W, v[5] * H], [v[6] * W, v[7] * H]])
    src = np.float32([[v[8] * W, v[9] * H], [v[10] * W, v[11] * H], [v[12] * W, v[13] * H], [v[14] * W, v[15] * H]])
    if invert:
        src, dst = dst, src
    return cv2.getPerspectiveTransform(src, dst)


@resilient
class Tile:
    DESCRIPTION = "Tile / repeat the image in a grid (columns x rows)."
    CATEGORY = "NukeMax/Transform"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Tiled grid image repeating the input columns x rows; connect to Reformat, Merge, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to repeat in a grid."}),
                "columns": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Number of horizontal repetitions. Raising it widens the output by repeating columns."}),
                "rows": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Number of vertical repetitions. Raising it increases output height by repeating rows."})}}
    def execute(self, image, columns, rows):
        require_image_bhwc(image)
        return (image.repeat(1, int(rows), int(columns), 1).contiguous(),)


@resilient
class Switch:
    DESCRIPTION = "Pass through input A or B selected by 'which' (0 = A, 1 = B)."
    CATEGORY = "NukeMax/Merge"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Selected image batch (A or B); connect to any downstream comp, color, or output node.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"A": ("IMAGE", {"tooltip": "First image batch, passed through when which is 0."}), "B": ("IMAGE", {"tooltip": "Second image batch, passed through when which is 1."}), "which": ("INT", {"default": 0, "min": 0, "max": 1, "tooltip": "Selector between inputs: 0 outputs A, 1 outputs B."})}}
    def execute(self, A, B, which):
        return (B if int(which) == 1 else A,)


# ───────────────────────── Generate ─────────────────────────
@resilient
class Noise:
    DESCRIPTION = "Generate uniform/fractal noise (greyscale or RGB), seeded."
    CATEGORY = "NukeMax/Generate"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Generated random noise image; connect to Merge, Grain Match, or displacement nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"width": ("INT", {"default": 1024, "min": 1, "max": 16384, "tooltip": "Output noise image width in pixels. Raising it produces a wider frame."}),
                "height": ("INT", {"default": 1024, "min": 1, "max": 16384, "tooltip": "Output noise image height in pixels. Raising it produces a taller frame."}),
                "type": (("greyscale", "rgb"), {"default": "greyscale", "tooltip": "Noise channels: greyscale repeats one random plane across RGB; rgb generates independent R/G/B noise."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1, "tooltip": "Random seed driving the generated noise pattern."})}}
    def execute(self, width, height, type, seed):
        g = torch.Generator().manual_seed(int(seed))
        W, H = int(width), int(height)
        if type == "rgb":
            out = torch.rand(1, H, W, 3, generator=g)
        else:
            n = torch.rand(1, H, W, 1, generator=g)
            out = n.repeat(1, 1, 1, 3)
        return (out,)


@resilient
class Radial:
    DESCRIPTION = "Generate a radial gradient (centre -> edge) — soft vignette / falloff source."
    CATEGORY = "NukeMax/Generate"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Generated radial falloff image; connect to Merge (multiply), Keymix, or Shuffle.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"width": ("INT", {"default": 1024, "min": 8, "max": 16384, "tooltip": "Output radial gradient width in pixels. Raising it produces a wider frame."}),
                "height": ("INT", {"default": 1024, "min": 8, "max": 16384, "tooltip": "Output radial gradient height in pixels. Raising it produces a taller frame."}),
                "radius": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "Normalized radius where the falloff reaches zero. Raising it enlarges the bright central disc; lowering it shrinks it."}),
                "invert": ("BOOLEAN", {"default": False, "tooltip": "Invert the gradient (1 - gradient) so the center is black and the outer region is white."})}}
    def execute(self, width, height, radius, invert):
        W, H = int(width), int(height)
        ys = torch.linspace(-1, 1, H).view(H, 1)
        xs = torch.linspace(-1, 1, W).view(1, W)
        d = torch.sqrt(xs ** 2 + ys ** 2) / max(1e-4, float(radius))
        g = (1.0 - d).clamp(0, 1)
        if invert:
            g = 1.0 - g
        return (g.view(1, H, W, 1).repeat(1, 1, 1, 3),)


@resilient
class Rectangle:
    DESCRIPTION = "Generate a filled rectangle on black (normalised x,y,w,h) — a quick garbage-matte / mask source."
    CATEGORY = "NukeMax/Generate"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK"); RETURN_NAMES = ("image", "mask")
    OUTPUT_TOOLTIPS = (
        "White rectangle on black as an RGB image; connect to Merge or Viewer.",
        "White rectangle on black as a mask; connect to Premult, Keymix, or Merge mask.",
    )
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        p = lambda d, tt: ("FLOAT", {"default": d, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": tt})
        return {"required": {"width": ("INT", {"default": 1024, "min": 8, "max": 16384, "tooltip": "Output canvas width in pixels. Raising it produces a wider frame."}),
                "height": ("INT", {"default": 1024, "min": 8, "max": 16384, "tooltip": "Output canvas height in pixels. Raising it produces a taller frame."}),
                "x": p(0.25, "Normalized left edge of the rectangle (0=left, 1=right). Raising it shifts the rectangle right."),
                "y": p(0.25, "Normalized top edge of the rectangle (0=top, 1=bottom). Raising it shifts the rectangle down."),
                "w": p(0.5, "Normalized width of the rectangle. Raising it makes the rectangle wider; lowering it makes it narrower."),
                "h": p(0.5, "Normalized height of the rectangle. Raising it makes the rectangle taller; lowering it makes it shorter.")}}
    def execute(self, width, height, x, y, w, h):
        W, H = int(width), int(height)
        m = torch.zeros(1, H, W)
        x0, y0 = int(x * W), int(y * H)
        x1, y1 = min(W, int((x + w) * W)), min(H, int((y + h) * H))
        if x1 > x0 and y1 > y0:
            m[:, y0:y1, x0:x1] = 1.0
        img = m.unsqueeze(-1).repeat(1, 1, 1, 3)
        return (img, m)


NODE_CLASS_MAPPINGS = {
    "NukeMax_Add": Add, "NukeMax_HueShift": HueShift, "NukeMax_Log2Lin": Log2Lin,
    "NukeMax_Posterize": Posterize, "NukeMax_ClipTest": ClipTest,
    "NukeMax_Keyer": Keyer, "NukeMax_Difference": Difference, "NukeMax_Despill": Despill,
    "NukeMax_Defocus": Defocus, "NukeMax_Soften": Soften,
    "NukeMax_CornerPin": CornerPin, "NukeMax_Tile": Tile, "NukeMax_Switch": Switch,
    "NukeMax_Noise": Noise, "NukeMax_Radial": Radial, "NukeMax_Rectangle": Rectangle,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_Add": "Add (NukeMax)", "NukeMax_HueShift": "HueShift (NukeMax)",
    "NukeMax_Log2Lin": "Log2Lin (NukeMax)", "NukeMax_Posterize": "Posterize (NukeMax)",
    "NukeMax_ClipTest": "ClipTest (NukeMax)", "NukeMax_Keyer": "Keyer (NukeMax)",
    "NukeMax_Difference": "Difference (NukeMax)", "NukeMax_Despill": "Despill (NukeMax)",
    "NukeMax_Defocus": "Defocus (NukeMax)", "NukeMax_Soften": "Soften (NukeMax)",
    "NukeMax_CornerPin": "CornerPin (NukeMax)", "NukeMax_Tile": "Tile (NukeMax)",
    "NukeMax_Switch": "Switch (NukeMax)", "NukeMax_Noise": "Noise (NukeMax)",
    "NukeMax_Radial": "Radial (NukeMax)", "NukeMax_Rectangle": "Rectangle (NukeMax)",
}
