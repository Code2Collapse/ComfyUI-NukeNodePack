"""Comp-operator tier — Grade batch.

The three Nuke grade operators that had no equivalent anywhere in this pack:

  ColorLookup  per-channel lookup curves with linear extrapolation
  SoftClip     asymptotic highlight/shadow rolloff — the *correct* answer to
               "this is too bright", as opposed to a hard clamp
  HueCorrect   per-hue saturation / luminance correction

Existing operators (Grade, ColorCorrect, Gamma, Multiply, Add, Exposure,
Saturation, ChannelMixer, HueShift, Log2Lin, Posterize, Clamp) were already
registered by earlier batches and are **not** duplicated here.

Contract: linear float in, linear float out. Nothing clamps to 0..1, all four
of R/G/B/A plus any AOV channels beyond them survive, and every failure raises
a message naming the input and the fix rather than returning a black frame.
"""
from __future__ import annotations

import torch

from .._is_changed_util import hash_args_and_kwargs
from ._comp_linear import (
    blend_with_mask,
    eval_curve,
    hue_bucket_weights,
    hue_degrees,
    join_rgb_alpha,
    luma,
    parse_curve,
    require_image,
    split_rgb_alpha,
)

_IDENTITY_CURVE = "0,0; 1,1"
_CURVE_HELP = ("Control points as 'x,y' pairs separated by ';'. The curve is "
               "linearly extrapolated past the first and last point, so values "
               "above 1.0 keep moving instead of flattening into a clamp.")


class ColorLookup:
    DESCRIPTION = ("Nuke ColorLookup: a master lookup curve followed by per-channel "
                   "R/G/B/A curves. Piecewise-linear between control points and "
                   "linearly extrapolated beyond them, so HDR values above 1.0 are "
                   "remapped rather than clipped.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Curve-remapped linear image with alpha and extra channels preserved; connect to Merge, Color, or output nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        curve = lambda: ("STRING", {"default": _IDENTITY_CURVE, "multiline": False,
                                    "tooltip": _CURVE_HELP})
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image batch to grade through master and per-channel lookup curves."}),
                "master": curve(),
                "red": curve(),
                "green": curve(),
                "blue": curve(),
                "alpha": curve(),
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Dissolve the result back toward the input."}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "Optional mask controlling where the lookup curve grade is blended in."})},
        }

    @staticmethod
    def _is_identity(points) -> bool:
        return len(points) == 2 and points[0] == (0.0, 0.0) and points[1] == (1.0, 1.0)

    def execute(self, image, master, red, green, blue, alpha, mix, mask=None):
        require_image(image)
        rgb, a, extra = split_rgb_alpha(image)
        out = rgb

        m_pts = parse_curve(master, "master")
        if not self._is_identity(m_pts):
            out = eval_curve(out, m_pts)

        per_channel = (parse_curve(red, "red"),
                       parse_curve(green, "green"),
                       parse_curve(blue, "blue"))
        if any(not self._is_identity(p) for p in per_channel):
            chans = []
            for i, pts in enumerate(per_channel):
                c = out[..., i:i + 1]
                chans.append(c if self._is_identity(pts) else eval_curve(c, pts))
            out = torch.cat(chans, dim=-1)

        a_out = a
        if a is not None:
            a_pts = parse_curve(alpha, "alpha")
            if not self._is_identity(a_pts):
                a_out = eval_curve(a, a_pts)

        f = float(mix)
        if f < 1.0:
            out = rgb + (out - rgb) * f
            if a_out is not None and a is not None:
                a_out = a + (a_out - a) * f
        out = blend_with_mask(rgb, out, mask)
        return (join_rgb_alpha(out, a_out, extra),)


class SoftClip:
    DESCRIPTION = ("Nuke SoftClip: roll highlights off asymptotically toward a ceiling "
                   "instead of clipping them flat. Below 'knee' the image is untouched "
                   "and the slope is continuous at the knee, so no visible edge appears. "
                   "Optionally does the same on the shadow side.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Image with highlights/shadows softly rolled off toward ceiling/floor; connect to Merge, ToneMap, or Write nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image batch to apply soft highlight/shadow rolloff to."}),
                "knee": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 100.0, "step": 0.01,
                                   "tooltip": "Values below this are passed through unchanged."}),
                "ceiling": ("FLOAT", {"default": 4.0, "min": -10.0, "max": 1000.0, "step": 0.1,
                                      "tooltip": "Asymptote. Output approaches but never reaches it. "
                                                 "Must be greater than 'knee'."}),
                "roll_shadows": ("BOOLEAN", {"default": False,
                                             "tooltip": "Mirror the rolloff below 'shadow_knee'."}),
                "shadow_knee": ("FLOAT", {"default": 0.0, "min": -100.0, "max": 10.0, "step": 0.01,
                                          "tooltip": "Values above this are unaffected by shadow rolloff when roll_shadows is on. Raising it starts rolling off shadows higher."}),
                "floor": ("FLOAT", {"default": -1.0, "min": -1000.0, "max": 10.0, "step": 0.1,
                                    "tooltip": "Lower asymptote. Must be less than 'shadow_knee'."}),
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Dissolve the soft-clipped result back toward the original image. Raising it increases the effect; 0 bypasses."}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "Optional mask controlling where the soft clip is applied."})},
        }

    @staticmethod
    def _roll_high(x, knee, ceiling):
        span = ceiling - knee
        over = (x - knee).clamp(min=0.0)
        return torch.where(x > knee, knee + span * (1.0 - torch.exp(-over / span)), x)

    def execute(self, image, knee, ceiling, roll_shadows, shadow_knee, floor, mix, mask=None):
        require_image(image)
        k, c = float(knee), float(ceiling)
        if c <= k:
            raise ValueError(
                f"'ceiling' ({c}) must be greater than 'knee' ({k}); otherwise there is "
                f"no headroom to roll off into. Raise 'ceiling' or lower 'knee'."
            )
        rgb, a, extra = split_rgb_alpha(image)
        out = self._roll_high(rgb, k, c)

        if roll_shadows:
            sk, fl = float(shadow_knee), float(floor)
            if fl >= sk:
                raise ValueError(
                    f"'floor' ({fl}) must be less than 'shadow_knee' ({sk}) when "
                    f"'roll_shadows' is on. Lower 'floor' or raise 'shadow_knee'."
                )
            # Mirror the highlight rolloff about the shadow knee.
            out = -self._roll_high(-out, -sk, -fl)

        f = float(mix)
        if f < 1.0:
            out = rgb + (out - rgb) * f
        out = blend_with_mask(rgb, out, mask)
        return (join_rgb_alpha(out, a, extra),)


# PORTED FROM: ComfyUI_Detonate (third_party/ComfyUI_Detonate) by ComfyUI_Detonate Contributors
# Ported from ComfyUI_Detonate (MIT, https://github.com/aTanguay/ComfyUI_Detonate), file nodes/color/huesatval.py
# (DetonateHueSatVal), used as the HSV controls of HueCorrect. MIT notice kept in NOTICE.md. The HSV->RGB case table
# is written with torch.where instead of masked assignment; checked in tests/test_l9400_batch_c.py.
HSV_RANGES = ("all", "reds", "yellows", "greens", "cyans", "blues", "magentas")
_HSV_CENTERS = {"reds": 0.0, "yellows": 1 / 6, "greens": 2 / 6, "cyans": 3 / 6, "blues": 4 / 6, "magentas": 5 / 6}


def _rgb_to_hsv(rgb):
    mx, idx = torch.max(rgb, dim=-1, keepdim=True)
    mn = torch.min(rgb, dim=-1, keepdim=True)[0]
    d = mx - mn
    r, g, b = rgb[..., 0:1], rgb[..., 1:2], rgb[..., 2:3]
    ok = d > 1e-7
    sd = torch.where(ok, d, torch.ones_like(d))
    h = torch.zeros_like(mx)
    h = torch.where(ok & (idx == 0), ((g - b) / sd) % 6.0, h)
    h = torch.where(ok & (idx == 1), (b - r) / sd + 2.0, h)
    h = torch.where(ok & (idx == 2), (r - g) / sd + 4.0, h)
    s = torch.where(mx > 1e-7, d / torch.where(mx > 1e-7, mx, torch.ones_like(mx)), torch.zeros_like(mx))
    return torch.cat([h / 6.0, s, mx], dim=-1)


def _hsv_to_rgb(hsv):
    h = hsv[..., 0:1] * 6.0
    s, v = hsv[..., 1:2], hsv[..., 2:3]
    i = torch.floor(h)
    f = h - i
    i = i.long() % 6
    p, q, t = v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f))
    table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = [torch.zeros_like(v) for _ in range(3)]
    for k, trip in enumerate(table):
        sel = i == k
        out = [torch.where(sel, c, o) for c, o in zip(trip, out)]
    return torch.cat(out, dim=-1)


def hue_sat_val(rgb, hue, saturation, value, hue_range="all", softness=0.3, preserve_luminance=False):
    """Detonate HueSatVal on an RGB tensor [..., 3]."""
    if hue == 0.0 and saturation == 0.0 and value == 0.0:
        return rgb
    if preserve_luminance:
        orig_l = rgb[..., 0:1] * 0.2126 + rgb[..., 1:2] * 0.7152 + rgb[..., 2:3] * 0.0722
    hsv = _rgb_to_hsv(rgb)
    hh, ss, vv = hsv[..., 0:1], hsv[..., 1:2], hsv[..., 2:3]
    if hue_range in _HSV_CENTERS:
        dist = torch.abs(hh - _HSV_CENTERS[hue_range])
        dist = torch.minimum(dist, 1.0 - dist)
        inner, outer = (1 / 6) * (1.0 - softness), (1 / 6) * (1.0 + softness)
        m = 1.0 - torch.clamp((dist - inner) / (outer - inner + 1e-7), 0.0, 1.0)
    else:
        m = torch.ones_like(hh)
    if hue != 0.0:
        hh = (hh + (hue / 360.0) * m) % 1.0
    if saturation != 0.0:
        ss = torch.clamp(ss * (1.0 + m * saturation), 0.0, 1.0)
    if value != 0.0:
        vv = torch.clamp(vv * (1.0 + m * value), 0.0, 1.0)
    out = _hsv_to_rgb(torch.cat([hh, ss, vv], dim=-1))
    if preserve_luminance and (saturation != 0.0 or hue != 0.0):
        new_l = out[..., 0:1] * 0.2126 + out[..., 1:2] * 0.7152 + out[..., 2:3] * 0.0722
        out = torch.clamp(out * (orig_l / (new_l + 1e-7)), 0.0, 1.0)
    return out


class HueCorrect:
    DESCRIPTION = ("Nuke HueCorrect: six hue buckets (red/yellow/green/cyan/blue/magenta) "
                   "each drive a gain on either saturation or luminance. Weights are "
                   "triangular with 60-degree spacing, so leaving every gain at 1.0 is an "
                   "exact identity. Hue is measured scale-invariantly, so HDR pixels are "
                   "bucketed correctly instead of all reading as white.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Hue-adjusted linear image with alpha and extra channels preserved; connect to Grade, Merge, or output nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        gain = lambda tt: ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": tt})
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image batch to adjust by hue bucket."}),
                "target": (("saturation", "luminance"), {"default": "saturation",
                           "tooltip": "saturation = chroma gain about Rec.709 luma; "
                                      "luminance = overall gain on that hue."}),
                "red": gain("Gain on red hues (0 deg). Raising it boosts saturation or luminance in reds; lowering it reduces them."),
                "yellow": gain("Gain on yellow hues (60 deg). Raising it boosts saturation or luminance in yellows; lowering it reduces them."),
                "green": gain("Gain on green hues (120 deg). Raising it boosts saturation or luminance in greens; lowering it reduces them."),
                "cyan": gain("Gain on cyan hues (180 deg). Raising it boosts saturation or luminance in cyans; lowering it reduces them."),
                "blue": gain("Gain on blue hues (240 deg). Raising it boosts saturation or luminance in blues; lowering it reduces them."),
                "magenta": gain("Gain on magenta hues (300 deg). Raising it boosts saturation or luminance in magentas; lowering it reduces them."),
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Dissolve the hue correction back toward the original image. Raising it increases the effect; 0 bypasses."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask controlling where the hue correction is applied."}),
                # L9.400 batch C: HSV controls ported from Detonate HueSatVal (MIT). All 0 = off (unchanged output).
                "hsv_hue": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0,
                            "tooltip": "HSV hue rotation in degrees, applied after the bucket gains. 0 = off."}),
                "hsv_saturation": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "HSV saturation: -1 = grey, 0 = off, +1 = double (clipped to 1)."}),
                "hsv_value": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01,
                              "tooltip": "HSV value: -1 = black, 0 = off, +1 = double. Clips V to 1 (not HDR safe)."}),
                "hsv_range": (list(HSV_RANGES), {"default": "all",
                              "tooltip": "Limit the HSV controls to one 60-degree hue range."}),
                "hsv_softness": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01,
                                 "tooltip": "Feather of the hue range selection."}),
                "hsv_preserve_luminance": ("BOOLEAN", {"default": False,
                                           "tooltip": "Restore the Rec.709 luminance after hue/saturation changes."}),
            },
        }

    def execute(self, image, target, red, yellow, green, cyan, blue, magenta, mix, mask=None,
                hsv_hue=0.0, hsv_saturation=0.0, hsv_value=0.0, hsv_range="all", hsv_softness=0.3,
                hsv_preserve_luminance=False):
        require_image(image)
        rgb, a, extra = split_rgb_alpha(image)
        gains = [float(red), float(yellow), float(green),
                 float(cyan), float(blue), float(magenta)]
        hsv_on = bool(hsv_hue or hsv_saturation or hsv_value)
        if (all(g == 1.0 for g in gains) and not hsv_on) or float(mix) == 0.0:
            return (join_rgb_alpha(rgb, a, extra),)

        if all(g == 1.0 for g in gains):
            out = rgb
        else:
            w = hue_bucket_weights(hue_degrees(rgb))               # [B,H,W,6]
            gv = torch.tensor(gains, device=rgb.device, dtype=rgb.dtype)
            gain = (w * gv).sum(dim=-1, keepdim=True)              # [B,H,W,1]

            if target == "saturation":
                l = luma(rgb).unsqueeze(-1)
                out = l + (rgb - l) * gain
            else:
                out = rgb * gain
        if hsv_on:
            out = hue_sat_val(out, float(hsv_hue), float(hsv_saturation), float(hsv_value), hsv_range,
                              float(hsv_softness), bool(hsv_preserve_luminance))

        f = float(mix)
        if f < 1.0:
            out = rgb + (out - rgb) * f
        out = blend_with_mask(rgb, out, mask)
        return (join_rgb_alpha(out, a, extra),)


NODE_CLASS_MAPPINGS = {
    "NukeMax_ColorLookup": ColorLookup,
    "NukeMax_SoftClip": SoftClip,
    "NukeMax_HueCorrect": HueCorrect,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_ColorLookup": "ColorLookup (NukeMax)",
    "NukeMax_SoftClip": "SoftClip (NukeMax)",
    "NukeMax_HueCorrect": "HueCorrect (NukeMax)",
}
