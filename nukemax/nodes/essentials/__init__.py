"""Essentials — the core Nuke daily-driver nodes that were still missing, so a
comp never needs a round-trip to Nuke for the basics:

  Color:    Grade, Multiply, Gamma, Invert, Exposure
  Merge:    Merge (all operations), Dissolve, Keymix
  Transform:Transform, Mirror
  Filter:   Sharpen, Median
  Generate: Constant, CheckerBoard, ColorBars, Ramp

All ops are pure-torch on [B,H,W,C] **linear float** tensors (no extra deps),
matching the existing NukeMax node style (resilient, alpha-preserving, hashed
IS_CHANGED).

Linear-float contract (PROCESS_PLATE.md section 3), applied Aug 2026: these
operators no longer clamp their colour output to 0..1. A 12.5 specular stays
12.5 through Grade/Merge/Transform/Blur instead of being flattened to white,
which is what a linear EXR pipeline requires. Grade carries Nuke's own
`black_clamp` / `white_clamp` switches (both off by default, as in Nuke) for
the cases where you genuinely do want a hard limit. Mattes and MASK outputs
are still bounded to 0..1 — that is a matte's definition, not a display
convenience.
"""
from __future__ import annotations

from ..._interrupt_check import check as _c2c_check_interrupt
import math

import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._tensor_util import reflect_pad
from .._keyframes import _parse_keyframes, _eval_curve  # noqa: F401  L7.28: shared helpers, re-exported

_LUMA = (0.2126, 0.7152, 0.0722)


def _gamma(x, g):
    """Nuke gamma: x^(1/g) for x > 0, pass through for x <= 0. HDR-safe."""
    g = float(g)
    if g == 1.0:
        return x
    return torch.where(x > 0, x.clamp(min=0) ** (1.0 / max(1e-6, g)), x)


def _match_hw(src, ref, mode="bilinear"):
    """Resample src [B,H,W,C] to ref's H,W without touching its channel count."""
    if src.shape[1:3] == ref.shape[1:3]:
        return src
    kw = {} if mode in ("nearest", "area") else {"align_corners": False}
    return F.interpolate(src.permute(0, 3, 1, 2), size=tuple(ref.shape[1:3]),
                         mode=mode, **kw).permute(0, 2, 3, 1).contiguous()


def _mask_1c(mask, ref):
    """MASK [B,H,W] (or [B,H,W,1]) -> [B,H,W,1] matched to ref's H,W and batch."""
    m = mask.unsqueeze(-1) if mask.dim() == 3 else mask[..., :1]
    m = m.to(device=ref.device, dtype=ref.dtype)
    m = _match_hw(m, ref)
    if m.shape[0] != ref.shape[0]:
        if m.shape[0] != 1:
            raise ValueError(
                f"mask has {m.shape[0]} frames but the image has {ref.shape[0]}. "
                f"Use a single mask frame (auto-broadcast) or matching frame counts."
            )
        m = m.expand(ref.shape[0], *m.shape[1:])
    return m


def _frames_ok(n_a, n_b, what_a, what_b):
    if n_a != n_b and 1 not in (n_a, n_b):
        raise ValueError(f"{what_a} has {n_a} frames and {what_b} has {n_b}; give them the same count "
                         "(or a single frame on one side).")


def _match_b_to_a(A, B):
    """A22 L9.124: B in A's format for Dissolve / Keymix - A's size (bilinear) and A's channels (a missing alpha
    counts as 1, extra channels are dropped). Frame counts must match or one side be a single frame."""
    _frames_ok(A.shape[0], B.shape[0], "A", "B")
    B = B.to(device=A.device, dtype=A.dtype)
    B = _match_hw(B, A)
    ca, cb = A.shape[-1], B.shape[-1]
    if cb < ca:
        B = torch.cat([B, torch.ones(*B.shape[:-1], ca - cb, device=B.device, dtype=B.dtype)], dim=-1)
    elif cb > ca:
        B = B[..., :ca]
    return B


def _mask_like(mask, ref, what="the image"):
    """MASK -> [Bm,H,W,1] at ref's size, device and dtype. Bm stays 1 or the mask's own count, so a still plate
    with an animated mask (or a still mask on a clip) still broadcasts; other mismatches are explained."""
    m = mask.unsqueeze(-1) if mask.dim() == 3 else mask[..., :1]
    _frames_ok(m.shape[0], ref.shape[0], "the mask", what)
    return _match_hw(m.to(device=ref.device, dtype=ref.dtype), ref)


# ───────────────────────── helpers ─────────────────────────
def _split(image):
    """-> (rgb [B,H,W,3], alpha [B,H,W,1] or None)."""
    rgb = image[..., :3]
    alpha = image[..., 3:4] if image.shape[-1] >= 4 else None
    return rgb, alpha


def _join(rgb, alpha):
    return torch.cat([rgb, alpha], dim=-1).contiguous() if alpha is not None else rgb.contiguous()


def _luma(rgb):
    return rgb[..., 0] * _LUMA[0] + rgb[..., 1] * _LUMA[1] + rgb[..., 2] * _LUMA[2]


_HEX_DIGITS = set("0123456789abcdefABCDEF")


def _hex(s, default=(0.0, 0.0, 0.0)):
    """'#RGB', '#RRGGBB' or '#RRGGBBAA' (alpha ignored) -> 0..1 floats. Empty -> default.
    A22 L9.124: a mistyped colour used to become the default (black) without a word; it now says what is wrong."""
    raw = str(s if s is not None else "").strip()
    h = raw[1:] if raw.startswith("#") else raw
    if not h:
        return default
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) not in (6, 8) or not set(h) <= _HEX_DIGITS:
        raise ValueError(f"'{raw}' is not a hex colour. Write it as #RRGGBB, for example #FF8000 (orange) or "
                         "#000000 (black).")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


# ───────────────────────── Color ─────────────────────────
_GRADE_KNOBS = ("blackpoint", "whitepoint", "lift", "gain", "multiply", "offset", "gamma")


def _parse_rgba(text, knob):
    """'r g b a' / 'r,g,b,a' / 'r g b' / one number -> list of 1, 3 or 4 floats."""
    parts = [p for p in text.replace(",", " ").split() if p]
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"Grade: {knob}_rgba = {text!r} is not a list of numbers. Write e.g. '1.2 1.0 0.9 1' "
                         f"or '1.2,1,0.9' or one number, or leave it empty to use the {knob} slider.") from None
    if len(vals) not in (1, 3, 4) or not all(v == v and abs(v) != float("inf") for v in vals):
        raise ValueError(f"Grade: {knob}_rgba = {text!r} has {len(vals)} values. Give 1, 3 (r g b) or 4 (r g b a) "
                         "finite numbers.")
    return vals


def _grade_per_channel(image, scal, texts, mask, black_clamp, white_clamp, reverse, mix):
    """The Nuke Grade formula with a value per channel. Alpha is graded only when a knob gives 4 values and the
    image has alpha (Nuke 'channels rgba'); knobs without a 4th value then use their scalar for alpha."""
    parsed = {k: _parse_rgba(t, k) for k, t in texts.items() if t}
    has_alpha = image.shape[-1] >= 4
    nc = 4 if (has_alpha and any(len(v) == 4 for v in parsed.values())) else 3
    vec = {}
    for k in _GRADE_KNOBS:
        v = parsed.get(k)
        if v is None:
            v = [float(scal[k])] * nc
        elif len(v) == 1:
            v = v * nc
        elif len(v) == 3:
            v = v + [float(scal[k])] if nc == 4 else v
        else:
            v = v[:nc]
        vec[k] = torch.tensor(v, dtype=image.dtype, device=image.device)
    x = image[..., :nc]
    bp, wp = vec["blackpoint"], vec["whitepoint"]
    d = wp - bp
    denom = torch.where(d.abs() > 1e-6, d, torch.full_like(d, 1e-6))
    a = vec["multiply"] * (vec["gain"] - vec["lift"]) / denom
    b = vec["offset"] + vec["lift"] - a * bp
    g = vec["gamma"]
    if not reverse:
        out = a * x + b
        out = torch.where((out > 0) & (g != 1.0), out.clamp(min=0) ** (1.0 / g), out)
    else:
        xg = torch.where((x > 0) & (g != 1.0), x.clamp(min=0) ** g, x)
        out = (xg - b) / torch.where(a.abs() > 1e-12, a, torch.full_like(a, 1e-12))
    if black_clamp:
        out = out.clamp(min=0)
    if white_clamp:
        out = out.clamp(max=1)
    w = float(mix)
    if mask is not None:
        w = _mask_like(mask, x) * w
    if not (isinstance(w, float) and w == 1.0):
        out = x * (1 - w) + out * w
    return torch.cat([out, image[..., nc:]], dim=-1).contiguous() if image.shape[-1] > nc else out.contiguous()


_GRADE_CHANNELS = {"auto": None, "rgb": (0, 1, 2), "rgba": (0, 1, 2, 3), "red": (0,), "green": (1,),
                   "blue": (2,), "alpha": (3,), "rg": (0, 1), "rb": (0, 2), "gb": (1, 2)}


def _grade_selected(image, scal, texts, mask, black_clamp, white_clamp, reverse, mix, channels, unpremult_by,
                    unpremult_mask):
    """L7.11 slice 9: Grade restricted to chosen channels and/or wrapped in unpremult -> grade -> premult."""
    C = image.shape[-1]
    sel = _GRADE_CHANNELS.get(channels, "bad")
    if sel == "bad":
        raise ValueError(f"Grade: channels = {channels!r} is not one of {', '.join(_GRADE_CHANNELS)}.")
    if sel is None:  # auto: RGB, plus alpha when a knob gives 4 values (the old rule)
        four = any(len(_parse_rgba(t, k)) == 4 for k, t in texts.items() if t)
        sel = (0, 1, 2, 3) if (C >= 4 and four) else (0, 1, 2)
    if 3 in sel and C < 4:
        if sel == (3,):
            raise ValueError("Grade: channels = alpha but this image has no alpha channel. Pick rgb, or feed RGBA.")
        sel = tuple(c for c in sel if c < 3)
    x = image
    a = None
    if unpremult_by == "alpha":
        if C < 4:
            raise ValueError("Grade: unpremult_by = alpha but this image has no alpha. Connect unpremult_mask and "
                             "pick mask, or set unpremult_by = none.")
        a = image[..., 3:4]
    elif unpremult_by == "mask":
        if unpremult_mask is None:
            raise ValueError("Grade: unpremult_by = mask needs the unpremult_mask input connected.")
        a = _mask_like(unpremult_mask, image)
        if a.shape[0] != image.shape[0]:
            a = a.expand(image.shape[0], -1, -1, -1)
    if a is not None:
        safe = a.clamp(min=1e-5)
        rgb = torch.where(a > 1e-5, image[..., :3] / safe, image[..., :3])
        x = torch.cat([rgb, image[..., 3:]], -1)
    # Grade every channel with per-channel knob vectors, then keep only the selected ones.
    full = {}
    for k in _GRADE_KNOBS:
        v = _parse_rgba(texts[k], k) if texts.get(k) else [float(scal[k])]
        if len(v) == 1:
            v = v * 4
        elif len(v) == 3:
            v = v + [float(scal[k])]
        full[k] = v
    nc = min(C, 4)
    gtexts = {k: " ".join(str(f) for f in full[k][:nc]) for k in _GRADE_KNOBS}
    # _grade_per_channel grades all nc channels when every knob has nc values (nc == 4 needs 4 values).
    graded = _grade_per_channel(x[..., :nc], scal, gtexts, mask, black_clamp, white_clamp, reverse, mix)
    out = x.clone()
    for c in sel:
        out[..., c] = graded[..., c]
    if a is not None:
        # premultiply back by the same matte; zero-alpha pixels keep their input colour (as Unpremult guards)
        out = torch.cat([torch.where(a > 1e-5, out[..., :3] * a, out[..., :3]), out[..., 3:]], -1)
    return out.contiguous()


@resilient
class Grade:
    DESCRIPTION = ("Nuke Grade: blackpoint/whitepoint remap to lift/gain, multiply, offset and gamma, exactly as "
                   "Nuke computes it: A = multiply*(gain-lift)/(whitepoint-blackpoint), B = offset+lift-A*blackpoint, "
                   "out = (A*in+B)^(1/gamma) (gamma leaves values <= 0 alone). black_clamp (on) / white_clamp (off) "
                   "as in Nuke; reverse undoes the grade; mix blends with the input. Linear float: no other clamp.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Graded linear-float image with alpha preserved; connect to Merge, ToneMap, Viewer, or Write nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        f = lambda d, lo, hi, st=0.001, tt="": ("FLOAT", {"default": d, "min": lo, "max": hi, "step": st, "tooltip": tt})
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to grade (alpha passes through untouched)."}),
            "blackpoint": f(0.0, -1.0, 1.0, tt="Input level mapped to lift. Raising it darkens shadows and crushes blacks; lowering it lifts dark values."),
            "whitepoint": f(1.0, 0.0, 4.0, tt="Input level mapped to gain. Lowering it brightens highlights; raising it compresses brights."),
            "lift": f(0.0, -1.0, 1.0, tt="Output value at blackpoint. Raising it lifts shadows; lowering it deepens blacks."),
            "gain": f(1.0, 0.0, 4.0, tt="Output value at whitepoint. Raising it brightens highlights; lowering it dims them."),
            "multiply": f(1.0, 0.0, 8.0, tt="Overall linear multiplier applied to (gain - lift). Raising it increases contrast and brightness; lowering it dims the image."),
            "offset": f(0.0, -1.0, 1.0, tt="Constant added to all RGB values before gamma. Raising it brightens the entire image uniformly; lowering it darkens it."),
            "gamma": f(1.0, 0.01, 5.0, 0.01, tt="Midtone gamma exponent (1/gamma). Raising it brightens midtones; lowering it darkens them."),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Where the grade applies; another size is resized to the image."}),
            # L9.39, appended (saved widgets keep their positions): Nuke Grade's own knobs
            "black_clamp": ("BOOLEAN", {"default": True,
                            "tooltip": "Clamp negative results to 0 (Nuke's default)."}),
            "white_clamp": ("BOOLEAN", {"default": False,
                            "tooltip": "Clamp results above 1 (off: highlights stay, linear float)."}),
            "reverse": ("BOOLEAN", {"default": False,
                        "tooltip": "Apply the inverse grade - undoes this grade with the same settings."}),
            "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Blend with the input (0 = untouched)."}),
            # L7.11, appended: Nuke's per-channel colour knobs. Empty = use the scalar above (unchanged output).
            **{f"{k}_rgba": ("STRING", {"default": "", "tooltip": (
                f"Per-channel {k}: 'r g b a', 'r,g,b,a', 'r g b' or one number. Empty = use the {k} slider. "
                "A 4th value grades the alpha channel of an RGBA image (then every knob grades alpha).")})
               for k in _GRADE_KNOBS},
            # L7.11 slice 9, appended: Nuke Grade 'channels' and 'unpremult by'. Defaults = old output exactly.
            "channels": (list(_GRADE_CHANNELS), {"default": "auto", "tooltip":
                "Which channels the grade touches. auto = RGB (plus alpha when a *_rgba knob gives 4 values), as "
                "before. rgb / rgba / red / green / blue / alpha / rg / rb / gb restrict it; other channels pass "
                "through."}),
            "unpremult_by": (["none", "alpha", "mask"], {"default": "none", "tooltip":
                "Nuke 'unpremult by': divide RGB by this matte before the grade and multiply back after, so a "
                "premultiplied image grades without dark edges. alpha = the image's own alpha; mask = the "
                "unpremult_mask input. Zero-alpha pixels are left alone."}),
            "unpremult_mask": ("MASK", {"tooltip": "Matte used when unpremult_by = mask (resized to the image)."}),
        }}

    def execute(self, image, blackpoint, whitepoint, lift, gain, multiply, offset, gamma, mask=None,
                black_clamp=True, white_clamp=False, reverse=False, mix=1.0, channels="auto",
                unpremult_by="none", unpremult_mask=None, **rgba):
        require_image_bhwc(image)
        scal = dict(blackpoint=blackpoint, whitepoint=whitepoint, lift=lift, gain=gain, multiply=multiply,
                    offset=offset, gamma=gamma)
        texts = {k: str(rgba.get(f"{k}_rgba") or "").strip() for k in _GRADE_KNOBS}
        if channels != "auto" or unpremult_by != "none":
            return (_grade_selected(image, scal, texts, mask, black_clamp, white_clamp, reverse, mix, channels,
                                    unpremult_by, unpremult_mask),)
        if any(texts.values()):
            return (_grade_per_channel(image, scal, texts, mask, black_clamp, white_clamp, reverse, mix),)
        rgb, alpha = _split(image)
        bp, wp = float(blackpoint), float(whitepoint)
        denom = (wp - bp) if abs(wp - bp) > 1e-6 else 1e-6
        # Nuke's Grade (L9.39: lift used to be multiplied by `multiply` too, and the result clamped to 0..1)
        a = float(multiply) * (float(gain) - float(lift)) / denom
        b = float(offset) + float(lift) - a * bp
        g = float(gamma)
        if not reverse:
            out = a * rgb + b
            if g != 1.0:
                out = torch.where(out > 0, out.clamp(min=0) ** (1.0 / g), out)
        else:
            x = torch.where(rgb > 0, rgb.clamp(min=0) ** g, rgb) if g != 1.0 else rgb
            out = (x - b) / (a if abs(a) > 1e-12 else 1e-12)
        if black_clamp:
            out = out.clamp(min=0)
        if white_clamp:
            out = out.clamp(max=1)
        w = float(mix)
        if mask is not None:
            w = _mask_like(mask, rgb) * w
        if not (isinstance(w, float) and w == 1.0):
            out = rgb * (1 - w) + out * w
        return (_join(out, alpha),)


@resilient
class Multiply:
    DESCRIPTION = "Multiply RGB by a constant (per-channel optional). Linear gain."
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Gain-scaled linear image with alpha preserved; connect to Merge, Grade, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        f = lambda tt: ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.01, "tooltip": tt})
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch whose RGB channels will be multiplied (alpha is preserved)."}),
                             "value": f("Master multiplier applied across all RGB channels. Raising it brightens the image linearly; 0 makes it black."),
                             "red": f("Red channel multiplier combined with value. Raising it boosts red; lowering it reduces red."),
                             "green": f("Green channel multiplier combined with value. Raising it boosts green; lowering it reduces green."),
                             "blue": f("Blue channel multiplier combined with value. Raising it boosts blue; lowering it reduces blue.")}}

    def execute(self, image, value, red, green, blue):
        require_image_bhwc(image)
        rgb, alpha = _split(image)
        g = torch.tensor([red * value, green * value, blue * value], device=rgb.device, dtype=rgb.dtype)
        return (_join(rgb * g, alpha),)


@resilient
class Gamma:
    DESCRIPTION = "Apply gamma correction (out = in ^ (1/gamma)); >1 brightens mids."
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Gamma-adjusted image with alpha preserved; connect to Grade, Merge, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch whose positive RGB values will be gamma-corrected (alpha is preserved)."}),
                             "gamma": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 5.0, "step": 0.01, "tooltip": "Gamma value applied as x^(1/gamma). Raising it brightens midtones; lowering it darkens them."})}}

    def execute(self, image, gamma):
        require_image_bhwc(image)
        rgb, alpha = _split(image)
        # values <= 0 pass through, as Nuke's Gamma does (they used to become 1e-6, then everything was clamped)
        out = torch.where(rgb > 0, rgb.clamp(min=0) ** (1.0 / float(gamma)), rgb) if gamma != 1.0 else rgb
        return (_join(out, alpha),)


@resilient
class Invert:
    DESCRIPTION = "Invert RGB (1 - value). Alpha is preserved."
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Image with inverted RGB channels (1 - RGB) and alpha preserved; connect to Merge, Shuffle, or output nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch whose RGB channels will be inverted (1 - RGB; alpha is preserved)."})}}

    def execute(self, image):
        require_image_bhwc(image)
        rgb, alpha = _split(image)
        return (_join(1.0 - rgb, alpha),)


@resilient
class Exposure:
    DESCRIPTION = "Adjust exposure in stops (out = in * 2^stops)."
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Exposure-adjusted linear image with alpha preserved; connect to Merge, ToneMap, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch whose RGB brightness will be adjusted (alpha is preserved)."}),
                             "stops": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.1, "tooltip": "Exposure shift in the chosen unit (f-stops, printer lights, or film density). Raising it brightens in stops/lights or darkens in film density."})},
                "optional": {
                    "exposure_mode": (("stops", "printer_lights", "film_density"), {
                        "default": "stops",
                        "tooltip": "Unit for the stops knob: f-stops, printer lights, or film density."}),
                    "multiply": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Additional linear multiplier applied after exposure scaling. Raising it boosts brightness; 0 outputs offset only."}),
                    "offset": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Constant added to RGB after exposure and multiply. Raising it lifts darks uniformly; lowering it darkens."}),
                    "preserve_highlights": ("BOOLEAN", {"default": True,
                        "tooltip": "On (default since L9.39): linear float, values above 1 stay. Off: clamp to "
                                   "0-1 (older workflows keep the value they were saved with)."}),
                }}

    def execute(self, image, stops, exposure_mode="stops", multiply=1.0, offset=0.0,
                preserve_highlights=True):
        require_image_bhwc(image)
        rgb, alpha = _split(image)
        s = float(stops)
        if exposure_mode == "printer_lights":
            exp_mult = 10.0 ** (s / 25.0)
        elif exposure_mode == "film_density":
            exp_mult = 10.0 ** (-s)
        else:
            exp_mult = 2.0 ** s
        out = rgb * exp_mult * float(multiply) + float(offset)
        if not preserve_highlights:
            out = out.clamp(0, 1)
        return (_join(out, alpha),)


# ───────────────────────── Merge ─────────────────────────
# saved workflows store the operation name: new ones are appended
_MERGE_OPS = ("over", "under", "atop", "in", "out", "mask", "stencil",
              "plus", "minus", "multiply", "screen", "overlay", "difference",
              "max", "min", "average",
              "soft_light", "hard_light", "color_dodge", "color_burn",
              "darken", "lighten", "exclusion", "divide", "hypot", "xor", "matte", "copy",
              "from", "conjoint_over", "disjoint_over", "geometric")


_MERGE_IN_SETS = ("rgba", "rgb", "alpha", "none")
_MERGE_OUT_SETS = ("rgba", "rgb", "alpha")
_MERGE_BBOX = ("full", "union", "intersection", "A", "B")


def _merge_channel_set(rgb, a, sel, name):
    """Apply a Merge input channel-set selector (L7.11 slice 10). 'rgba' returns the inputs unchanged."""
    if sel == "rgba":
        return rgb, a
    if sel == "rgb":
        return rgb, None
    if sel == "alpha":
        return torch.zeros_like(rgb), (a if a is not None else torch.ones_like(rgb[..., :1]))
    if sel == "none":
        return torch.zeros_like(rgb), torch.zeros_like(rgb[..., :1])
    raise ValueError(f"{name}_channels {sel!r}: pick one of {', '.join(_MERGE_IN_SETS)}.")


def _content_box(img):
    """(N,H,W,1) 0/1 mask of each frame's bounding box of non-zero pixels (alpha if present, else any channel)."""
    src = img[..., 3] if img.shape[-1] >= 4 else img.abs().amax(-1)
    nz = src != 0
    N, H, W = nz.shape
    out = torch.zeros(N, H, W, 1, dtype=img.dtype, device=img.device)
    rows, cols = nz.any(2), nz.any(1)
    for i in range(N):
        r = torch.nonzero(rows[i]).flatten(); c = torch.nonzero(cols[i]).flatten()
        if r.numel():
            out[i, int(r[0]):int(r[-1]) + 1, int(c[0]):int(c[-1]) + 1] = 1
    return out


def _merge_bbox_mask(A, B, mode):
    if mode == "full":
        return None
    if mode not in _MERGE_BBOX:
        raise ValueError(f"bbox {mode!r}: pick one of {', '.join(_MERGE_BBOX)}.")
    ka, kb = _content_box(A), _content_box(B)
    if ka.shape[0] != kb.shape[0]:
        n = max(ka.shape[0], kb.shape[0]); ka, kb = ka.expand(n, -1, -1, -1), kb.expand(n, -1, -1, -1)
    if mode == "A":
        return ka
    if mode == "B":
        return kb
    if mode == "intersection":
        return ka * kb
    ys, xs = torch.maximum(ka, kb).squeeze(-1).any(2), torch.maximum(ka, kb).squeeze(-1).any(1)
    out = torch.zeros_like(ka)                               # union = box enclosing both boxes, as in Nuke
    for i in range(out.shape[0]):
        r = torch.nonzero(ys[i]).flatten(); c = torch.nonzero(xs[i]).flatten()
        if r.numel():
            out[i, int(r[0]):int(r[-1]) + 1, int(c[0]):int(c[-1]) + 1] = 1
    return out


def _merge_op(op, A, B, a, b):
    """Nuke's Merge formula for one set of channels. A, B premultiplied values; a, b their alphas (broadcast). The
    same formula runs on the alpha channel itself (A = a, B = b), as Nuke's Merge does with output = rgba."""
    if op == "over":       return A + B * (1 - a)
    if op == "under":      return A * (1 - b) + B
    if op == "atop":       return A * b + B * (1 - a)
    if op == "in":         return A * b
    if op == "out":        return A * (1 - b)
    if op == "mask":       return B * a
    if op == "stencil":    return B * (1 - a)
    if op == "plus":       return A + B
    if op == "minus":      return A - B                       # Nuke: A - B ("from" is B - A)
    if op == "from":       return B - A
    if op == "multiply":   return torch.where((A < 0) & (B < 0), A, A * B)
    if op == "screen":     # Foundry: A+B-AB if 0<A<1 and 0<B<1, otherwise max(A,B)
        return torch.where((A > 0) & (A < 1) & (B > 0) & (B < 1), A + B - A * B, torch.maximum(A, B))
    if op == "overlay":    return torch.where(B < 0.5, 2 * A * B, 1 - 2 * (1 - A) * (1 - B))
    if op == "hard_light": return torch.where(A < 0.5, 2 * A * B, 1 - 2 * (1 - A) * (1 - B))
    if op == "soft_light":
        return torch.where(B < 0.5, 2 * A * B + B ** 2 * (1 - 2 * A),
                           2 * B * (1 - A) + torch.sqrt(B.clamp(min=0)) * (2 * A - 1))
    if op == "difference": return (A - B).abs()
    if op in ("max", "lighten"): return torch.maximum(A, B)
    if op in ("min", "darken"):  return torch.minimum(A, B)
    if op == "average":    return (A + B) * 0.5
    if op == "color_dodge":
        return torch.where(A >= 1.0, torch.maximum(A, B), B / (1 - A).clamp(min=1e-7))
    if op == "color_burn":
        return torch.where(A <= 0.0, torch.minimum(A, B), 1 - (1 - B) / A.clamp(min=1e-7))
    if op == "exclusion":  return A + B - 2 * A * B
    if op == "divide":                                       # Nuke: A / B, 0 where both are negative
        q = A / torch.where(B.abs() < 1e-12, torch.full_like(B, 1e-12), B)
        return torch.where((A < 0) & (B < 0), torch.zeros_like(A), q)
    if op == "hypot":      return torch.sqrt(A * A + B * B)
    if op == "xor":        return A * (1 - b) + B * (1 - a)
    if op == "matte":      return A * a + B * (1 - a)       # A unpremultiplied over B
    if op == "copy":       return A
    if op == "geometric":
        den = A + B
        return torch.where(den.abs() < 1e-12, torch.zeros_like(A), 2 * A * B / torch.where(
            den.abs() < 1e-12, torch.ones_like(den), den))
    if op == "conjoint_over":                                # A + B(1-a)/b where a < b, else A
        return torch.where(a >= b, A, A + B * (1 - a / b.clamp(min=1e-12)))
    if op == "disjoint_over":                                # A + B(1-a)/b where a + b > 1, else A + B
        return torch.where(a + b <= 1, A + B, A + B * (1 - a) / b.clamp(min=1e-12))
    raise ValueError(f"Unknown merge operation {op!r}; pick one of {', '.join(_MERGE_OPS)}.")


@resilient
class Merge:
    DESCRIPTION = ("Nuke Merge: A merged with B by the chosen operation (over, under, atop, in, out, mask, stencil, "
                   "plus, minus, from, multiply, screen, overlay, difference, max, min, average, divide, conjoint / "
                   "disjoint over, ...). As in Nuke the operation runs on alpha too, the output takes B's format "
                   "(A is resized to it), and nothing is clamped. 'mix' (times the optional mask) dissolves the "
                   "result back toward B.")
    CATEGORY = "NukeMax/Merge"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "also_merged")
    OUTPUT_TOOLTIPS = ("Composited linear image in B's resolution combining A and B; connect to downstream Merge, Color, Viewer, or Write nodes.",
                       "Also-merge result: also_merge_A merged with also_merge_B by the same operation, mix, mask, "
                       "bbox and the MAIN A / B alphas (Nuke 'also merge'). Black when neither is connected.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "A": ("IMAGE", {"tooltip": "Foreground image batch (resized to match B's dimensions)."}),
            "B": ("IMAGE", {"tooltip": "Background image batch whose resolution defines the output format."}),
            "operation": (_MERGE_OPS, {"default": "over", "tooltip": "Nuke Porter-Duff or blend operator applied across RGB and alpha (e.g. over, plus, multiply, screen, difference)."}),
            "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Blend the merge result back toward B (1 = full merge)."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Optional matte: the mix is applied only where it is white."}),
            # L9.39 - appended
            "invert_mask": ("BOOLEAN", {"default": False, "tooltip": "Use the inverse of the mask."}),
            # L9.400 batch E, appended (nothing connected = output unchanged): ER-VFX Combine N-layer stack (MIT).
            **{f"stack_{i}": ("IMAGE", {"tooltip": f"Layer {i} stacked over the merge result (after mix), with "
                                                    "its mode / opacity from stack_params. RGBA layers use their "
                                                    "own alpha. Display-referred: the stacked RGB is clamped 0..1."})
               for i in range(1, 5)},
            "stack_params": ("STRING", {"default": "{}",
                             "tooltip": 'Per-layer blend as JSON {"layers":[{"mode":"screen","opacity":0.8},...]}. '
                                        "Modes: normal, add, screen, multiply, overlay, soft light, difference, "
                                        "lighten, darken. Missing entries = add at opacity 1 (ER Combine)."}),
            # L7.11 slice 10, appended (defaults = output unchanged)
            "A_channels": (_MERGE_IN_SETS, {"default": "rgba",
                           "tooltip": "Channels taken from A. rgb = A treated as opaque (its alpha ignored); "
                                      "alpha = A's alpha only (RGB black); none = A is empty."}),
            "B_channels": (_MERGE_IN_SETS, {"default": "rgba",
                           "tooltip": "Channels taken from B for the operation (same meanings as A_channels). "
                                      "Channels not written by output_channels still pass through from B."}),
            "output_channels": (_MERGE_OUT_SETS, {"default": "rgba",
                                "tooltip": "Channels the merge writes. rgb = merged RGB with B's alpha; alpha = "
                                           "merged alpha with B's RGB."}),
            "also_merge_A": ("IMAGE", {"tooltip": "Extra layer of A (e.g. a utility pass) merged with "
                                                   "also_merge_B into the also_merged output."}),
            "also_merge_B": ("IMAGE", {"tooltip": "Extra layer of B for the also-merge (black if unconnected)."}),
            "bbox": (_MERGE_BBOX, {"default": "full",
                     "tooltip": "Output bounding box: full = whole frame (as before); union / intersection / A / B "
                                "= content box of A, B (non-zero pixels); outside it the output is black, as in "
                                "Nuke's Merge bbox."}),
        }}

    def execute(self, A, B, operation, mix, mask=None, invert_mask=False, stack_1=None, stack_2=None,
                stack_3=None, stack_4=None, stack_params="{}", A_channels="rgba", B_channels="rgba",
                output_channels="rgba", also_merge_A=None, also_merge_B=None, bbox="full"):
        require_image_bhwc(A); require_image_bhwc(B)
        if A.shape[0] != B.shape[0] and 1 not in (A.shape[0], B.shape[0]):
            raise ValueError(f"A has {A.shape[0]} frames and B has {B.shape[0]}; give them the same count "
                             "(or a single frame on one side).")
        A = _match_hw(A, B).to(B.dtype)                       # B's format, as in Nuke
        a_rgb, a_a = _split(A)
        b_rgb, b_a = _split(B)
        a_rgb, a_a = _merge_channel_set(a_rgb, a_a, A_channels, "A")
        b_rgb_sel, b_a_sel = _merge_channel_set(b_rgb, b_a, B_channels, "B")
        aa = a_a if a_a is not None else torch.ones_like(a_rgb[..., :1])
        ba = b_a_sel if b_a_sel is not None else torch.ones_like(b_rgb[..., :1])
        out = _merge_op(operation, a_rgb, b_rgb_sel, aa, ba)
        has_alpha = a_a is not None or b_a_sel is not None
        out_a = _merge_op(operation, aa, ba, aa, ba) if has_alpha else None
        m = torch.full_like(b_rgb[..., :1], float(mix))
        if mask is not None:
            mm = _mask_1c(mask, b_rgb)
            m = m * ((1.0 - mm) if invert_mask else mm)
        if mask is not None or float(mix) < 1.0:
            out = b_rgb_sel * (1 - m) + out * m
            if out_a is not None:
                out_a = ba * (1 - m) + out_a * m
        layers = [stack_1, stack_2, stack_3, stack_4]
        if any(t is not None for t in layers):
            from ..comp import _er_ports as er
            out = er.stack_layers(out, layers, er.parse_layers(stack_params)).to(out.dtype)
        if output_channels not in _MERGE_OUT_SETS:
            raise ValueError(f"output_channels {output_channels!r}: pick one of {', '.join(_MERGE_OUT_SETS)}.")
        if output_channels == "rgb":                          # merged RGB, B's own alpha passes through
            out_a = b_a
        elif output_channels == "alpha":                      # merged alpha, B's own RGB passes through
            out = b_rgb
            if out_a is None:
                out_a = torch.ones_like(b_rgb[..., :1])
        keep = _merge_bbox_mask(A, B, bbox)
        also = None
        if also_merge_A is not None or also_merge_B is not None:
            ref = also_merge_B if also_merge_B is not None else B
            require_image_bhwc(ref)
            xa = _match_hw(also_merge_A, ref).to(B.dtype) if also_merge_A is not None else torch.zeros_like(ref)
            xb = _match_hw(also_merge_B, ref).to(B.dtype) if also_merge_B is not None else torch.zeros_like(ref)
            if xa.shape[-1] != xb.shape[-1]:
                c = min(xa.shape[-1], xb.shape[-1]); xa, xb = xa[..., :c], xb[..., :c]
            if xb.shape[1:3] != b_rgb.shape[1:3]:
                xa = _match_hw(xa, B).to(B.dtype); xb = _match_hw(xb, B).to(B.dtype)
            # Nuke "also merge": the extra layer uses the same operation and the main A / B alphas
            also = _merge_op(operation, xa, xb, aa, ba)
            if mask is not None or float(mix) < 1.0:
                also = xb * (1 - m) + also * m
            if keep is not None:
                also = also * keep
            also = also.contiguous()
        if keep is not None:
            out = out * keep
            if out_a is not None:
                out_a = out_a * keep
        if also is None:
            also = torch.zeros_like(B[..., :3])
        return (_join(out, out_a), also)


@resilient
class Dissolve:
    DESCRIPTION = "Cross-dissolve between A and B by 'which' (0 = A, 1 = B)."
    CATEGORY = "NukeMax/Merge"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Linearly blended image between A and B in A's format; connect to Merge, Color, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"A": ("IMAGE", {"tooltip": "First image batch (selected when which is 0.0)."}), "B": ("IMAGE", {"tooltip": "Second image batch (resized and channel-matched to A; selected when which is 1.0)."}),
                             "which": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Cross-dissolve weight between A and B. Raising it shifts from A (0) toward B (1)."})}}

    def execute(self, A, B, which):
        require_image_bhwc(A); require_image_bhwc(B)
        B = _match_b_to_a(A, B)
        w = float(which)
        return ((A * (1 - w) + B * w).contiguous(),)


@resilient
class Keymix:
    DESCRIPTION = "Keymix: A where mask=1, B where mask=0 (A*mask + B*(1-mask))."
    CATEGORY = "NukeMax/Merge"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Image mixing A and B through the matte in A's format; connect to Merge, Color, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"A": ("IMAGE", {"tooltip": "Foreground image batch placed where mask is 1."}), "B": ("IMAGE", {"tooltip": "Background image batch placed where mask is 0."}), "mask": ("MASK", {"tooltip": "Blend matte selecting A (1) over B (0)."})}}

    def execute(self, A, B, mask):
        require_image_bhwc(A); require_image_bhwc(B)
        B = _match_b_to_a(A, B)
        m = _mask_like(mask, A if A.shape[0] >= B.shape[0] else B, "the images")
        return ((A * m + B * (1 - m)).contiguous(),)


# ───────────────────────── Transform ─────────────────────────
@resilient
class Transform:
    DESCRIPTION = ("2D Transform: translate (px), rotate (deg), scale, around a center, "
                   "with a chosen filter. Uses an affine grid sample.")
    CATEGORY = "NukeMax/Transform"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("2D affine-transformed image preserving all channels; connect to Merge, Crop, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to transform."}),
            "translate_x": ("FLOAT", {"default": 0.0, "min": -8192, "max": 8192, "step": 1, "tooltip": "Horizontal shift in pixels. Raising it moves the image right; lowering it moves it left."}),
            "translate_y": ("FLOAT", {"default": 0.0, "min": -8192, "max": 8192, "step": 1, "tooltip": "Vertical shift in pixels. Raising it moves the image down; lowering it moves it up."}),
            "rotate": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 0.1, "tooltip": "Rotation angle in degrees around the transform center. Raising it rotates further clockwise/positive."}),
            "scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01, "tooltip": "Uniform scale multiplier. Raising it enlarges the image; lowering it shrinks it."}),
            # NOTE: lanczos / keys / mitchell were briefly offered here and every
            # one of them silently ran bicubic. F.grid_sample supports only
            # nearest / bilinear / bicubic, and an arbitrary affine warp cannot
            # use a separable kernel without a bespoke resampler. Offering a
            # filter that quietly does something else is worse than not offering
            # it - a compositor picking "lanczos" would be measuring a lie.
            "filter": (("bilinear", "nearest", "bicubic"),
                       {"default": "bilinear", "tooltip": "Resampling interpolation filter used during the affine warp."}),
            "wrap": (("black", "edge", "reflection"), {"default": "black", "tooltip": "How pixels outside the source frame are filled: black (zeros), edge (border clamp), or reflection."}),
        }, "optional": {
            "center_x": ("FLOAT", {"default": -1.0, "min": -8192, "max": 8192, "step": 1,
                         "tooltip": "Horizontal pivot in pixels for rotation, scale and skew; -1 (any negative) = "
                                    "image centre (legacy default). Keyed: a curve that crosses 0 JUMPS from the "
                                    "image centre to the left edge, because negatives mean 'centre' - key the real "
                                    "pixel position on every key instead of -1."}),
            "center_y": ("FLOAT", {"default": -1.0, "min": -8192, "max": 8192, "step": 1, "tooltip": "Vertical pivot coordinate in pixels for rotation, scale, and skew (-1, any negative, uses image center). Raising it moves the pivot down. Keyed: a curve that crosses 0 JUMPS from the image centre to the top edge, because negatives mean 'centre' - key the real pixel position on every key instead of -1."}),
            "skew_x": ("FLOAT", {"default": 0.0, "min": -89.0, "max": 89.0, "step": 0.1, "tooltip": "Horizontal skew angle in degrees. Raising or lowering it shears horizontally."}),
            "skew_y": ("FLOAT", {"default": 0.0, "min": -89.0, "max": 89.0, "step": 0.1, "tooltip": "Vertical skew angle in degrees. Raising or lowering it shears vertically."}),
            "scale_x": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01, "tooltip": "Additional horizontal scale multiplier combined with scale. Raising it stretches horizontally; lowering it squashes."}),
            "scale_y": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01, "tooltip": "Additional vertical scale multiplier combined with scale. Raising it stretches vertically; lowering it squashes."}),
            # L9.39, appended
            "invert": ("BOOLEAN", {"default": False,
                       "tooltip": "Apply the inverse transform (undoes this one with the same settings)."}),
            # L7.11 slice 5, appended
            "resample": (_RESAMPLE_CHOICES, {"default": "use filter",
                         "tooltip": "Nuke's extra filters as a real resampler: keys (sharp Catmull-Rom), simon, rifman "
                                    "(sharper), mitchell (balanced), parzen (soft B-spline), lanczos4 / lanczos6 "
                                    "(sharpest, can ring). Shrinking widens the kernel so it also filters. "
                                    "'use filter' keeps the filter setting."}),
            "motion_blur": ("INT", {"default": 0, "min": 0, "max": 64,
                            "tooltip": "Motion blur samples (0 = off). Without keyframes: blurs along the move from "
                                       "the untransformed picture to this transform, as if it happened in one frame. "
                                       "With keyframes: blurs along the animated curves around each frame (see "
                                       "shutter / shutter_offset)."}),
            "shutter": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.01,
                        "tooltip": "Shutter length. Without keyframes: the fraction of the untransformed -> set "
                                   "move it covers. With keyframes: its length in FRAMES (0.5 = half a frame, "
                                   "1 = a whole frame of animation). Raising it lengthens the blur."}),
            "shutter_offset": (("end", "centred", "start"), {"default": "end",
                               "tooltip": "Where the shutter sits. Without keyframes, against the set transform: "
                                          "ending on it, centred on it, or starting on it (overshoots past it). With "
                                          "keyframes, against each frame's time t: end = [t - shutter, t] (toward the "
                                          "previous frame), centred = around t, start = [t, t + shutter] (toward the "
                                          "next frame)."}),
            # L7.11 slice 16, appended: animated values (Nuke per-knob keyframes) over the batch
            "keyframes": ("STRING", {"default": "", "multiline": True,
                          "tooltip": 'Animated values per batch frame (empty = static, unchanged). JSON per knob: '
                                     '{"translate_x": {"0": 0, "24": 200}, "rotate": {"0": 0, "24": 90}}. '
                                     'Knobs: translate_x/y, rotate, scale, center_x/y, skew_x/y, scale_x/y. '
                                     'Frames are batch indices; values between keys are interpolated, held '
                                     'outside. Optional "interpolation": "linear" | "smooth" | "constant". '
                                     'Knobs without keys use the widget value. Keyed values must be finite and '
                                     'inside the widget range (an error names knob + frame). With keys, '
                                     'motion_blur samples the curves over the shutter interval in frames '
                                     '(default shutter 0.5 + end = the last half frame before each frame).'}),
        }}

    def execute(self, image, translate_x, translate_y, rotate, scale, filter, wrap,
                center_x=-1.0, center_y=-1.0, skew_x=0.0, skew_y=0.0,
                scale_x=1.0, scale_y=1.0, invert=False,
                resample="use filter", motion_blur=0, shutter=0.5, shutter_offset="end", keyframes=""):
        require_image_bhwc(image)
        B, H, W, C = image.shape
        x = image.permute(0, 3, 1, 2)
        pad = {"black": "zeros", "edge": "border", "reflection": "reflection"}[wrap]
        mode = filter if filter in ("nearest", "bilinear", "bicubic") else "bilinear"
        kern = _RESAMPLE_KERNELS.get(str(resample))
        params = (float(translate_x), float(translate_y), float(rotate), float(scale), float(center_x),
                  float(center_y), float(skew_x), float(skew_y), float(scale_x), float(scale_y))
        n = int(motion_blur)
        curves, interp = _parse_transform_keyframes(keyframes)
        if curves:
            return (_transform_animated(x, params, curves, interp, mode, pad, kern, invert, n, shutter,
                                        shutter_offset).permute(0, 2, 3, 1).contiguous(),)
        if n <= 0:
            px_map = _transform_px_map(W, H, *params, invert=invert)
            out = _transform_sample(x, px_map, mode, pad, kern)
            return (out.permute(0, 2, 3, 1).contiguous(),)
        # L7.11 slice 5: motion blur. There are no animated values, so the move is the transform itself: as if
        # the picture travelled from untransformed (u=0) to the set transform (u=1) during one frame. The shutter
        # covers that fraction of the move, ending at (end), centred on (centred) or starting at (start) the set
        # transform; parameters are interpolated (scales geometrically) and the samples averaged.
        sh = max(0.0, float(shutter))
        lo = {"end": 1.0 - sh, "centred": 1.0 - sh * 0.5, "start": 1.0}.get(str(shutter_offset), 1.0 - sh)
        us = [lo + sh * (i + 0.5) / n for i in range(n)] if sh > 0 else [lo + sh]
        tx, ty, rot, sc, cx, cy, kx, ky, sx_, sy_ = params
        acc = None
        for u in us:
            _c2c_check_interrupt()
            p = (tx * u, ty * u, rot * u, max(1e-6, sc) ** u, cx, cy, kx * u, ky * u,
                 max(1e-6, sx_) ** u, max(1e-6, sy_) ** u)
            o = _transform_sample(x, _transform_px_map(W, H, *p, invert=invert), mode, pad, kern)
            acc = o if acc is None else acc + o
        return ((acc / len(us)).permute(0, 2, 3, 1).contiguous(),)


# ── L7.11 slice 16: Transform keyframes (clean-room; Nuke-style per-knob animation curves) ──
_TRANSFORM_KNOBS = ("translate_x", "translate_y", "rotate", "scale", "center_x", "center_y",
                    "skew_x", "skew_y", "scale_x", "scale_y")


def _parse_transform_keyframes(text):
    """Parse the keyframes JSON -> ({knob_index: [(frame, value), ...] sorted}, interpolation). Empty -> ({}, ..).
    Unknown knobs / bad values raise a ValueError naming them (no silent ignore). L7.28: keyed values must be finite
    and inside the knob's widget range (min..max of INPUT_TYPES, e.g. scale >= 0.01, skew within +-89)."""
    return _parse_keyframes(text, _TRANSFORM_KNOBS, "Transform", '{"translate_x": {"0": 0, "24": 200}}',
                            ranges=_transform_knob_ranges())


def _transform_knob_ranges():
    """knob -> (min, max) read from Transform's own widgets, so keyed values obey exactly the widget limits."""
    it = Transform.INPUT_TYPES()
    spec = {**it["required"], **it["optional"]}
    return {k: (float(spec[k][1]["min"]), float(spec[k][1]["max"])) for k in _TRANSFORM_KNOBS}


def _transform_animated(x, params, curves, interp, mode, pad, kern, invert, n, shutter, shutter_offset):
    """Per-frame transform from keyframe curves. Motion blur samples the curves over the shutter interval ending
    at (end) / centred on (centred) / starting at (start) the frame, in frame units (shutter 0.5 = half a frame)."""
    B, C, H, W = x.shape

    def at(t):
        return tuple(_eval_curve(curves[i], t, interp) if i in curves else params[i] for i in range(len(params)))

    sh = max(0.0, float(shutter))
    lo = {"end": -sh, "centred": -sh * 0.5, "start": 0.0}.get(str(shutter_offset), -sh)
    outs = []
    for b in range(B):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        xb = x[b:b + 1]
        if n <= 0 or sh <= 0:
            outs.append(_transform_sample(xb, _transform_px_map(W, H, *at(float(b)), invert=invert), mode, pad, kern))
            continue
        acc = None
        for i in range(n):
            t = b + lo + sh * (i + 0.5) / n
            o = _transform_sample(xb, _transform_px_map(W, H, *at(t), invert=invert), mode, pad, kern)
            acc = o if acc is None else acc + o
        outs.append(acc / n)
    return torch.cat(outs, 0)


def _transform_px_map(W, H, translate_x, translate_y, rotate, scale, center_x, center_y, skew_x, skew_y,
                      scale_x, scale_y, invert=False):
    """Transform's output-pixel -> input-pixel map (3x3, float64, pixel-centre coordinates)."""
    ang = torch.tensor(float(rotate) * 3.14159265 / 180.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    legacy = (center_x < 0 and center_y < 0 and skew_x == 0.0 and skew_y == 0.0
              and scale_x == 1.0 and scale_y == 1.0)
    # The output->input map is built in PIXEL space: in = A_inv (out - c) + c - T, then expressed in
    # grid_sample's normalised coordinates. L9.39: it used to be built in normalised space, where x and y have
    # different scales on a non-square frame, so a rotation sheared the picture. For square frames this is
    # exactly the previous matrix, so existing results do not change.
    if legacy:
        s = 1.0 / max(1e-6, float(scale))
        a_inv = [[s * float(cos), s * float(sin)], [-s * float(sin), s * float(cos)]]
        c = ((W - 1) * 0.5, (H - 1) * 0.5)
    else:
        sx = 1.0 / max(1e-6, float(scale) * float(scale_x))
        sy = 1.0 / max(1e-6, float(scale) * float(scale_y))
        skx = float(skew_x) * 3.14159265 / 180.0
        sky = float(skew_y) * 3.14159265 / 180.0
        tan_x, tan_y = float(torch.tan(torch.tensor(skx))), float(torch.tan(torch.tensor(sky)))
        cf, sf = float(cos), float(sin)
        # A22 L9.124: the second row read `sy * sf + ...`; it must be -sin like the legacy path (S^-1 R(-theta)),
        # or a rotation squashed the picture (singular at 45 degrees) whenever a centre / skew / axis scale was set.
        a_inv = [[sx * cf + tan_y * sx * sf, sx * sf], [-sy * sf + tan_x * sy * cf, sy * cf]]
        # a centre given in pixel-edge coordinates is pixel-centre cx - 0.5 (what the old formula meant)
        c = (float(center_x) - 0.5 if center_x >= 0 else (W - 1) * 0.5,
             float(center_y) - 0.5 if center_y >= 0 else (H - 1) * 0.5)
    m = torch.tensor([[a_inv[0][0], a_inv[0][1], 0.0], [a_inv[1][0], a_inv[1][1], 0.0], [0.0, 0.0, 1.0]],
                     dtype=torch.float64)
    to_c = torch.tensor([[1.0, 0, -c[0]], [0, 1.0, -c[1]], [0, 0, 1.0]], dtype=torch.float64)
    back = torch.tensor([[1.0, 0, c[0] - float(translate_x)], [0, 1.0, c[1] - float(translate_y)],
                         [0, 0, 1.0]], dtype=torch.float64)
    px_map = back @ m @ to_c                                       # out_px -> in_px
    if invert:
        px_map = torch.linalg.inv(px_map)
    return px_map


def _transform_sample(x, px_map, mode, pad, kern=None):
    """Sample BCHW ``x`` through the out->in pixel map: grid_sample (the original path) or, with ``kern``, the
    separable-kernel resampler below."""
    B, C, H, W = x.shape
    if kern is not None:
        return _kernel_warp(x, px_map, kern, pad)
    d = torch.tensor([[W * 0.5, 0, (W - 1) * 0.5], [0, H * 0.5, (H - 1) * 0.5], [0, 0, 1.0]],
                     dtype=torch.float64)                          # normalised -> pixel (align_corners=False)
    theta = (torch.linalg.inv(d) @ px_map @ d)[:2].to(x.dtype).unsqueeze(0).repeat(B, 1, 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid.to(x.dtype), mode=mode, padding_mode=pad, align_corners=False)


# ── L7.11 slice 5: Nuke's filter set, as a real resampler (clean-room; formulas are the published ones) ──
def _bc_cubic(B, C):
    """Mitchell-Netravali BC-cubic (Mitchell & Netravali 1988). Keys B=0,C=.5; Simon C=.75; Rifman C=1;
    Mitchell B=C=1/3; Parzen (cubic B-spline) B=1,C=0."""
    def k(t):
        t = t.abs()
        t2, t3 = t * t, t * t * t
        a = ((12 - 9 * B - 6 * C) * t3 + (-18 + 12 * B + 6 * C) * t2 + (6 - 2 * B)) / 6.0
        b = ((-B - 6 * C) * t3 + (6 * B + 30 * C) * t2 + (-12 * B - 48 * C) * t + (8 * B + 24 * C)) / 6.0
        return torch.where(t < 1, a, torch.where(t < 2, b, torch.zeros_like(t)))
    return k, 2


def _lanczos(a):
    def k(t):
        t = t.abs()
        v = torch.sinc(t) * torch.sinc(t / a)
        return torch.where(t < a, v, torch.zeros_like(t))
    return k, a


_RESAMPLE_KERNELS = {
    "keys": _bc_cubic(0.0, 0.5), "simon": _bc_cubic(0.0, 0.75), "rifman": _bc_cubic(0.0, 1.0),
    "mitchell": _bc_cubic(1.0 / 3.0, 1.0 / 3.0), "parzen": _bc_cubic(1.0, 0.0),
    "lanczos4": _lanczos(2), "lanczos6": _lanczos(3),
}
_RESAMPLE_CHOICES = ("use filter",) + tuple(_RESAMPLE_KERNELS)


def _kernel_warp(x, px_map, kern, pad):
    """Inverse-mapped warp with a separable kernel over a (2r)x(2r) tap window. When the warp shrinks the
    picture the kernel is stretched by the local scale (so it also low-passes, like Nuke's filtering on
    minification) - the scale is taken from the map's linear part, per axis."""
    fn, r = kern
    B, C, H, W = x.shape
    dev = x.device
    m = px_map.to(torch.float64)
    # footprint: how many input pixels one output pixel step covers, per input axis (>= 1)
    lin = m[:2, :2]
    fx = max(1.0, float(lin[0].abs().sum()))
    fy = max(1.0, float(lin[1].abs().sum()))
    rx, ry = int(math.ceil(r * fx)), int(math.ceil(r * fy))
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=dev),
                            torch.arange(W, dtype=torch.float64, device=dev), indexing="ij")
    m = m.to(dev)
    sx = m[0, 0] * xx + m[0, 1] * yy + m[0, 2]
    sy = m[1, 0] * xx + m[1, 1] * yy + m[1, 2]
    x0, y0 = torch.floor(sx), torch.floor(sy)
    flat = x.reshape(B, C, H * W)
    acc = torch.zeros(B, C, H * W, dtype=x.dtype, device=dev)
    wsum = torch.zeros(H * W, dtype=torch.float64, device=dev)

    def idx(i, n):
        if pad == "border":
            return i.clamp(0, n - 1), None
        if pad == "reflection":
            p = torch.remainder(i, 2 * n)
            return torch.where(p >= n, 2 * n - 1 - p, p), None
        inside = (i >= 0) & (i < n)
        return i.clamp(0, n - 1), inside

    wxs = []
    for j in range(-rx + 1, rx + 1):
        ix = x0 + j
        wxs.append((ix, fn((sx - ix) / fx)))
    for i in range(-ry + 1, ry + 1):
        iy = y0 + i
        wy = fn((sy - iy) / fy)
        cy, iny = idx(iy.long(), H)
        for ix, wx in wxs:
            cx, inx = idx(ix.long(), W)
            w = (wx * wy).reshape(-1)
            wsum += w
            if iny is not None:
                w = w * (iny & inx).reshape(-1).to(w.dtype)
            g = flat[:, :, (cy * W + cx).reshape(-1)]
            acc += g * w.to(x.dtype)
    return (acc / wsum.clamp_min(1e-12).to(x.dtype)).reshape(B, C, H, W)


@resilient
class Mirror:
    DESCRIPTION = "Flop (mirror horizontal) and/or Flip (mirror vertical)."
    CATEGORY = "NukeMax/Transform"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Horizontally and/or vertically mirrored image; connect to Merge, Transform, or output nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to mirror."}),
                             "flop_horizontal": ("BOOLEAN", {"default": False, "tooltip": "Mirror the image left-to-right across the vertical axis."}),
                             "flip_vertical": ("BOOLEAN", {"default": False, "tooltip": "Mirror the image top-to-bottom across the horizontal axis."})}}

    def execute(self, image, flop_horizontal, flip_vertical):
        require_image_bhwc(image)
        out = image
        if flop_horizontal:
            out = torch.flip(out, dims=[2])
        if flip_vertical:
            out = torch.flip(out, dims=[1])
        return (out.contiguous(),)


# ───────────────────────── Filter ─────────────────────────
def _pad_edges(x, pads):
    """Mirror padding (BCHW); edge-repeat where the image is not larger than the pad, where mirror padding cannot
    run (A22 L9.124: a size-64 Sharpen or a size-8 Median on a small image raised a PyTorch padding error)."""
    left, right, top, bottom = pads
    H, W = x.shape[-2], x.shape[-1]
    if max(left, right) < W and max(top, bottom) < H:
        return reflect_pad(x, pads)
    return F.pad(x, pads, mode="replicate")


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
    x = F.conv2d(_pad_edges(x, (radius, radius, 0, 0)), kh, groups=Cc)
    x = F.conv2d(_pad_edges(x, (0, 0, radius, radius)), kv, groups=Cc)
    return x.permute(0, 2, 3, 1)


@resilient
class Sharpen:
    DESCRIPTION = "Unsharp-mask sharpen: amount * (image - blurred), added back."
    CATEGORY = "NukeMax/Filter"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Sharpened image with alpha preserved; connect to Merge, Color, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to sharpen (alpha is preserved)."}),
                             "amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.05, "tooltip": "Unsharp-mask gain added back to RGB. Raising it sharpens edges more; 0 leaves the image unchanged."}),
                             "size": ("INT", {"default": 3, "min": 1, "max": 64, "tooltip": "Gaussian blur radius in pixels for the unsharp mask. Raising it targets broader edge halos; lowering it targets fine detail."})}}

    def execute(self, image, amount, size):
        require_image_bhwc(image)
        rgb, alpha = _split(image)
        blurred = _gauss(rgb, int(size))
        out = rgb + (rgb - blurred) * float(amount)
        return (_join(out, alpha),)


_MEDIAN_BUDGET_BYTES = 256 * 1024 ** 2     # unfold working set per strip


def _median_rows_per_strip(channels: int, radius: int, width: int, budget: int) -> int:
    """Rows per strip so one unfold (C x k^2 x rows x W float32, about twice for the median) stays in budget."""
    k = 2 * int(radius) + 1
    per_row = max(1, int(channels) * k * k * int(width) * 4 * 2)
    return max(1, int(budget) // per_row)


def _temporal_denoise(image, mode, radius, motion_compensate, threshold):
    """L7.11 slice 8 (clean-room): per frame t, align frames t-radius..t+radius to t, then take the per-pixel median
    or mean. Alignment = backward warp of frame s by the flow t->s (pure-torch LK from flow/, so no cv2 8-bit
    clip of HDR values). A neighbour pixel further than `threshold` (max abs RGB) from frame t is dropped at that
    pixel (ghost guard). Alpha is left untouched. Frames are processed one at a time to bound memory."""
    from ...core import flow as nflow
    from ..flow import _farneback_like_flow
    rgb, alpha = _split(image)
    B = rgb.shape[0]
    x = rgb.permute(0, 3, 1, 2).contiguous()  # B,3,H,W
    y = _luma(rgb).unsqueeze(1)  # B,1,H,W
    out = torch.empty_like(x)
    for t in range(B):
        _c2c_check_interrupt()
        cur = x[t:t + 1]
        stack, keep = [cur], [torch.ones_like(cur[:, :1], dtype=torch.bool)]
        for s in range(max(0, t - radius), min(B, t + radius + 1)):
            _c2c_check_interrupt()
            if s == t:
                continue
            nb = x[s:s + 1]
            if motion_compensate:
                fl = _farneback_like_flow(y[t:t + 1], y[s:s + 1])  # maps a pixel of t to its place in s
                nb = nflow.backward_warp(nb, fl)
            stack.append(nb)
            if threshold > 0:
                keep.append((nb - cur).abs().amax(dim=1, keepdim=True) <= threshold)
            else:
                keep.append(torch.ones_like(cur[:, :1], dtype=torch.bool))
        v = torch.cat(stack, 0)  # N,3,H,W
        m = torch.cat(keep, 0).expand_as(v)  # N,3,H,W
        if mode == "mean":
            w = m.to(v.dtype)
            out[t] = (v * w).sum(0) / w.sum(0)
        else:
            # masked median: dropped samples become NaN, nanmedian ignores them (frame t is always kept).
            out[t] = torch.where(m, v, torch.full_like(v, float("nan"))).nanmedian(dim=0).values
    return _join(out.permute(0, 2, 3, 1), alpha)


@resilient
class Median:
    DESCRIPTION = "Median filter (salt-and-pepper / grain denoise). size = window radius. Optional temporal pass (median/mean over motion-compensated neighbouring frames) for video grain."
    CATEGORY = "NukeMax/Filter"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Median-denoised image with alpha preserved; connect to Keyer, Merge, or Color nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch to median-filter (alpha is preserved)."}),
                             "size": ("INT", {"default": 1, "min": 1, "max": 8, "tooltip": "Window radius in pixels (kernel width 2*size+1). Raising it removes larger speckles and smooths more detail; lowering it preserves finer structure."})},
                "optional": {
                    # L7.11 slice 8: opt-in temporal denoise. Defaults keep the old spatial-only output bit-identical.
                    "temporal_mode": (("off", "median", "mean"), {"default": "off", "tooltip": "Temporal denoise across neighbouring frames of the batch (run before the spatial median). off = spatial only (old behaviour). median = per-pixel median of the aligned frames (keeps edges, removes grain and dropouts). mean = average of the aligned frames (strongest grain reduction)."}),
                    "temporal_radius": ("INT", {"default": 1, "min": 1, "max": 4, "tooltip": "Frames on each side used by the temporal pass (window 2*radius+1, clipped at the clip ends). More frames = less noise, more risk of ghosting on fast motion."}),
                    "motion_compensate": ("BOOLEAN", {"default": True, "tooltip": "Align each neighbour to the current frame with optical flow (pure-torch multi-scale Lucas-Kanade) before combining. Off = no alignment (frames combined as they are), only for locked-off shots."}),
                    "temporal_threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 100.0, "step": 0.005, "tooltip": "Ghost guard: an aligned neighbour pixel whose RGB differs from the current frame by more than this (max abs, image units) is ignored at that pixel, so occlusions and flow errors fall back to the current frame. 0 = no guard."}),
                    "spatial": ("BOOLEAN", {"default": True, "tooltip": "Run the spatial median (size) after the temporal pass. Turn off for a temporal-only denoise that keeps fine spatial detail."}),
                }}

    def execute(self, image, size, temporal_mode="off", temporal_radius=1, motion_compensate=True,
                temporal_threshold=0.1, spatial=True):
        require_image_bhwc(image)
        if temporal_mode in ("median", "mean") and image.shape[0] > 1:
            image = _temporal_denoise(image, temporal_mode, int(temporal_radius), bool(motion_compensate),
                                      float(temporal_threshold))
        if not spatial:
            return (image.contiguous(),)
        r = int(size)
        rgb, alpha = _split(image)
        x = rgb.permute(0, 3, 1, 2)
        k = 2 * r + 1
        B, C, H, W = x.shape
        padded = _pad_edges(x, (r, r, r, r))
        out = torch.empty_like(x)
        # A22 L9.124: one frame at a time, in row strips. Unfolding the whole batch held B x C x k^2 x H x W floats
        # (~7 GB per 1080p frame at size 8). The median of each window is the same, so the result is identical.
        rows = _median_rows_per_strip(C, r, W, _MEDIAN_BUDGET_BYTES)
        for b in range(B):
            for y0 in range(0, H, rows):
                y1 = min(H, y0 + rows)
                strip = padded[b:b + 1, :, y0:y1 + 2 * r, :]
                p = F.unfold(strip, kernel_size=k).view(1, C, k * k, -1)
                out[b:b + 1, :, y0:y1, :] = p.median(dim=2).values.view(1, C, y1 - y0, W)
        return (_join(out.permute(0, 2, 3, 1), alpha),)


# ───────────────────────── Generators ─────────────────────────
@resilient
class Constant:
    DESCRIPTION = "Generate a solid-colour image at a chosen resolution."
    CATEGORY = "NukeMax/Generate"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Generated solid-color RGB image batch; connect to Merge, Keymix, or Transform nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1920, "min": 1, "max": 16384, "tooltip": "Output image width in pixels. Raising it creates a wider frame."}),
            "height": ("INT", {"default": 1080, "min": 1, "max": 16384, "tooltip": "Output image height in pixels. Raising it creates a taller frame."}),
            "color": ("STRING", {"default": "#000000", "tooltip": "Hex color string (#RGB, #RRGGBB, or #RRGGBBAA) filling the constant image."}),
            "batch": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Number of identical frames in the generated batch. Raising it outputs more frames."}),
        }}

    def execute(self, width, height, color, batch):
        r, g, b = _hex(color)
        out = torch.zeros(int(batch), int(height), int(width), 3)
        out[..., 0], out[..., 1], out[..., 2] = r, g, b
        return (out,)


@resilient
class CheckerBoard:
    DESCRIPTION = "Generate a checkerboard test pattern (size = square size in px)."
    CATEGORY = "NukeMax/Generate"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Generated checkerboard test pattern image; connect to Transform, STMap Apply, or Merge.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1920, "min": 1, "max": 16384, "tooltip": "Output checkerboard width in pixels. Raising it creates a wider frame."}),
            "height": ("INT", {"default": 1080, "min": 1, "max": 16384, "tooltip": "Output checkerboard height in pixels. Raising it creates a taller frame."}),
            "size": ("INT", {"default": 64, "min": 1, "max": 2048, "tooltip": "Side length of each checkerboard square in pixels. Raising it draws larger squares; lowering it draws finer tiles."}),
        }}

    def execute(self, width, height, size):
        W, H, s = int(width), int(height), max(1, int(size))
        ys = (torch.arange(H).view(H, 1) // s)
        xs = (torch.arange(W).view(1, W) // s)
        board = ((xs + ys) % 2).float()
        out = board.view(1, H, W, 1).repeat(1, 1, 1, 3) * 0.8 + 0.1
        return (out,)


@resilient
class ColorBars:
    DESCRIPTION = "Generate SMPTE-style vertical colour bars."
    CATEGORY = "NukeMax/Generate"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Generated color-bars calibration image; connect to OCIO, LUT Apply, or Viewer nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1920, "min": 8, "max": 16384, "tooltip": "Output color-bars width in pixels. Raising it creates a wider frame."}),
            "height": ("INT", {"default": 1080, "min": 8, "max": 16384, "tooltip": "Output color-bars height in pixels. Raising it creates a taller frame."}),
        }}

    def execute(self, width, height):
        W, H = int(width), int(height)
        bars = [(1, 1, 1), (1, 1, 0), (0, 1, 1), (0, 1, 0), (1, 0, 1), (1, 0, 0), (0, 0, 1)]
        out = torch.zeros(1, H, W, 3)
        bw = W / len(bars)
        for i, (r, g, b) in enumerate(bars):
            x0, x1 = int(i * bw), int((i + 1) * bw)
            out[0, :, x0:x1, 0], out[0, :, x0:x1, 1], out[0, :, x0:x1, 2] = r * 0.75, g * 0.75, b * 0.75
        return (out,)


@resilient
class Ramp:
    DESCRIPTION = "Generate a linear gradient ramp (horizontal/vertical) between two values."
    CATEGORY = "NukeMax/Generate"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Generated gradient ramp image; connect to Keymix, Merge, or color-calibration nodes.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1920, "min": 8, "max": 16384, "tooltip": "Output ramp width in pixels. Raising it creates a wider frame."}),
            "height": ("INT", {"default": 1080, "min": 8, "max": 16384, "tooltip": "Output ramp height in pixels. Raising it creates a taller frame."}),
            "direction": (("horizontal", "vertical"), {"default": "horizontal", "tooltip": "Ramp axis when extended_pattern is 'off' (left-to-right or top-to-bottom)."}),
            "start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Starting brightness at the beginning/center of the ramp. Raising it brightens the start value."}),
            "end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Ending brightness at the end/edge of the ramp. Lowering it dims the end value."}),
        }, "optional": {
            "extended_pattern": (("off", "radial", "diagonal", "checkerboard"), {
                "default": "off",
                "tooltip": "When off, only horizontal/vertical (legacy). Otherwise overrides direction."}),
        }}

    def execute(self, width, height, direction, start, end, extended_pattern="off"):
        W, H = int(width), int(height)
        if extended_pattern == "off":
            if direction == "horizontal":
                t = torch.linspace(float(start), float(end), W).view(1, 1, W, 1)
                out = t.repeat(1, H, 1, 3)
            else:
                t = torch.linspace(float(start), float(end), H).view(1, H, 1, 1)
                out = t.repeat(1, 1, W, 3)
            return (out.clamp(0, 1),)
        y = torch.linspace(0, 1, H).view(-1, 1).expand(H, W)
        x = torch.linspace(0, 1, W).view(1, -1).expand(H, W)
        if extended_pattern == "horizontal":
            ramp = x
        elif extended_pattern == "vertical":
            ramp = y
        elif extended_pattern == "diagonal":
            ramp = (x + y) * 0.5
        elif extended_pattern == "radial":
            cx, cy = W * 0.5, H * 0.5
            yy = torch.arange(H, dtype=torch.float32).view(-1, 1) - cy
            xx = torch.arange(W, dtype=torch.float32).view(1, -1) - cx
            dist = torch.sqrt(xx ** 2 + yy ** 2)
            ramp = (dist / dist.max().clamp(min=1e-6)).clamp(0, 1)
        else:  # checkerboard
            cs = max(1, min(W, H) // 8)
            ramp = ((x * W // cs) % 2 + (y * H // cs) % 2) % 2
        ramp = float(start) + ramp * (float(end) - float(start))
        out = ramp.unsqueeze(0).unsqueeze(-1).repeat(1, 1, 1, 3)
        return (out.clamp(0, 1),)


NODE_CLASS_MAPPINGS = {
    "NukeMax_Grade": Grade,
    "NukeMax_Multiply": Multiply,
    "NukeMax_Gamma": Gamma,
    "NukeMax_Invert": Invert,
    "NukeMax_Exposure": Exposure,
    "NukeMax_Merge": Merge,
    "NukeMax_Dissolve": Dissolve,
    "NukeMax_Keymix": Keymix,
    "NukeMax_Transform": Transform,
    "NukeMax_Mirror": Mirror,
    "NukeMax_Sharpen": Sharpen,
    "NukeMax_Median": Median,
    "NukeMax_Constant": Constant,
    "NukeMax_CheckerBoard": CheckerBoard,
    "NukeMax_ColorBars": ColorBars,
    "NukeMax_Ramp": Ramp,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_Grade": "Grade (NukeMax)",
    "NukeMax_Multiply": "Multiply (NukeMax)",
    "NukeMax_Gamma": "Gamma (NukeMax)",
    "NukeMax_Invert": "Invert (NukeMax)",
    "NukeMax_Exposure": "Exposure (NukeMax)",
    "NukeMax_Merge": "Merge (NukeMax)",
    "NukeMax_Dissolve": "Dissolve (NukeMax)",
    "NukeMax_Keymix": "Keymix (NukeMax)",
    "NukeMax_Transform": "Transform (NukeMax)",
    "NukeMax_Mirror": "Mirror (NukeMax)",
    "NukeMax_Sharpen": "Sharpen (NukeMax)",
    "NukeMax_Median": "Median (NukeMax)",
    "NukeMax_Constant": "Constant (NukeMax)",
    "NukeMax_CheckerBoard": "CheckerBoard (NukeMax)",
    "NukeMax_ColorBars": "ColorBars (NukeMax)",
    "NukeMax_Ramp": "Ramp (NukeMax)",
}
