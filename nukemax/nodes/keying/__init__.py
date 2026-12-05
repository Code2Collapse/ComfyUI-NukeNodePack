"""Keying — Nuke-style keyer + premult math.

A compositing pack with no keyer forces a round-trip to Nuke for the most
common task of all: pulling a matte off a green/blue screen. This ecosystem
adds that, plus the premultiply/unpremultiply pair every correct `Merge (over)`
depends on.

Nodes:
  - ChromaKeyer  : screen-colour difference keyer with softness + despill,
                   outputs despilled IMAGE + MASK (alpha). Equivalent to a
                   light Keylight/IBK for the everyday case.
  - Premult      : RGB *= alpha  (straight → premultiplied).
  - Unpremult    : RGB /= alpha  (premultiplied → straight, /0 guarded).

All ops are pure-torch on [B,H,W,C] float 0..1 tensors.
"""
from __future__ import annotations

import torch

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs


def _rgb_a(image: torch.Tensor):
    """Split [B,H,W,C] into R,G,B and (alpha or ones)."""
    C = image.shape[-1]
    R = image[..., 0]
    G = image[..., 1] if C > 1 else R
    B = image[..., 2] if C > 2 else R
    A = image[..., 3] if C > 3 else torch.ones_like(R)
    return image, R, G, B, A


@resilient
class ChromaKeyer:
    DESCRIPTION = "Screen-colour difference keyer with softness and despill. Outputs the despilled image plus an alpha matte (foreground = 1)."
    CATEGORY = "NukeMax/Keying"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "MASK")
    RETURN_NAMES = ("image", "matte", "core", "edge")
    OUTPUT_TOOLTIPS = (
        "Input RGB with screen spill suppressed.",
        "Alpha matte: 1 on the foreground subject, 0 on the screen.",
        "Core matte: the matte hardened with core_clip_black / core_clip_white (solid interior, no soft edge).",
        "Edge matte: the soft transition band only (matte minus core) - for edge-only treatment.",
    )


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Footage shot against a coloured screen."}),
                "screen": (("green", "blue", "red"), {"default": "green",
                            "tooltip": "Which screen colour to key out."}),
                "tolerance": ("FLOAT", {"default": 0.05, "min": -1.0, "max": 1.0, "step": 0.005,
                            "tooltip": "Where the matte starts to open. Lower = keys more of the screen."}),
                "softness": ("FLOAT", {"default": 0.20, "min": 0.001, "max": 1.0, "step": 0.005,
                            "tooltip": "Width of the soft edge between full foreground and full screen."}),
                "despill": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                            "tooltip": "How strongly to pull screen colour out of the edges (1 = full)."}),
            },
            # L7.11 slice 9, appended (saved widgets keep their positions). Defaults = the old output exactly.
            "optional": {
                "screen_color": ("STRING", {"default": "", "tooltip":
                    "Picked screen colour, '#RRGGBB' or 'r g b' (0..1 floats). Empty = use the screen combo. When "
                    "set, its strongest channel is the key channel and the difference is normalised so this colour "
                    "keys at exactly 1 (Keylight 'screen colour')."}),
                "screen_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip":
                    "Scales the screen difference before tolerance/softness. Higher keys more of the screen; lower "
                    "keeps more foreground (Keylight 'screen gain')."}),
                "screen_balance": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip":
                    "How the two other channels are combined: -1 = the larger of the two (old behaviour); 0..1 = "
                    "weighted mix, balance*first + (1-balance)*second in RGB order (Keylight 'screen balance')."}),
                "clip_black": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip":
                    "Matte values at or below this become 0 (cleans the screen area)."}),
                "clip_white": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip":
                    "Matte values at or above this become 1 (fills holes in the subject)."}),
                "inside_mask": ("MASK", {"tooltip":
                    "Holdout: where this mask is 1 the matte is forced to 1 (Keylight 'inside mask')."}),
                "outside_mask": ("MASK", {"tooltip":
                    "Garbage matte: where this mask is 1 the matte is forced to 0 (Keylight 'outside mask')."}),
                "core_clip_black": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip":
                    "core output: matte values at or below this are 0 in the core matte."}),
                "core_clip_white": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip":
                    "core output: matte values at or above this are 1 in the core matte."}),
            },
        }

    def execute(self, image, screen, tolerance, softness, despill, screen_color="", screen_gain=1.0,
                screen_balance=-1.0, clip_black=0.0, clip_white=1.0, inside_mask=None, outside_mask=None,
                core_clip_black=0.5, core_clip_white=0.9):
        require_image_bhwc(image)
        image, R, G, B, _A = _rgb_a(image)
        sc = _parse_screen_color(screen_color)
        if sc is not None:
            screen = ("red", "green", "blue")[max(range(3), key=lambda i: sc[i])]
        if screen == "green":
            prim, other = G, torch.maximum(R, B)
            ci = 1
        elif screen == "blue":
            prim, other = B, torch.maximum(R, G)
            ci = 2
        else:
            prim, other = R, torch.maximum(G, B)
            ci = 0
        others = [c for c in (0, 1, 2) if c != ci]
        bal = float(screen_balance)
        if bal >= 0.0:
            chans = (R, G, B)
            other = bal * chans[others[0]] + (1.0 - bal) * chans[others[1]]
        # Screen "dominance": positive where the screen colour outweighs the rest.
        d = prim - other
        dk = d
        if sc is not None:
            o0, o1 = sc[others[0]], sc[others[1]]
            ds = sc[ci] - (max(o0, o1) if bal < 0.0 else bal * o0 + (1.0 - bal) * o1)
            if ds <= 1e-4:
                raise ValueError(f"ChromaKeyer: screen_color {screen_color!r} has no dominant channel to key on; "
                                 "pick a saturated screen colour (e.g. '#20C040') or clear it.")
            dk = d / ds
        if float(screen_gain) != 1.0:
            dk = dk * float(screen_gain)
        hi = tolerance + max(1e-4, float(softness))
        bg = ((dk - tolerance) / (hi - tolerance)).clamp(0.0, 1.0)  # 1 = pure screen
        matte = (1.0 - bg).clamp(0.0, 1.0)                          # 1 = foreground
        if float(clip_black) != 0.0 or float(clip_white) != 1.0:
            matte = _clip(matte, clip_black, clip_white)
        if inside_mask is not None:
            matte = torch.maximum(matte, _mask_to(inside_mask, matte))
        if outside_mask is not None:
            matte = matte * (1.0 - _mask_to(outside_mask, matte))
        core = _clip(matte, core_clip_black, core_clip_white)
        edge = (matte - core).clamp(0.0, 1.0)

        rgb = image[..., :3].clone()
        if despill > 0.0:
            # Suppress the screen channel down toward the other channels in spill areas.
            spill = (d.clamp(min=0.0)) * float(despill)
            new_prim = torch.maximum(prim - spill, other)
            rgb[..., ci] = torch.minimum(rgb[..., ci], new_prim)
        rgb = rgb.contiguous()                 # L9.39: despilled colour is not clamped
        return (rgb, matte, core.contiguous(), edge.contiguous())


def _parse_screen_color(text):
    """'' -> None; '#RGB' / '#RRGGBB' / 'r g b' / 'r,g,b' (0..1) -> [r, g, b]."""
    t = str(text or "").strip()
    if not t:
        return None
    try:
        if t.startswith("#"):
            h = t[1:]
            if len(h) == 3:
                h = "".join(c * 2 for c in h)
            if len(h) not in (6, 8):
                raise ValueError
            return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
        v = [float(p) for p in t.replace(",", " ").split()]
        if len(v) != 3:
            raise ValueError
        return v
    except ValueError:
        raise ValueError(f"ChromaKeyer: screen_color = {t!r} is not a colour. Write '#20C040', '0.1 0.75 0.25' "
                         "or leave it empty to use the screen combo.") from None


def _clip(m, lo, hi):
    lo, hi = float(lo), float(hi)
    return ((m - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)


def _mask_to(mask, ref):
    """MASK [B,H,W] / [H,W] -> ref's [B,H,W] (bilinear resize, single frame broadcasts)."""
    m = mask.unsqueeze(0) if mask.dim() == 2 else (mask[..., 0] if mask.dim() == 4 else mask)
    m = m.to(device=ref.device, dtype=ref.dtype)
    if m.shape[1:] != ref.shape[1:]:
        m = torch.nn.functional.interpolate(m.unsqueeze(1), size=tuple(ref.shape[1:]), mode="bilinear",
                                            align_corners=False)[:, 0]
    if m.shape[0] != ref.shape[0]:
        if m.shape[0] != 1:
            raise ValueError(f"ChromaKeyer: the mask has {m.shape[0]} frames and the image {ref.shape[0]}.")
        m = m.expand(ref.shape[0], -1, -1)
    return m


@resilient
class Premult:
    DESCRIPTION = "Premultiply: multiply RGB by an alpha matte (straight → premultiplied), as required before a Merge (over)."
    CATEGORY = "NukeMax/Keying"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Premultiplied RGB (or RGBA) image with RGB multiplied by alpha; connect to Merge (over) or Transform.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Straight-alpha image batch to premultiply (RGB multiplied by alpha)."}),
            },
            "optional": {
                "alpha": ("MASK", {"tooltip": "Matte to premultiply with (1 keeps, 0 zeroes). Not connected: the "
                                              "image's own alpha, as Nuke's Premult does."}),
                "output": (["rgba", "rgb"], {"default": "rgba", "tooltip":
                    "rgba keeps the alpha with the premultiplied colour (what Merge over needs); rgb drops it."}),
            },
        }

    def execute(self, image, alpha=None, output="rgba"):
        rgb, a = _rgb_and_alpha(image, alpha, "Premult")
        return (_out(rgb * a, a, output),)


@resilient
class Unpremult:
    DESCRIPTION = "Unpremultiply: divide RGB by an alpha matte (premultiplied → straight) so colour ops act on un-darkened edges. Division by zero is guarded."
    CATEGORY = "NukeMax/Keying"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Unpremultiplied straight RGB (or RGBA) image; connect to Grade or ColorCorrect, then follow with Premult.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Premultiplied image batch to unpremultiply (RGB divided by alpha)."}),
            },
            "optional": {
                "alpha": ("MASK", {"tooltip": "Matte to divide by; zero-alpha pixels are left unchanged. Not "
                                              "connected: the image's own alpha."}),
                "output": (["rgba", "rgb"], {"default": "rgba", "tooltip": "rgba keeps the alpha; rgb drops it."}),
            },
        }

    def execute(self, image, alpha=None, output="rgba"):
        rgb, a = _rgb_and_alpha(image, alpha, "Unpremult")
        safe = a.clamp(min=1e-5)
        return (_out(torch.where(a > 1e-5, rgb / safe, rgb), a, output),)


def _rgb_and_alpha(image, alpha, who):
    """(rgb [B,H,W,3], alpha [B,H,W,1]): the MASK when connected (resized / broadcast to the image), else the
    image's own alpha. No clamp: linear float (PROCESS_PLATE section 3)."""
    require_image_bhwc(image)
    rgb = image[..., :3]
    if alpha is None:
        if image.shape[-1] < 4:
            raise ValueError(f"{who}: connect an alpha MASK - this image has no alpha channel.")
        return rgb, image[..., 3:4]
    a = alpha.unsqueeze(0) if alpha.dim() == 2 else alpha
    a = (a.unsqueeze(-1) if a.dim() == 3 else a[..., :1]).to(device=rgb.device, dtype=rgb.dtype)
    if a.shape[1:3] != rgb.shape[1:3]:
        a = torch.nn.functional.interpolate(a.permute(0, 3, 1, 2), size=tuple(rgb.shape[1:3]), mode="bilinear",
                                            align_corners=False).permute(0, 2, 3, 1)
    if a.shape[0] != rgb.shape[0]:
        if a.shape[0] != 1:
            raise ValueError(f"{who}: the mask has {a.shape[0]} frames and the image {rgb.shape[0]}.")
        a = a.expand(rgb.shape[0], -1, -1, -1)
    return rgb, a


def _out(rgb, a, output):
    return (torch.cat([rgb, a], -1) if output == "rgba" else rgb).contiguous()


NODE_CLASS_MAPPINGS = {
    "NukeMax_ChromaKeyer": ChromaKeyer,
    "NukeMax_Premult": Premult,
    "NukeMax_Unpremult": Unpremult,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_ChromaKeyer": "Chroma Keyer (NukeMax)",
    "NukeMax_Premult": "Premult (NukeMax)",
    "NukeMax_Unpremult": "Unpremult (NukeMax)",
}
# L9.400 batch A: Detonate ports (MIT). Guarded so a failure never costs this family its nodes.
try:
    from .detonate_matte import NODE_CLASS_MAPPINGS as _l9400_map, NODE_DISPLAY_NAME_MAPPINGS as _l9400_names

    NODE_CLASS_MAPPINGS.update(_l9400_map)
    NODE_DISPLAY_NAME_MAPPINGS.update(_l9400_names)
except Exception as _l9400_exc:  # noqa: BLE001
    import logging as _l9400_log

    _l9400_log.getLogger("nukemax").warning("[NukeMax] detonate_matte not loaded: %s", _l9400_exc)
