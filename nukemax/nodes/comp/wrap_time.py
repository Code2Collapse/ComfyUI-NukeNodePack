# PORTED FROM: radiance (third_party/radiance) by FXTD Studios
# Ported from radiance (GPL-3.0, https://github.com/fxtdstudios/radiance, LICENSE file in the local checkout),
# file nodes/vfx/multipass/relight_comp.py: _blur_bhwc and the light-wrap block of
# RadianceMultipassComposite.composite (straight fg + blurred bg * edge band * amount, then alpha-over).
# Same licence as this pack; notice kept in NOTICE.md / CREDITS.md. The arithmetic is unchanged; differences:
# runs on the image's own device (no GPU hop / chunk sink), the edge band radius can be set (0 = radiance's
# radius // 2), alpha may come from a MASK or the foreground's 4th channel, and a wrap-only output is added.
# Checked against the original in tests/test_l711_slice1.py.
# edge_extend (edge decontamination, L9.81) is written from scratch: Nuke EdgeExtend-style normalised blur.
# TimeOffset is written from scratch (no source): Nuke TimeOffset semantics on a B = T batch.
"""Light Wrap (radiance port) and Time Offset (L7.11 slice 1)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import reflect_pad, require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs


# ───────────────────────── radiance: light wrap ─────────────────────────
def blur_bhwc(x: torch.Tensor, radius: int) -> torch.Tensor:
    """radiance _blur_bhwc: box blur (avg_pool) with reflect padding."""
    if radius <= 0:
        return x
    b, h, w, c = x.shape
    radius = min(int(radius), max(0, h - 1), max(0, w - 1))
    if radius <= 0:
        return x
    k = radius * 2 + 1
    x4 = x.permute(0, 3, 1, 2).reshape(b * c, 1, h, w)
    x4 = reflect_pad(x4, (radius, radius, radius, radius))  # = F.pad reflect here (radius < size)
    x4 = F.avg_pool2d(x4, kernel_size=k, stride=1)
    return x4.reshape(b, c, h, w).permute(0, 2, 3, 1)


def _frames(x: torch.Tensor, n: int, what: str) -> torch.Tensor:
    if x.shape[0] == n:
        return x
    if x.shape[0] == 1:
        return x.expand(n, *x.shape[1:])
    raise ValueError(f"Light Wrap: {what} has {x.shape[0]} frames but the foreground has {n}. "
                     f"Give it 1 frame or {n} frames.")


def edge_extend(straight, matte, radius, core=0.98):
    """Edge decontamination: replace soft-edge colour (polluted by the old backing) with colour pushed out of
    the solid core: ext = blur(fg*core)/blur(core); non-core pixels take ext (alpha is untouched), core pixels
    and pixels the radius cannot reach keep their colour. radius 0 = unchanged."""
    if int(radius) <= 0:
        return straight
    solid = (matte >= float(core)).to(straight.dtype).unsqueeze(-1)
    num = blur_bhwc(straight * solid, int(radius))
    den = blur_bhwc(solid, int(radius))
    ok = den > 1e-6
    ext = torch.where(ok, num / den.clamp(min=1e-6), straight)
    return torch.where(solid > 0.5, straight, ext)


def light_wrap(fg, alpha, bg, intensity, radius, edge_radius=0, premultiplied_input=False, edge_extend_radius=0):
    """-> (composite, wrap_only, premult_fg) all [B,H,W,3]; alpha [B,H,W] in 0..1."""
    fg = fg[..., :3].float().clamp(min=0.0)
    matte = alpha.float().clamp(0.0, 1.0)
    bg = bg[..., :3].float().to(fg.device).clamp(min=0.0)
    if premultiplied_input:
        straight = torch.where(matte.unsqueeze(-1) > 1e-8, fg / matte.unsqueeze(-1).clamp(min=1e-8),
                               torch.zeros_like(fg))
    else:
        straight = fg
    if int(edge_extend_radius) > 0:
        straight = edge_extend(straight, matte, int(edge_extend_radius))
    er = int(edge_radius) if int(edge_radius) > 0 else max(1, int(radius) // 2)
    if intensity > 0.0:
        soft_bg = blur_bhwc(bg, int(radius))
        edge = (blur_bhwc(matte.unsqueeze(-1), er)[..., 0] - matte).clamp(0.0, 1.0)
        wrap = soft_bg * edge.unsqueeze(-1) * float(intensity)
    else:
        wrap = torch.zeros_like(straight)
    straight = straight + wrap
    premult = straight * matte.unsqueeze(-1)
    comp = premult + bg * (1.0 - matte).unsqueeze(-1)
    return comp, wrap * matte.unsqueeze(-1), premult


@resilient
class LightWrap:
    DESCRIPTION = ("Nuke-style Light Wrap: the background is box-blurred and added to the foreground inside the soft "
                   "inner edge of its alpha, then the foreground goes over the background. Use it so a keyed or CG "
                   "element picks up the plate's light at its edges. Feed scene-linear images; values above 1 stay.")
    CATEGORY = "NukeMax/Merge"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("composite", "foreground_wrapped", "wrap_only", "alpha")
    OUTPUT_TOOLTIPS = (
        "Foreground (with the wrap) over the background; connect to Grade, Viewer or Write.",
        "Premultiplied foreground including the wrap, no background; connect to Merge (over) or Write.",
        "Only the added wrap light, premultiplied (Nuke's 'generate wrap only'); add it with Merge (plus).",
        "The matte used (0..1); connect to Merge, Keymix or a mask input.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "foreground": ("IMAGE", {"tooltip": "Foreground (RGB or RGBA). Its 4th channel is the alpha when no alpha mask is connected."}),
            "background": ("IMAGE", {"tooltip": "Background plate, same width and height as the foreground (1 frame or as many as the foreground)."}),
            "intensity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 4.0, "step": 0.01,
                          "tooltip": "How much blurred background light is added at the edges. 0 = plain over."}),
            "diffuse": ("INT", {"default": 8, "min": 0, "max": 256, "step": 1,
                        "tooltip": "Box blur radius (pixels) of the background light. Larger = softer, more spread light."}),
        }, "optional": {
            "alpha": ("MASK", {"tooltip": "Foreground matte (1 = foreground). Default: the foreground's alpha channel."}),
            "edge_width": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1,
                           "tooltip": "How far (pixels) the wrap reaches inside the alpha edge. 0 = half of diffuse (radiance default)."}),
            "premultiplied_input": ("BOOLEAN", {"default": False,
                                    "tooltip": "On when the foreground is already multiplied by its alpha; it is divided first."}),
            "edge_extend": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1,
                            "tooltip": "Edge decontaminate: replaces the colour of soft alpha edges (hair, motion blur) with colour spread out from the solid core, removing the old green/blue backing fringe. Radius in pixels; 0 = off."}),
        }}

    def execute(self, foreground, background, intensity, diffuse, alpha=None, edge_width=0, premultiplied_input=False,
                edge_extend=0):
        require_image_bhwc(foreground)
        require_image_bhwc(background)
        n, h, w = foreground.shape[:3]
        if background.shape[1:3] != (h, w):
            raise ValueError(f"Light Wrap: background is {background.shape[2]}x{background.shape[1]} but the "
                             f"foreground is {w}x{h}. Reformat one of them to match first.")
        if alpha is None:
            if foreground.shape[-1] < 4:
                raise ValueError("Light Wrap: the foreground has no alpha channel. Connect a MASK to 'alpha' "
                                 "(for example from a keyer) or give an RGBA foreground.")
            alpha = foreground[..., 3]
        else:
            if alpha.dim() == 2:
                alpha = alpha.unsqueeze(0)
            if alpha.shape[1:3] != (h, w):
                raise ValueError(f"Light Wrap: alpha is {alpha.shape[2]}x{alpha.shape[1]} but the foreground is "
                                 f"{w}x{h}. Resize the mask to match first.")
            alpha = alpha.to(foreground.device)
        alpha = _frames(alpha, n, "alpha")
        background = _frames(background, n, "background")
        comp, wrap, premult = light_wrap(foreground, alpha, background, float(intensity), int(diffuse),
                                         int(edge_width), bool(premultiplied_input), int(edge_extend))
        return (comp.contiguous(), premult.contiguous(), wrap.contiguous(), alpha.float().clamp(0, 1).contiguous())


# ───────────────────────── Time Offset (from scratch) ─────────────────────────
_OUTSIDE = ("hold", "loop", "black")


def time_offset_indices(n: int, offset: int, outside: str, reverse: bool):
    """Source frame index for each output frame (None = black). Nuke TimeOffset: out[t] = in[t - offset],
    reverse first plays the clip backwards (in'[t] = in[n-1-t])."""
    idx = []
    for t in range(n):
        s = t - int(offset)
        if not 0 <= s < n:
            if outside == "hold":
                s = min(max(s, 0), n - 1)
            elif outside == "loop":
                s %= n
            else:
                idx.append(None)
                continue
        idx.append(n - 1 - s if reverse else s)
    return idx


@resilient
class TimeOffset:
    DESCRIPTION = ("Nuke TimeOffset on a clip (batch = frames): output frame t shows input frame t - offset. "
                   "Frames that fall outside the clip hold the first/last frame, loop around, or turn black. "
                   "reverse plays the clip backwards first. Pure frame re-indexing: pixel values are untouched.")
    CATEGORY = "NukeMax/Time"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    OUTPUT_TOOLTIPS = (
        "The re-timed clip, same frame count; connect to Merge, Write or a video saver.",
        "The mask re-timed the same way (empty when no mask was connected); connect to Merge or a mask input.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Clip to shift; batch index = frame."}),
            "offset": ("INT", {"default": 0, "min": -100000, "max": 100000, "step": 1,
                       "tooltip": "Frames to shift. +5: the clip starts 5 frames later; -5: 5 frames earlier."}),
            "outside": (list(_OUTSIDE), {"default": "hold",
                        "tooltip": "Frames outside the clip: hold the first/last frame, loop the clip, or black."}),
            "reverse": ("BOOLEAN", {"default": False, "tooltip": "Play the clip backwards (applied before the offset)."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Optional mask clip, re-timed with the same mapping (same frame count as image)."}),
        }}

    @staticmethod
    def _apply(x, idx):
        n = x.shape[0]
        src = torch.tensor([0 if i is None else i for i in idx], dtype=torch.long, device=x.device)
        out = x.index_select(0, src)
        black = [t for t, i in enumerate(idx) if i is None]
        if black:
            out[torch.tensor(black, dtype=torch.long, device=x.device)] = 0
        return out

    def execute(self, image, offset, outside, reverse, mask=None):
        require_image_bhwc(image)
        if outside not in _OUTSIDE:
            raise ValueError(f"Time Offset: outside must be one of {', '.join(_OUTSIDE)}, got {outside!r}.")
        n = image.shape[0]
        idx = time_offset_indices(n, int(offset), outside, bool(reverse))
        out = self._apply(image, idx)
        if mask is None:
            m = torch.zeros((n, image.shape[1], image.shape[2]), dtype=torch.float32, device=image.device)
        else:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            if mask.shape[0] == 1 and n > 1:
                mask = mask.expand(n, -1, -1)
            if mask.shape[0] != n:
                raise ValueError(f"Time Offset: mask has {mask.shape[0]} frames but the image has {n}. "
                                 "Give it 1 frame or the same number of frames.")
            m = self._apply(mask, idx)
        return (out, m)


NODE_CLASS_MAPPINGS = {
    "NukeMax_LightWrap": LightWrap,
    "NukeMax_TimeOffset": TimeOffset,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_LightWrap": "Light Wrap (NukeMax)",
    "NukeMax_TimeOffset": "Time Offset (NukeMax)",
}
