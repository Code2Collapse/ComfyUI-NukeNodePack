# PORTED FROM: ComfyUI-OCIO (third_party/ComfyUI-OCIO) by Slava Sexton (AI VFX NEWS)
# Ported from ComfyUI-OCIO (Apache-2.0, https://github.com/SlavaSexton/ComfyUI-OCIO), file repair_nodes.py
# (OCIOClipRepair). Upstream Apache-2.0 code may be included in this GPL-3.0 work; notice kept in NOTICE.md / CREDITS.md.
# The algorithm (mask from display codes, square grow, 3x box-blur feather, mid-tone level match,
# composite in the space handed in) is unchanged and checked against the original in
# tests/test_l9400_batch_a2.py. The measured rationale for the defaults lives in the upstream docstring.
"""Clip Repair (L9.400 batch A): put an HDR reconstruction ONLY where the plate ran out of data."""
from __future__ import annotations

import numpy as np
import torch

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._interrupt_check import check as _c2c_check_interrupt

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)   # Rec.709


def _luma(arr):
    return arr[..., :3] @ _LUMA


def _dilate(mask, radius):
    """Square grow by `radius` px (iterated 3x3 cross max, as upstream)."""
    if radius <= 0:
        return mask
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, mode="edge")
        out = np.maximum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:], p[1:-1, 1:-1]])
    return out


def _blur(mask, radius):
    """Separable box blur repeated 3x (cheap Gaussian) to hide the composite seam."""
    if radius <= 0:
        return mask
    k = max(1, int(radius))
    out = mask.astype(np.float32)
    for _ in range(3):
        pad = np.pad(out, ((0, 0), (k, k)), mode="edge")
        cs = np.cumsum(pad, axis=1)
        out = (cs[:, 2 * k:] - cs[:, :-2 * k]) / (2 * k)
        pad = np.pad(out, ((k, k), (0, 0)), mode="edge")
        cs = np.cumsum(pad, axis=0)
        out = (cs[2 * k:, :] - cs[:-2 * k, :]) / (2 * k)
    return np.clip(out, 0.0, 1.0)


def clip_repair(plate, reconstruction, repair_highlights=True, highlight_level=0.97, repair_shadows=False,
                shadow_level=0.010, grow=6, feather=24, match_levels=True, plate_space="display codes"):
    """Returns (image, mask, report). Same maths as upstream OCIOClipRepair.repair."""
    p = plate.detach().cpu().numpy().astype(np.float32)
    r = reconstruction.detach().cpu().numpy().astype(np.float32)
    if r.shape[0] == 1 and p.shape[0] > 1:
        r = np.repeat(r, p.shape[0], axis=0)
    if r.shape[1:3] != p.shape[1:3]:
        raise ValueError(
            f"Clip Repair: plate is {p.shape[2]}x{p.shape[1]} but the reconstruction is {r.shape[2]}x{r.shape[1]}. "
            "Resize one of them first (e.g. NukeMax Reformat) - this node will not guess the resampling for HDR data.")
    if r.shape[0] != p.shape[0]:
        raise ValueError(f"Clip Repair: plate has {p.shape[0]} frames but the reconstruction has {r.shape[0]} "
                         "(give one frame or the same count).")

    out = np.empty_like(p)
    masks = np.zeros(p.shape[:3], dtype=np.float32)
    notes = []
    hi_pct = lo_pct = mask_pct = 0.0
    gain_used = 1.0
    linear_plate = plate_space == "scene linear"     # declared, never detected (see upstream docstring)

    for i in range(p.shape[0]):
        _c2c_check_interrupt()
        pl, rc = p[i], r[i]
        code = pl[..., :3].max(axis=2)
        if linear_plate:
            code = np.power(np.clip(code, 0.0, None), 1.0 / 2.4)
        m = np.zeros(code.shape, dtype=np.float32)
        if repair_highlights:
            hit = (code >= highlight_level).astype(np.float32)
            hi_pct += float(hit.mean()) * 100.0 / p.shape[0]
            m = np.maximum(m, hit)
        if repair_shadows:
            hit = (code <= shadow_level).astype(np.float32)
            lo_pct += float(hit.mean()) * 100.0 / p.shape[0]
            m = np.maximum(m, hit)
        m = _blur(_dilate(m, grow), feather)
        masks[i] = m
        mask_pct += float(m.mean()) * 100.0 / p.shape[0]

        src = rc
        if match_levels:
            lp, lr = _luma(pl), _luma(rc)
            band = (lp > max(shadow_level, 1e-4) * 4.0) & (lp < 0.5)
            if band.sum() > 64:
                gain = float(np.clip(float(np.median(lp[band]) / max(np.median(lr[band]), 1e-9)), 0.05, 20.0))
                src = rc * gain
                gain_used = gain
            else:
                notes.append("too few mid-tone pixels to match levels; used the pass as-is")

        m3 = m[..., None]
        out[i, ..., :3] = pl[..., :3] * (1.0 - m3) + src[..., :3] * m3
        if p.shape[3] > 3:
            out[i, ..., 3:] = pl[..., 3:]

    report = (f"Clip Repair: mask covers {mask_pct:.2f}% of frame "
              f"(clipped: {hi_pct:.2f}% high, {lo_pct:.2f}% low), grow {grow} px, feather {feather} px")
    if match_levels:
        report += f", reconstruction scaled x{gain_used:.3f} on mid-tones"
    if not repair_highlights and not repair_shadows:
        report += "\n  note: both ends are off, so the plate passed through unchanged"
    if repair_shadows:
        report += ("\n  note: shadow repair is on. Check the blacks against the plate at +3 EV - "
                   "a reconstruction that smooths them is worse than the plate's own texture.")
    for t in notes:
        report += "\n  note: " + t
    return torch.from_numpy(out).to(plate.device), torch.from_numpy(masks).to(plate.device), report


@resilient
class ClipRepair:
    DESCRIPTION = ("Composite an HDR reconstruction (SDR-to-HDR pass) into a plate's clipped highlights and/or "
                   "crushed shadows only; everything else stays the plate, so tone, texture and frame-to-frame "
                   "stability are kept. Shadow repair is off by default: measured reconstructions smoothed the blacks.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "repair_mask", "report")
    OUTPUT_TOOLTIPS = (
        "Plate with the reconstruction composited inside the repair mask only.",
        "Soft repair mask (1 = taken from the reconstruction); connect to a Viewer to check coverage.",
        "Coverage, clipped percentages and the level-match gain used.",
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plate": ("IMAGE", {"tooltip": "Original frames. Everything outside the mask comes from here unchanged."}),
            "reconstruction": ("IMAGE", {"tooltip": "SDR-to-HDR pass over the same frames (same size; one frame or the same count). Used only inside the mask."}),
            "repair_highlights": ("BOOLEAN", {"default": True, "tooltip": "Rebuild blown highlights - the end that reconstructs well."}),
            "highlight_level": ("FLOAT", {"default": 0.97, "min": 0.50, "max": 1.0, "step": 0.005, "tooltip": "Repair above this display code value. Detail dies before 1.0, so 0.80-0.99 is normal; pick it where the pass's gain over the plate flattens."}),
            "repair_shadows": ("BOOLEAN", {"default": False, "tooltip": "Off on purpose: measured passes returned SMOOTH shadows, replacing the plate's real texture."}),
            "shadow_level": ("FLOAT", {"default": 0.010, "min": 0.0, "max": 0.20, "step": 0.001, "tooltip": "Repair below this display code value."}),
            "grow": ("INT", {"default": 6, "min": 0, "max": 64, "tooltip": "Expand the mask so the repair starts just before the damage."}),
            "feather": ("INT", {"default": 24, "min": 0, "max": 256, "tooltip": "Soften the mask edge so the composite does not read as a seam."}),
            "match_levels": ("BOOLEAN", {"default": True, "tooltip": "Scale the reconstruction to the plate on mid-tones before compositing."}),
            "plate_space": (["display codes", "scene linear"], {"default": "display codes", "tooltip": "What the plate is in (declared, not detected). Levels are always display codes; a linear plate is encoded for the mask only and still composited in linear."}),
        }}

    def execute(self, plate, reconstruction, repair_highlights, highlight_level, repair_shadows, shadow_level,
                grow, feather, match_levels, plate_space="display codes"):
        require_image_bhwc(plate)
        require_image_bhwc(reconstruction)
        return clip_repair(plate, reconstruction, repair_highlights, highlight_level, repair_shadows,
                           shadow_level, int(grow), int(feather), match_levels, plate_space)


NODE_CLASS_MAPPINGS = {"NukeMax_ClipRepair": ClipRepair}
NODE_DISPLAY_NAME_MAPPINGS = {"NukeMax_ClipRepair": "Clip Repair (NukeMax)"}
