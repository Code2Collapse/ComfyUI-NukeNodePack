"""Plate-match tier (owner 2026-11-30, Varanasi R&D doc section 2, A4, B4, B6): make generated frames sit in the plate.

NukeMax_BorderRingColorMatch   measure the generator's colour shift ONLY on untouched background just outside the
                               subject and correct the whole frame (the body never biases the fit).
NukeMax_PlateGrainMatchMasked  measure the plate's grain on that ring and add matching grain INSIDE the subject only.
NukeMax_TwoShotPassComp        back-to-front two-shot composite with a foreground holdout (+ optional Poisson seam).
NukeMax_FlowWarpOrnamentComp   carry the plate's real ornaments onto a body that changed shape (optical flow).

All are linear float, unclamped (HDR-safe) unless a step says otherwise; alpha and extra AOV channels pass through on
the input's device. Reviewed adversarially by agy (Neon) twice on 2026-11-30; every finding is fixed and has a test.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..utils.resilience import resilient
from .._tensor_util import require_image_bhwc
from .._is_changed_util import hash_args_and_kwargs
from ._comp_linear import join_rgb_alpha, split_rgb_alpha
from .._interrupt_check import check as _c2c_check_interrupt

MIN_RING_PX = 200
SOFT = 0.01                     # any mask value above this counts as subject (soft feathered edges are subject)
LUMA = np.array([0.2126, 0.7152, 0.0722])


# ── shared helpers ────────────────────────────────────────────────────────────────────────────────────────────

def _np_rgb(image: torch.Tensor) -> np.ndarray:
    return image[..., :3].detach().float().cpu().numpy().astype(np.float64)


def _back(rgb: np.ndarray, like: torch.Tensor, alpha, extra) -> torch.Tensor:
    """RGB numpy -> tensor on the input's device / dtype, with its alpha and extra channels put back."""
    t = torch.from_numpy(rgb.astype(np.float32)).to(device=like.device, dtype=like.dtype)
    a = alpha.to(device=like.device, dtype=like.dtype) if alpha is not None else None
    e = extra.to(device=like.device, dtype=like.dtype) if extra is not None else None
    return join_rgb_alpha(t, a, e)


def _mask_like(mask, b: int, h: int, w: int) -> np.ndarray:
    m = mask.detach().float().cpu()
    if m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    elif m.ndim == 4 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim != 3:
        raise ValueError(f"A mask must be [frames, height, width]; got {tuple(mask.shape)}.")
    if m.shape[0] not in (1, b):
        raise ValueError(f"The mask has {m.shape[0]} frames but the images have {b}; give the same count "
                         "(or a single-frame mask).")
    if m.shape[0] == 1 and b > 1:
        m = m.expand(b, -1, -1)
    if tuple(m.shape[1:]) != (h, w):
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0).numpy().astype(np.float32)


def ring_from(mask: np.ndarray, inner_px: int, outer_px: int) -> np.ndarray:
    """[H,W] -> 1 on the untouched band just outside the subject: distance from the subject in (inner, inner+outer].
    Distance transform, so any ring width costs the same (no giant dilation kernel)."""
    outside = (mask <= SOFT).astype(np.uint8)
    if outside.all():
        return np.zeros_like(mask)
    d = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    return ((d > inner_px) & (d <= inner_px + outer_px)).astype(np.float32)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), max(0.05, float(sigma)))


def _feather(m: np.ndarray, px: float) -> np.ndarray:
    return np.clip(_blur(m, px / 2.0), 0.0, 1.0) if px > 0 else m


def _interp_params(params: list) -> list:
    """Missing (None) frames are linearly interpolated between found ones (held flat at the ends)."""
    known = [i for i, p in enumerate(params) if p is not None]
    arr = np.stack([params[i] for i in known])
    idx = np.arange(len(params))
    return list(np.stack([np.interp(idx, known, arr[:, j]) for j in range(arr.shape[1])], 1))


def _smooth(params: list, window: int) -> list:
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if w == 1 or len(params) < 2:
        return params
    arr = np.stack(params)
    half = w // 2
    pad = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    k = np.ones(w) / w
    return list(np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(arr.shape[1])], 1))


# ── colour spaces ─────────────────────────────────────────────────────────────────────────────────────────────

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return np.sign(x) * np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return np.sign(x) * np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


# Oklab (Bjorn Ottosson 2020, public-domain formulas); input is LINEAR sRGB / Rec.709
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1I, _M2I = np.linalg.inv(_M1), np.linalg.inv(_M2)


def to_oklab(rgb_linear: np.ndarray) -> np.ndarray:
    return np.cbrt(rgb_linear @ _M1.T) @ _M2.T                 # cbrt is defined for negatives (no NaN on HDR)


def from_oklab(lab: np.ndarray) -> np.ndarray:
    return ((lab @ _M2I.T) ** 3) @ _M1I.T


# ── Border-Ring Color Match ───────────────────────────────────────────────────────────────────────────────────

RIDGE = 1e-3                    # pull toward "no change" when the ring has little colour variety
GAIN_LIMITS = (0.5, 2.0)
CHROMA_EPS = 0.02               # Oklab a/b spread floor: a neutral ring must not blow up the ratio


def fit(mode: str, gen: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """gen, plate [N,3] (working space) -> parameter vector. Centred and ridge-regularised toward identity, with
    gains bounded, so a flat or one-colour ring cannot produce wild gains (agy review #4)."""
    mg, mp = gen.mean(0), plate.mean(0)
    gc, pc = gen - mg, plate - mp
    n = max(1, len(gen))
    if mode == "gain_offset":
        out = []
        for c in range(3):
            var = float((gc[:, c] ** 2).sum()) / n
            cov = float((gc[:, c] * pc[:, c]).sum()) / n
            a = float(np.clip((cov + RIDGE) / (var + RIDGE), *GAIN_LIMITS))
            out.extend([a, float(mp[c] - a * mg[c])])
        return np.asarray(out)
    if mode == "affine_rgb":
        G = gc.T @ gc / n + RIDGE * np.eye(3)
        D = gc.T @ (pc - gc) / n                              # solve for M - I (shrinks toward identity)
        M = np.eye(3) + np.linalg.solve(G, D)
        w, v = np.linalg.eigh((M + M.T) / 2)
        if w.min() < GAIN_LIMITS[0] or w.max() > GAIN_LIMITS[1]:
            M = v @ np.diag(np.clip(w, *GAIN_LIMITS)) @ v.T + (M - M.T) / 2
        t = mp - mg @ M
        return np.concatenate([M.reshape(-1), t])
    if mode == "oklab_chroma":
        g, p = to_oklab(gen), to_oklab(plate)
        out = []
        for c in (1, 2):
            out.extend([g[:, c].mean(), g[:, c].std() + CHROMA_EPS, p[:, c].mean(), p[:, c].std() + CHROMA_EPS])
        return np.asarray(out)
    raise ValueError(f"unknown mode {mode!r}")


def apply(mode: str, params: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """rgb [...,3] in the working space -> matched, no clamp."""
    flat = rgb.reshape(-1, 3)
    if mode == "gain_offset":
        out = flat * params[0::2] + params[1::2]
    elif mode == "affine_rgb":
        out = flat @ params[:9].reshape(3, 3) + params[9:]
    else:
        lab = to_oklab(flat)
        damp = np.clip(lab[:, 0] / 0.2, 0.0, 1.0)              # no chroma shift into blacks (L -> 0)
        for k, c in enumerate((1, 2)):
            gm, gs, pm, ps = params[4 * k: 4 * k + 4]
            moved = (lab[:, c] - gm) * (ps / gs) + pm
            lab[:, c] = lab[:, c] + damp * (moved - lab[:, c])
        out = from_oklab(lab)
    return out.reshape(rgb.shape)


@resilient
class BorderRingColorMatch:
    DESCRIPTION = ("Match a generated frame to its plate by measuring the colour shift ONLY on a ring of untouched "
                   "background just outside the subject (the body never biases the fit), then correcting the whole "
                   "frame. gain_offset, affine_rgb, or oklab_chroma (fixes a tint without touching luminance). "
                   "Regularised toward 'no change', temporally smoothed, unclamped.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("matched", "ring_mask", "stats")
    OUTPUT_TOOLTIPS = ("The generated frames corrected to the plate (alpha and AOVs preserved).",
                       "The ring the colour was measured on (check it sits on untouched background).",
                       "Per-frame fit: ring pixel count and the mean error before / after on the ring.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plate": ("IMAGE", {"tooltip": "The original plate (or the crop the generator received)."}),
            "generated": ("IMAGE", {"tooltip": "The decoded generator output, same size and frame count."}),
            "mask": ("MASK", {"tooltip": "The subject (what was regenerated). The ring is measured OUTSIDE it."}),
            "mode": (["gain_offset", "affine_rgb", "oklab_chroma"], {"default": "affine_rgb",
                     "tooltip": "gain_offset: per channel; affine_rgb: 3x3 + offset (cross-channel casts); "
                                "oklab_chroma: colour only, luminance untouched."}),
            "inner_px": ("INT", {"default": 6, "min": 0, "max": 256,
                                 "tooltip": "Gap between the subject edge and the ring (skips the blended seam)."}),
            "outer_px": ("INT", {"default": 48, "min": 4, "max": 512, "tooltip": "Ring width in pixels."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "Blend between the generated frame (0) and the fully matched one (1)."}),
            "temporal_smooth": ("INT", {"default": 5, "min": 1, "max": 31, "step": 2,
                                        "tooltip": "Frames averaged in the fit (1 = per frame)."}),
        }, "optional": {
            "colorspace": (["linear", "srgb_display"], {"default": "linear",
                           "tooltip": "What the images hold. NukeMax works in linear; a generator's decode is usually "
                                      "display sRGB (doc B4). The fit runs in linear either way."}),
        }}

    def execute(self, plate, generated, mask, mode, inner_px, outer_px, strength, temporal_smooth,
                colorspace="linear"):
        require_image_bhwc(plate)
        require_image_bhwc(generated)
        if plate.shape[:3] != generated.shape[:3]:
            raise ValueError(f"plate {tuple(plate.shape[:3])} and generated {tuple(generated.shape[:3])} must have "
                             "the same frames, height and width (crop / resize them first).")
        b, h, w = generated.shape[:3]
        m = _mask_like(mask, b, h, w)
        _rgb, g_alpha, g_extra = split_rgb_alpha(generated)
        gn, pn = _np_rgb(generated), _np_rgb(plate)
        if colorspace == "srgb_display":
            gn, pn = srgb_to_linear(gn), srgb_to_linear(pn)
        rings = np.stack([ring_from(m[t], int(inner_px), int(outer_px)) for t in range(b)])
        params, info = [], []
        for t in range(b):
            sel = rings[t] > 0.5
            src = "ring"
            if sel.sum() < MIN_RING_PX:
                sel, src = m[t] <= SOFT, "background"
            if sel.sum() < MIN_RING_PX:
                params.append(None)
                info.append({"frame": t, "pixels": int(sel.sum()), "from": "held"})
                continue
            gs, ps = gn[t][sel], pn[t][sel]
            pr = fit(mode, gs, ps)
            params.append(pr)
            info.append({"frame": t, "pixels": int(sel.sum()), "from": src,
                         "error_before": round(float(np.abs(gs - ps).mean()), 5)})
        if not any(p is not None for p in params):
            raise ValueError("No frame has enough untouched background around the subject to measure the colour "
                             f"(needs {MIN_RING_PX}+ pixels). Lower inner_px, raise outer_px, or check the mask.")
        final = _smooth(_interp_params(params), temporal_smooth)
        out = np.empty_like(gn)
        s = float(strength)
        for t in range(b):
            out[t] = gn[t] + s * (apply(mode, final[t], gn[t]) - gn[t])
            sel = rings[t] > 0.5
            if info[t].get("from") != "held" and sel.sum() >= MIN_RING_PX:
                info[t]["error_after"] = round(float(np.abs(out[t][sel] - pn[t][sel]).mean()), 5)
        if colorspace == "srgb_display":
            out = linear_to_srgb(out)
        return (_back(out, generated, g_alpha, g_extra), torch.from_numpy(rings).to(generated.device),
                json.dumps({"mode": mode, "colorspace": colorspace, "frames": info}))


# ── Plate Grain Match, Masked ─────────────────────────────────────────────────────────────────────────────────

NLF_BINS = 8
GRAIN_CORR = 0.75               # share of grain common to R, G and B (film / sensor grain is mostly luminance)


def noise_level_function(plate: np.ndarray, sel: np.ndarray, hp_sigma: float = 2.0):
    """Grain per channel vs luminance, on `sel`: robust (1.4826 * MAD) on LOW-GRADIENT pixels of the high-pass, so
    edges and texture are not counted as grain (agy review #7). -> (bin centres [K], sigma [K,3]) or None."""
    resid = plate - _blur(plate, hp_sigma)
    gray = (plate @ LUMA).astype(np.float32)
    grad = np.hypot(cv2.Sobel(_blur(gray, 1.0), cv2.CV_32F, 1, 0), cv2.Sobel(_blur(gray, 1.0), cv2.CV_32F, 0, 1))
    sel = sel & (grad <= np.percentile(grad[sel], 60)) if sel.sum() else sel
    if sel.sum() < 60:
        return None
    lum, r = gray[sel], resid[sel]
    lo, hi = float(np.percentile(lum, 1)), float(np.percentile(lum, 99))
    edges = np.linspace(lo, hi if hi > lo else lo + 1e-3, NLF_BINS + 1)
    idx = np.clip(np.digitize(lum, edges) - 1, 0, NLF_BINS - 1)
    centres, sig = [], []
    for k in range(NLF_BINS):
        hit = idx == k
        if hit.sum() >= 30:
            d = r[hit]
            centres.append(float(lum[hit].mean()))
            sig.append(1.4826 * np.median(np.abs(d - np.median(d, 0)), 0))
    if not centres:
        return None
    return np.asarray(centres), np.asarray(sig)


def grain_sigma_at(lum: np.ndarray, nlf) -> np.ndarray:
    """Interpolate the NLF between bin centres (no banding) -> [H,W,3]."""
    centres, sig = nlf
    return np.stack([np.interp(lum, centres, sig[:, c]) for c in range(3)], -1)


@resilient
class PlateGrainMatchMasked:
    DESCRIPTION = ("Re-grain a generated subject to match the camera plate: the plate's grain (per channel and "
                   "brightness, measured robustly on smooth ring pixels) is added INSIDE the mask only, fresh every "
                   "frame and mostly common to R, G, B like real grain - the background keeps its own grain, never "
                   "doubled. Linear float, no clamp.")
    CATEGORY = "NukeMax/PlateTools"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("grained", "grain_only", "nlf_report")
    OUTPUT_TOOLTIPS = ("The comp with matched grain inside the mask.",
                       "The grain that was added (centred on 0; view with an offset).",
                       "Measured grain strength per brightness band and channel.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plate": ("IMAGE", {"tooltip": "The camera plate the grain is measured from (one frame or every frame)."}),
            "comp": ("IMAGE", {"tooltip": "The composite whose subject lacks grain (same size as the plate)."}),
            "mask": ("MASK", {"tooltip": "Where grain is added (the generated subject)."}),
            "ring_inner_px": ("INT", {"default": 6, "min": 0, "max": 256,
                                      "tooltip": "Gap between the subject and the measuring ring."}),
            "ring_outer_px": ("INT", {"default": 64, "min": 8, "max": 512, "tooltip": "Measuring ring width."}),
            "grain_size": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 4.0, "step": 0.05,
                                     "tooltip": "Clump size of the added grain in pixels (0 = single-pixel). Match it "
                                                "by eye against the plate - it is not estimated."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                                   "tooltip": "Multiplier on the measured grain strength."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1,
                             "tooltip": "Grain pattern seed (every frame gets its own stream from it)."}),
        }}

    def execute(self, plate, comp, mask, ring_inner_px, ring_outer_px, grain_size, strength, seed):
        require_image_bhwc(plate)
        require_image_bhwc(comp)
        if plate.shape[1:3] != comp.shape[1:3]:
            raise ValueError("plate and comp must have the same height and width.")
        b, h, w = comp.shape[:3]
        pb = plate.shape[0]
        if pb not in (1, b):
            raise ValueError(f"plate has {pb} frames, comp has {b}; give the same count (or one plate frame).")
        m = _mask_like(mask, b, h, w)
        _rgb, c_alpha, c_extra = split_rgb_alpha(comp)
        cn, pn = _np_rgb(comp), _np_rgb(plate)
        nlfs = []
        for t in range(b):
            _c2c_check_interrupt()
            p = pn[0 if pb == 1 else t]
            sel = ring_from(m[t], int(ring_inner_px), int(ring_outer_px)) > 0.5
            if sel.sum() < MIN_RING_PX:
                sel = m[t] <= SOFT
            nlfs.append(noise_level_function(p, sel) if sel.sum() >= MIN_RING_PX else None)
        good = [i for i, x in enumerate(nlfs) if x is not None]
        if not good:
            raise ValueError(f"No frame has enough plate around the subject to measure grain (needs {MIN_RING_PX}+ "
                             "pixels). Widen the ring or check the mask.")
        # temporal: average each frame's grain curve with its neighbours' on a common luminance axis (no pumping)
        axis = np.linspace(min(nlfs[i][0].min() for i in good), max(nlfs[i][0].max() for i in good), 16)
        curves = [np.stack([np.interp(axis, nlfs[i][0], nlfs[i][1][:, c]) for c in range(3)], 1).reshape(-1)
                  if nlfs[i] is not None else None for i in range(b)]
        curves = _smooth(_interp_params(curves), 5)
        out, grain_img, rep = np.empty_like(cn), np.zeros_like(cn), []
        for t in range(b):
            _c2c_check_interrupt()
            sig_curve = curves[t].reshape(16, 3)
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), t]))
            common = rng.standard_normal((h, w, 1))
            own = rng.standard_normal((h, w, 3))
            n = (np.sqrt(GRAIN_CORR) * common + np.sqrt(1 - GRAIN_CORR) * own).astype(np.float32)
            if grain_size > 0:
                n = _blur(n, grain_size)
                n /= max(1e-6, float(n.std()))
            sig = grain_sigma_at(cn[t] @ LUMA, (axis, sig_curve))
            g = n * sig * float(strength) * m[t][..., None]
            grain_img[t] = g
            out[t] = cn[t] + g
            rep.append({"frame": t, "measured": nlfs[t] is not None,
                        "sigma_mid": [round(float(v), 5) for v in sig_curve[8]]})
        return (_back(out, comp, c_alpha, c_extra),
                torch.from_numpy(grain_img.astype(np.float32)).to(device=comp.device, dtype=comp.dtype),
                json.dumps({"frames": rep}))


# ── Two-Shot Pass Comp ────────────────────────────────────────────────────────────────────────────────────────

def poisson_blend(dst: np.ndarray, src: np.ndarray, matte: np.ndarray) -> np.ndarray | None:
    """OpenCV seamless clone of src into dst over matte, done in display sRGB (8-bit operator; linear 8-bit would
    crush shadows). None on HDR input or a region too small / touching nothing."""
    if dst.min() < 0 or dst.max() > 1 or src.min() < 0 or src.max() > 1:
        return None
    hard = (matte > 0.5).astype(np.uint8) * 255
    hard[[0, -1], :] = 0
    hard[:, [0, -1]] = 0                                       # seamlessClone needs the region inside the frame
    ys, xs = np.nonzero(hard)                                  # recomputed AFTER the border clear (agy review #6)
    if len(ys) < 16:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    center = (int(x0 + (x1 - x0 + 1) // 2), int(y0 + (y1 - y0 + 1) // 2))   # matches seamlessClone's w // 2
    enc = lambda x: np.clip(linear_to_srgb(x) * 255.0, 0, 255).round().astype(np.uint8)  # noqa: E731
    try:
        out = cv2.seamlessClone(enc(src), enc(dst), hard, center, cv2.NORMAL_CLONE)
    except cv2.error:
        return None
    return srgb_to_linear(out.astype(np.float64) / 255.0)


@resilient
class TwoShotPassComp:
    DESCRIPTION = ("Back-to-front two-shot composite (Varanasi doc section 2): pass 1 = the BACKGROUND character, "
                   "pass 2 = the FOREGROUND character over it (pass 1 is held out under pass 2). With only pass2_mask "
                   "it gives pass 1's held-out matte for a separate comp. Optional Poisson seam blend (doc: 30-45 %), "
                   "skipped on HDR frames. Linear float otherwise.")
    CATEGORY = "NukeMax/PlateTools"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("composite", "combined_matte", "pass1_holdout", "report")
    OUTPUT_TOOLTIPS = ("Plate with both characters composited back-to-front.",
                       "Union of both characters' mattes (over operator).",
                       "Pass 1's matte after the foreground holdout (what pass 1 really shows).",
                       "Which frames / passes used the Poisson seam blend, and why others did not.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plate": ("IMAGE", {"tooltip": "The original plate."}),
            "pass1_image": ("IMAGE", {"tooltip": "Pass 1 render (the BACKGROUND character), full frame."}),
            "pass1_mask": ("MASK", {"tooltip": "Pass 1 character's matte."}),
            "feather_px": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 64.0, "step": 0.5,
                                     "tooltip": "Edge feather of both mattes (px)."}),
            "poisson_mix": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "Share of a Poisson (seamless clone) blend mixed in to melt exposure "
                                                 "seams; doc: 0.30-0.45. 0 = plain feathered over."}),
        }, "optional": {
            "pass2_image": ("IMAGE", {"tooltip": "Pass 2 render (the FOREGROUND character), full frame."}),
            "pass2_mask": ("MASK", {"tooltip": "Pass 2 character's matte; pass 1 is held out under it."}),
        }}

    def execute(self, plate, pass1_image, pass1_mask, feather_px, poisson_mix, pass2_image=None, pass2_mask=None):
        for img in (plate, pass1_image) + ((pass2_image,) if pass2_image is not None else ()):
            require_image_bhwc(img)
            if img.shape[:3] != plate.shape[:3]:
                raise ValueError("plate and the pass images must have the same frames, height and width.")
        if pass2_image is not None and pass2_mask is None:
            raise ValueError("pass2_image needs pass2_mask (its matte) together with it.")
        b, h, w = plate.shape[:3]
        m1 = _mask_like(pass1_mask, b, h, w)
        m2 = _mask_like(pass2_mask, b, h, w) if pass2_mask is not None else np.zeros_like(m1)
        _rgb, p_alpha, p_extra = split_rgb_alpha(plate)
        pl, i1 = _np_rgb(plate), _np_rgb(pass1_image)
        i2 = _np_rgb(pass2_image) if pass2_image is not None else None
        out = np.empty_like(pl)
        hold1 = np.empty_like(m1)
        combined = np.empty_like(m1)
        notes = []
        mix = float(poisson_mix)
        for t in range(b):
            _c2c_check_interrupt()
            f1, f2 = _feather(m1[t], feather_px), _feather(m2[t], feather_px)
            # pass 1 over the plate with ITS OWN matte, then pass 2 over that: the holdout is applied once, by the
            # over (agy review #1: applying (1 - f2) to pass 1 as well leaked plate on the overlap edge)
            c1 = pl[t] * (1.0 - f1[..., None]) + i1[t] * f1[..., None]
            if mix > 0:
                pz = poisson_blend(pl[t], i1[t], m1[t])
                notes.append({"frame": t, "pass": 1, "poisson": pz is not None})
                if pz is not None:
                    c1 = c1 * (1.0 - mix) + (pl[t] * (1.0 - f1[..., None]) + pz * f1[..., None]) * mix
            c = c1
            if i2 is not None:
                c = c1 * (1.0 - f2[..., None]) + i2[t] * f2[..., None]
                if mix > 0:
                    pz = poisson_blend(c1, i2[t], m2[t])
                    notes.append({"frame": t, "pass": 2, "poisson": pz is not None})
                    if pz is not None:
                        c = c * (1.0 - mix) + (c1 * (1.0 - f2[..., None]) + pz * f2[..., None]) * mix
            out[t] = c
            hold1[t] = f1 * (1.0 - f2)
            combined[t] = f1 + f2 - f1 * f2                    # the over operator on the mattes
        dev = plate.device
        return (_back(out, plate, p_alpha, p_extra), torch.from_numpy(np.clip(combined, 0, 1)).to(dev),
                torch.from_numpy(hold1).to(dev), json.dumps({"poisson_mix": mix, "frames": notes}))


# ── Flow-Warp Ornament Comp ───────────────────────────────────────────────────────────────────────────────────

def dis_flow(src_gray: np.ndarray, dst_gray: np.ndarray, preset: str) -> np.ndarray:
    """Dense flow dst -> src (OpenCV DIS, no weights): for every dst pixel, where it came from in src. [H,W,2]."""
    p = {"fast": cv2.DISOPTICAL_FLOW_PRESET_FAST, "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
         "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST}[preset]
    dis = cv2.DISOpticalFlow_create(p)
    enc = lambda x: np.clip(linear_to_srgb(np.clip(x, 0, None)) * 255.0, 0, 255).astype(np.uint8)  # noqa: E731
    return dis.calc(enc(dst_gray), enc(src_gray), None)


def backward_warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


@resilient
class FlowWarpOrnamentComp:
    DESCRIPTION = ("Moved-geometry ornaments (Varanasi doc A4, scenario 2): beads / threads / wounds sat on a body "
                   "that changed shape, so pasting the original pixels back gives double or floating beads. Dense "
                   "optical flow (OpenCV DIS, no weights) from the generated frame back to the plate carries the "
                   "ORIGINAL ornament pixels and matte onto the new body, with an optional soft contact shadow. Large "
                   "shape changes can exceed what flow follows: check flow_vis.")
    CATEGORY = "NukeMax/PlateTools"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("composited", "warped_mask", "flow_vis")
    OUTPUT_TOOLTIPS = ("Generated frame with the original ornaments warped onto it.",
                       "The ornament matte after the warp (where they now are).",
                       "Flow magnitude (bright = large motion) - check it follows the body.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plate": ("IMAGE", {"tooltip": "The original plate (with the real ornaments)."}),
            "generated": ("IMAGE", {"tooltip": "The regenerated body (ornaments missing or wrong), same size."}),
            "ornament_mask": ("MASK", {"tooltip": "Ornaments on the PLATE (beads, threads, wounds)."}),
            "flow_quality": (["medium", "fast", "ultrafast"], {"default": "medium",
                             "tooltip": "OpenCV DIS preset: medium is the most accurate."}),
            "feather_px": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 16.0, "step": 0.5,
                                     "tooltip": "Edge feather of the warped ornament matte (doc: 2-4)."}),
            "shadow_strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                                          "tooltip": "Soft contact shadow under the ornaments (0 = none)."}),
            "shadow_px": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 32.0, "step": 0.5,
                                    "tooltip": "Shadow softness and downward offset in pixels."}),
        }}

    def execute(self, plate, generated, ornament_mask, flow_quality, feather_px, shadow_strength, shadow_px):
        require_image_bhwc(plate)
        require_image_bhwc(generated)
        if plate.shape[:3] != generated.shape[:3]:
            raise ValueError("plate and generated must have the same frames, height and width.")
        b, h, w = generated.shape[:3]
        om = _mask_like(ornament_mask, b, h, w)
        _rgb, g_alpha, g_extra = split_rgb_alpha(generated)
        gn, pn = _np_rgb(generated), _np_rgb(plate)
        out, wm, vis = np.empty_like(gn), np.empty_like(om), np.empty_like(gn)
        for t in range(b):
            _c2c_check_interrupt()
            flow = dis_flow(pn[t] @ LUMA, gn[t] @ LUMA, flow_quality)
            orn = backward_warp(pn[t], flow)
            m = np.clip(backward_warp(om[t], flow), 0.0, 1.0)
            a = _feather(m, feather_px)[..., None]
            base = gn[t]
            if shadow_strength > 0:
                k = int(round(shadow_px))
                sh = np.roll(_blur(m, shadow_px), k, axis=0)
                if k > 0:
                    sh[:k] = 0
                base = base * (1.0 - float(shadow_strength) * np.clip(sh, 0, 1)[..., None])
            out[t] = base * (1.0 - a) + orn * a
            wm[t] = m
            mag = np.linalg.norm(flow, axis=2)
            vis[t] = np.repeat((mag / max(1e-6, float(mag.max())))[..., None], 3, 2)
        dev = generated.device
        return (_back(out, generated, g_alpha, g_extra), torch.from_numpy(wm).to(dev),
                torch.from_numpy(vis.astype(np.float32)).to(dev))


NODE_CLASS_MAPPINGS = {"NukeMax_BorderRingColorMatch": BorderRingColorMatch,
                       "NukeMax_PlateGrainMatchMasked": PlateGrainMatchMasked,
                       "NukeMax_TwoShotPassComp": TwoShotPassComp,
                       "NukeMax_FlowWarpOrnamentComp": FlowWarpOrnamentComp}
NODE_DISPLAY_NAME_MAPPINGS = {"NukeMax_BorderRingColorMatch": "Border-Ring Color Match (NukeMax)",
                              "NukeMax_PlateGrainMatchMasked": "Plate Grain Match, Masked (NukeMax)",
                              "NukeMax_TwoShotPassComp": "Two-Shot Pass Comp (NukeMax)",
                              "NukeMax_FlowWarpOrnamentComp": "Flow-Warp Ornament Comp (NukeMax)"}
