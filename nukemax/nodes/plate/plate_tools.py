"""
Plate-tools nodes (C2C):
  - GrainMatchMEC: Extract grain spectrum from a reference plate and re-apply
    it to a clean image so synthetic content matches the source plate.
  - PlateStabilizerMEC: Affine-stabilize a video batch to its first frame
    using cv2 ORB feature matching when available, else falls back to
    cross-correlation translation.
  - CleanPlateExtractorMEC: Median across a batch (with optional mask
    exclusion) to produce a clean plate.
  - DifferenceMatteMEC: Per-pixel difference between two images → MASK.

cv2 is optional; degraded fallbacks are provided.
"""

from __future__ import annotations
from ... import _interrupt_check as _IC

import json
import logging

import torch

from ... import _progress as _PB
from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._tensor_util import reflect_pad
logger = logging.getLogger("MEC.PlateTools")


def _try_cv2():
    try:
        import cv2  # type: ignore[import-not-found]
        return cv2
    except ImportError:
        return None


# ──────────────────────────────────────────────────────────────────────
#  GrainMatch (FFT-based)
# ──────────────────────────────────────────────────────────────────────

def _luma(t: torch.Tensor) -> torch.Tensor:
    return 0.2126 * t[..., 0] + 0.7152 * t[..., 1] + 0.0722 * t[..., 2]


def _denoise_box(t: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Cheap NCHW box-filter denoiser. t: [B,H,W,C]."""
    if k <= 1:
        return t
    pad = k // 2
    x = t.permute(0, 3, 1, 2)
    weight = torch.ones(x.shape[1], 1, k, k, device=x.device, dtype=x.dtype) / (k * k)
    x = reflect_pad(x, (pad, pad, pad, pad))
    x = torch.nn.functional.conv2d(x, weight, groups=x.shape[1])
    return x.permute(0, 2, 3, 1)


def _grain_without_edges(grain: torch.Tensor, k: int, gen: torch.Generator) -> tuple[torch.Tensor, float]:
    """*grain* [B,H,W,C] with the picture detail (edges, texture) taken out, and the share of pixels replaced.

    Reference minus blur also holds every edge. A pixel counts as picture where the residual around it is clearly
    stronger than in the quiet part of the same frame; it gets grain from another, quiet place of that frame."""
    out, replaced = grain.clone(), 0.0
    H, W = grain.shape[1:3]
    for i in range(grain.shape[0]):
        _IC.check()
        g = grain[i]
        rms = _denoise_box((g * g).mean(-1, keepdim=True)[None], k)[0, ..., 0].clamp(min=0).sqrt()
        quiet = float(torch.quantile(rms.flatten()[:: max(1, rms.numel() // 1_000_000)].float(), 0.25))
        hit = (rms > 1.6 * quiet)
        replaced += float(hit.float().mean()) / grain.shape[0]
        todo = hit.clone()
        for _ in range(24):
            if not bool(todo.any()):
                break
            dy, dx = (int(torch.randint(0, n, (1,), generator=gen)) for n in (H, W))
            ok = todo & ~torch.roll(hit, (dy, dx), (0, 1))
            out[i][ok] = torch.roll(g, (dy, dx), (0, 1))[ok]
            todo &= ~ok
        out[i][todo] = 0.0                                # no quiet place found: no grain rather than an edge
    return out, replaced


@resilient
class GrainMatchMEC:
    """Extract grain noise from ``reference`` and add it to ``target``.

    Grain estimate = reference - denoise(reference). The grain is rescaled
    to ``intensity`` and added to ``target``. If the reference has multiple
    frames, a random frame is sampled for each target frame so the result
    is temporally non-static.
    """


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference": ("IMAGE", {"tooltip": "Reference plate whose grain will be sampled."}),
                "target": ("IMAGE", {"tooltip": "Clean image batch to receive the matched grain."}),
            },
            "optional": {
                "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip": "Multiplier on the extracted grain before adding to the target."}),
                "denoise_kernel": ("INT", {"default": 5, "min": 3, "max": 15, "step": 2, "tooltip": "Box-filter kernel size used to estimate denoise(reference); odd values only."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "tooltip": "Seed controlling which reference frame is sampled per target frame."}),
                "protect_edges": ("BOOLEAN", {"default": False, "tooltip": "Off: grain = reference minus its blur, which also copies the reference's edges and texture onto the target. On: those places get grain from a flat part of the same reference frame instead. Turn it on when outlines of the reference show up in the result. Needs some flat area in the reference; areas that are much grainier than the rest count as detail."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info_json")
    OUTPUT_TOOLTIPS = ("Target image batch with reference grain re-applied.", "JSON metadata describing grain std and parameters used.")
    FUNCTION = "match"
    CATEGORY = "C2C/PlateTools"
    DESCRIPTION = "Extract grain from a reference plate and re-apply it to target."

    def match(
        self, reference: torch.Tensor, target: torch.Tensor,
        intensity: float = 1.0, denoise_kernel: int = 5, seed: int = 0,
        protect_edges: bool = False,
    ):
        require_image_bhwc(reference, "reference")
        require_image_bhwc(target, "target")
        ref = reference
        if ref.shape[1:3] != target.shape[1:3]:
            x = ref.permute(0, 3, 1, 2)
            x = torch.nn.functional.interpolate(
                x, size=target.shape[1:3], mode="bilinear", align_corners=False,
            )
            ref = x.permute(0, 2, 3, 1)
        # Force odd kernel
        k = max(3, int(denoise_kernel) | 1)
        denoised = _denoise_box(ref, k)
        grain = ref - denoised
        grain_std = float(grain.std().item())
        # Per-target-frame, sample a random reference frame
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        B = target.shape[0]
        idx = torch.randint(0, ref.shape[0], (B,), generator=gen)
        sampled = grain[idx]
        info = {"grain_std": grain_std, "intensity": intensity, "denoise_kernel": k}
        if protect_edges:
            used, inv = torch.unique(idx, return_inverse=True)
            clean, share = _grain_without_edges(grain[used], k, gen)
            sampled = clean[inv]
            info.update(grain_std=float(clean.std().item()), protect_edges=True, replaced_share=round(share, 4))
        out = target + intensity * sampled     # L9.39: grain on linear float, no clamp
        return (out, json.dumps(info))


# ──────────────────────────────────────────────────────────────────────
#  PlateStabilizer
# ──────────────────────────────────────────────────────────────────────

def _phase_correlate_shift(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Translation-only fallback: integer shift via FFT phase correlation.

    a, b: 2D float tensors of equal HxW. Returns (dy, dx) that aligns b → a.
    """
    A = torch.fft.fft2(a)
    B = torch.fft.fft2(b)
    R = A * B.conj()
    R = R / (R.abs() + 1e-8)
    r = torch.fft.ifft2(R).real
    H, W = r.shape
    flat = r.flatten().argmax().item()
    py, px = flat // W, flat % W
    if py > H // 2:
        py -= H
    if px > W // 2:
        px -= W
    return float(py), float(px)


def _warp_translate(img: torch.Tensor, dy: float, dx: float) -> torch.Tensor:
    """Translate IMAGE [H,W,C] by (dy, dx) pixels via affine_grid."""
    H, W = img.shape[:2]
    theta = torch.tensor(
        [[1.0, 0.0, -2.0 * dx / max(W - 1, 1)],
         [0.0, 1.0, -2.0 * dy / max(H - 1, 1)]],
        device=img.device, dtype=img.dtype,
    ).unsqueeze(0)
    grid = torch.nn.functional.affine_grid(theta, [1, img.shape[-1], H, W], align_corners=True)
    x = img.permute(2, 0, 1).unsqueeze(0)
    out = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.squeeze(0).permute(1, 2, 0)


# L7.11 slice 6 helpers: estimate a frame->frame0 similarity per frame, optionally smooth the camera path, warp in float.

def _detect_view(images: torch.Tensor, tonemap: str) -> torch.Tensor:
    """Tone-mapped COPY of the batch for detection only; [B,H,W,C] in [0,1]. Never used for output."""
    x = images[..., :3].clamp(min=0.0)
    if tonemap == "reinhard":
        return x / (1.0 + x)
    if tonemap == "log":
        y = torch.log1p(x)
        return y / y.max().clamp(min=1e-6)
    return x.clamp(max=1.0)


def _estimate_mats(det: torch.Tensor, max_features: int, cv2):
    """Return (list of 2x3 float64 frame->frame0 matrices or None, backend)."""
    import numpy as np
    B = det.shape[0]
    mats = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])]
    if cv2 is None:
        ref = _luma(det[0])
        for i in _PB.track(range(1, B), None, "PlateTools"):
            _IC.check()
            dy, dx = _phase_correlate_shift(ref, _luma(det[i]))
            # _warp_translate(img, dy, dx) samples at p - (dx, dy): forward map p -> p + (dx, dy)
            mats.append(np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]]))
        return mats, "fft_translate"
    to8 = lambda t: cv2.cvtColor((t.cpu().numpy() * 255.0).clip(0, 255).astype("uint8"), cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=int(max_features))
    kp1, des1 = orb.detectAndCompute(to8(det[0]), None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for i in _PB.track(range(1, B), None, "PlateTools"):
        _IC.check()
        kp2, des2 = orb.detectAndCompute(to8(det[i]), None)
        mat = None
        if des1 is not None and des2 is not None and len(kp2) >= 4:
            matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:50]
            if len(matches) >= 4:
                src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                mat, _ = cv2.estimateAffinePartial2D(dst, src, method=cv2.RANSAC)
        mats.append(None if mat is None else mat.astype("float64"))
    return mats, "orb"


def _smooth_path(mats, sigma: float):
    """Gaussian-smooth the 6 matrix entries over time (edge-replicated). Similarity stays near-similarity."""
    import numpy as np
    arr = np.stack([m.reshape(-1) for m in mats], 0)  # [B,6]
    B = arr.shape[0]
    rad = max(1, int(round(3.0 * sigma)))
    t = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-(t * t) / (2.0 * sigma * sigma))
    k /= k.sum()
    idx = np.clip(np.arange(B)[:, None] + t.astype(int)[None, :], 0, B - 1)
    sm = (arr[idx] * k[None, :, None]).sum(1)
    return [r.reshape(2, 3) for r in sm]


def _compose(a, b):
    """2x3 affine a after b."""
    import numpy as np
    A = np.vstack([a, [0.0, 0.0, 1.0]])
    Bm = np.vstack([b, [0.0, 0.0, 1.0]])
    return (A @ Bm)[:2]


def _invert(a):
    import numpy as np
    return np.linalg.inv(np.vstack([a, [0.0, 0.0, 1.0]]))[:2]


def _warp_affine_float(img: torch.Tensor, mat) -> torch.Tensor:
    """Warp float [H,W,C] by a forward 2x3 pixel matrix (out(p') = in(M^-1 p')), border reflect, no clamp."""
    H, W = img.shape[:2]
    inv = torch.tensor(_invert(mat), dtype=torch.float64)
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
    sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
    grid = torch.stack([2.0 * sx / max(W - 1, 1) - 1.0, 2.0 * sy / max(H - 1, 1) - 1.0], -1)
    grid = grid.to(device=img.device, dtype=img.dtype).unsqueeze(0)
    x = img.permute(2, 0, 1).unsqueeze(0)
    out = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
    return out.squeeze(0).permute(1, 2, 0)


def _rebase_to_reference(mats, ref: int):
    """frame->frame0 matrices -> frame->frame[ref] matrices (inv(M_ref) after M_i)."""
    if ref == 0:
        return mats
    inv_ref = _invert(mats[ref])
    return [_compose(inv_ref, m) for m in mats]


def _restrict_components(c, H: int, W: int, translate: bool, rotate: bool, scale: bool):
    """Keep only the chosen parts of a similarity correction, decomposed about the image centre."""
    import numpy as np
    if translate and rotate and scale:
        return c
    a, b = float(c[0, 0]), float(c[1, 0])
    s = float(np.hypot(a, b)) or 1.0
    th = float(np.arctan2(b, a))
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    moved = c @ np.array([cx, cy, 1.0])
    tx, ty = (moved[0] - cx, moved[1] - cy) if translate else (0.0, 0.0)
    s = s if scale else 1.0
    th = th if rotate else 0.0
    ca, sa = s * np.cos(th), s * np.sin(th)
    # rotate/scale about the centre, then translate
    return np.array([[ca, -sa, cx - ca * cx + sa * cy + tx],
                     [sa, ca, cy - sa * cx - ca * cy + ty]], dtype=np.float64)


def _stabilize_v2(images: torch.Tensor, max_features: int, mode: str, sigma: float, tonemap: str, cv2,
                  reference_frame: int = 0, translate: bool = True, rotate: bool = True, scale: bool = True):
    import numpy as np
    det = _detect_view(images, tonemap)
    mats, backend = _estimate_mats(det, max_features, cv2)
    failed = [i for i, m in enumerate(mats) if m is None]
    # failed frames borrow the nearest valid estimate (they are still warped, so the path has no hole)
    for i in failed:
        j = min((k for k in range(len(mats)) if mats[k] is not None), key=lambda k: abs(k - i))
        mats[i] = mats[j]
    ref = int(min(max(int(reference_frame), 0), len(mats) - 1))
    mats = _rebase_to_reference(mats, ref)  # smooth mode is invariant to this (linear smoothing commutes)
    if mode == "smooth":
        sm = _smooth_path(mats, max(0.5, sigma))
        corr = [_compose(_invert(s), m) for s, m in zip(sm, mats)]
    else:
        corr = mats
    H, W = images.shape[1], images.shape[2]
    corr = [_restrict_components(c, H, W, translate, rotate, scale) for c in corr]
    out = []
    for i in range(images.shape[0]):
        _IC.check()
        c = corr[i]
        out.append(images[i] if np.allclose(c, [[1, 0, 0], [0, 1, 0]], atol=1e-9) else _warp_affine_float(images[i], c))
    info = {"backend": backend, "mode": mode, "detection_tonemap": tonemap, "smoothing_frames": sigma,
            "failed_frames": failed, "reference_frame": ref,
            "components": {"translate": translate, "rotate": rotate, "scale": scale},
            "corrections": [{"frame": i, "dx": round(float(c[0, 2]), 4), "dy": round(float(c[1, 2]), 4),
                             "matrix": [[round(float(v), 8) for v in row] for row in c]}
                            for i, c in enumerate(corr)]}
    return (torch.stack(out, 0), json.dumps(info))


@resilient
class PlateStabilizerMEC:
    """Affine-stabilize a video batch to its first frame.

    With cv2 available, uses ORB features + estimateAffinePartial2D.
    Without cv2, falls back to per-frame translation via FFT phase correlation.
    """


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"images": ("IMAGE", {"tooltip": "Image batch to stabilize to its first frame."})},
            "optional": {
                "max_features": ("INT", {"default": 500, "min": 50, "max": 5000, "step": 50, "tooltip": "Maximum ORB feature count when cv2 is available."}),
                "mode": (["lock_to_first", "smooth"], {"default": "lock_to_first", "tooltip": "lock_to_first: pin every frame to frame 0 (old behaviour). smooth: keep the intended camera move and remove only jitter (Gaussian-smoothed camera path)."}),
                "smoothing_frames": ("FLOAT", {"default": 8.0, "min": 0.5, "max": 120.0, "step": 0.5, "tooltip": "smooth mode: Gaussian sigma of the camera-path smoothing, in frames. Larger = steadier, follows the move less."}),
                "detection_tonemap": (["none", "reinhard", "log"], {"default": "none", "tooltip": "HDR-safe tracking: tone-map a COPY of each frame for feature detection only (reinhard x/(1+x) or batch-normalised log). Output pixels are never tone-mapped. Any non-none value (or smooth mode) also warps in float, so values above 1 survive."}),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1, "tooltip": "lock_to_first mode: the frame every other frame is pinned to (0 = first frame, old behaviour). Clamped to the batch. smooth mode does not depend on it."}),
                "stabilize_translate": ("BOOLEAN", {"default": True, "tooltip": "Remove translation (Nuke Stabilize T). Off = the plate keeps its x/y move."}),
                "stabilize_rotate": ("BOOLEAN", {"default": True, "tooltip": "Remove rotation (Nuke Stabilize R), about the image centre."}),
                "stabilize_scale": ("BOOLEAN", {"default": True, "tooltip": "Remove scale/zoom (Nuke Stabilize S), about the image centre."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info_json")
    OUTPUT_TOOLTIPS = ("Stabilized image batch warped to frame 0.", "JSON describing the backend and per-frame transform records.")
    FUNCTION = "stabilize"
    CATEGORY = "C2C/PlateTools"
    DESCRIPTION = "Stabilize a video batch to frame 0 (or smooth the camera path) via ORB+affine (cv2) or FFT translation; optional HDR-safe detection."

    def stabilize(self, images: torch.Tensor, max_features: int = 500, mode: str = "lock_to_first",
                  smoothing_frames: float = 8.0, detection_tonemap: str = "none", reference_frame: int = 0,
                  stabilize_translate: bool = True, stabilize_rotate: bool = True, stabilize_scale: bool = True):
        require_image_bhwc(images)
        B = images.shape[0]
        if B <= 1:
            return (images, json.dumps({"backend": "noop", "frames": B}))
        cv2 = _try_cv2()
        comps = (bool(stabilize_translate), bool(stabilize_rotate), bool(stabilize_scale))
        if mode != "lock_to_first" or detection_tonemap != "none" or int(reference_frame) != 0 or not all(comps):
            # L7.11 slice 6: smoothing + HDR-safe detection; slice 19: reference frame + T/R/S toggles.
            # The default path below stays byte-for-byte the old one.
            return _stabilize_v2(images, int(max_features), str(mode), float(smoothing_frames),
                                 str(detection_tonemap), cv2, int(reference_frame), *comps)
        if cv2 is None:
            return self._stabilize_fft(images)
        return self._stabilize_orb(images, max_features, cv2)

    def _stabilize_fft(self, images: torch.Tensor):
        ref = _luma(images[0])
        out = [images[0]]
        shifts = []
        for i in _PB.track(range(1, images.shape[0]), None, "PlateTools"):
            _IC.check()
            cur = _luma(images[i])
            dy, dx = _phase_correlate_shift(ref, cur)
            out.append(_warp_translate(images[i], dy, dx))
            shifts.append({"frame": i, "dy": dy, "dx": dx})
        return (torch.stack(out, dim=0), json.dumps({"backend": "fft_translate", "shifts": shifts}))

    def _stabilize_orb(self, images: torch.Tensor, max_features: int, cv2):
        import numpy as np
        ref_np = (images[0].cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
        ref_gray = cv2.cvtColor(ref_np, cv2.COLOR_RGB2GRAY)
        orb = cv2.ORB_create(nfeatures=int(max_features))
        kp1, des1 = orb.detectAndCompute(ref_gray, None)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        out = [images[0]]
        records = []
        for i in _PB.track(range(1, images.shape[0]), None, "PlateTools"):
            _IC.check()
            cur_np = (images[i].cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
            cur_gray = cv2.cvtColor(cur_np, cv2.COLOR_RGB2GRAY)
            kp2, des2 = orb.detectAndCompute(cur_gray, None)
            warped = images[i]
            mat = None
            if des1 is not None and des2 is not None and len(kp2) >= 4:
                matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:50]
                if len(matches) >= 4:
                    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    mat, _ = cv2.estimateAffinePartial2D(dst, src, method=cv2.RANSAC)
            if mat is not None:
                h, w = ref_gray.shape
                warped_np = cv2.warpAffine(
                    cur_np, mat, (w, h),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
                )
                warped = torch.from_numpy(warped_np.astype("float32") / 255.0)
                records.append({"frame": i, "ok": True})
            else:
                records.append({"frame": i, "ok": False})
            out.append(warped)
        return (torch.stack(out, dim=0), json.dumps({"backend": "orb", "frames": records}))


# ──────────────────────────────────────────────────────────────────────
#  CleanPlate
# ──────────────────────────────────────────────────────────────────────

@resilient
class CleanPlateExtractorMEC:
    """Pixelwise median across a batch with optional mask exclusion.

    Excluded pixels are ignored in the median; if no valid samples remain,
    the first frame's pixel is used.
    """


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"images": ("IMAGE", {"tooltip": "Image batch to median across."})},
            "optional": {
                "exclude_mask": ("MASK", {"tooltip": "Pixels where mask>=0.5 are excluded from the median."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("clean_plate",)
    OUTPUT_TOOLTIPS = ("Single-frame clean plate computed as a per-pixel median.",)
    FUNCTION = "extract"
    CATEGORY = "C2C/PlateTools"
    DESCRIPTION = "Median across a batch (with optional mask exclusion) → clean plate."

    def extract(self, images: torch.Tensor, exclude_mask: torch.Tensor | None = None):
        require_image_bhwc(images)
        if images.shape[0] == 1:
            return (images.clone(),)
        if exclude_mask is None:
            med = images.median(dim=0).values
            return (med.unsqueeze(0),)
        m = exclude_mask
        if m.dim() == 4:
            m = m[..., 0]
        if m.shape[0] != images.shape[0]:
            raise ValueError(
                f"exclude_mask batch ({m.shape[0]}) ≠ images batch ({images.shape[0]})",
            )
        valid = (m < 0.5).unsqueeze(-1).to(images.dtype)  # [B,H,W,1]
        # For pixels that are ever invalid, replace with NaN-equivalent and
        # take the masked median by replacing invalid samples with the per-pixel
        # mean of valid ones (cheap and stable).
        out = images.clone()
        for c in _PB.track(range(images.shape[-1]), images.shape[-1], "PlateTools"):
            vals = images[..., c]  # [B,H,W]
            mask = valid[..., 0]
            # Replace invalid with first-valid per pixel
            big = torch.full_like(vals, float("inf"))
            masked = torch.where(mask > 0.5, vals, big)
            sort_v, _ = torch.sort(masked, dim=0)
            n_valid = mask.sum(dim=0)  # [H,W]
            counts = n_valid.clamp_min(1)
            mid_idx = ((counts - 1) // 2).long().unsqueeze(0)  # [1,H,W]
            med = torch.gather(sort_v, 0, mid_idx).squeeze(0)
            # L7.07: test the UNclamped count - after clamp_min(1) this was never true, so a pixel excluded in
            # every frame took the +inf sentinel instead of the documented first-frame value.
            no_valid = n_valid < 1
            med = torch.where(no_valid, vals[0], med)
            out[..., c] = med.unsqueeze(0).expand_as(out[..., c])
        return (out[:1].clone(),)


# ──────────────────────────────────────────────────────────────────────
#  DifferenceMatte
# ──────────────────────────────────────────────────────────────────────

@resilient
class DifferenceMatteMEC:
    """Per-pixel L2 (or L1) distance between two IMAGEs → MASK."""


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE", {"tooltip": "Reference image (e.g. clean plate)."}),
                "image_b": ("IMAGE", {"tooltip": "Comparison image; auto-resized to match image_a."}),
            },
            "optional": {
                "metric": (["l2", "l1"], {"default": "l2", "tooltip": "Per-pixel difference metric across RGB channels."}),
                "threshold": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Difference value at which the mask is fully on."}),
                "softness": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Soft transition width around the threshold (0=hard step)."}),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    OUTPUT_TOOLTIPS = ("Per-pixel difference mask in [0,1].",)
    FUNCTION = "compute"
    CATEGORY = "C2C/PlateTools"
    DESCRIPTION = "Difference matte: |a-b| → MASK with threshold + softness."

    def compute(
        self, image_a: torch.Tensor, image_b: torch.Tensor,
        metric: str = "l2", threshold: float = 0.05, softness: float = 0.05,
    ):
        require_image_bhwc(image_a, "image_a")
        require_image_bhwc(image_b, "image_b")
        # MANUAL bug-fix (Apr 2026): if the two IMAGE inputs are sized
        # differently (e.g. one branch was upscaled), bilinearly resize
        # ``image_b`` to match ``image_a`` instead of hard-raising. Mirrors
        # the auto-resize behaviour already in GrainMatchMEC.
        if image_a.shape[1:3] != image_b.shape[1:3]:
            x = image_b.permute(0, 3, 1, 2)
            x = torch.nn.functional.interpolate(
                x, size=image_a.shape[1:3], mode="bilinear", align_corners=False,
            )
            image_b = x.permute(0, 2, 3, 1)
        if image_a.shape[0] != image_b.shape[0]:
            # Broadcast batch by repeating the smaller along dim-0.
            if image_b.shape[0] == 1:
                image_b = image_b.expand_as(image_a).contiguous()
            elif image_a.shape[0] == 1:
                image_a = image_a.expand_as(image_b).contiguous()
            else:
                raise ValueError(
                    f"DifferenceMatteMEC: incompatible batch sizes "
                    f"{image_a.shape[0]} vs {image_b.shape[0]}"
                )
        diff = image_a - image_b
        if metric == "l1":
            d = diff.abs().mean(dim=-1)
        else:
            d = (diff * diff).sum(dim=-1).sqrt() / (3.0 ** 0.5)
        if softness <= 1e-6:
            mask = (d >= threshold).to(d.dtype)
        else:
            lo = max(threshold - softness, 0.0)
            hi = threshold + softness
            mask = ((d - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
        return (mask,)


NODE_CLASS_MAPPINGS = {
    "GrainMatchMEC": GrainMatchMEC,
    "PlateStabilizerMEC": PlateStabilizerMEC,
    "CleanPlateExtractorMEC": CleanPlateExtractorMEC,
    "DifferenceMatteMEC": DifferenceMatteMEC,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GrainMatchMEC": "Grain Match (C2C)",
    "PlateStabilizerMEC": "Plate Stabilizer (C2C)",
    "CleanPlateExtractorMEC": "Clean Plate Extractor (C2C)",
    "DifferenceMatteMEC": "Difference Matte (C2C)",
}

# L7.66 (owner D0.48): Difference (NukeMax) does this node's job through this class (metric l2 / l1). The node leaves the
# menu when web/nukemax_legacy_ids.json carries its row (saved workflows then switch over); until then it stays.
from ...legacy_ids import BY_OLD as _MERGED  # noqa: E402

if "DifferenceMatteMEC" in _MERGED:
    del NODE_CLASS_MAPPINGS["DifferenceMatteMEC"], NODE_DISPLAY_NAME_MAPPINGS["DifferenceMatteMEC"]
