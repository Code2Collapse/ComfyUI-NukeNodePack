# PORTED FROM: radiance (third_party/radiance) by FXTD Studios
# Ported from radiance (GPL-3.0, https://github.com/fxtdstudios/radiance), file nodes/vfx/optics.py
# (RadianceChromaticAberration, RadianceAnamorphicStreaks, RadianceFilmGrain). Same licence as this pack.
# PORTED FROM: ComfyUI-ER-VFX-Nodepack (third_party/ComfyUI-ER-VFX-Nodepack) by Hector Gallego Fernandez (ER Academy)
# Ported from ComfyUI-ER-VFX-Nodepack (MIT, https://github.com/esperandoelrender/ComfyUI-ER-VFX-Nodepack, Copyright (c) 2026 Hector Gallego Fernandez (ER Academy)),
# file er_lens_fx/__init__.py (ERLensFlare, ERLensCameraDirt, ERCameraDefocus). MIT notice kept in NOTICE.md.
# Upstream WebGL panel UI is NOT copied: these nodes use plain widgets.
# PORTED FROM: ComfyUI_Detonate (third_party/ComfyUI_Detonate) by ComfyUI_Detonate Contributors
# Ported from ComfyUI_Detonate (MIT, https://github.com/aTanguay/ComfyUI_Detonate), file nodes/filter/grain.py
# (DetonateGrain grain models). MIT notice kept in NOTICE.md.
# Arithmetic is unchanged; radiance's chunking helpers are replaced by a plain per-chunk loop on the image's
# device and ER's per-frame CUDA picking by the image's device. Checked against the originals in
# tests/test_l9400_batch_b.py. NKD LensBlurNode was NOT used (no LICENSE file in that checkout, NEEDS_OWNER).
"""Lens / optics look (L9.400 batch B): Chromatic Aberration, Anamorphic Streaks, Lens Flare, Lens Dirt,
Lens Blur (aperture bokeh) and Grain (synthesis; GrainMatchMEC / Plate Grain Match stay the matching tools)."""
from __future__ import annotations

from ..._interrupt_check import check as _c2c_check_interrupt
import json
import math

import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc, reflect_pad
from ..._is_changed_util import hash_args_and_kwargs

_CHUNK = 8


def _split(image):
    return image[..., :3], (image[..., 3:] if image.shape[-1] > 3 else None)


def _join(rgb, alpha):
    return torch.cat([rgb, alpha.to(rgb)], dim=-1).contiguous() if alpha is not None else rgb.contiguous()


# ───────────────────────── radiance: chromatic aberration ─────────────────────────
def chromatic_aberration(image, shift_r, shift_g, shift_b, center_x, center_y, invert):
    B, H, W, C = image.shape
    dev, dtype = image.device, torch.float32
    y, x = torch.meshgrid(torch.linspace(-1, 1, H, device=dev, dtype=dtype),
                          torch.linspace(-1, 1, W, device=dev, dtype=dtype), indexing="ij")
    cx, cy = center_x * 2.0 - 1.0, center_y * 2.0 - 1.0
    center = torch.tensor([cx, cy], device=dev, dtype=dtype)
    grid = torch.stack((x - cx, y - cy), dim=-1).unsqueeze(0)
    grids = []
    for shift in [shift_r, shift_g, shift_b][:min(3, C)]:
        if shift == 0.0:
            grids.append(None)
            continue
        s = shift if not invert else (1.0 / (1.0 + shift) - 1.0)
        grids.append(grid * (1.0 + s) + center)
    outs = []
    for a in range(0, B, _CHUNK):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        img = image[a:a + _CHUNK].to(dtype).permute(0, 3, 1, 2)
        n = img.shape[0]
        ch = []
        for c, g in enumerate(grids):
            if g is None:
                ch.append(img[:, c:c + 1])
            else:
                ch.append(F.grid_sample(img[:, c:c + 1], g.expand(n, -1, -1, -1), mode="bicubic",
                                        padding_mode="reflection", align_corners=True))
        if C > 3:
            ch.append(img[:, 3:])
        outs.append(torch.cat(ch, dim=1).permute(0, 2, 3, 1))
    return torch.cat(outs, 0).contiguous()


# ───────────── L9.450 #12: auto-measured lateral CA (EXPERIMENTAL, C2C original) ─────────────
_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])


def _ca_residuals(target, guide, weight, grid, center, shifts):
    """Weighted least-squares residual of target ~ a * warp(guide, s) + b for every candidate s.

    warp() uses the same radial grid convention as chromatic_aberration(), so the best s is directly the shift
    chromatic_aberration() would need to put that fringe on a clean image.
    """
    wsum = weight.sum().clamp_min(1e-12)
    out = []
    for s in shifts:
        _c2c_check_interrupt()
        g = grid * (1.0 + float(s)) + center
        gs = F.grid_sample(guide, g.expand(guide.shape[0], -1, -1, -1), mode="bilinear",
                           padding_mode="reflection", align_corners=True)
        mx, my = (weight * gs).sum() / wsum, (weight * target).sum() / wsum
        dx, dy = gs - mx, target - my
        var = (weight * dx * dx).sum()
        a = (weight * dx * dy).sum() / var.clamp_min(1e-12)
        r = dy - a * dx
        out.append(float((weight * r * r).sum() / wsum))
    return out


def _refine(shifts, res):
    i = min(range(len(res)), key=res.__getitem__)
    best = shifts[i]
    if 0 < i < len(res) - 1:
        y0, y1, y2 = res[i - 1], res[i], res[i + 1]
        den = y0 - 2.0 * y1 + y2
        if den > 1e-20:
            step = shifts[i + 1] - shifts[i]
            best = shifts[i] + 0.5 * (y0 - y2) / den * step
    return best, i


def measure_lateral_ca(plate, center_x=0.5, center_y=0.5, max_shift=0.02, coarse=81):
    """EXPERIMENTAL. Estimate the plate's lateral chromatic aberration as radial R and B scales relative to G.

    Assumes most strong edges in the plate are neutral (grey) so R, G and B edges coincide on clean glass; a
    plate of saturated colour edges biases the estimate - the confidence numbers say how distinct the minimum is.
    Returns shift_r / shift_b in the units of the shift_r / shift_b widgets (pass them straight in).
    """
    require_image_bhwc(plate)
    if plate.shape[-1] < 3:
        raise ValueError("Chromatic Aberration: auto_measure needs an RGB reference_plate; this one has "
                         f"{plate.shape[-1]} channel(s), so there is no red/blue fringe to measure.")
    max_shift = float(max_shift)
    if not (max_shift > 0.0):
        raise ValueError("Chromatic Aberration: measure_max_shift must be above 0.")
    B = plate.shape[0]
    idx = sorted({int(round(i)) for i in torch.linspace(0, B - 1, min(B, 8)).tolist()})
    x = plate[idx][..., :3].to(torch.float32).permute(0, 3, 1, 2)
    H, W = x.shape[-2:]
    scale = 1024.0 / max(H, W)
    if scale < 1.0:
        x = F.interpolate(x, size=(max(8, int(H * scale)), max(8, int(W * scale))), mode="area")
    H, W = x.shape[-2:]
    dev = x.device
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    kx = _SOBEL_X.to(dev).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gp = reflect_pad(g, (1, 1, 1, 1))
    mag = torch.sqrt(F.conv2d(gp, kx) ** 2 + F.conv2d(gp, ky) ** 2)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
    cx, cy = center_x * 2.0 - 1.0, center_y * 2.0 - 1.0
    rad = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    weight = mag * (rad / rad.max().clamp_min(1e-6)).view(1, 1, H, W)
    # Ignore a 2 px frame: reflection padding makes the border unreliable.
    weight[..., :2, :] = 0
    weight[..., -2:, :] = 0
    weight[..., :, :2] = 0
    weight[..., :, -2:] = 0
    if float(weight.sum()) <= 1e-8:
        raise ValueError("Chromatic Aberration: the reference_plate has no edges away from the optical centre "
                         "to measure aberration on (flat or blank frame). Feed a plate with detail.")
    grid = torch.stack((xx - cx, yy - cy), dim=-1).unsqueeze(0)
    center = torch.tensor([cx, cy], device=dev)
    shifts = torch.linspace(-max_shift, max_shift, int(coarse)).tolist()
    result = {"frames_used": len(idx)}
    for name, ch in (("r", r), ("b", b)):
        res = _ca_residuals(ch, g, weight, grid, center, shifts)
        best, i = _refine(shifts, res)
        # Fine pass around the coarse minimum (one coarse step either side).
        step = shifts[1] - shifts[0]
        fine = torch.linspace(best - step, best + step, 21).tolist()
        fres = _ca_residuals(ch, g, weight, grid, center, fine)
        best, _ = _refine(fine, fres)
        med = sorted(res)[len(res) // 2]
        conf = 0.0 if med <= 1e-20 else max(0.0, min(1.0, 1.0 - min(fres) / med))
        if i in (0, len(res) - 1):
            conf = 0.0  # minimum sits on the search boundary: real shift may be larger than measure_max_shift
        result[f"shift_{name}"] = float(max(-max_shift, min(max_shift, best)))
        result[f"confidence_{name}"] = round(conf, 4)
    return result


# ───────────── L9.637: corner MTF match (EXPERIMENTAL, C2C original) ─────────────
_MTF_SIGMA0 = 1.0          # reblur sigma of the gradient-ratio estimator
_MTF_CENTRE_R = 0.35       # normalised radius below which a pixel counts as "centre"
_MTF_CORNER_R = 0.75       # normalised radius above which a pixel counts as "corner"
_MTF_MIN_EDGES = 16
_MTF50_K = math.sqrt(2.0 * math.log(2.0)) / (2.0 * math.pi)  # Gaussian PSF: MTF50 = K / sigma (cycles/pixel)


def _gauss_blur_rgb(x, sigma):
    """Separable Gaussian blur of a [B, C, H, W] tensor, reflect padded. sigma <= 1e-3 returns x unchanged."""
    sigma = float(sigma)
    if sigma <= 1e-3:
        return x
    rad = max(1, int(math.ceil(3.0 * sigma)))
    xs = torch.arange(-rad, rad + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(xs * xs) / (2.0 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(reflect_pad(x, (rad, rad, 0, 0)), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(reflect_pad(x, (0, 0, rad, rad)), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _norm_radius(H, W, center_x, center_y, dev):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
                            indexing="ij")
    cx, cy = center_x * 2.0 - 1.0, center_y * 2.0 - 1.0
    rad = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return rad / rad.max().clamp_min(1e-6)


def measure_edge_sigma(image, center_x=0.5, center_y=0.5, what="image"):
    """EXPERIMENTAL. Edge-blur proxy at the centre and the corners (reblur gradient-ratio method, after
    Zhuo & Sim 2011): at a step edge blurred by a Gaussian of sigma s, the gradient peak drops by
    sqrt(s^2 + s0^2) / s when the image is blurred again with s0, so s = s0 / sqrt(R^2 - 1).

    Returns sigmas in the input's own pixels and the Gaussian-PSF MTF50 they imply (cycles/pixel). This is a
    proxy, not a slanted-edge ISO 12233 measurement: textures and non-step edges bias it.
    """
    require_image_bhwc(image, what)
    B = image.shape[0]
    idx = sorted({int(round(i)) for i in torch.linspace(0, B - 1, min(B, 8)).tolist()})
    x = image[idx].to(torch.float32)
    if x.shape[-1] >= 3:
        y = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    else:
        y = x[..., 0]
    y = y.unsqueeze(1)
    H0, W0 = y.shape[-2:]
    scale = min(1.0, 1024.0 / max(H0, W0))
    if scale < 1.0:
        # Antialiased bilinear, not "area": area pooling at a non-integer factor leaves a 1/2-pixel beat pattern
        # whose sharp steps read as edges and made a 5 px blur measure as ~2 px (L9.637 test).
        y = F.interpolate(y, size=(max(8, int(H0 * scale)), max(8, int(W0 * scale))), mode="bilinear",
                          align_corners=False, antialias=True)
        scale = y.shape[-1] / W0
    H, W = y.shape[-2:]
    dev = y.device
    kx = _SOBEL_X.to(dev).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)

    def grad(t):
        tp = reflect_pad(t, (1, 1, 1, 1))
        return torch.sqrt(F.conv2d(tp, kx) ** 2 + F.conv2d(tp, ky) ** 2)

    g = grad(y)
    gr = grad(_gauss_blur_rgb(y, _MTF_SIGMA0))
    peak = g == F.max_pool2d(g, 5, 1, 2)
    peak[..., :3, :] = False
    peak[..., -3:, :] = False
    peak[..., :, :3] = False
    peak[..., :, -3:] = False
    rn = _norm_radius(H, W, center_x, center_y, dev).view(1, 1, H, W).expand_as(peak)
    out = {}
    for name, sel in (("centre", rn < _MTF_CENTRE_R), ("corner", rn > _MTF_CORNER_R)):
        # Threshold per region and frame, so soft corners are not judged against the sharp centre's peaks.
        gmax = (g * sel).amax(dim=(-2, -1), keepdim=True)
        m = peak & sel & (g > 0.1 * gmax) & (gmax > 1e-6)
        n = int(m.sum())
        if n < _MTF_MIN_EDGES:
            where = "centre" if name == "centre" else "corners"
            raise ValueError(f"Chromatic Aberration: mtf_match found too few edges in the {where} of the {what} "
                             f"to measure sharpness ({n} found, {_MTF_MIN_EDGES} needed). Feed an image with "
                             f"detail in the {where}.")
        ratio = g[m] / gr[m].clamp_min(1e-12)
        r = float(ratio.median())
        s = _MTF_SIGMA0 / math.sqrt(max(r * r - 1.0, 1e-4))
        s = min(max(s, 0.0), 32.0) / scale
        out[f"edge_sigma_{name}"] = round(s, 4)
        out[f"mtf50_{name}"] = round(_MTF50_K / max(s, 1e-3), 4)
        out[f"edges_{name}"] = n
    out["frames_used"] = len(idx)
    return out


def radial_blur(image, sigma_corner, center_x=0.5, center_y=0.5):
    """Gaussian blur whose sigma grows with the square of the distance from the optical centre:
    sigma(r) = sigma_corner * min(r / 0.875, 1.15)^2 (r = 1 at the farthest pixel). RGB only; alpha untouched."""
    sigma_corner = float(sigma_corner)
    if sigma_corner <= 1e-3:
        return image.contiguous()
    B, H, W, C = image.shape
    dev, dtype = image.device, torch.float32
    rn = _norm_radius(H, W, center_x, center_y, dev)
    smap = sigma_corner * torch.clamp(rn / 0.875, max=1.15) ** 2
    levels = torch.linspace(0.0, float(smap.max()), 7).tolist()
    step = levels[1] - levels[0]
    pos = (smap / step).clamp(0, len(levels) - 1)
    lo = pos.floor().long().clamp(max=len(levels) - 2)
    frac = (pos - lo.to(pos.dtype)).view(1, 1, H, W)
    lo = lo.view(1, 1, H, W)
    outs = []
    for a in range(0, B, _CHUNK):
        _c2c_check_interrupt()
        img = image[a:a + _CHUNK].to(dtype).permute(0, 3, 1, 2)
        rgb = img[:, :min(3, C)]
        acc = torch.zeros_like(rgb)
        for li, s in enumerate(levels):
            bl = _gauss_blur_rgb(rgb, s)
            w = torch.where(lo == li, 1.0 - frac, torch.zeros_like(frac)) + \
                torch.where(lo == li - 1, frac, torch.zeros_like(frac))
            acc = acc + bl * w
        if C > 3:
            acc = torch.cat([acc, img[:, 3:]], 1)
        outs.append(acc.permute(0, 2, 3, 1))
    return torch.cat(outs, 0).contiguous()


def _excess(m):
    return math.sqrt(max(0.0, m["edge_sigma_corner"] ** 2 - m["edge_sigma_centre"] ** 2))


def match_corner_mtf(image, plate, center_x=0.5, center_y=0.5, max_blur=4.0, iterations=3):
    """EXPERIMENTAL. Blur `image` radially so its corner-vs-centre softness matches `plate`'s.

    Target = the plate's corner excess sqrt(pc^2 - pz^2) (Gaussian widths add in quadrature). The first guess
    puts that excess on top of the image's own centre sharpness; then up to `iterations` closed-loop steps
    re-measure the result with the same estimator and rescale the blur, so estimator bias (edge selection on a
    radially varying blur) cancels between plate and result. One sigma for the whole batch (no flicker).
    """
    max_blur = float(max_blur)
    p = measure_edge_sigma(plate, center_x, center_y, "reference_plate")
    i = measure_edge_sigma(image, center_x, center_y, "image")
    k = image.shape[2] / plate.shape[2]  # plate pixels -> image pixels
    pz, pc = p["edge_sigma_centre"] * k, p["edge_sigma_corner"] * k
    iz, ic = i["edge_sigma_centre"], i["edge_sigma_corner"]
    target = math.sqrt(max(0.0, pc * pc - pz * pz))
    need = math.sqrt(max(0.0, iz * iz + target * target - ic * ic))
    sigma_add = min(need, max_blur)
    out, a, steps, stop = image.contiguous(), dict(i), 0, ""
    if sigma_add > 1e-3:
        out = radial_blur(image, sigma_add, center_x, center_y)
        a = measure_edge_sigma(out, center_x, center_y, "image")
        stop = "iterations"
        for _ in range(int(iterations)):
            _c2c_check_interrupt()
            got = _excess(a)
            if abs(got - target) < 0.05:
                stop = "matched"
                break
            if got < 1e-3:
                # The estimator sees no corner excess on the result (plates whose softness is not a Gaussian growing
                # with r^2 can do this). Growing the blur blindly overshoots on such plates (measured), so stop and
                # say so in the report instead.
                stop = "no_excess"
                break
            need = sigma_add * target / got  # unclamped wish of this step
            nxt = min(need, max_blur)
            if abs(nxt - sigma_add) < 1e-3:
                stop = "stalled"
                break
            sigma_add, steps = nxt, steps + 1
            out = radial_blur(image, sigma_add, center_x, center_y)
            a = measure_edge_sigma(out, center_x, center_y, "image")
    achieved = _excess(a)
    converged = abs(achieved - target) <= max(0.15 * target, 0.05)
    warning = ""
    if not converged:
        warning = (f"Corner softness did not converge: the result measures a corner excess blur of {achieved:.3f} px "
                   f"against the plate's {target:.3f} px")
        if stop == "no_excess":
            warning += (f"; the blur applied ({sigma_add:.3f} px at the corners) produced no measurable corner "
                        f"softening, so refinement stopped early after {steps} refine steps")
        elif stop == "iterations":
            warning += f" after {steps} refine steps (the most allowed)"
        elif stop == "" and need <= max_blur + 1e-9:
            warning += "; the image's corners are already at least as soft as the plate's, and mtf_match only adds blur"
        if need > max_blur + 1e-9:
            warning += f"; the blur hit mtf_max_blur ({max_blur:g}) - raise it to soften the corners more"
        warning += (". The plate's softness may not follow the Gaussian, radius-squared model this match uses; "
                    "check the corners by eye.")
    plate_px = dict(p, edge_sigma_centre=round(pz, 4), edge_sigma_corner=round(pc, 4),
                    mtf50_centre=round(_MTF50_K / max(pz, 1e-3), 4), mtf50_corner=round(_MTF50_K / max(pc, 1e-3), 4))
    rep = {"experimental": True, "method": "reblur gradient ratio, Gaussian PSF proxy (MTF50 in cycles/pixel)",
           "plate": plate_px, "input_before": i, "input_after": a,
           "target_corner_excess_sigma": round(target, 4), "achieved_corner_excess_sigma": round(_excess(a), 4),
           "refine_steps": steps, "corner_blur_sigma_applied": round(sigma_add, 4),
           "clamped_by_mtf_max_blur": bool(need > max_blur + 1e-9),
           "converged": bool(converged), "warning": warning}
    return out, rep


@resilient
class ChromaticAberration:
    DESCRIPTION = ("Lateral chromatic aberration: scales R, G and B radially about the optical centre by separate "
                   "amounts (colour fringes toward the edges). Invert removes a measured fringe. Alpha untouched.")
    CATEGORY = "NukeMax/Lens"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "ca_report")
    OUTPUT_TOOLTIPS = ("Image with per-channel radial shift; alpha preserved.",
                       "JSON: the shifts used. source 'manual' = the widgets; source 'measured' = auto_measure "
                       "(EXPERIMENTAL) with a 0-1 confidence per channel. Key 'mtf_match' (only when mtf_match is "
                       "on, EXPERIMENTAL): edge-blur sigma and MTF50 proxies at centre and corners of the plate and "
                       "of the image before/after, plus the corner blur applied.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        f = lambda d, t: ("FLOAT", {"default": d, "min": -0.1, "max": 0.1, "step": 0.001, "tooltip": t})
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image or sequence; R, G and B are resampled separately."}),
            "shift_r": f(0.005, "Radial scale of red. Positive pushes it outward."),
            "shift_g": f(0.0, "Radial scale of green; usually 0 (reference channel)."),
            "shift_b": f(-0.005, "Radial scale of blue. Negative pulls it inward."),
            "center_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Optical centre X (0.5 = middle)."}),
            "center_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Optical centre Y (0.5 = middle)."}),
            "invert": ("BOOLEAN", {"default": False, "tooltip": "Apply the exact inverse shift, to remove aberration with the same numbers."}),
        },
            # L9.450 #12 (appended, optional): old saves and prompts without these run exactly as before.
            "optional": {
                "reference_plate": ("IMAGE", {"tooltip": "Plate to measure the lens fringe from (auto_measure). "
                                              "Its R and B are compared with G along edges away from the centre."}),
                "auto_measure": ("BOOLEAN", {"default": False, "tooltip": "EXPERIMENTAL. Measure shift_r and "
                                             "shift_b from reference_plate and apply those to this image instead "
                                             "of the widgets (shift_g and invert still come from the widgets). "
                                             "Assumes the plate's strong edges are mostly neutral grey."}),
                "measure_max_shift": ("FLOAT", {"default": 0.02, "min": 0.001, "max": 0.1, "step": 0.001,
                                                "tooltip": "Largest |shift| auto_measure searches. Confidence 0 "
                                                           "means the best fit hit this limit."}),
                # L9.637 (appended, optional): corner MTF match. Off = the node runs exactly as before.
                "mtf_match": ("BOOLEAN", {"default": False, "tooltip": "EXPERIMENTAL. Measure edge sharpness at "
                                          "the centre and the corners of reference_plate and of this image, then "
                                          "blur this image radially (more toward the corners) so its corner "
                                          "softness matches the plate's. Applied before the fringe. Numbers in "
                                          "ca_report.mtf_match."}),
                "mtf_max_blur": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 16.0, "step": 0.1,
                                           "tooltip": "Largest Gaussian blur (sigma, pixels) mtf_match may add at "
                                                      "the corners."}),
            }}

    def execute(self, image, shift_r, shift_g, shift_b, center_x, center_y, invert, reference_plate=None,
                auto_measure=False, measure_max_shift=0.02, mtf_match=False, mtf_max_blur=4.0):
        require_image_bhwc(image)
        report = {"source": "manual", "shift_r": float(shift_r), "shift_g": float(shift_g),
                  "shift_b": float(shift_b)}
        if auto_measure:
            if reference_plate is None:
                raise ValueError("Chromatic Aberration: auto_measure is on but no reference_plate is connected. "
                                 "Connect the plate to measure, or turn auto_measure off.")
            m = measure_lateral_ca(reference_plate, float(center_x), float(center_y), float(measure_max_shift))
            shift_r, shift_b = m["shift_r"], m["shift_b"]
            report = {"source": "measured", "experimental": True, "shift_r": float(shift_r),
                      "shift_g": float(shift_g), "shift_b": float(shift_b),
                      "confidence_r": m["confidence_r"], "confidence_b": m["confidence_b"],
                      "frames_used": m["frames_used"]}
        if mtf_match:
            if reference_plate is None:
                raise ValueError("Chromatic Aberration: mtf_match is on but no reference_plate is connected. "
                                 "Connect the plate whose lens softness to match, or turn mtf_match off.")
            image, report["mtf_match"] = match_corner_mtf(image, reference_plate, float(center_x), float(center_y),
                                                          float(mtf_max_blur))
        return (chromatic_aberration(image, float(shift_r), float(shift_g), float(shift_b),
                                     float(center_x), float(center_y), bool(invert)), json.dumps(report))


# ───────────────────────── radiance: anamorphic streaks ─────────────────────────
_DIRECTIONS = ["Horizontal", "Vertical", "Diagonal +45", "Diagonal -45"]


def _streak_kernel(padding, falloff, device, dtype):
    coords = torch.linspace(-padding, padding, padding * 2 + 1, device=device, dtype=dtype)
    k = torch.exp(-torch.abs(coords) / (max(padding, 1) / falloff))
    return k / k.sum()


def _directional_blur(x, kernel, padding, direction):
    in_c = x.shape[1]
    if direction == "Horizontal":
        return F.conv2d(x, kernel.view(1, 1, 1, -1).repeat(in_c, 1, 1, 1), padding=(0, padding), groups=in_c)
    if direction == "Vertical":
        return F.conv2d(x, kernel.view(1, 1, -1, 1).repeat(in_c, 1, 1, 1), padding=(padding, 0), groups=in_c)
    B = x.shape[0]
    ang = math.radians(45.0 if direction == "Diagonal +45" else -45.0)
    c, s = math.cos(ang), math.sin(ang)
    t_fwd = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)
    t_inv = torch.tensor([[c, s, 0.0], [-s, c, 0.0]], device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)
    rot = F.grid_sample(x, F.affine_grid(t_fwd, x.size(), align_corners=True), mode="bilinear",
                        padding_mode="zeros", align_corners=True)
    bl = F.conv2d(rot, kernel.view(1, 1, 1, -1).repeat(in_c, 1, 1, 1), padding=(0, padding), groups=in_c)
    return F.grid_sample(bl, F.affine_grid(t_inv, bl.size(), align_corners=True), mode="bilinear",
                         padding_mode="zeros", align_corners=True)


def anamorphic_streaks(image, threshold, length, cr, cg, cb, intensity, direction, falloff):
    B, H, W, C = image.shape
    dev, dtype = image.device, torch.float32
    passes = max(1, int(math.log2(max(length, 1))))
    kernels, pad = [], length
    for _ in range(passes):
        kernels.append((_streak_kernel(pad, falloff, dev, dtype), pad))
        pad = max(1, int(pad * 0.75))
    tint = torch.tensor([cr, cg, cb], dtype=dtype, device=dev).view(1, 3, 1, 1)
    outs, passes_out = [], []
    for a in range(0, B, _CHUNK):
        _c2c_check_interrupt()
        img = image[a:a + _CHUNK].to(dtype).permute(0, 3, 1, 2)
        rgb = img[:, :3]
        bl = F.relu(rgb - threshold)
        for k, p in kernels:
            bl = _directional_blur(bl, k, p, direction)
        st = bl * tint * intensity
        o = rgb + st
        if C > 3:
            o, st = torch.cat([o, img[:, 3:]], 1), torch.cat([st, img[:, 3:]], 1)
        outs.append(o.permute(0, 2, 3, 1))
        passes_out.append(st.permute(0, 2, 3, 1))
    return torch.cat(outs, 0).contiguous(), torch.cat(passes_out, 0).contiguous()


@resilient
class AnamorphicStreaks:
    DESCRIPTION = ("Anamorphic lens streaks (Nuke 'Streak' / glint look): highlights above the threshold are "
                   "smeared by cascaded exponential 1-D blurs, tinted and added back. Scene-linear input recommended.")
    CATEGORY = "NukeMax/Lens"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "streak_pass")
    OUTPUT_TOOLTIPS = ("Image with the streaks added.", "Streaks alone (add it over the plate yourself).")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        col = lambda d, t: ("FLOAT", {"default": d, "min": 0.0, "max": 5.0, "step": 0.01, "tooltip": t})
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image to streak; values above the threshold drive the flare."}),
            "threshold": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Only the part of each channel above this value streaks (1.0 = SDR white)."}),
            "streak_length": ("INT", {"default": 64, "min": 1, "max": 512, "tooltip": "Maximum tail length in pixels."}),
            "streak_color_r": col(0.0, "Streak tint, red."),
            "streak_color_g": col(0.5, "Streak tint, green."),
            "streak_color_b": col(1.0, "Streak tint, blue (default: anamorphic blue-cyan)."),
            "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Streak gain."}),
            "streak_direction": (_DIRECTIONS, {"default": "Horizontal", "tooltip": "Streak direction."}),
            "streak_falloff": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 20.0, "step": 0.1, "tooltip": "Decay rate: higher = tighter, shorter tail."}),
        }}

    def execute(self, image, threshold, streak_length, streak_color_r, streak_color_g, streak_color_b,
                intensity, streak_direction, streak_falloff):
        require_image_bhwc(image)
        if streak_direction not in _DIRECTIONS:
            raise ValueError(f"Anamorphic Streaks: unknown direction {streak_direction!r}; pick one of {_DIRECTIONS}.")
        return anamorphic_streaks(image, float(threshold), int(streak_length), float(streak_color_r),
                                  float(streak_color_g), float(streak_color_b), float(intensity),
                                  streak_direction, float(streak_falloff))


# ───────────────────────── ER: shared helpers ─────────────────────────
def _smoothstep(a, b, x):
    t = torch.clamp((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_rev(a, b, x):
    denom = torch.clamp(torch.as_tensor(b - a), max=-1e-6)
    t = torch.clamp((x - a) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hsv_rgb(h_deg, s):
    h = ((h_deg % 360.0) + 360.0) % 360.0 / 60.0
    x = 1.0 - abs((h % 2.0) - 1.0)
    rgb = ([1.0, x, 0.0] if h < 1 else [x, 1.0, 0.0] if h < 2 else [0.0, 1.0, x] if h < 3 else
           [0.0, x, 1.0] if h < 4 else [x, 0.0, 1.0] if h < 5 else [1.0, 0.0, x])
    return [1.0 - s * (1.0 - c) for c in rgb]


def _gauss_kernel(sigma_px, dev):
    sigma = max(1.0, sigma_px)
    rad = min(int(3 * sigma), 127)
    xs = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-(xs * xs) / (2 * sigma * sigma))
    return (k / k.sum()).view(1, 1, 1, -1)


def _blur_sep(x, kernel):
    rad = kernel.shape[-1] // 2
    x = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="replicate"), kernel.expand(3, 1, 1, -1), groups=3)
    return F.conv2d(F.pad(x, (0, 0, rad, rad), mode="replicate"), kernel.transpose(2, 3).expand(3, 1, -1, 1), groups=3)


def _layer_with_alpha(layer):
    a = layer[..., :3].amax(dim=-1, keepdim=True).clamp(0.0, 1.0)
    return torch.cat([layer[..., :3], a], dim=-1)


# ───────────────────────── ER: lens flare ─────────────────────────
_GHOSTS = [(-0.55, 0.11, 160.0, 0.25), (0.32, 0.06, 30.0, 0.35), (0.55, 0.12, 60.0, 0.25),
           (0.85, 0.05, 210.0, 0.30), (1.20, 0.16, 100.0, 0.22), (1.55, 0.09, 320.0, 0.28)]
MAX_FLARES = 4
DEFAULT_FLARE = {"x": 0.7, "y": 0.3, "intensity": 1.0, "core": 1.0, "core_radius": 1.0, "scale": 1.0, "hue": 35.0,
                 "sat": 0.35, "ghosts": 0.5, "streak": 0.4, "streak_hue": 245.0, "streak_width": 1.0, "rays": 0.3,
                 "ray_count": 7.0, "ray_rotation": 0.0, "rotation": 0.0, "on": True}


def parse_flares(s):
    """Flares from a JSON list (ER's format); unknown keys ignored, missing keys take defaults."""
    try:
        data = json.loads(s or "[]")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Lens Flare: extra_flares_json is not valid JSON ({exc}). Use a list like "
                         '[{"x": 0.2, "y": 0.6, "hue": 200}] or leave it as [].') from exc
    if not isinstance(data, list):
        raise ValueError("Lens Flare: extra_flares_json must be a JSON list of flare objects, e.g. [] or [{...}].")
    out = []
    for item in data[:MAX_FLARES]:
        if isinstance(item, dict):
            f = dict(DEFAULT_FLARE)
            f.update({k: item[k] for k in f if k in item})
            out.append(f)
    return out


def flare_field(H, W, f, dev):
    aspect = W / H
    gy, gx = torch.meshgrid(torch.linspace(0.0, 1.0, H, device=dev), torch.linspace(0.0, 1.0, W, device=dev),
                            indexing="ij")
    px, py = (gx - 0.5) * aspect, gy - 0.5
    lx, ly = (float(f["x"]) - 0.5) * aspect, float(f["y"]) - 0.5
    scale, hue, sat = float(f["scale"]), float(f["hue"]), float(f["sat"])
    ghosts, streak, rays = float(f["ghosts"]), float(f["streak"]), float(f["rays"])
    rot = math.radians(float(f.get("rotation", 0.0)))
    cosr, sinr = math.cos(rot), math.sin(rot)
    dx, dy = px - lx, py - ly
    rl = torch.sqrt(dx * dx + dy * dy)
    tint = torch.tensor(_hsv_rgb(hue, sat), device=dev).view(3, 1, 1)
    cr = scale * max(0.05, float(f.get("core_radius", 1.0)))
    core = (1.2 * torch.exp(-(rl / (0.05 * cr)) ** 2) + 0.45 * torch.exp(-(rl / (0.16 * cr)) ** 2)) * float(f.get("core", 1.0))
    acc = core.unsqueeze(0) * tint
    if rays > 0:
        ang = torch.atan2(dy, dx) - math.radians(float(f.get("ray_rotation", 0.0)))
        k = max(1.0, float(f["ray_count"])) * 0.5
        star = torch.abs(torch.cos(ang * k)) ** 24 * torch.exp(-(rl / (0.45 * scale)) ** 1.5)
        acc = acc + rays * 0.6 * star.unsqueeze(0) * tint
    if streak > 0:
        sw = 0.015 * max(0.05, float(f["streak_width"])) * scale
        st = torch.exp(-(dy / sw) ** 2) * torch.exp(-torch.abs(dx) / (0.55 * scale))
        scol = torch.tensor(_hsv_rgb(float(f["streak_hue"]), min(1.0, sat + 0.2)), device=dev).view(3, 1, 1)
        acc = acc + streak * st.unsqueeze(0) * scol
    if ghosts > 0:
        for t, size, hshift, wgt in _GHOSTS:
            bx, by = -lx * (t + 1.0), -ly * (t + 1.0)
            cxg, cyg = lx + bx * cosr - by * sinr, ly + bx * sinr + by * cosr
            d = torch.sqrt((px - cxg) ** 2 + (py - cyg) ** 2)
            gcol = torch.tensor(_hsv_rgb(hue + hshift, min(1.0, sat + 0.35)), device=dev).view(3, 1, 1)
            acc = acc + ghosts * wgt * torch.exp(-(d / (size * scale)) ** 2).unsqueeze(0) * gcol
        rc = torch.sqrt(px * px + py * py)
        acc = acc + ghosts * 0.30 * torch.exp(-((rc - 0.42 * scale) / 0.10) ** 2).unsqueeze(0) * tint
    return acc * float(f["intensity"])


def lens_flare(image, flares, blend="screen"):
    """(image, flare_layer). screen = ER's clamped screen; add = unclamped scene-linear add (NukeMax extra)."""
    B, H, W, _ = image.shape
    rgb, alpha = _split(image)
    flares = [f for f in flares if f.get("on", True)]
    if not flares:
        return image.clone(), torch.zeros(B, H, W, 3, device=image.device)
    total = None
    for f in flares:
        fld = flare_field(H, W, f, image.device)
        total = fld if total is None else total + fld
    flare = torch.clamp(total, 0.0, 1.0).permute(1, 2, 0).unsqueeze(0)
    rgb = rgb.float()
    if blend == "add":
        out = rgb + flare
    else:
        out = torch.clamp(1.0 - (1.0 - rgb) * (1.0 - flare), 0.0, 1.0)
    return _join(out, alpha), flare.expand(B, -1, -1, -1).contiguous()


@resilient
class LensFlare:
    DESCRIPTION = ("Procedural lens flare: core glow, starburst rays, anamorphic streak, ghost trail along the "
                   "light-to-centre axis and a halo ring. One flare from the widgets, up to 3 more from JSON. "
                   "Outputs the comp plus the flare pass alone (RGB over black and RGBA).")
    CATEGORY = "NukeMax/Lens"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "flare_layer", "flare_layer_alpha")
    OUTPUT_TOOLTIPS = ("Image with the flare blended on.", "Flare alone over black (for Add/Screen merges).",
                       "Flare alone as RGBA, alpha = brightness (for over merges).")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        def f(key, lo, hi, step, tip):
            return ("FLOAT", {"default": float(DEFAULT_FLARE[key]), "min": lo, "max": hi, "step": step, "tooltip": tip})
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Plate to flare (display-referred for screen; any for add)."}),
            "x": f("x", -1.0, 2.0, 0.01, "Light source X (0 = left, 1 = right; outside frame allowed)."),
            "y": f("y", -1.0, 2.0, 0.01, "Light source Y (0 = top, 1 = bottom)."),
            "intensity": f("intensity", 0.0, 10.0, 0.01, "Overall flare gain."),
            "core": f("core", 0.0, 10.0, 0.01, "Core glow gain."),
            "core_radius": f("core_radius", 0.05, 10.0, 0.01, "Core glow radius multiplier."),
            "scale": f("scale", 0.05, 10.0, 0.01, "Size of the whole flare."),
            "hue": f("hue", 0.0, 360.0, 1.0, "Flare tint hue in degrees."),
            "sat": f("sat", 0.0, 1.0, 0.01, "Flare tint saturation."),
            "ghosts": f("ghosts", 0.0, 5.0, 0.01, "Ghost trail and halo ring strength."),
            "ghost_angle": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Rotate the ghost trail around the light (0 = natural light-to-centre axis)."}),
            "streak": f("streak", 0.0, 5.0, 0.01, "Horizontal anamorphic streak strength."),
            "streak_hue": f("streak_hue", 0.0, 360.0, 1.0, "Streak hue in degrees."),
            "streak_width": f("streak_width", 0.05, 10.0, 0.01, "Streak thickness multiplier."),
            "rays": f("rays", 0.0, 5.0, 0.01, "Starburst ray strength."),
            "ray_count": f("ray_count", 1.0, 32.0, 1.0, "Number of starburst spikes."),
            "ray_rotation": f("ray_rotation", -180.0, 180.0, 1.0, "Rotate the starburst in degrees."),
        }, "optional": {
            "extra_flares_json": ("STRING", {"default": "[]", "multiline": True, "tooltip": "Up to 3 more flares as a JSON list of objects with the same keys (x, y, hue, ghosts, rotation, on, ...)."}),
            "blend": (["screen", "add"], {"default": "screen", "tooltip": "screen = clamped screen (SDR); add = unclamped add for scene-linear / HDR plates."}),
        }}

    def execute(self, image, x, y, intensity, core, core_radius, scale, hue, sat, ghosts, ghost_angle, streak,
                streak_hue, streak_width, rays, ray_count, ray_rotation, extra_flares_json="[]", blend="screen"):
        require_image_bhwc(image)
        main = dict(DEFAULT_FLARE, x=x, y=y, intensity=intensity, core=core, core_radius=core_radius, scale=scale,
                    hue=hue, sat=sat, ghosts=ghosts, rotation=ghost_angle, streak=streak, streak_hue=streak_hue,
                    streak_width=streak_width, rays=rays, ray_count=ray_count, ray_rotation=ray_rotation)
        flares = [main] + parse_flares(extra_flares_json)[:MAX_FLARES - 1]
        out, layer = lens_flare(image, flares, blend)
        return out, layer, _layer_with_alpha(layer)


# ───────────────────────── ER: lens dirt ─────────────────────────
def _perm(x):
    return torch.remainder((x * 34.0 + 1.0) * x, 289.0)


def _hash2(x, y, k):
    return torch.frac(_perm(_perm(torch.remainder(x + k * 31.0, 289.0)) + torch.remainder(y + k * 17.0, 289.0)) / 41.0)


def _vnoise01(qx, qy, k):
    cx, cy = torch.floor(qx), torch.floor(qy)
    fx, fy = qx - cx, qy - cy
    ux, uy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
    a, b = _hash2(cx, cy, k), _hash2(cx + 1.0, cy, k)
    c, d = _hash2(cx, cy + 1.0, k), _hash2(cx + 1.0, cy + 1.0, k)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


DEFAULT_DIRT = {"amount": 1.0, "size": 1.0, "density": 0.5, "smudge": 0.5, "softness": 0.4, "seed": 7.0,
                "base": 0.15, "highlights": 1.0, "threshold": 0.7, "hue": 40.0, "sat": 0.08}


def dirt_map(H, W, p, dev):
    aspect = W / H
    size, density = max(0.2, float(p["size"])), float(p["density"])
    smudge, softness, seed = float(p["smudge"]), float(p["softness"]), float(int(p["seed"]))
    ys = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / W * aspect
    py, px = torch.meshgrid(ys, xs, indexing="ij")
    qx, qy = px * (18.0 / size), py * (18.0 / size)
    cqx, cqy = torch.floor(qx), torch.floor(qy)
    fqx, fqy = qx - cqx, qy - cqy
    edge = 0.85 - 0.75 * softness
    speck = torch.zeros_like(qx)
    for oy in (-1.0, 0.0, 1.0):
        for ox in (-1.0, 0.0, 1.0):
            cellx, celly = cqx + ox, cqy + oy
            hx, hy = _hash2(cellx, celly, seed), _hash2(cellx, celly, seed + 57.0)
            hr, he = _hash2(cellx, celly, seed + 113.0), _hash2(cellx, celly, seed + 171.0)
            ho = _hash2(cellx, celly, seed + 229.0)
            dx, dy = ox + hx - fqx, oy + hy - fqy
            d = torch.sqrt(dx * dx + dy * dy)
            r = 0.10 + 0.22 * hr
            speck = torch.maximum(speck, _smoothstep_rev(r, r * edge, d) * (he < density).float() * (0.45 + 0.55 * ho))
    q2x, q2y = px * (3.5 / size), py * (3.5 / size)
    n1 = _vnoise01(q2x, q2y, seed + 300.0)
    n2 = _vnoise01(q2x * 2.0 + 11.0, q2y * 2.0 + 7.0, seed + 300.0)
    n3 = _vnoise01(q2x * 4.0 + 23.0, q2y * 4.0 + 29.0, seed + 300.0)
    fbm = (0.5 * n1 + 0.25 * n2 + 0.125 * n3) / 0.875
    return torch.clamp(speck + _smoothstep(0.5, 0.9, fbm) * smudge * 0.75, 0.0, 1.0)


def lens_dirt(image, p, dirt_texture=None):
    B, H, W, _ = image.shape
    dev = image.device
    rgb, alpha = _split(image)
    if dirt_texture is not None:  # NukeMax extra: a real dirt plate instead of the procedural map
        t = dirt_texture[..., :3].float().mean(-1, keepdim=True).permute(0, 3, 1, 2)
        dmap = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[:1].to(dev).clamp(0, 1)
    else:
        dmap = dirt_map(H, W, p, dev).view(1, 1, H, W)
    dirt = dmap * float(p["amount"])
    tint = torch.tensor(_hsv_rgb(float(p["hue"]), float(p["sat"])), device=dev).view(1, 3, 1, 1)
    kb = _gauss_kernel(0.04 * W, dev)
    outs, layers = [], []
    for i in range(B):
        _c2c_check_interrupt()
        img = rgb[i:i + 1].float().permute(0, 3, 1, 2)
        hl = _blur_sep(torch.clamp(img - float(p["threshold"]), min=0.0), kb)
        add = dirt * tint * (float(p["base"]) + float(p["highlights"]) * 2.0 * hl)
        outs.append(torch.clamp(img + add, 0.0, 1.0).permute(0, 2, 3, 1))
        layers.append(torch.clamp(add, 0.0, 1.0).permute(0, 2, 3, 1))
    return _join(torch.cat(outs, 0), alpha), torch.cat(layers, 0).contiguous()


@resilient
class LensDirt:
    DESCRIPTION = ("Lens dirt on the front element: procedural dust specks and smudges (deterministic by seed), "
                   "revealed by the plate's blurred highlights. Optional dirt_texture replaces the procedural map.")
    CATEGORY = "NukeMax/Lens"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "dirt_layer", "dirt_layer_alpha")
    OUTPUT_TOOLTIPS = ("Image with the dirt added.", "Dirt alone over black (for Add/Screen).",
                       "Dirt alone as RGBA, alpha = brightness.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        def f(key, lo, hi, step, tip):
            return ("FLOAT", {"default": float(DEFAULT_DIRT[key]), "min": lo, "max": hi, "step": step, "tooltip": tip})
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Plate (display-referred, 0-1)."}),
            "amount": f("amount", 0.0, 5.0, 0.01, "Dirt strength."),
            "size": f("size", 0.2, 10.0, 0.01, "Speck / smudge scale."),
            "density": f("density", 0.0, 1.0, 0.01, "Fraction of cells that hold a speck."),
            "smudge": f("smudge", 0.0, 1.0, 0.01, "Smudge (fbm) strength."),
            "softness": f("softness", 0.0, 1.0, 0.01, "Speck edge softness."),
            "seed": ("INT", {"default": 7, "min": 0, "max": 100000, "tooltip": "Dirt pattern seed."}),
            "base": f("base", 0.0, 2.0, 0.01, "Dirt visible everywhere, before highlights."),
            "highlights": f("highlights", 0.0, 5.0, 0.01, "How strongly highlights reveal the dirt."),
            "threshold": f("threshold", 0.0, 1.0, 0.01, "Brightness above which highlights reveal dirt."),
            "hue": f("hue", 0.0, 360.0, 1.0, "Dirt tint hue."),
            "sat": f("sat", 0.0, 1.0, 0.01, "Dirt tint saturation."),
        }, "optional": {
            "dirt_texture": ("IMAGE", {"tooltip": "Optional scanned dirt plate (luminance used, first frame, resized)."}),
        }}

    def execute(self, image, amount, size, density, smudge, softness, seed, base, highlights, threshold, hue, sat,
                dirt_texture=None):
        require_image_bhwc(image)
        p = dict(amount=amount, size=size, density=density, smudge=smudge, softness=softness, seed=seed, base=base,
                 highlights=highlights, threshold=threshold, hue=hue, sat=sat)
        out, layer = lens_dirt(image, p, dirt_texture)
        return out, layer, _layer_with_alpha(layer)


# ───────────────────────── ER: lens blur (aperture bokeh) ─────────────────────────
def aperture_kernel(rpx, blades, rot_deg, dev):
    r = max(1.0, float(rpx))
    n = int(round(blades))
    size = int(math.ceil(r)) * 2 + 3
    c = size // 2
    ys = torch.arange(size, device=dev, dtype=torch.float32) - c
    gy, gx = torch.meshgrid(ys, ys, indexing="ij")
    d = torch.sqrt(gx * gx + gy * gy)
    if n >= 3:
        ang = torch.atan2(gy, gx) - math.radians(rot_deg)
        step = 2.0 * math.pi / n
        a = torch.remainder(ang, step) - step * 0.5
        rp = r * math.cos(math.pi / n) / torch.cos(a).clamp(min=1e-4)
    else:
        rp = torch.full_like(d, r)
    k = torch.clamp((rp - d) + 0.5, 0.0, 1.0)
    s = k.sum()
    return (k / s if float(s) > 0 else k), size


def _fft_blur(x, kernel, ksize):
    B, C, H, W = x.shape
    pad = ksize // 2
    xp = reflect_pad(x, (pad, pad, pad, pad))
    Hp, Wp = xp.shape[-2:]
    kp = torch.zeros((Hp, Wp), device=x.device, dtype=torch.float32)
    kp[:ksize, :ksize] = kernel
    kp = torch.roll(kp, shifts=(-pad, -pad), dims=(0, 1))
    out = torch.fft.irfft2(torch.fft.rfft2(xp) * torch.fft.rfft2(kp).unsqueeze(0).unsqueeze(0), s=(Hp, Wp))
    return out[..., pad:pad + H, pad:pad + W]


def lens_blur(image, radius_percent, blades, blade_rotation, boost, threshold, fringe, clamp_output=True):
    rgb, alpha = _split(image)
    boost, thr, fringe = max(0.0, boost), min(0.99, max(0.0, threshold)), max(0.0, fringe)
    outs = []
    for i in range(rgb.shape[0]):
        _c2c_check_interrupt()
        img = rgb[i:i + 1].movedim(-1, 1).float()
        W = img.shape[-1]
        rpx = max(0.0, radius_percent) / 100.0 * W
        if rpx < 0.75:
            outs.append(rgb[i:i + 1].float().clone())
            continue
        luma = img[:, 0:1] * 0.2126 + img[:, 1:2] * 0.7152 + img[:, 2:3] * 0.0722
        t = torch.clamp((luma - thr) / max(1.0 - thr, 1e-3), 0.0, 1.0)
        wgt = 1.0 + boost * 4.0 * t * t
        radii = [rpx * (1.0 + fringe * 0.10), rpx, rpx * (1.0 - fringe * 0.10)]
        num, den = [], []
        for ci in range(3):
            k, ks = aperture_kernel(radii[ci], blades, blade_rotation, img.device)
            num.append(_fft_blur(img[:, ci:ci + 1] * wgt, k, ks))
            den.append(_fft_blur(wgt, k, ks))
        o = torch.cat(num, 1) / torch.cat(den, 1).clamp(min=1e-6)
        if clamp_output:
            o = torch.clamp(o, 0.0, 1.0)
        outs.append(o.movedim(1, -1))
    return _join(torch.cat(outs, 0), alpha)


@resilient
class LensBlur:
    DESCRIPTION = ("Camera lens blur: aperture-shaped bokeh (disc or N-blade polygon, rotatable), highlight boost so "
                   "speculars bloom into bright bokeh, optional chromatic fringe. Radius is % of width, so the look "
                   "survives resolution changes. Alpha untouched. (Defocus stays the plain disc blur.)")
    CATEGORY = "NukeMax/Lens"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Lens-blurred image.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image or sequence to defocus."}),
            "radius_percent": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 25.0, "step": 0.05, "tooltip": "Bokeh radius as % of image width (below ~0.75 px: unchanged)."}),
            "blades": ("INT", {"default": 0, "min": 0, "max": 16, "tooltip": "Aperture blades: 0-2 = round disc, 3+ = polygon."}),
            "blade_rotation": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Polygon rotation in degrees."}),
            "highlight_boost": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "How strongly bright pixels dominate the bokeh (0 = plain average)."}),
            "threshold": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Luma above which highlights are boosted."}),
            "fringe": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Chromatic fringe on the bokeh edge (per-channel radius)."}),
        }, "optional": {
            "clamp_output": ("BOOLEAN", {"default": True, "tooltip": "Clamp to 0-1 like the original; turn off to keep HDR values."}),
        }}

    def execute(self, image, radius_percent, blades, blade_rotation, highlight_boost, threshold, fringe,
                clamp_output=True):
        require_image_bhwc(image)
        return (lens_blur(image, float(radius_percent), int(blades), float(blade_rotation), float(highlight_boost),
                          float(threshold), float(fringe), bool(clamp_output)),)


# ───────────────────────── Grain: radiance film model + Detonate models ─────────────────────────
GRAIN_MODELS = ["film (radiance)", "film", "digital", "organic", "halftone"]


def _gauss_blur_2d(x, sigma):
    if sigma < 0.1:
        return x
    r = max(1, int(math.ceil(sigma * 3.0)))
    coords = torch.linspace(-r, r, r * 2 + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), padding=(0, r), groups=C)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), padding=(r, 0), groups=C)


def radiance_grain(image, size, strength, off_r, off_g, off_b, hdr_aware, seed):
    B, H, W, C = image.shape
    gen = torch.Generator().manual_seed(int(seed))
    sizes = [max(0.1, size + off_r), max(0.1, size + off_g), max(0.1, size + off_b)]
    n = min(3, C)
    noises = [torch.randn(B, 1, H, W, generator=gen).to(image.device, image.dtype) for _ in range(n)]
    outs = []
    for a in range(0, B, _CHUNK):
        _c2c_check_interrupt()
        g = torch.cat([_gauss_blur_2d(noises[c][a:a + _CHUNK].float().mul(strength), sizes[c]) for c in range(n)], 1)
        img = image[a:a + _CHUNK].float().permute(0, 3, 1, 2)
        rgb = img[:, :3]
        if hdr_aware:
            luma = (0.2126 * rgb[:, 0:1].clamp(min=0.0) + 0.7152 * rgb[:, 1:2].clamp(min=0.0)
                    + 0.0722 * rgb[:, 2:3].clamp(min=0.0))
            g = g * (1.0 / (luma + 1.0).sqrt())
        o = rgb + g
        if C > 3:
            o = torch.cat([o, img[:, 3:]], 1)
        outs.append(o.permute(0, 2, 3, 1))
    return torch.cat(outs, 0).contiguous()


def _grain_resize(grain, size):
    if size == 1.0:
        return grain
    B, H, W, C = grain.shape
    x = grain.permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(max(1, int(H / size)), max(1, int(W / size))), mode="bilinear", align_corners=False)
    return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)


def detonate_grain_noise(B, H, W, size, model, color, gen):
    ch = 3 if color else 1
    if model == "film":
        g = _grain_resize(torch.randn(B, H, W, ch, generator=gen), size)
    elif model == "digital":
        g = _grain_resize(torch.rand(B, H, W, ch, generator=gen) * 2.0 - 1.0, size)
    elif model == "organic":
        g = torch.randn(B, H, W, ch, generator=gen)
        g = _grain_resize(g * 0.7 + torch.randn(B, H, W, ch, generator=gen) * 0.3, size)
    else:  # halftone
        y = torch.linspace(0, H * size, H).unsqueeze(1).repeat(1, W)
        x = torch.linspace(0, W * size, W).unsqueeze(0).repeat(H, 1)
        pat = torch.sin(x * 0.5) * torch.sin(y * 0.5) + torch.randn(H, W, generator=gen) * 0.3
        g = pat.unsqueeze(0).unsqueeze(3).repeat(B, 1, 1, ch)
    g = g * 0.5
    if not color and g.shape[3] != 1:
        g = g.mean(dim=3, keepdim=True)
    return g


def detonate_grain(image, intensity, size, model, color, shadow_bias, highlight_bias, ri, gi, bi, seed, clamp):
    if intensity <= 0.0:
        return image
    B, H, W, C = image.shape
    rgb, alpha = _split(image)
    gen = torch.Generator().manual_seed(int(seed))
    g = detonate_grain_noise(B, H, W, size, model, color, gen).to(rgb.device, rgb.dtype)
    if color:
        g = g * torch.tensor([ri, gi, bi], dtype=rgb.dtype, device=rgb.device).view(1, 1, 1, 3)
    if shadow_bias != 0.0 or highlight_bias != 0.0:
        luma = rgb[..., 0:1] * 0.2126 + rgb[..., 1:2] * 0.7152 + rgb[..., 2:3] * 0.0722
        m = 1.0
        if shadow_bias != 0.0:
            m = m + (1.0 - luma) * (-shadow_bias)
        if highlight_bias != 0.0:
            m = m + luma * highlight_bias
        g = g * (m if not color else m.repeat(1, 1, 1, 3))
    out = rgb + g * intensity
    if clamp:
        out = torch.clamp(out, 0.0, 1.0)
    return _join(out, alpha)


@resilient
class Grain:
    DESCRIPTION = ("Synthesise film / digital grain (Nuke Grain). 'film (radiance)' = per-channel Gaussian grain, "
                   "optionally weaker in highlights (HDR-safe); film / digital / organic / halftone = Detonate models "
                   "with colour, shadow/highlight bias and per-channel gain. Deterministic per seed. To COPY grain "
                   "from a plate use Grain Match / Plate Grain Match instead.")
    CATEGORY = "NukeMax/Filter"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Grained image; alpha preserved.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        g = lambda d, lo, hi, st, t: ("FLOAT", {"default": d, "min": lo, "max": hi, "step": st, "tooltip": t})
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image or sequence to grain."}),
            "model": (GRAIN_MODELS, {"default": "film (radiance)", "tooltip": "Grain model (see node description)."}),
            "strength": g(0.04, 0.0, 1.0, 0.001, "Grain amplitude (0.015 fine, 0.04 medium, 0.12 heavy)."),
            "size": g(1.0, 0.1, 10.0, 0.05, "Grain size: Gaussian sigma in px (radiance) or coarseness (Detonate)."),
            "seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1, "tooltip": "Grain seed (same seed = same grain)."}),
        }, "optional": {
            "size_r_offset": g(0.1, -1.0, 1.0, 0.05, "film (radiance): red size offset (px)."),
            "size_g_offset": g(0.0, -1.0, 1.0, 0.05, "film (radiance): green size offset (px)."),
            "size_b_offset": g(-0.1, -1.0, 1.0, 0.05, "film (radiance): blue size offset (px)."),
            "hdr_aware": ("BOOLEAN", {"default": True, "tooltip": "film (radiance): scale grain by 1/sqrt(luma+1)."}),
            "color": ("BOOLEAN", {"default": False, "tooltip": "Detonate models: colour grain instead of mono."}),
            "shadow_bias": g(0.0, -1.0, 1.0, 0.01, "Detonate models: negative = more grain in shadows."),
            "highlight_bias": g(0.0, -1.0, 1.0, 0.01, "Detonate models: positive = more grain in highlights."),
            "red_gain": g(1.0, 0.0, 2.0, 0.01, "Detonate colour grain: red gain."),
            "green_gain": g(1.0, 0.0, 2.0, 0.01, "Detonate colour grain: green gain."),
            "blue_gain": g(1.0, 0.0, 2.0, 0.01, "Detonate colour grain: blue gain."),
            "clamp_output": ("BOOLEAN", {"default": False, "tooltip": "Detonate models: clamp to 0-1 (the original always did)."}),
        }}

    def execute(self, image, model, strength, size, seed, size_r_offset=0.1, size_g_offset=0.0, size_b_offset=-0.1,
                hdr_aware=True, color=False, shadow_bias=0.0, highlight_bias=0.0, red_gain=1.0, green_gain=1.0,
                blue_gain=1.0, clamp_output=False):
        require_image_bhwc(image)
        if model not in GRAIN_MODELS:
            raise ValueError(f"Grain: unknown model {model!r}; pick one of {GRAIN_MODELS}.")
        if model == "film (radiance)":
            return (radiance_grain(image, float(size), float(strength), float(size_r_offset), float(size_g_offset),
                                   float(size_b_offset), bool(hdr_aware), int(seed)),)
        return (detonate_grain(image, float(strength), float(size), model, bool(color), float(shadow_bias),
                               float(highlight_bias), float(red_gain), float(green_gain), float(blue_gain),
                               int(seed), bool(clamp_output)),)


NODE_CLASS_MAPPINGS = {
    "NukeMax_ChromaticAberration": ChromaticAberration,
    "NukeMax_AnamorphicStreaks": AnamorphicStreaks,
    "NukeMax_LensFlare": LensFlare,
    "NukeMax_LensDirt": LensDirt,
    "NukeMax_LensBlur": LensBlur,
    "NukeMax_Grain": Grain,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_ChromaticAberration": "Chromatic Aberration (NukeMax)",
    "NukeMax_AnamorphicStreaks": "Anamorphic Streaks (NukeMax)",
    "NukeMax_LensFlare": "Lens Flare (NukeMax)",
    "NukeMax_LensDirt": "Lens Dirt (NukeMax)",
    "NukeMax_LensBlur": "Lens Blur (NukeMax)",
    "NukeMax_Grain": "Grain (NukeMax)",
}
