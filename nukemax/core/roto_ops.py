"""Roto math added in L7.10: per-point keyframes, per-point feather, shutter
(motion-blur) sampling and the shape-transform fit used by roto tracking.

Everything here is pure torch, no ComfyUI imports. The legacy paths of the roto
nodes do not call into this module, so their output is unchanged.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from . import splines
from .._interrupt_check import check as _c2c_check_interrupt


# ---------------------------------------------------------------- per-point keys

def resolve_point_keys(values: torch.Tensor, keyed: Optional[torch.Tensor],
                       times: Optional[list] = None, ease=None) -> torch.Tensor:
    """Fill every UNKEYED (frame, point) of `values` from that point's own keys.

    values: (T, N, ...) per-frame per-point data (points, handles or feather).
    keyed:  (T, N) bool, True where the point carries a key on that frame;
            None = all keyed (returns `values` unchanged, same object).
    times:  the timeline position of each of the T frames (default 0..T-1).
    ease:   optional f(t) -> t for the blend between the two surrounding keys.

    A point with keys interpolates between its previous and next key and holds
    its first / last key outside them (Nuke CV behaviour). A point with NO key
    on any frame keeps its stored values.
    """
    if keyed is None:
        return values
    keyed = keyed.bool()
    T, N = keyed.shape
    if bool(keyed.all()):
        return values
    tt = list(range(T)) if times is None else [float(x) for x in times]
    out = values.clone()
    for n in range(N):
        ks = [t for t in range(T) if bool(keyed[t, n])]
        if not ks:
            continue
        for t in range(T):
            if bool(keyed[t, n]):
                continue
            prev = [k for k in ks if tt[k] <= tt[t]]
            nxt = [k for k in ks if tt[k] >= tt[t]]
            if not prev:
                out[t, n] = values[nxt[0], n]
            elif not nxt:
                out[t, n] = values[prev[-1], n]
            else:
                a, b = prev[-1], nxt[0]
                span = tt[b] - tt[a]
                u = 0.0 if span <= 0 else (tt[t] - tt[a]) / span
                if ease is not None:
                    u = float(ease(u))
                out[t, n] = values[a, n] * (1.0 - u) + values[b, n] * u
    return out


# ---------------------------------------------------------------- shutter

def shutter_times(t: int, shutter: float, samples: int, offset: str) -> list:
    """Sample times (in frames) across the shutter interval of frame `t`.

    The interval is `shutter` frames long and starts at t - shutter/2
    ("centred"), t ("start") or t - shutter ("end"). Samples are the centres of
    `samples` equal strata, so they are symmetric about the interval centre.
    """
    s = max(1, int(samples))
    if offset == "start":
        a = float(t)
    elif offset == "end":
        a = float(t) - shutter
    else:
        a = float(t) - 0.5 * shutter
    return [a + shutter * (k + 0.5) / s for k in range(s)]


def lerp_frames(x: torch.Tensor, tau: float) -> torch.Tensor:
    """x: (T, ...) sampled at integer frames. Linear sample at time tau, held
    (clamped) outside [0, T-1]."""
    T = x.shape[0]
    if T == 1:
        return x[0]
    tau = min(max(tau, 0.0), float(T - 1))
    i0 = int(math.floor(tau))
    i1 = min(i0 + 1, T - 1)
    u = tau - i0
    if u <= 0.0:
        return x[i0]
    return x[i0] * (1.0 - u) + x[i1] * u


# ---------------------------------------------------------------- per-point feather

def polyline_feather(feather: torch.Tensor, closed: bool, samples_per_segment: int) -> torch.Tensor:
    """Per-sample feather for the polyline `splines.shape_to_polyline` builds:
    linear along each segment between its two vertex feathers. (T,N) -> (T,P)."""
    T, N = feather.shape
    if N < 2:
        return feather.clone()
    nxt = torch.arange(N, device=feather.device)
    nxt = (nxt + 1) % N if closed else (nxt + 1).clamp(max=N - 1)
    t = torch.linspace(0, 1, samples_per_segment, device=feather.device, dtype=feather.dtype)
    f = feather.unsqueeze(-1) * (1 - t) + feather[:, nxt].unsqueeze(-1) * t   # (T,N,S)
    if not closed:
        f = f[:, :-1]
    return f.reshape(T, -1)


def rasterize_polygon_sdf_varfeather(polyline: torch.Tensor, feather_pts: torch.Tensor,
                                     H: int, W: int, closed: bool = True) -> torch.Tensor:
    """Like `splines.rasterize_polygon_sdf`, but the feather varies along the
    outline: each pixel uses the feather of the NEAREST outline point (linear
    along the nearest edge). Same centred falloff (signed/f + 0.5) as the
    uniform rasterizer, so a constant feather gives the same mask (the callers
    dispatch a constant feather to the original function, bit-identical).

    polyline: (T,P,2); feather_pts: (T,P) per-sample feather in pixels.
    """
    T, P, _ = polyline.shape
    device, dtype = polyline.device, polyline.dtype
    out = torch.zeros(T, H, W, device=device, dtype=dtype)
    if P < 2 or H <= 0 or W <= 0:
        return out
    hard = splines.rasterize_polygon_sdf(polyline, H, W, feather=0.0, closed=closed) if closed else None
    if closed:
        idx = torch.arange(P, device=device)
        a_all, b_all = polyline, polyline[:, idx.roll(-1)]
        fa_all, fb_all = feather_pts, feather_pts[:, idx.roll(-1)]
    else:
        a_all, b_all = polyline[:, :-1], polyline[:, 1:]
        fa_all, fb_all = feather_pts[:, :-1], feather_pts[:, 1:]
    xs = torch.arange(W, device=device, dtype=dtype)
    ys = torch.arange(H, device=device, dtype=dtype)
    for t in range(T):
        _c2c_check_interrupt()
        fmax = float(feather_pts[t].max().item()) if feather_pts.numel() else 0.0
        if fmax <= 0:
            out[t] = hard[t] if closed else 0.0
            continue
        a_t, b_t = a_all[t], b_all[t]
        ab_t = b_t - a_t
        l2_t = (ab_t * ab_t).sum(-1).clamp_min(1e-12)
        fa_t, fb_t = fa_all[t], fb_all[t]
        band = (0.5 * fmax if closed else fmax) + 1.0
        dmin2 = torch.full((H, W), float("inf"), device=device, dtype=dtype)
        fsel = torch.zeros((H, W), device=device, dtype=dtype)
        lo = torch.minimum(a_t, b_t) - band
        hi = torch.maximum(a_t, b_t) + band
        x0s = lo[:, 0].floor().clamp(0, W - 1).to(torch.int64).tolist()
        x1s = hi[:, 0].ceil().clamp(0, W - 1).to(torch.int64).tolist()
        y0s = lo[:, 1].floor().clamp(0, H - 1).to(torch.int64).tolist()
        y1s = hi[:, 1].ceil().clamp(0, H - 1).to(torch.int64).tolist()
        hx, lx, hy, ly = hi[:, 0].tolist(), lo[:, 0].tolist(), hi[:, 1].tolist(), lo[:, 1].tolist()
        for e in range(a_t.shape[0]):
            if hx[e] < 0 or lx[e] > W - 1 or hy[e] < 0 or ly[e] > H - 1:
                continue
            x0, x1, y0, y1 = x0s[e], x1s[e], y0s[e], y1s[e]
            sub = torch.stack(torch.meshgrid(ys[y0:y1 + 1], xs[x0:x1 + 1], indexing="ij")[::-1], dim=-1)
            pts = sub.reshape(-1, 2)
            ap = pts - a_t[e]
            tp = ((ap * ab_t[e]).sum(-1) / l2_t[e]).clamp(0, 1)
            closest = a_t[e] + tp.unsqueeze(-1) * ab_t[e]
            shp = (y1 - y0 + 1, x1 - x0 + 1)
            d2 = ((pts - closest) ** 2).sum(-1).view(shp)
            fe = (fa_t[e] + (fb_t[e] - fa_t[e]) * tp).view(shp)
            vd = dmin2[y0:y1 + 1, x0:x1 + 1]
            vf = fsel[y0:y1 + 1, x0:x1 + 1]
            better = d2 < vd
            vd.copy_(torch.where(better, d2, vd))
            vf.copy_(torch.where(better, fe, vf))
        min_d = dmin2.sqrt()
        fpos = fsel > 0
        fs = torch.where(fpos, fsel, torch.ones_like(fsel))
        if closed:
            inside = hard[t] > 0.5
            signed = torch.where(inside, min_d, -min_d)
            soft = (signed / fs + 0.5).clamp(0, 1)
            out[t] = torch.where(fpos & torch.isfinite(min_d), soft, inside.to(dtype))
        else:
            soft = 1.0 - (min_d / fs).clamp(0, 1)
            out[t] = torch.where(fpos & torch.isfinite(min_d), soft, torch.zeros_like(soft))
    return out


def rasterize_shape(points, handles_in, handles_out, feather_tn, H, W, closed,
                    samples_per_segment, feather_mode: str, feather_override: float) -> torch.Tensor:
    """(T,N,2)x3 + (T,N) feather -> (T,H,W) mask with the given feather mode.

    feather_mode "uniform" = the pre-L7.10 behaviour (override, else the mean of
    ALL per-vertex feathers of the shape, one value). "per_point" uses each
    vertex's own feather; an override >= 0 still wins (one value everywhere).
    """
    poly = splines.shape_to_polyline(points, handles_in, handles_out, closed=closed,
                                     samples_per_segment=samples_per_segment)
    if feather_override >= 0:
        return splines.rasterize_polygon_sdf(poly, H=H, W=W, feather=feather_override, closed=closed)
    if feather_mode != "per_point":
        f = float(feather_tn.mean().item()) if feather_tn.numel() else 0.0
        return splines.rasterize_polygon_sdf(poly, H=H, W=W, feather=f, closed=closed)
    out = []
    for t in range(poly.shape[0]):
        _c2c_check_interrupt()
        ft = feather_tn[t]
        if ft.numel() == 0 or bool((ft == ft[0]).all()):
            # constant on this frame: the original rasterizer, bit-identical
            out.append(splines.rasterize_polygon_sdf(poly[t:t + 1], H=H, W=W,
                                                     feather=float(ft[0]) if ft.numel() else 0.0,
                                                     closed=closed))
        else:
            fp = polyline_feather(feather_tn[t:t + 1], closed, samples_per_segment) \
                if points.shape[1] >= 2 else ft.unsqueeze(0)
            out.append(rasterize_polygon_sdf_varfeather(poly[t:t + 1], fp, H, W, closed=closed))
    return torch.cat(out, dim=0)


# ---------------------------------------------------------------- transform fit

def fit_transform(src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor, model: str,
                  iters: int = 4, huber_px: float = 1.5):
    """Robust (IRLS, Huber) fit of dst ~ M(src). src/dst: (K,2); weights (K,).

    model: "translate" | "similarity" (rotation + uniform scale + translation)
           | "affine". Returns (A (2,2), b (2,), inlier_fraction).
    """
    src = src.double(); dst = dst.double(); w0 = weights.double().clamp_min(0)
    K = src.shape[0]
    eye = torch.eye(2, dtype=torch.float64)
    if K == 0 or float(w0.sum()) <= 0:
        return eye.float(), torch.zeros(2), 0.0
    c = (src * w0.unsqueeze(1)).sum(0) / w0.sum()
    s = src - c
    w = w0.clone()
    A, b = eye.clone(), torch.zeros(2, dtype=torch.float64)
    for _ in range(max(1, iters)):
        sw = w.sqrt().unsqueeze(1)
        if model == "translate":
            tvec = ((dst - src) * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-12)
            A, b = eye.clone(), tvec
        elif model == "similarity" and K >= 2:
            # x' = a*x - q*y + tx ; y' = q*x + a*y + ty  (on centred src)
            zeros, ones = torch.zeros(K, dtype=torch.float64), torch.ones(K, dtype=torch.float64)
            rx = torch.stack([s[:, 0], -s[:, 1], ones, zeros], 1)
            ry = torch.stack([s[:, 1], s[:, 0], zeros, ones], 1)
            M = torch.cat([rx * sw, ry * sw], 0)
            y = torch.cat([dst[:, 0:1] * sw, dst[:, 1:2] * sw], 0).squeeze(1)
            sol = torch.linalg.lstsq(M, y.unsqueeze(1)).solution.squeeze(1)
            a_, q_, tx, ty = sol.tolist()
            A = torch.tensor([[a_, -q_], [q_, a_]], dtype=torch.float64)
            b = torch.tensor([tx, ty], dtype=torch.float64) - A @ c
        elif model == "affine" and K >= 3:
            M = torch.cat([s, torch.ones(K, 1, dtype=torch.float64)], 1) * sw
            sol = torch.linalg.lstsq(M, dst * sw).solution          # (3,2)
            A = sol[:2].T.contiguous()
            b = sol[2] - A @ c
        else:   # too few samples for the model: fall back to translation
            tvec = ((dst - src) * w.unsqueeze(1)).sum(0) / w.sum().clamp_min(1e-12)
            A, b = eye.clone(), tvec
        r = ((src @ A.T + b) - dst).norm(dim=1)
        w = w0 * torch.where(r <= huber_px, torch.ones_like(r), huber_px / r.clamp_min(1e-12))
    r = ((src @ A.T + b) - dst).norm(dim=1)
    inl = float((w0 * (r <= 2 * huber_px)).sum() / w0.sum())
    return A.float(), b.float(), inl


def sample_field(field_chw: torch.Tensor, pts_n2: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of a (C,H,W) field at (N,2) xy points (clamped to the
    image) -> (N,C)."""
    H, W = field_chw.shape[-2:]
    x = pts_n2[:, 0].clamp(0, W - 1)
    y = pts_n2[:, 1].clamp(0, H - 1)
    x0 = x.floor().long(); x1 = (x0 + 1).clamp(max=W - 1)
    y0 = y.floor().long(); y1 = (y0 + 1).clamp(max=H - 1)
    wx = (x - x0.to(x.dtype)).unsqueeze(0); wy = (y - y0.to(y.dtype)).unsqueeze(0)
    f = field_chw
    v = (f[:, y0, x0] * (1 - wx) * (1 - wy) + f[:, y0, x1] * wx * (1 - wy)
         + f[:, y1, x0] * (1 - wx) * wy + f[:, y1, x1] * wx * wy)
    return v.T
