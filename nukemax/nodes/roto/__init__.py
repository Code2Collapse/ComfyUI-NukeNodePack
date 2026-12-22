"""Smart Roto System — Concept 1.

Nodes:
  - Roto Spline Editor (Interactive)  -> ROTO_SHAPE
  - Roto Shape From JSON              -> ROTO_SHAPE   (file-based fallback)
  - Roto Shape To AI Tracker          -> ROTO_SHAPE, TRACKING_DATA
  - Roto Shape Renderer               -> MASK
  - Roto Shape To Diffusion Guidance  -> MASK, MASK (soft), MASK (latent), STRING (sam_prompts)
"""
from __future__ import annotations

from ..._interrupt_check import check as _c2c_check_interrupt
import json
import math

import torch

from ...core import blur, splines
from ...core import roto_ops
from ...core.flow import backward_warp
from ...types import RotoShape, TrackingData
from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs



def _xy_list(v, what: str, idx: int) -> list:
    if not isinstance(v, (list, tuple)):
        raise ValueError(f"Roto spline: frame {idx + 1} '{what}' must be a list of [x, y] pairs.")
    out = []
    for p in v:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            raise ValueError(f"Roto spline: frame {idx + 1} '{what}' has an entry that is not an [x, y] pair: {p!r}.")
        try:
            out.append([float(p[0]), float(p[1])])
        except (TypeError, ValueError):
            raise ValueError(f"Roto spline: frame {idx + 1} '{what}' has a non-numeric coordinate: {p!r}.") from None
    return out


def _parse_roto_frame(f, idx: int):
    """One editor frame -> (points, in, out, feather) as plain lists."""
    if not isinstance(f, dict):
        raise ValueError(f"Roto spline: frame {idx + 1} is not an object with 'points'.")
    pts = _xy_list(f.get("points", []), "points", idx)
    n = len(pts)
    a_in = _xy_list(f["in"], "in", idx) if "in" in f else [list(p) for p in pts]
    a_out = _xy_list(f["out"], "out", idx) if "out" in f else [list(p) for p in pts]
    for name, h in (("in", a_in), ("out", a_out)):
        if len(h) != n:
            raise ValueError(
                f"Roto spline: frame {idx + 1} has {n} points but {len(h)} '{name}' handles; "
                "re-open the roto editor and save to repair it.")
    fe = f.get("feather", [0.0] * n)
    try:
        fe = [float(v) for v in fe]
    except (TypeError, ValueError):
        raise ValueError(f"Roto spline: frame {idx + 1} 'feather' must be a list of numbers.") from None
    fe = (fe + [0.0] * n)[:n]   # the editor keeps these aligned; tolerate a short list
    return pts, a_in, a_out, fe


def _parse_keyed(f, n: int):
    """Schema v2 (L7.10): optional per-frame 'keyed' list (one bool per point).
    Missing = every point keyed (all saves before L7.10)."""
    k = f.get("keyed") if isinstance(f, dict) else None
    if not isinstance(k, (list, tuple)):
        return [True] * n
    k = [v is not False for v in k]   # as the editor (k !== false): only an explicit false un-keys
    return (k + [True] * n)[:n]


def _pad_roto_frame(pts, a_in, a_out, fe, n_target: int, closed: bool):
    """Insert points until the frame has n_target points without changing its curve."""
    pts = [list(p) for p in pts]
    a_in = [list(p) for p in a_in]
    a_out = [list(p) for p in a_out]
    fe = list(fe)
    if not pts:
        # an empty frame covers nothing: park degenerate points far off-canvas
        far = [-1.0e6, -1.0e6]
        return ([list(far) for _ in range(n_target)], [list(far) for _ in range(n_target)],
                [list(far) for _ in range(n_target)], [0.0] * n_target)

    def lerp(a, b, t):
        return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]

    while len(pts) < n_target:
        n = len(pts)
        nseg = n if (closed and n > 2) else n - 1
        if nseg <= 0:   # a single point: duplicate it (the shape stays one point)
            pts.append(list(pts[0])); a_in.append(list(a_in[0])); a_out.append(list(a_out[0])); fe.append(fe[0])
            continue
        best, best_len = 0, -1.0
        for i in range(nseg):   # split the longest segment (control-polygon length)
            j = (i + 1) % n
            c = (pts[i], a_out[i], a_in[j], pts[j])
            ln = sum(math.dist(c[k], c[k + 1]) for k in range(3))
            if ln > best_len:
                best, best_len = i, ln
        i = best
        j = (i + 1) % n
        p0, p1, p2, p3 = pts[i], a_out[i], a_in[j], pts[j]
        a, b, c = lerp(p0, p1, 0.5), lerp(p1, p2, 0.5), lerp(p2, p3, 0.5)
        d, e = lerp(a, b, 0.5), lerp(b, c, 0.5)
        m = lerp(d, e, 0.5)
        a_out[i] = a
        a_in[j] = c
        pts.insert(i + 1, m); a_in.insert(i + 1, d); a_out.insert(i + 1, e)
        fe.insert(i + 1, 0.5 * (fe[i] + fe[j]))
    return pts, a_in, a_out, fe


# ---------------- Roto Spline Editor (interactive) ----------------

@resilient
class RotoSplineEditor:
    """Interactive bezier editor. The JS widget posts a JSON spline state
    into the hidden `spline_state` STRING widget. This node parses it.

    JSON schema:
      {
        "version": 2,                      # optional; absent = 1
        "frames": [
          { "points": [[x,y],...], "in": [[x,y],...], "out": [[x,y],...],
            "feather": [f,...],
            "keyed": [true,false,...] }    # v2, optional: per-point keys
        ],
        "closed": true,
        "canvas": {"h": H, "w": W}
      }

    v2 per-point keyframes (L7.10): a point that is NOT keyed on a frame takes
    its position, handles and feather from its own keys on other frames
    (linear in frame index, held before its first / after its last key). A
    state without "keyed" (every v1 save) is all-keyed and parses exactly as
    before. Keys only apply when every frame has the same point count.
    """
    DESCRIPTION = "Parse a JSON spline state from the interactive bezier editor into a ROTO_SHAPE on the given canvas."
    CATEGORY = "NukeMax/Roto"
    FUNCTION = "execute"
    RETURN_TYPES = ("ROTO_SHAPE",)
    RETURN_NAMES = ("roto",)
    OUTPUT_TOOLTIPS = ("Per-frame roto shape (points, handles, feather, canvas).",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "spline_state": ("STRING", {"multiline": True, "default": "{}", "tooltip": "JSON string from the JS bezier editor describing per-frame points, handles, and feather."}),
                "canvas_height": ("INT", {"default": 512, "min": 8, "max": 8192, "tooltip": "Canvas height in pixels when the JSON does not specify one."}),
                "canvas_width": ("INT", {"default": 512, "min": 8, "max": 8192, "tooltip": "Canvas width in pixels when the JSON does not specify one."}),
            },
        }

    def execute(self, spline_state: str, canvas_height: int, canvas_width: int):
        try:
            data = json.loads(spline_state) if spline_state.strip() else {}
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):   # "null", "[]", ... : the editor opens these as an empty state
            data = {}
        frames = data.get("frames")
        canvas = data.get("canvas")
        if not isinstance(canvas, dict):
            canvas = {}

        def _dim(v, fallback):   # null / 0 / junk size (the editor draws those at a default): use the input
            try:
                v = int(v)
            except (TypeError, ValueError):
                return int(fallback)
            return v if v > 0 else int(fallback)
        H = _dim(canvas.get("h"), canvas_height)
        W = _dim(canvas.get("w"), canvas_width)
        closed = bool(data.get("closed", True))
        if not frames:
            # Default 4-vertex rectangle in the middle
            cx, cy = W * 0.5, H * 0.5
            r = min(H, W) * 0.25
            pts = torch.tensor([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]])
            return (RotoShape.from_polygon(pts, (H, W), feather=0.0, closed=closed),)
        # Frames may hold DIFFERENT point counts (the editor lets you add or
        # delete points on one frame only). ROTO_SHAPE is a (T,N,2) tensor, so
        # shorter frames are brought up to the longest one by de Casteljau
        # splits of their own longest segments: the inserted points lie ON the
        # curve and the curve is unchanged, so each frame rasterizes from its
        # own shape. Frames that already share N are not touched (old saves
        # load and render exactly as before).
        parsed = [_parse_roto_frame(f, i) for i, f in enumerate(frames)]
        T = len(parsed)
        N = max(len(p[0]) for p in parsed)
        keyed = None
        if N and all(len(p[0]) == N for p in parsed):
            kl = [_parse_keyed(f, N) for f in frames]
            if not all(all(k) for k in kl):
                keyed = torch.tensor(kl, dtype=torch.bool)
        pts = torch.zeros(T, N, 2)
        hin = torch.zeros(T, N, 2)
        hout = torch.zeros(T, N, 2)
        feather = torch.zeros(T, N)
        for i, (p, a_in, a_out, fe) in enumerate(parsed):
            if len(p) != N:
                p, a_in, a_out, fe = _pad_roto_frame(p, a_in, a_out, fe, N, closed)
            if N:
                pts[i] = torch.tensor(p, dtype=torch.float32).reshape(-1, 2)
                hin[i] = torch.tensor(a_in, dtype=torch.float32).reshape(-1, 2)
                hout[i] = torch.tensor(a_out, dtype=torch.float32).reshape(-1, 2)
                feather[i] = torch.tensor(fe, dtype=torch.float32)
        if keyed is not None:
            pts = roto_ops.resolve_point_keys(pts, keyed)
            hin = roto_ops.resolve_point_keys(hin, keyed)
            hout = roto_ops.resolve_point_keys(hout, keyed)
            feather = roto_ops.resolve_point_keys(feather, keyed)
        return (RotoShape(points=pts, handles_in=hin, handles_out=hout, feather=feather,
                          canvas_h=H, canvas_w=W, closed=closed, keyed=keyed),)


# ---------------- Roto Shape From JSON (file path) ----------------

@resilient
class RotoShapeFromFile:
    DESCRIPTION = "Load a ROTO_SHAPE from a JSON file on disk using the same schema as the spline editor."
    CATEGORY = "NukeMax/Roto"
    FUNCTION = "execute"
    RETURN_TYPES = ("ROTO_SHAPE",)
    RETURN_NAMES = ("roto",)
    OUTPUT_TOOLTIPS = ("Roto shape parsed from the JSON file.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"path": ("STRING", {"default": "", "tooltip": "Filesystem path to a roto JSON file (the spline editor's schema) or an .svg file (paths, polygons, rects, circles, ellipses)."})},
            # L7.10: SVG import. Optional and appended, so saved workflows keep their layout.
            "optional": {
                "svg_mode": (("auto", "single shape", "shapes as frames"), {"default": "auto", "tooltip": "SVG only. auto: an SVG written by this pack (Roto Shape -> Diffusion Guidance 'svg') loads every frame; any other SVG loads one shape. 'shapes as frames' turns every shape into one frame."}),
                "svg_shape_index": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "SVG only: which shape (0 = first, in document order; each subpath counts) for 'single shape' / auto."}),
                "svg_canvas_height": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "SVG only: canvas height to scale the SVG onto; 0 keeps the SVG's own viewBox / size."}),
                "svg_canvas_width": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "SVG only: canvas width to scale the SVG onto; 0 keeps the SVG's own viewBox / size."}),
            },
        }

    def execute(self, path: str, svg_mode: str = "auto", svg_shape_index: int = 0,
                svg_canvas_height: int = 0, svg_canvas_width: int = 0):
        from pathlib import Path
        # L7.87: an empty path opened '.' ("PermissionError: [Errno 13] Permission denied: '.'")
        if not str(path or "").strip():
            raise ValueError("Roto shape from file: enter the path of a roto JSON file.")
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Roto shape from file: no file at {str(p)!r}.")
        with p.open("r", encoding="utf-8") as f:
            txt = f.read()
        if p.suffix.lower() == ".svg" or txt.lstrip()[:5].lower() in ("<?xml", "<svg ", "<svg>"):
            from ...core import roto_svg
            hw = (int(svg_canvas_height), int(svg_canvas_width)) if svg_canvas_height and svg_canvas_width else None
            state = roto_svg.svg_to_editor_state(txt, mode=svg_mode, shape_index=svg_shape_index, canvas_hw=hw)
            txt = json.dumps(state)
        editor = RotoSplineEditor()
        return editor.execute(txt, 512, 512)


# ---------------- Roto Shape To AI Tracker ----------------

@resilient
class RotoShapeToAITracker:
    """Propagate a frame-0 ROTO_SHAPE across an IMAGE batch using optical
    flow. If a FLOW_FIELD is provided, we use it directly. Otherwise we
    compute a fast Lucas-Kanade-like estimate per-vertex via local
    cross-correlation (math, not a model).
    """
    DESCRIPTION = "Propagate a frame-0 roto shape across a frame batch using a flow field or per-vertex NCC tracking."
    CATEGORY = "NukeMax/Roto"
    FUNCTION = "execute"
    RETURN_TYPES = ("ROTO_SHAPE", "TRACKING_DATA")
    RETURN_NAMES = ("roto_animated", "tracks")
    OUTPUT_TOOLTIPS = ("Roto shape with per-frame propagated points and handles.", "Per-frame tracking data (coords, velocity, confidence) for the vertices.")


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "roto": ("ROTO_SHAPE", {"tooltip": "Source roto shape; only frame 0 is used as the seed."}),
                "frames": ("IMAGE", {"tooltip": "Image batch to propagate the shape across."}),
            },
            "optional": {
                "flow": ("FLOW_FIELD", {"tooltip": "Optional precomputed flow field; bypasses NCC search."}),
                "search_radius": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "NCC search window radius in pixels when no flow is provided."}),
                # L7.10 RotoTrack (appended; defaults = the behaviour before L7.10)
                "track_method": (("auto", "point_flow", "translate", "similarity", "affine"), {"default": "auto", "tooltip": "auto: as before (flow per point when a flow is wired, else NCC per point). point_flow: every point and handle follows the optical flow on its own. translate / similarity / affine: fit ONE robust transform per frame and move the whole shape with it - steadier, keeps the shape's form. With a wired flow the transform is fitted to that flow inside the shape (occlusions down-weighted); without one, corner features in and around the shape are tracked (OpenCV pyramidal LK, forward-backward checked), falling back to a computed flow when OpenCV or the features are missing."}),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Frame the roto shape is drawn on. Tracking runs forward AND backward from it. The seed is the roto's frame at this index (its last frame if it has fewer)."}),
            },
        }

    def execute(self, roto: RotoShape, frames: torch.Tensor, flow=None, search_radius: int = 8,
                track_method: str = "auto", reference_frame: int = 0):
        require_image_bhwc(frames)
        if track_method != "auto" or int(reference_frame) != 0:
            return self._track(roto, frames, flow, int(search_radius), track_method, int(reference_frame))
        # frames: (B,H,W,C) ComfyUI -> (B,C,H,W)
        if frames.shape[-1] in (1, 3, 4) and frames.shape[1] not in (1, 3, 4):
            frames_bchw = frames.permute(0, 3, 1, 2).contiguous()
        else:
            frames_bchw = frames
        B, _, H, W = frames_bchw.shape
        # Use first frame's ROTO; replicate or trim points across B.
        pts0 = roto.points[0].clone()  # (N,2)
        hin0 = roto.handles_in[0].clone()
        hout0 = roto.handles_out[0].clone()
        feather0 = roto.feather[0].clone()
        N = pts0.shape[0]
        out_pts = torch.zeros(B, N, 2)
        out_hin = torch.zeros(B, N, 2)
        out_hout = torch.zeros(B, N, 2)
        out_pts[0] = pts0
        out_hin[0] = hin0
        out_hout[0] = hout0
        velocity = torch.zeros(B, N, 2)
        confidence = torch.ones(B, N)

        if flow is not None and B - 1 <= flow.flow_fwd.shape[0]:
            # Use flow field for propagation.
            cur = pts0.clone()
            cur_in = hin0.clone()
            cur_out = hout0.clone()
            for t in range(1, B):
                _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
                f_t = flow.flow_fwd[t - 1]  # (2,H,W)
                disp = self._sample_flow(f_t, cur)
                cur = cur + disp
                cur_in = cur_in + self._sample_flow(f_t, cur_in)
                cur_out = cur_out + self._sample_flow(f_t, cur_out)
                out_pts[t] = cur
                out_hin[t] = cur_in
                out_hout[t] = cur_out
                velocity[t] = disp
        else:
            # Fallback: local NCC search per vertex.
            cur = pts0.clone()
            cur_in = hin0.clone()
            cur_out = hout0.clone()
            for t in range(1, B):
                disp = self._ncc_track(frames_bchw[t - 1], frames_bchw[t], cur, search_radius)
                cur = cur + disp
                cur_in = cur_in + disp
                cur_out = cur_out + disp
                out_pts[t] = cur
                out_hin[t] = cur_in
                out_hout[t] = cur_out
                velocity[t] = disp

        feather_b = feather0.unsqueeze(0).expand(B, -1).clone()
        animated = RotoShape(
            points=out_pts, handles_in=out_hin, handles_out=out_hout,
            feather=feather_b, canvas_h=H, canvas_w=W, closed=roto.closed, name=roto.name,
        )
        td = TrackingData(coords=out_pts, velocity=velocity, confidence=confidence,
                          canvas_h=H, canvas_w=W)
        return (animated, td)

    # ---- L7.10 RotoTrack: bidirectional tracking, internal flow, transform fit
    def _track(self, roto: RotoShape, frames: torch.Tensor, flow, search_radius: int,
               method: str, ref: int):
        frames_bchw = frames.permute(0, 3, 1, 2).contiguous()
        B, _, H, W = frames_bchw.shape
        ref = max(0, min(ref, B - 1))
        seed = min(ref, roto.T - 1)
        rigid = method in ("translate", "similarity", "affine")
        user_flow = flow is not None
        gray = None
        if rigid and not user_flow:
            # No wired flow: track corner features inside the shape (KLT). Dense flow over a flat, textureless
            # interior is near zero (aperture problem) and under-tracked a moving solid shape (measured live, L7.10).
            try:
                import cv2  # noqa: F401
                g = (0.299 * frames[..., 0] + 0.587 * frames[..., 1] + 0.114 * frames[..., 2])
                gray = (g.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
            except ImportError:
                gray = None
        if method != "auto" and flow is None and B > 1:
            from ..flow import ComputeOpticalFlow
            flow = ComputeOpticalFlow().execute(frames, "auto", 1.5)[0]
        have_flow = flow is not None and flow.flow_fwd.shape[0] >= B - 1 and B > 1
        if method == "auto" and flow is not None and not (flow.flow_bwd.shape[0] >= B - 1):
            have_flow = False
        N = roto.N
        out = {k: torch.zeros(B, N, 2) for k in ("p", "i", "o")}
        out["p"][ref] = roto.points[seed].float()
        out["i"][ref] = roto.handles_in[seed].float()
        out["o"][ref] = roto.handles_out[seed].float()
        velocity = torch.zeros(B, N, 2)
        confidence = torch.ones(B, N)

        def step(t_from: int, t_to: int):
            cp, ci, co = out["p"][t_from], out["i"][t_from], out["o"][t_from]
            fwd = t_to > t_from
            klt = self._klt_motion(gray[t_from], gray[t_to], cp, ci, co, roto.closed, H, W, method)                 if gray is not None else None
            if klt is not None:
                A, b, conf = klt
                out["p"][t_to], out["i"][t_to], out["o"][t_to] = cp @ A.T + b, ci @ A.T + b, co @ A.T + b
                confidence[t_to] = conf
                return
            if have_flow:
                # fwd[t] maps frame t -> t+1, bwd[t] maps frame t+1 -> t (sampled on the FROM frame's grid)
                f = flow.flow_fwd[t_from] if fwd else flow.flow_bwd[t_to]
                f = f.float()
                occ = None
                if fwd and getattr(flow, "occlusion_fwd", None) is not None and flow.occlusion_fwd.shape[0] > t_from:
                    occ = flow.occlusion_fwd[t_from].float()
                if rigid:
                    A, b, conf = self._fit_shape_motion(f, occ, cp, ci, co, roto.closed, H, W, method)
                    np_, ni, no = cp @ A.T + b, ci @ A.T + b, co @ A.T + b
                    confidence[t_to] = conf
                else:
                    np_ = cp + roto_ops.sample_field(f, cp)
                    ni = ci + roto_ops.sample_field(f, ci)
                    no = co + roto_ops.sample_field(f, co)
                    if occ is not None:
                        confidence[t_to] = 1.0 - roto_ops.sample_field(occ, cp)[:, 0].clamp(0, 1)
            else:
                d = self._ncc_track(frames_bchw[t_from], frames_bchw[t_to], cp, search_radius)
                np_, ni, no = cp + d, ci + d, co + d
            out["p"][t_to], out["i"][t_to], out["o"][t_to] = np_, ni, no

        for t in range(ref + 1, B):
            step(t - 1, t)
        for t in range(ref - 1, -1, -1):
            step(t + 1, t)
        if B > 1:   # as the legacy path: velocity[t] = motion from frame t-1 to t
            velocity[1:] = out["p"][1:] - out["p"][:-1]
        feather_b = roto.feather[seed].float().unsqueeze(0).expand(B, -1).clone()
        animated = RotoShape(points=out["p"], handles_in=out["i"], handles_out=out["o"], feather=feather_b,
                             canvas_h=H, canvas_w=W, closed=roto.closed, name=roto.name)
        td = TrackingData(coords=out["p"].clone(), velocity=velocity, confidence=confidence,
                          canvas_h=H, canvas_w=W)
        return (animated, td)

    @staticmethod
    def _klt_motion(g0, g1, cp, ci, co, closed, H, W, method):
        """Corner features in the (dilated) shape, pyramidal LK both ways, robust transform fit.
        Returns (A, b, confidence) or None when too few features survive."""
        import cv2
        import numpy as np
        need = {"translate": 1, "similarity": 2, "affine": 3}[method]
        if closed and cp.shape[0] >= 3:
            poly = splines.shape_to_polyline(cp[None], ci[None], co[None], closed=True, samples_per_segment=8)
            m = splines.rasterize_polygon_sdf(poly, H, W, feather=0.0, closed=True)[0]
            mask = (m > 0.5).numpy().astype(np.uint8) * 255
            ext = (poly[0].max(0).values - poly[0].min(0).values).max().item()
        else:
            mask = np.zeros((H, W), np.uint8)
            for x, y in cp.round().long().tolist():
                if 0 <= x < W and 0 <= y < H:
                    mask[y, x] = 255
            ext = float((cp.max(0).values - cp.min(0).values).max().item()) if cp.shape[0] > 1 else 16.0
        r = int(max(4, min(32, 0.1 * ext + 4)))   # the outline's corners sit ON the edge: widen the region
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=400, qualityLevel=0.01, minDistance=4, mask=mask, blockSize=5)
        if p0 is None or len(p0) < need:
            return None
        lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
        if p1 is None:
            return None
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
        fb = np.linalg.norm((p0r - p0).reshape(-1, 2), axis=1)
        good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.0)
        if int(good.sum()) < need:
            return None
        src = torch.from_numpy(p0.reshape(-1, 2)[good]).float()
        dst = torch.from_numpy(p1.reshape(-1, 2)[good]).float()
        A, b, inl = roto_ops.fit_transform(src, dst, torch.ones(src.shape[0]), method)
        return A, b, float(inl) * min(1.0, float(good.sum()) / max(1, len(p0)) * 2.0)

    @staticmethod
    def _fit_shape_motion(f, occ, cp, ci, co, closed, H, W, method):
        """Flow samples inside the shape (plus its points) -> robust transform."""
        sh = RotoShape(points=cp[None], handles_in=ci[None], handles_out=co[None],
                       feather=torch.zeros(1, cp.shape[0]), canvas_h=H, canvas_w=W, closed=closed)
        src = [cp]
        if closed and cp.shape[0] >= 3:
            poly = splines.shape_to_polyline(sh.points, sh.handles_in, sh.handles_out, closed=True,
                                             samples_per_segment=8)
            lo = poly[0].min(0).values.floor().clamp(min=0)
            hi = poly[0].max(0).values.ceil()
            x0, y0 = int(lo[0]), int(lo[1])
            x1, y1 = min(W - 1, int(hi[0])), min(H - 1, int(hi[1]))
            if x1 > x0 and y1 > y0:
                stride = max(1, int(math.sqrt((x1 - x0 + 1) * (y1 - y0 + 1) / 4000.0)))
                m = splines.rasterize_polygon_sdf(poly, H, W, feather=0.0, closed=True)[0]
                ys, xs = torch.meshgrid(torch.arange(y0, y1 + 1, stride), torch.arange(x0, x1 + 1, stride),
                                        indexing="ij")
                inside = m[ys, xs] > 0.5
                if inside.any():
                    src.append(torch.stack([xs[inside], ys[inside]], 1).float())
        src = torch.cat(src, 0)
        disp = roto_ops.sample_field(f, src)
        w = torch.ones(src.shape[0])
        if occ is not None:
            w = (1.0 - roto_ops.sample_field(occ, src)[:, 0]).clamp(0, 1)
        A, b, inl = roto_ops.fit_transform(src, src + disp, w, method)
        return A, b, inl

    @staticmethod
    def _sample_flow(flow_2hw: torch.Tensor, pts_n2: torch.Tensor) -> torch.Tensor:
        """Sample a (2,H,W) flow at (N,2) sub-pixel points -> (N,2)."""
        H, W = flow_2hw.shape[-2:]
        x = pts_n2[:, 0].clamp(0, W - 1)
        y = pts_n2[:, 1].clamp(0, H - 1)
        x0 = x.floor().long(); x1 = (x0 + 1).clamp(max=W - 1)
        y0 = y.floor().long(); y1 = (y0 + 1).clamp(max=H - 1)
        wx = x - x0.float(); wy = y - y0.float()
        f00 = flow_2hw[:, y0, x0]; f10 = flow_2hw[:, y0, x1]
        f01 = flow_2hw[:, y1, x0]; f11 = flow_2hw[:, y1, x1]
        sampled = (f00 * (1 - wx) * (1 - wy) + f10 * wx * (1 - wy)
                   + f01 * (1 - wx) * wy + f11 * wx * wy)
        return sampled.T  # (N,2)

    @staticmethod
    def _ncc_track(a_chw: torch.Tensor, b_chw: torch.Tensor, pts: torch.Tensor, radius: int) -> torch.Tensor:
        """Cheap normalized cross-correlation per vertex inside a small
        search window. Patch size = 7x7. Returns (N,2) displacement.
        """
        C, H, W = a_chw.shape
        patch = 3
        N = pts.shape[0]
        disp = torch.zeros(N, 2)
        for i in range(N):
            cx = int(round(float(pts[i, 0].item())))
            cy = int(round(float(pts[i, 1].item())))
            x0 = max(cx - patch, 0); x1 = min(cx + patch + 1, W)
            y0 = max(cy - patch, 0); y1 = min(cy + patch + 1, H)
            tmpl = a_chw[:, y0:y1, x0:x1]
            if tmpl.numel() == 0:
                continue
            ph, pw = tmpl.shape[-2:]
            best = (-1e9, 0, 0)
            tmpl_n = tmpl - tmpl.mean()
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    sy0 = y0 + dy; sx0 = x0 + dx
                    sy1 = sy0 + ph; sx1 = sx0 + pw
                    if sy0 < 0 or sx0 < 0 or sy1 > H or sx1 > W:
                        continue
                    cand = b_chw[:, sy0:sy1, sx0:sx1]
                    cand_n = cand - cand.mean()
                    num = (tmpl_n * cand_n).sum().item()
                    den = (tmpl_n.norm() * cand_n.norm()).clamp_min(1e-8).item()
                    score = num / den
                    if score > best[0]:
                        best = (score, dx, dy)
            disp[i, 0] = best[1]; disp[i, 1] = best[2]
        return disp


# ---------------- Roto Shape Renderer ----------------

@resilient
class RotoShapeRenderer:
    DESCRIPTION = "Rasterize a ROTO_SHAPE to a per-frame mask with optional flow-driven directional motion blur."
    CATEGORY = "NukeMax/Roto"
    FUNCTION = "execute"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    OUTPUT_TOOLTIPS = ("Rasterized per-frame roto mask.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "roto": ("ROTO_SHAPE", {"tooltip": "Roto shape to rasterize."}),
                "samples_per_segment": ("INT", {"default": 16, "min": 2, "max": 128, "tooltip": "Bezier sampling density per segment when building the polyline."}),
                "feather_override": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 256.0, "step": 0.1, "tooltip": "Feather radius in pixels; <0 uses the per-vertex feather mean."}),
            },
            "optional": {
                "flow": ("FLOW_FIELD", {"tooltip": "Optional flow used to drive directional motion blur."}),
                "motion_blur_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip": "Multiplier on flow vectors for the directional blur amount."}),
                # L7.10 (appended; defaults = the output before L7.10, bit for bit)
                "feather_mode": (("uniform", "per_point"), {"default": "uniform", "tooltip": "uniform: one feather for the whole shape (the override, else the mean of the per-point feathers) - as before. per_point: every point's own feather (set per point in the roto editor), blended along each segment; the falloff at a pixel comes from the nearest point of the outline. A feather_override >= 0 still wins."}),
                "shutter": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip": "Shape motion blur: shutter length in frames (0.5 = 180 degrees). The shape is rendered at shutter_samples times inside the interval (points, handles and feather interpolated between frames) and averaged. 0 = off (exactly the unblurred mask)."}),
                "shutter_samples": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Shape renders averaged per frame when shutter > 0. More = smoother blur, slower (cost x samples)."}),
                "shutter_offset": (("centred", "start", "end"), {"default": "centred", "tooltip": "Where the shutter interval sits around the frame: centred on it, starting at it, or ending at it."}),
            },
        }

    def execute(self, roto: RotoShape, samples_per_segment: int, feather_override: float,
                flow=None, motion_blur_strength: float = 0.0, feather_mode: str = "uniform",
                shutter: float = 0.0, shutter_samples: int = 8, shutter_offset: str = "centred"):
        # A shape with NO POINTS covers nothing - that is an empty mask at the
        # requested canvas size, not an error. Previously this reached
        # shape_to_polyline and died reshaping an empty tensor to (N,2)
        # ("expanded size of the tensor (2) must match the existing size (0)"),
        # which @resilient swallowed into a fallback mask. The P0 loudness change
        # (on_error now raises by default) surfaced it as a real crash.
        n_pts = int(roto.points.shape[-2]) if roto.points.ndim >= 2 else 0
        if n_pts == 0:
            t = int(roto.points.shape[0]) if roto.points.ndim >= 3 else 1
            return (torch.zeros(max(1, t), roto.canvas_h, roto.canvas_w, dtype=torch.float32),)

        if feather_mode == "per_point" or (shutter > 0 and roto.T > 1):
            mask = self._render_l710(roto, samples_per_segment, feather_override, feather_mode,
                                     float(shutter), int(shutter_samples), shutter_offset)
            return (self._flow_blur(mask, flow, motion_blur_strength).clamp(0, 1),)

        polyline = splines.shape_to_polyline(
            roto.points, roto.handles_in, roto.handles_out,
            closed=roto.closed, samples_per_segment=samples_per_segment,
        )
        # .mean() of an empty feather tensor is NaN, which then poisons the SDF.
        feather = (
            feather_override
            if feather_override >= 0
            else (float(roto.feather.mean().item()) if roto.feather.numel() else 0.0)
        )
        mask = splines.rasterize_polygon_sdf(
            polyline, H=roto.canvas_h, W=roto.canvas_w, feather=feather, closed=roto.closed,
        )  # (T,H,W)
        # Optional flow-driven motion blur (per-pair).
        if flow is not None and motion_blur_strength > 0 and mask.shape[0] > 1:
            T = mask.shape[0]
            blurred = mask.clone().unsqueeze(1)  # (T,1,H,W)
            for t in range(min(T, flow.flow_fwd.shape[0] + 1) - 1):
                _c2c_check_interrupt()
                f = flow.flow_fwd[t] * motion_blur_strength  # (2,H,W)
                dx = f[0:1].unsqueeze(0); dy = f[1:2].unsqueeze(0)
                blurred[t:t + 1] = blur.directional_blur(blurred[t:t + 1], dx, dy, samples=8)
            mask = blurred.squeeze(1)
        return (mask.clamp(0, 1),)

    @staticmethod
    def _flow_blur(mask, flow, strength):
        if flow is None or strength <= 0 or mask.shape[0] <= 1:
            return mask
        T = mask.shape[0]
        blurred = mask.clone().unsqueeze(1)
        for t in range(min(T, flow.flow_fwd.shape[0] + 1) - 1):
            _c2c_check_interrupt()
            f = flow.flow_fwd[t] * strength
            blurred[t:t + 1] = blur.directional_blur(blurred[t:t + 1], f[0:1].unsqueeze(0), f[1:2].unsqueeze(0),
                                                     samples=8)
        return blurred.squeeze(1)

    @staticmethod
    def _render_l710(roto, sps, feather_override, feather_mode, shutter, samples, offset):
        """Per-point feather and/or shutter-sampled shape motion blur."""
        H, W, T = roto.canvas_h, roto.canvas_w, roto.T
        if feather_mode != "per_point":
            # uniform = ONE value for the whole shape (mean over all frames), as the legacy path
            u = feather_override if feather_override >= 0 else (
                float(roto.feather.mean().item()) if roto.feather.numel() else 0.0)
            feather_override = u
        def render(p, i, o, fe):
            return roto_ops.rasterize_shape(p[None], i[None], o[None], fe[None], H, W, roto.closed, sps,
                                            feather_mode, feather_override)[0]
        out = torch.zeros(T, H, W, dtype=torch.float32)
        for t in range(T):
            _c2c_check_interrupt()
            if shutter <= 0 or T == 1:
                out[t] = render(roto.points[t], roto.handles_in[t], roto.handles_out[t], roto.feather[t])
                continue
            acc = torch.zeros(H, W, dtype=torch.float32)
            taus = roto_ops.shutter_times(t, shutter, samples, offset)
            for tau in taus:
                acc += render(roto_ops.lerp_frames(roto.points, tau), roto_ops.lerp_frames(roto.handles_in, tau),
                              roto_ops.lerp_frames(roto.handles_out, tau), roto_ops.lerp_frames(roto.feather, tau))
            out[t] = acc / len(taus)
        return out


# ---------------- Roto Shape To Diffusion Guidance ----------------

@resilient
class RotoShapeToDiffusionGuidance:
    """Dual-output bridge: hard mask, soft inpaint mask, latent-space mask,
    and SAM-style point/box prompts as JSON.
    """
    DESCRIPTION = "Convert a roto shape into hard, soft, and latent-resolution masks plus SAM-style box+point prompts as JSON."
    CATEGORY = "NukeMax/Roto"
    FUNCTION = "execute"
    RETURN_TYPES = ("MASK", "MASK", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("mask_hard", "mask_soft", "mask_latent", "sam_prompts_json", "svg")
    OUTPUT_TOOLTIPS = ("Hard binary roto mask at canvas resolution.", "Soft Gaussian-feathered roto mask for inpainting.", "Roto mask downsampled to latent resolution.", "JSON list of per-frame SAM prompts (boxes, points, labels).", "The shape as SVG text (L7.10): one cubic <path> per frame, per-point feather kept as data-feather. Save it as .svg for Illustrator / Inkscape / Nuke, or load it back with Roto Shape From File.")


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "roto": ("ROTO_SHAPE", {"tooltip": "Roto shape to convert into diffusion guidance."}),
                "soft_radius_px": ("FLOAT", {"default": 16.0, "min": 0.0, "max": 256.0, "tooltip": "Gaussian feather radius in pixels for the soft mask."}),
                "latent_downscale": ("INT", {"default": 8, "min": 1, "max": 32, "tooltip": "Spatial downscale factor for the latent-resolution mask (e.g. 8 for SD VAE)."}),
                "samples_per_segment": ("INT", {"default": 16, "min": 2, "max": 128, "tooltip": "Bezier sampling density per segment."}),
            },
        }

    def execute(self, roto: RotoShape, soft_radius_px: float, latent_downscale: int,
                samples_per_segment: int):
        polyline = splines.shape_to_polyline(
            roto.points, roto.handles_in, roto.handles_out,
            closed=roto.closed, samples_per_segment=samples_per_segment,
        )
        hard = splines.rasterize_polygon_sdf(polyline, roto.canvas_h, roto.canvas_w, feather=0.0, closed=roto.closed)
        # Soft mask: gaussian-blurred hard mask
        h_bchw = hard.unsqueeze(1)
        soft = blur.gaussian_blur(h_bchw, soft_radius_px / 3.0).squeeze(1).clamp(0, 1)
        # Latent mask: downscale hard
        H_l = max(1, roto.canvas_h // latent_downscale)
        W_l = max(1, roto.canvas_w // latent_downscale)
        latent = torch.nn.functional.interpolate(h_bchw, size=(H_l, W_l), mode="area").squeeze(1)
        # SAM prompts: bounding boxes + centroid points per frame
        prompts = []
        for t in range(roto.T):
            pts = polyline[t]
            x0 = float(pts[:, 0].min()); x1 = float(pts[:, 0].max())
            y0 = float(pts[:, 1].min()); y1 = float(pts[:, 1].max())
            cx = float(pts[:, 0].mean()); cy = float(pts[:, 1].mean())
            prompts.append({
                "frame": t,
                "boxes": [[x0, y0, x1, y1]],
                "points": [[cx, cy]],
                "labels": [1],
            })
        from ...core import roto_svg
        return (hard.clamp(0, 1), soft, latent.clamp(0, 1), json.dumps(prompts), roto_svg.roto_shape_to_svg(roto))


# ---------------- Roto Keyframe Interpolator ----------------

@resilient
class RotoKeyframeInterp:
    """Interpolate a sparse-keyframe ROTO_SHAPE to a dense per-frame ROTO_SHAPE.

    The input shape stores a small set of keyframes (e.g. T=2 for frame
    1 and frame 10). This node expands it to T_out frames using
    smoothstep (Hermite) interpolation between adjacent keyframes — so
    point positions and bezier handles tween smoothly, not snap.
    """
    DESCRIPTION = "Interpolate sparse-keyframe roto data to a dense per-frame ROTO_SHAPE using smoothstep tweening between keyframes."
    CATEGORY = "NukeMax/Roto"
    FUNCTION = "execute"
    RETURN_TYPES = ("ROTO_SHAPE",)
    RETURN_NAMES = ("roto",)
    OUTPUT_TOOLTIPS = ("Dense per-frame interpolated roto shape; connect to Roto Shape Renderer, Roto Shape Stack, or Roto Shape To Diffusion Guidance.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "roto": ("ROTO_SHAPE", {"tooltip": "Sparse-keyframe roto shape to interpolate across frames."}),
                "keyframe_indices": ("STRING", {
                    "default": "0,9",
                    "tooltip": "Comma-separated 0-based frame indices the input keyframes correspond to.",
                }),
                "frame_count": ("INT", {"default": 10, "min": 1, "max": 4096, "tooltip": "Total number of output frames to generate. Raising it extends the sequence; lowering it shortens it."}),
                "easing": (("linear", "smoothstep", "smootherstep"), {"default": "smoothstep", "tooltip": "Interpolation curve between adjacent keyframes: linear moves at constant speed, while smoothstep and smootherstep ease in and out."}),
            },
        }

    def execute(self, roto, keyframe_indices: str, frame_count: int, easing: str):
        kf = [int(s.strip()) for s in keyframe_indices.split(",") if s.strip() != ""]
        if len(kf) != roto.points.shape[0]:
            # fallback: assume evenly spaced
            kf = list(range(roto.points.shape[0]))
        Tin, N = roto.points.shape[:2]
        Tout = int(frame_count)
        out_pts = torch.zeros(Tout, N, 2)
        out_hin = torch.zeros(Tout, N, 2)
        out_hout = torch.zeros(Tout, N, 2)
        out_feather = torch.zeros(Tout, N)

        def ease(t):
            if easing == "linear":  return t
            if easing == "smoothstep":   return t * t * (3 - 2 * t)
            return t * t * t * (t * (t * 6 - 15) + 10)

        for f in range(Tout):
            # Find surrounding keyframes.
            if f <= kf[0]:
                a = b = 0; t = 0.0
            elif f >= kf[-1]:
                a = b = Tin - 1; t = 0.0
            else:
                for i in range(len(kf) - 1):
                    if kf[i] <= f <= kf[i + 1]:
                        a, b = i, i + 1
                        span = max(1, kf[i + 1] - kf[i])
                        t = (f - kf[i]) / span
                        break
            te = ease(t)
            out_pts[f]     = roto.points[a] * (1 - te) + roto.points[b] * te
            out_hin[f]     = roto.handles_in[a] * (1 - te) + roto.handles_in[b] * te
            out_hout[f]    = roto.handles_out[a] * (1 - te) + roto.handles_out[b] * te
            out_feather[f] = roto.feather[a] * (1 - te) + roto.feather[b] * te

        keyed = getattr(roto, "keyed", None)
        if keyed is not None and not bool(keyed.all()):
            # L7.10 per-point keyframes: every point tweens between ITS OWN keys only.
            out_pts, out_hin, out_hout, out_feather = self._per_point(roto, kf, Tout, ease)

        return (RotoShape(points=out_pts, handles_in=out_hin, handles_out=out_hout,
                          feather=out_feather, canvas_h=roto.canvas_h, canvas_w=roto.canvas_w,
                          closed=roto.closed, name=roto.name),)

    @staticmethod
    def _per_point(roto, kf, Tout, ease):
        keyed = roto.keyed.bool()
        Tin, N = keyed.shape
        res = []
        for src in (roto.points, roto.handles_in, roto.handles_out, roto.feather):
            dense = torch.zeros((Tout,) + tuple(src.shape[1:]), dtype=src.dtype)
            for n in range(N):
                ks = [k for k in range(Tin) if bool(keyed[k, n])]
                if not ks:
                    ks = list(range(Tin))
                times = [kf[k] for k in ks]
                for f in range(Tout):
                    if f <= times[0]:
                        dense[f, n] = src[ks[0], n]
                    elif f >= times[-1]:
                        dense[f, n] = src[ks[-1], n]
                    else:
                        for j in range(len(ks) - 1):
                            if times[j] <= f <= times[j + 1]:
                                span = max(1, times[j + 1] - times[j])
                                te = ease((f - times[j]) / span)
                                dense[f, n] = src[ks[j], n] * (1 - te) + src[ks[j + 1], n] * te
                                break
            res.append(dense)
        return tuple(res)


from .roto_stack import (
    RotoShapeStack,
    NODE_CLASS_MAPPINGS as _STACK_NCM,
    NODE_DISPLAY_NAME_MAPPINGS as _STACK_NDM,
)


NODE_CLASS_MAPPINGS = {
    "NukeMax_RotoSplineEditor": RotoSplineEditor,
    "NukeMax_RotoShapeFromFile": RotoShapeFromFile,
    "NukeMax_RotoShapeToAITracker": RotoShapeToAITracker,
    "NukeMax_RotoShapeRenderer": RotoShapeRenderer,
    "NukeMax_RotoShapeToDiffusionGuidance": RotoShapeToDiffusionGuidance,
    "NukeMax_RotoKeyframeInterp": RotoKeyframeInterp,
    **_STACK_NCM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_RotoSplineEditor": "Roto Spline Editor",
    "NukeMax_RotoShapeFromFile": "Roto Shape From File",
    "NukeMax_RotoShapeToAITracker": "Roto Shape → AI Tracker",
    "NukeMax_RotoShapeRenderer": "Roto Shape Renderer",
    "NukeMax_RotoShapeToDiffusionGuidance": "Roto Shape → Diffusion Guidance",
    "NukeMax_RotoKeyframeInterp": "Roto Keyframe Interp",
    **_STACK_NDM,
}