"""Essentials 3 — more core Nuke daily-drivers (batch 3):

  Filter:    Blur (Gaussian), EdgeDetect, Emboss, Bilateral, ZDefocus, MinMax
  Transform: Position, ContactSheet, AppendClip
  Generate:  Text, Grid, Vignette
  Color:     ChannelMixer, HistEQ

Pure-torch on [B,H,W,C] float 0..1 (cv2/PIL used only where noted, guarded),
matching the existing NukeMax node style (resilient, alpha-preserving, hashed).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._tensor_util import reflect_pad
from ..._tensor_util import check_frame_counts
from ..._interrupt_check import check as _c2c_check_interrupt

try:
    import cv2
    import numpy as np
    _HAVE_CV2 = True
except Exception:  # noqa: BLE001
    _HAVE_CV2 = False

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAVE_PIL = True
except Exception:  # noqa: BLE001
    _HAVE_PIL = False

_LUMA = (0.2126, 0.7152, 0.0722)


def _split(image):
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


def _gauss1d(n, sigma, device, dtype):
    n = max(1, int(n))
    xs = torch.arange(2 * n + 1, device=device, dtype=dtype) - n
    k = torch.exp(-(xs ** 2) / (2 * sigma * sigma))
    return k / k.sum()


def _sep_blur(img_bhwc, rx, ry):
    """Separable Gaussian blur with independent x/y radii (pixels)."""
    rx = int(max(0, round(rx)))
    ry = int(max(0, round(ry)))
    if rx < 1 and ry < 1:
        return img_bhwc
    x = img_bhwc.permute(0, 3, 1, 2)
    Cc = x.shape[1]
    if rx >= 1:
        kx = _gauss1d(rx, max(0.5, rx / 2.0), x.device, x.dtype).view(1, 1, 1, -1).repeat(Cc, 1, 1, 1)
        x = F.conv2d(reflect_pad(x, (rx, rx, 0, 0)), kx, groups=Cc)
    if ry >= 1:
        ky = _gauss1d(ry, max(0.5, ry / 2.0), x.device, x.dtype).view(1, 1, -1, 1).repeat(Cc, 1, 1, 1)
        x = F.conv2d(reflect_pad(x, (0, 0, ry, ry)), ky, groups=Cc)
    return x.permute(0, 2, 3, 1)


def _conv3x3(img_bhwc, kernel):
    """Apply a 3x3 kernel (list of 9) to each channel independently."""
    x = img_bhwc.permute(0, 3, 1, 2)
    Cc = x.shape[1]
    k = torch.tensor(kernel, device=x.device, dtype=x.dtype).view(1, 1, 3, 3).repeat(Cc, 1, 1, 1)
    x = F.conv2d(reflect_pad(x, (1, 1, 1, 1)), k, groups=Cc)
    return x.permute(0, 2, 3, 1)


# ───────────────────────── Filter ─────────────────────────
@resilient
class Blur:
    DESCRIPTION = "Gaussian blur with independent horizontal / vertical size (Nuke Blur)."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Gaussian-blurred image (optionally including alpha); connect to Merge, Glow, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to apply separable Gaussian blur to."}),
            "size": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 256.0, "step": 0.5, "tooltip": "Vertical blur radius in pixels (horizontal radius is size * aspect). Raising it blurs more strongly; 0 leaves the image sharp."}),
            "aspect": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 20.0, "step": 0.05,
                                 "tooltip": "vertical = size, horizontal = size*aspect"}),
            "blur_alpha": ("BOOLEAN", {"default": True, "tooltip": "Blur the alpha channel along with RGB; turn off to keep the alpha matte crisp."}),
        }}
    def execute(self, image, size, aspect, blur_alpha):
        require_image_bhwc(image)
        rgb, a = _split(image)
        rx, ry = size * aspect, size
        rgb = _sep_blur(rgb, rx, ry)
        if a is not None and blur_alpha:
            a = _sep_blur(a, rx, ry).clamp(0, 1)
        return (_join(rgb, a),)


@resilient
class EdgeDetect:
    DESCRIPTION = "Edge detection (Sobel / Prewitt / Laplacian / Roberts) on luma → matte."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK"); RETURN_NAMES = ("image", "mask")
    OUTPUT_TOOLTIPS = (
        "Detected edge magnitude as an RGB image; connect to Merge or Viewer.",
        "Detected edge magnitude as a mask in [0,1]; connect to Premult, Keymix, or Merge mask.",
    )
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to detect edges on."}),
            "operator": (["sobel", "prewitt", "laplacian", "roberts"], {"tooltip": "3x3 edge-detection filter kernel (sobel, prewitt, laplacian, or roberts)."}),
            "gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.1, "tooltip": "Multiplier applied to edge magnitudes before clamping to [0,1]. Raising it makes fainter edges brighter; lowering it dims them."}),
            "colored": ("BOOLEAN", {"default": False, "tooltip": "Per-channel edges instead of luma."}),
        }}
    def _grad(self, x, operator):
        if operator == "laplacian":
            return _conv3x3(x, [0, 1, 0, 1, -4, 1, 0, 1, 0]).abs()
        if operator == "roberts":
            gx = _conv3x3(x, [0, 0, 0, 0, 1, 0, 0, 0, -1])
            gy = _conv3x3(x, [0, 0, 0, 0, 0, 1, 0, -1, 0])
            return (gx ** 2 + gy ** 2).sqrt()
        if operator == "prewitt":
            gx = _conv3x3(x, [-1, 0, 1, -1, 0, 1, -1, 0, 1])
            gy = _conv3x3(x, [-1, -1, -1, 0, 0, 0, 1, 1, 1])
        else:  # sobel
            gx = _conv3x3(x, [-1, 0, 1, -2, 0, 2, -1, 0, 1])
            gy = _conv3x3(x, [-1, -2, -1, 0, 0, 0, 1, 2, 1])
        return (gx ** 2 + gy ** 2).sqrt()
    def execute(self, image, operator, gain, colored):
        require_image_bhwc(image)
        rgb, _ = _split(image)
        if colored:
            e = (self._grad(rgb, operator) * gain).clamp(0, 1)
            mask = _luma(e).clamp(0, 1)
            return (e, mask)
        l = _luma(rgb).unsqueeze(-1)
        e = (self._grad(l, operator) * gain).clamp(0, 1)
        return (e.repeat(1, 1, 1, 3), e[..., 0].clamp(0, 1))


@resilient
class Emboss:
    DESCRIPTION = "Directional emboss (relief) filter."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Directional relief-embossed image with alpha preserved; connect to Merge (overlay/soft_light) or Viewer.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to apply directional relief embossing to (alpha is preserved)."}),
            "angle": ("FLOAT", {"default": 135.0, "min": 0.0, "max": 360.0, "step": 5.0, "tooltip": "Light direction angle in degrees for the emboss relief kernel. Changing it rotates the highlight/shadow direction."}),
            "amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1, "tooltip": "Strength multiplier for the emboss relief. Raising it deepens the relief contrast; 0 flattens it."}),
            "grey": ("BOOLEAN", {"default": True, "tooltip": "Bias to mid-grey like a classic emboss."}),
        }}
    def execute(self, image, angle, amount, grey):
        require_image_bhwc(image)
        rgb, a = _split(image)
        th = math.radians(angle)
        dx, dy = math.cos(th), -math.sin(th)
        k = [-dx - dy, -dy, dx - dy,
             -dx, 0.0, dx,
             -dx + dy, dy, dx + dy]
        k = [v * amount for v in k]
        out = _conv3x3(rgb, k)
        if grey:
            out = out + 0.5
        return (_join(out, a),)


@resilient
class Bilateral:
    DESCRIPTION = "Edge-preserving (bilateral) smoothing — clean noise while keeping edges crisp."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Edge-preserving smoothed image with alpha preserved; connect to Color, Merge, or Keyer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to smooth while preserving edges (alpha is preserved)."}),
            "size": ("INT", {"default": 5, "min": 1, "max": 25, "tooltip": "Spatial neighborhood radius in pixels (diameter 2*size+1). Raising it smooths broader areas; lowering it keeps filtering local."}),
            "sigma_space": ("FLOAT", {"default": 4.0, "min": 0.5, "max": 50.0, "step": 0.5, "tooltip": "Spatial Gaussian falloff in pixels. Raising it gives distant pixels in the window more weight; lowering it concentrates weight near the center."}),
            "sigma_color": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Color-difference tolerance for blending across edges. Raising it smooths across stronger edges; lowering it preserves finer contrast edges."}),
        }}
    def execute(self, image, size, sigma_space, sigma_color):
        require_image_bhwc(image)
        rgb, a = _split(image)
        if _HAVE_CV2:
            out = torch.empty_like(rgb)
            d = int(size) * 2 + 1
            # L9.80 slice 6 (HDR audit): float32 through cv2 - the old uint8 hop clipped to 0..1 and to 256 levels
            arr = np.ascontiguousarray(rgb.detach().cpu().float().numpy())
            for i in range(arr.shape[0]):
                _c2c_check_interrupt()
                f = cv2.bilateralFilter(arr[i], d, float(sigma_color), float(sigma_space))
                out[i] = torch.from_numpy(f.reshape(arr[i].shape)).to(rgb.device, rgb.dtype)
            return (_join(out, a),)
        # Pure-torch fallback: windowed joint domain/range weighting.
        r = int(size)
        x = rgb.permute(0, 3, 1, 2)
        B, Cc, H, W = x.shape
        xp = reflect_pad(x, (r, r, r, r))
        acc = torch.zeros_like(x); wsum = torch.zeros(B, 1, H, W, device=x.device, dtype=x.dtype)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                shift = xp[:, :, r + dy:r + dy + H, r + dx:r + dx + W]
                ws = math.exp(-(dx * dx + dy * dy) / (2 * sigma_space * sigma_space))
                diff = ((shift - x) ** 2).sum(1, keepdim=True)
                wr = torch.exp(-diff / (2 * sigma_color * sigma_color))
                w = wr * ws
                acc += shift * w; wsum += w
        out = (acc / wsum.clamp(min=1e-6)).permute(0, 2, 3, 1)
        return (_join(out, a),)


@resilient
class ZDefocus:
    DESCRIPTION = "Depth-driven defocus — blur scales with distance from the focal plane (a depth map drives it)."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Depth-defocused image with alpha preserved; connect to Merge, ToneMap, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to defocus by depth (alpha is preserved)."}),
            "depth": ("IMAGE", {"tooltip": "Depth map (0=near .. 1=far). Luma is used."}),
            "focus_depth": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Normalized depth value kept sharply in focus. Raising it focuses farther back; lowering it focuses closer."}),
            "max_blur": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 128.0, "step": 1.0, "tooltip": "Maximum blur radius in pixels at the farthest distance from focus_depth. Raising it increases out-of-focus blur; 0 disables blur."}),
            "layers": ("INT", {"default": 6, "min": 2, "max": 16, "tooltip": "Number of discrete depth blur bands composited. Raising it produces smoother depth transitions at higher compute cost."}),
        }, "optional": {
            # L7.11 slice 4: appended optional inputs; the defaults reproduce the old output bit for bit.
            "band_blend": (["hard", "smooth"], {"default": "hard", "tooltip": "How neighbouring depth bands meet. hard = the original stepped bands (visible seams on depth ramps); smooth = each pixel mixes the two nearest band blurs by its exact defocus amount, so ramps defocus without steps."}),
            "bokeh": (["gaussian", "disc", "polygon"], {"default": "gaussian", "tooltip": "Shape of the out-of-focus blur. gaussian = the original soft blur; disc = round lens bokeh; polygon = N-blade aperture bokeh (see blades / blade_rotation). disc/polygon are slower (FFT per band)."}),
            "blades": ("INT", {"default": 6, "min": 3, "max": 12, "tooltip": "Aperture blade count for bokeh=polygon. Ignored for gaussian and disc."}),
            "blade_rotation": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 360.0, "step": 1.0, "tooltip": "Rotation of the polygon aperture in degrees for bokeh=polygon. Ignored otherwise."}),
            # L7.11 slice 12: depth modes, focal point, size in pixels, occlusion. Defaults = old output.
            "depth_mode": (["normalized", "distance", "inverse_distance"], {"default": "normalized", "tooltip": "How the depth map is read. normalized = the original 0=near..1=far map, blur grows linearly away from focus_depth; distance = raw camera distance (larger = farther); inverse_distance = 1/distance (larger = nearer, e.g. many monocular depth models). The two physical modes use the thin-lens circle of confusion |1 - focal/z| and focus on focal_distance."}),
            "focal_distance": ("FLOAT", {"default": 1.0, "min": 0.0001, "max": 1000000.0, "step": 0.01, "tooltip": "Focus plane as a camera distance (same units as the depth map in distance mode; inverse_distance maps are inverted first). Only used by distance / inverse_distance without a focal point."}),
            "use_focal_point": ("BOOLEAN", {"default": False, "tooltip": "Pick the focus from the depth map itself: the depth sampled at focal_x, focal_y (per frame) becomes the focus plane, overriding focus_depth / focal_distance."}),
            "focal_x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Horizontal position of the focal point (0 = left, 1 = right). Only with use_focal_point."}),
            "focal_y": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Vertical position of the focal point (0 = top, 1 = bottom). Only with use_focal_point."}),
            "size": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1024.0, "step": 0.5, "tooltip": "Blur size in pixels per unit of circle of confusion (Nuke size); max_blur then acts as the maximum (Nuke maximum) clamp. 0 = original behaviour (blur reaches max_blur at the farthest normalised distance; physical modes normalise to the frame's largest CoC)."}),
            "occlusion": ("BOOLEAN", {"default": False, "tooltip": "Foreground-over-background layering: depth layers are blurred with their own coverage and composited back to front, so a sharp subject is not smeared by the blurred background behind it and a blurred foreground spreads over what is behind it. Uses hard bands (band_blend is ignored); slower."}),
        }}
    def execute(self, image, depth, focus_depth, max_blur, layers, band_blend="hard", bokeh="gaussian",
                blades=6, blade_rotation=0.0, depth_mode="normalized", focal_distance=1.0,
                use_focal_point=False, focal_x=0.5, focal_y=0.5, size=0.0, occlusion=False):
        require_image_bhwc(image)
        check_frame_counts(image.shape[0], depth.shape[0], "image", "depth")   # A22 L9.137
        rgb, a = _split(image)
        d = _luma(depth[..., :3]) if depth.shape[-1] >= 3 else depth[..., 0]
        if d.shape[1:3] != rgb.shape[1:3]:
            d = F.interpolate(d.unsqueeze(1), size=rgb.shape[1:3], mode="bilinear",
                              align_corners=False).squeeze(1)
        if depth_mode not in ("normalized", "distance", "inverse_distance"):
            raise ValueError(f"depth_mode must be 'normalized', 'distance' or 'inverse_distance', got {depth_mode!r}.")
        default_path = (depth_mode == "normalized" and not use_focal_point and float(size) <= 0.0)
        if default_path:
            coc = (d - focus_depth).abs()  # 0 at focus .. up to ~max(focus,1-focus)
            denom = max(focus_depth, 1.0 - focus_depth, 1e-3)
            coc = (coc / denom).clamp(0, 1)  # [B,H,W] normalised blur strength
            near = d < focus_depth
        else:
            coc, near = _zdefocus_coc(d, depth_mode, focus_depth, focal_distance, use_focal_point,
                                      focal_x, focal_y, float(size), float(max_blur))
        n = int(layers)
        if band_blend not in ("hard", "smooth"):
            raise ValueError(f"band_blend must be 'hard' or 'smooth', got {band_blend!r}.")
        if bokeh not in ("gaussian", "disc", "polygon"):
            raise ValueError(f"bokeh must be 'gaussian', 'disc' or 'polygon', got {bokeh!r}.")
        if bokeh == "gaussian":
            blur = lambda radius: _sep_blur(rgb, radius, radius)  # noqa: E731  (original path)
        else:
            nblades = int(blades) if bokeh == "polygon" else 0
            blur = lambda radius: _aperture_blur(rgb, radius, nblades, float(blade_rotation))  # noqa: E731
        if occlusion:
            return (_join(_zdefocus_layered(rgb, coc, near, n, max_blur, bokeh, blades, blade_rotation), a),)
        if band_blend == "smooth":
            # Tent weights over the bands (they sum to 1): pixel at position p = coc*(n-1) mixes
            # band floor(p) and floor(p)+1 linearly. Band 0 is the sharp plate.
            pos = coc * (n - 1)
            out = torch.zeros_like(rgb)
            for i in range(n):
                _c2c_check_interrupt()
                w = (1.0 - (pos - i).abs()).clamp(min=0.0).to(rgb.dtype).unsqueeze(-1)
                if not bool((w > 0).any()):
                    continue
                band = rgb if i == 0 else blur(i / (n - 1) * max_blur)
                out = out + band * w
            return (_join(out, a),)
        out = rgb.clone()
        # Composite progressively-blurred copies, selecting each by a CoC band.
        for i in range(1, n):
            _c2c_check_interrupt()
            t = i / (n - 1)
            radius = t * max_blur
            blurred = blur(radius)
            lo = (i - 0.5) / (n - 1)
            w = (coc >= lo).to(rgb.dtype).unsqueeze(-1)
            out = out * (1 - w) + blurred * w
        return (_join(out, a),)


def _zdefocus_coc(d, depth_mode, focus_depth, focal_distance, use_focal_point, fx, fy, size, max_blur):
    """L7.11 slice 12: normalised CoC [B,H,W] in 0..1 (1 = max_blur px) and the near-of-focus mask.

    normalized: |d - f| (f in map units). distance / inverse_distance: thin-lens |1 - f/z| with z the
    camera distance (inverse maps are inverted). size > 0: radius = size * raw CoC px, clamped by max_blur;
    size == 0: normalised by max(f, 1-f) (normalized) or by the frame's largest CoC (physical modes)."""
    B, H, W = d.shape
    d = d.float()
    if depth_mode == "inverse_distance":
        z = 1.0 / d.clamp(min=1e-6)
    else:
        z = d
    if use_focal_point:
        xi = min(W - 1, max(0, int(round(float(fx) * (W - 1)))))
        yi = min(H - 1, max(0, int(round(float(fy) * (H - 1)))))
        f = z[:, yi, xi].view(B, 1, 1)
    elif depth_mode == "normalized":
        f = torch.full((B, 1, 1), float(focus_depth), dtype=z.dtype, device=z.device)
    else:
        f = torch.full((B, 1, 1), float(focal_distance), dtype=z.dtype, device=z.device)
    if depth_mode == "normalized":
        raw = (z - f).abs()
        norm = torch.maximum(f, 1.0 - f).clamp(min=1e-3)
    else:
        z = z.clamp(min=1e-6)
        raw = (1.0 - f / z).abs()
        norm = raw.amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    near = z < f
    if size > 0.0:
        coc = (raw * size / max(max_blur, 1e-6)).clamp(0, 1) if max_blur > 0 else torch.zeros_like(raw)
    else:
        coc = (raw / norm).clamp(0, 1)
    return coc, near


def _zdefocus_layered(rgb, coc, near, n, max_blur, bokeh, blades, blade_rotation):
    """L7.11 slice 12: occlusion-aware ZDefocus. Each (side, band) layer is blurred premultiplied with its
    own coverage and composited 'over' back to front: far side from largest CoC to the focus plane, then
    near side from the focus plane outwards, so nearer layers always sit on top."""
    idx = torch.round(coc * (n - 1)).long()  # band per pixel
    def blur(x, radius):
        if bokeh == "gaussian":
            return _sep_blur(x, radius, radius)
        nb = int(blades) if bokeh == "polygon" else 0
        return _aperture_blur(x, radius, nb, float(blade_rotation))
    order = [(False, i) for i in range(n - 1, -1, -1)] + [(True, i) for i in range(n)]
    acc = torch.zeros_like(rgb)
    acc_a = torch.zeros_like(rgb[..., :1])
    for is_near, i in order:
        _c2c_check_interrupt()
        m = ((idx == i) & (near == is_near)).to(rgb.dtype).unsqueeze(-1)
        if not bool((m > 0).any()):
            continue
        layer = torch.cat([rgb * m, m], dim=-1)
        if i > 0:
            layer = blur(layer, i / (n - 1) * max_blur)
        la = layer[..., 3:4].clamp(0, 1)
        acc = acc * (1 - la) + layer[..., :3]
        acc_a = acc_a * (1 - la) + la
    out = acc / acc_a.clamp(min=1e-6)
    return torch.where(acc_a > 1e-4, out, rgb)


def _aperture_blur(rgb_bhwc, radius, blades, rot_deg):
    """Disc (blades=0) or N-blade polygon bokeh blur of radius px; reuses the LensBlur aperture kernel."""
    from ..lens.optics_look import aperture_kernel, _fft_blur
    if radius < 0.75:
        return rgb_bhwc
    x = rgb_bhwc.movedim(-1, 1).float()
    k, ks = aperture_kernel(radius, blades, rot_deg, x.device)
    return _fft_blur(x, k, ks).movedim(1, -1).to(rgb_bhwc.dtype)


@resilient
class MinMax:
    DESCRIPTION = "Morphological min / max / range filter (grow or shrink bright regions)."
    CATEGORY = "NukeMax/Filter"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Morphologically filtered image with alpha preserved; connect to Blur, Merge, or matte nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch for morphological filtering (alpha is preserved)."}),
            "operation": (["max (dilate)", "min (erode)", "range"], {"tooltip": "Morphological operator: max (dilate) expands brights, min (erode) shrinks brights, range outputs max - min."}),
            "size": ("INT", {"default": 3, "min": 1, "max": 49, "tooltip": "Window radius in pixels (kernel size 2*size+1). Raising it expands or erodes over a wider neighborhood; lowering it keeps changes tighter."}),
        }}
    def execute(self, image, operation, size):
        require_image_bhwc(image)
        rgb, a = _split(image)
        x = rgb.permute(0, 3, 1, 2)
        k = int(size) * 2 + 1
        mx = F.max_pool2d(x, k, stride=1, padding=k // 2)
        if operation.startswith("max"):
            out = mx
        elif operation.startswith("min"):
            out = -F.max_pool2d(-x, k, stride=1, padding=k // 2)
        else:
            mn = -F.max_pool2d(-x, k, stride=1, padding=k // 2)
            out = mx - mn
        return (_join(out.permute(0, 2, 3, 1), a),)


# ───────────────────────── Transform ─────────────────────────
@resilient
class Position:
    DESCRIPTION = "Integer pixel translate (no interpolation), with black / wrap edges (Nuke Position)."
    CATEGORY = "NukeMax/Transform"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Integer-shifted image with no resampling blur; connect to Merge, Crop, or output nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to shift by exact integer pixel offsets."}),
            "x": ("INT", {"default": 0, "min": -16384, "max": 16384, "tooltip": "Horizontal integer pixel shift. Raising it moves the image right; lowering it moves it left."}),
            "y": ("INT", {"default": 0, "min": -16384, "max": 16384, "tooltip": "Vertical integer pixel shift using Nuke convention (positive up). Raising it moves the image up; lowering it moves it down."}),
            "wrap": ("BOOLEAN", {"default": False, "tooltip": "Wrap shifted pixels around the opposite frame edges instead of filling uncovered borders with black."}),
        }}
    def execute(self, image, x, y, wrap):
        require_image_bhwc(image)
        H, W = image.shape[1], image.shape[2]
        # Nuke y is up; shift rows by -y so positive y moves the image up.
        sx, sy = int(x), int(-y)
        if wrap:
            out = torch.roll(image, shifts=(sy, sx), dims=(1, 2))
            return (out.contiguous(),)
        out = torch.zeros_like(image)
        # source range that lands inside the frame after shifting
        ys0, ys1 = max(0, -sy), min(H, H - sy)
        xs0, xs1 = max(0, -sx), min(W, W - sx)
        yd0, xd0 = max(0, sy), max(0, sx)
        if ys1 > ys0 and xs1 > xs0:
            out[:, yd0:yd0 + (ys1 - ys0), xd0:xd0 + (xs1 - xs0), :] = image[:, ys0:ys1, xs0:xs1, :]
        return (out.contiguous(),)


@resilient
class ContactSheet:
    DESCRIPTION = "Lay every image in the batch out into a single rows×cols contact sheet."
    CATEGORY = "NukeMax/Transform"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Single-frame contact sheet tiling all batch frames; connect to Viewer or Write nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image batch whose frames will be tiled into a single contact sheet."}),
            "columns": ("INT", {"default": 0, "min": 0, "max": 64,
                                 "tooltip": "0 = auto (near-square)."}),
            "gap": ("INT", {"default": 4, "min": 0, "max": 256, "tooltip": "Spacing in pixels between adjacent tiles in the sheet. Raising it widens the gaps; 0 packs tiles flush."}),
        }, "optional": {
            # A22 L9.137, appended (1.0 = as before): the sheet holds as many pixels as the clip
            "tile_scale": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05,
                                     "tooltip": "Scale of each tile. Lower it for long clips: the sheet holds as many "
                                                "pixels as the whole clip."}),
            # L9.400 batch E, appended (empty = unchanged): wedge labels, the backend idea of ER Wedge Preview
            # (its gallery is front-end only; no upstream code is used).
            "labels": ("STRING", {"default": "", "multiline": True,
                       "tooltip": "Wedge labels, one line per tile in batch order (e.g. 'cfg 4.0 / seed 1'). "
                                  "Drawn on a dark band at the bottom of each tile. Empty = no labels."}),
            "title": ("STRING", {"default": "",
                      "tooltip": "Optional title drawn in a band above the sheet. Empty = no band."}),
        }}
    def execute(self, image, columns, gap, tile_scale=1.0, labels="", title=""):
        require_image_bhwc(image)
        if float(tile_scale) < 1.0:
            th = max(1, int(round(image.shape[1] * float(tile_scale))))
            tw = max(1, int(round(image.shape[2] * float(tile_scale))))
            image = F.interpolate(image.permute(0, 3, 1, 2), size=(th, tw), mode="area").permute(0, 2, 3, 1)
        B, H, W, C = image.shape
        cols = int(columns) if columns > 0 else max(1, int(math.ceil(math.sqrt(B))))
        rows = int(math.ceil(B / cols))
        g = int(gap)
        need = (rows * H + (rows - 1) * g) * (cols * W + (cols - 1) * g) * C * image.element_size()
        if image.device.type == "cpu":
            try:
                import psutil
                avail = int(psutil.virtual_memory().available)
            except Exception:  # noqa: BLE001
                avail = None
            if avail is not None and need > avail * 0.9:
                raise MemoryError(f"Contact Sheet: the sheet needs {need / 1e9:.1f} GB and {avail / 1e9:.1f} GB is "
                                  "free. Lower tile_scale (or feed fewer frames).")
        sheet = torch.zeros(1, rows * H + (rows - 1) * g, cols * W + (cols - 1) * g, C,
                            device=image.device, dtype=image.dtype)
        if C >= 4:
            sheet[..., 3] = 0.0
        for i in range(B):
            r, c = divmod(i, cols)
            y0, x0 = r * (H + g), c * (W + g)
            sheet[0, y0:y0 + H, x0:x0 + W, :] = image[i]
        lines = [ln.strip() for ln in str(labels or "").splitlines()]
        if any(lines):
            for i in range(min(B, len(lines))):
                if lines[i]:
                    r, c = divmod(i, cols)
                    _stamp_text(sheet[0], lines[i], r * (H + g), c * (W + g), H, W)
        if str(title or "").strip():
            th = max(16, min(96, sheet.shape[2] // 24))
            band = torch.zeros(1, th, sheet.shape[2], C, device=sheet.device, dtype=sheet.dtype)
            if C >= 4:
                band[..., 3] = 1.0
            _stamp_text(band[0], str(title).strip(), 0, 0, th, sheet.shape[2], box=False)
            sheet = torch.cat([band, sheet], dim=1)
        return (sheet.contiguous(),)


def _text_mask(text, height, width, px):
    """Anti-aliased text coverage [h, w] (float32 0..1) rendered with Pillow's default font."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=px)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    im = Image.new("L", (max(1, width), max(1, height)), 0)
    ImageDraw.Draw(im).text((max(2, px // 3), max(0, (height - px) // 2)), text, fill=255, font=font)
    import numpy as np
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)


def _stamp_text(tile_area, text, y0, x0, H, W, box=True):
    """Write white text (with a dark band when box) into tile_area[y0:y0+H, x0:x0+W] in place."""
    px = max(10, min(48, H // 12))
    bh = min(H, int(px * 1.6))
    ys = y0 + H - bh if box else y0
    m = _text_mask(text, bh, W, px).to(tile_area.device, tile_area.dtype).unsqueeze(-1)
    reg = tile_area[ys:ys + bh, x0:x0 + W, :3]
    if box:
        reg.mul_(0.35)
    reg.mul_(1.0 - m).add_(m)


@resilient
class AppendClip:
    DESCRIPTION = "Concatenate two image batches along the frame (batch) axis — A then B."
    CATEGORY = "NukeMax/Transform"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Concatenated frame sequence in input a's resolution and channel count; connect to Viewer or Write nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"a": ("IMAGE", {"tooltip": "First image batch; defines the output resolution and channel count."})}, "optional": {"b": ("IMAGE", {"tooltip": "Optional second image batch appended after a (resized/channel-matched to a)."}), "c": ("IMAGE", {"tooltip": "Optional third image batch appended after b (resized/channel-matched to a)."})}}
    def _match(self, ref, x):
        if x.shape[1:3] != ref.shape[1:3]:
            x = F.interpolate(x.permute(0, 3, 1, 2), size=ref.shape[1:3], mode="bilinear",
                              align_corners=False).permute(0, 2, 3, 1)
        if x.shape[-1] != ref.shape[-1]:
            if x.shape[-1] < ref.shape[-1]:
                pad = torch.ones(*x.shape[:-1], ref.shape[-1] - x.shape[-1], device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad], dim=-1)
            else:
                x = x[..., :ref.shape[-1]]
        return x
    def execute(self, a, b=None, c=None):
        require_image_bhwc(a)
        clips = [a]
        if b is not None:
            clips.append(self._match(a, b))
        if c is not None:
            clips.append(self._match(a, c))
        return (torch.cat(clips, dim=0).contiguous(),)


# ───────────────────────── Generate ─────────────────────────
@resilient
class Text:
    DESCRIPTION = "Burn text onto the image (slate / annotation). Uses PIL if available."
    CATEGORY = "NukeMax/Generate"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK"); RETURN_NAMES = ("image", "mask")
    OUTPUT_TOOLTIPS = (
        "Input image with rendered text composited over it; connect to Viewer or Write nodes.",
        "Rasterized text alpha mask in [0,1]; connect to Merge mask, Premult, or Blur.",
    )
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch onto which the text will be composited."}),
            "text": ("STRING", {"default": "NukeMax", "multiline": True, "tooltip": "Text string to render onto each frame (supports multiple lines)."}),
            "size": ("INT", {"default": 48, "min": 4, "max": 1024, "tooltip": "Font size in pixels. Raising it draws larger text; lowering it draws smaller text."}),
            "x": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Normalized horizontal anchor position (0=left, 1=right). Raising it moves the text right."}),
            "y": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Normalized vertical anchor position (0=top, 1=bottom). Raising it moves the text down."}),
            "color": ("STRING", {"default": "#ffffff", "tooltip": "Hex text color (#RGB, #RRGGBB, or #RRGGBBAA)."}),
        }}
    def execute(self, image, text, size, x, y, color):
        require_image_bhwc(image)
        B, H, W, C = image.shape
        if not _HAVE_PIL:
            # No PIL → return image unchanged + empty matte rather than crash.
            return (image.contiguous(), torch.zeros(B, H, W, device=image.device, dtype=image.dtype))
        r, g, b = _hex(color, (1.0, 1.0, 1.0))
        out = image.clone()
        matte = torch.zeros(B, H, W, device=image.device, dtype=image.dtype)
        try:
            font = ImageFont.truetype("arial.ttf", int(size))
        except Exception:  # noqa: BLE001
            # A22 L9.137: without arial.ttf (most Linux installs) load_default() ignored `size`; Pillow >= 10.1 takes it
            try:
                font = ImageFont.load_default(size=int(size))
            except TypeError:
                font = ImageFont.load_default()
        px, py = int(x * W), int(y * H)
        for i in range(B):
            layer = Image.new("L", (W, H), 0)
            d = ImageDraw.Draw(layer)
            d.multiline_text((px, py), str(text), fill=255, font=font, spacing=4)
            # np.asarray reads a PIL "L" image with or without cv2 (A22 L9.137: the old no-cv2 branch iterated ints)
            m = torch.from_numpy(np.asarray(layer, dtype=np.float32) / 255.0).to(image.device, image.dtype)
            matte[i] = m
            col = torch.tensor([r, g, b], device=image.device, dtype=image.dtype).view(1, 1, 3)
            out[i, ..., :3] = out[i, ..., :3] * (1 - m.unsqueeze(-1)) + col * m.unsqueeze(-1)
            if C >= 4:
                out[i, ..., 3] = torch.maximum(out[i, ..., 3], m)
        # A22 L9.137: no clamp - the plate may be scene-linear HDR; only the text colour (0..1) is written in
        return (out.contiguous(), matte)


@resilient
class Grid:
    DESCRIPTION = "Generate a grid / graph-paper pattern (line spacing, width, colours)."
    CATEGORY = "NukeMax/Generate"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Generated grid pattern image; connect to STMap Apply, Transform, or Merge.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1024, "min": 8, "max": 16384, "tooltip": "Output grid image width in pixels. Raising it creates a wider frame."}),
            "height": ("INT", {"default": 1024, "min": 8, "max": 16384, "tooltip": "Output grid image height in pixels. Raising it creates a taller frame."}),
            "spacing": ("INT", {"default": 64, "min": 2, "max": 4096, "tooltip": "Distance between grid lines in pixels. Raising it creates larger cells; lowering it makes a denser grid."}),
            "line_width": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Thickness of each grid line in pixels. Raising it draws thicker lines."}),
            "line_color": ("STRING", {"default": "#808080", "tooltip": "Hex color string (#RGB or #RRGGBB) for the grid lines."}),
            "bg_color": ("STRING", {"default": "#000000", "tooltip": "Hex color string (#RGB or #RRGGBB) for the background between lines."}),
        }}
    def execute(self, width, height, spacing, line_width, line_color, bg_color):
        W, H = int(width), int(height)
        lr, lg, lb = _hex(line_color, (0.5, 0.5, 0.5))
        br, bg, bb = _hex(bg_color, (0.0, 0.0, 0.0))
        img = torch.empty(1, H, W, 3)
        img[..., 0] = br; img[..., 1] = bg; img[..., 2] = bb
        sp, lw = max(2, int(spacing)), max(1, int(line_width))
        ys = (torch.arange(H) % sp) < lw
        xs = (torch.arange(W) % sp) < lw
        line = ys.view(H, 1) | xs.view(1, W)
        for ch, v in enumerate((lr, lg, lb)):
            img[0, ..., ch] = torch.where(line, torch.tensor(v), img[0, ..., ch])
        return (img.contiguous(),)


@resilient
class Vignette:
    DESCRIPTION = "Radial vignette — darken (or brighten) toward the frame edges."
    CATEGORY = "NukeMax/Generate"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Vignetted image with alpha preserved; connect to ToneMap, Merge, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to apply a radial edge vignette to (alpha is preserved)."}),
            "amount": ("FLOAT", {"default": 0.5, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Vignette strength; positive values darken corners toward black, negative values brighten corners toward 1.0, and 0 is a no-op."}),
            "radius": ("FLOAT", {"default": 0.75, "min": 0.05, "max": 2.0, "step": 0.01, "tooltip": "Normalized radial distance from center where the vignette begins. Raising it pushes the vignette closer to the corners; lowering it closes in toward the center."}),
            "softness": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "Width of the radial transition beyond radius. Raising it creates a more gradual falloff; lowering it makes the vignette edge sharper."}),
        }}
    def execute(self, image, amount, radius, softness):
        require_image_bhwc(image)
        rgb, a = _split(image)
        B, H, W, _ = rgb.shape
        yy = torch.linspace(-1, 1, H, device=rgb.device, dtype=rgb.dtype).view(H, 1)
        xx = torch.linspace(-1, 1, W, device=rgb.device, dtype=rgb.dtype).view(1, W)
        # aspect-correct radial distance
        ar = W / max(1, H)
        d = torch.sqrt((xx * max(1.0, ar)) ** 2 + (yy * max(1.0, 1.0 / ar)) ** 2)
        edge = ((d - radius) / max(1e-3, softness)).clamp(0, 1)
        mask = (edge * abs(amount)).view(1, H, W, 1)
        if amount >= 0:
            out = rgb * (1.0 - mask)
        else:
            # A22 L9.137: values above 1 were pulled DOWN toward 1 by (1 - rgb) < 0; they now stay as they are
            out = torch.where(rgb <= 1.0, rgb + (1.0 - rgb) * mask, rgb)
        return (_join(out, a),)


# ───────────────────────── Color ─────────────────────────
@resilient
class ChannelMixer:
    DESCRIPTION = "RGB channel mixer — each output channel is a weighted sum of input R/G/B (e.g. B&W mix)."
    CATEGORY = "NukeMax/Color"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Channel-mixed image with alpha preserved; connect to Grade, Merge, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        m = lambda d, tt: ("FLOAT", {"default": d, "min": -2.0, "max": 2.0, "step": 0.01, "tooltip": tt})
        return {"required": {"image": ("IMAGE", {"tooltip": "Input image batch whose RGB channels will be linearly mixed (alpha is preserved)."}),
                "rr": m(1.0, "Contribution of input Red to output Red. Raising it increases red in the red channel; negative values invert/subtract."),
                "rg": m(0.0, "Contribution of input Green to output Red. Raising it mixes green into the red channel."),
                "rb": m(0.0, "Contribution of input Blue to output Red. Raising it mixes blue into the red channel."),
                "gr": m(0.0, "Contribution of input Red to output Green. Raising it mixes red into the green channel."),
                "gg": m(1.0, "Contribution of input Green to output Green. Raising it increases green in the green channel; negative values invert/subtract."),
                "gb": m(0.0, "Contribution of input Blue to output Green. Raising it mixes blue into the green channel."),
                "br": m(0.0, "Contribution of input Red to output Blue. Raising it mixes red into the blue channel."),
                "bg": m(0.0, "Contribution of input Green to output Blue. Raising it mixes green into the blue channel."),
                "bb": m(1.0, "Contribution of input Blue to output Blue. Raising it increases blue in the blue channel; negative values invert/subtract."),
                "monochrome": ("BOOLEAN", {"default": False, "tooltip": "Copy the mixed Red output channel across R, G, and B to produce a greyscale/monochrome mix."})}}
    def execute(self, image, rr, rg, rb, gr, gg, gb, br, bg, bb, monochrome):
        require_image_bhwc(image)
        rgb, a = _split(image)
        mat = torch.tensor([[rr, rg, rb], [gr, gg, gb], [br, bg, bb]],
                           device=rgb.device, dtype=rgb.dtype)
        out = torch.einsum("bhwc,oc->bhwo", rgb, mat)
        if monochrome:
            out = out[..., 0:1].repeat(1, 1, 1, 3)
        return (_join(out, a),)


@resilient
class HistEQ:
    DESCRIPTION = "Histogram equalisation / CLAHE on luma — boost local contrast (cv2 if available)."
    CATEGORY = "NukeMax/Color"; FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",); RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Contrast-equalized image with alpha preserved; connect to Merge, Color, or Viewer nodes.",)
    @classmethod
    def IS_CHANGED(cls, **k): return hash_args_and_kwargs(**k)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Input image batch to histogram-equalize on luminance (alpha is preserved)."}),
            "mode": (["global", "clahe"], {"tooltip": "Equalization method: global equalizes across the whole frame; clahe applies contrast-limited adaptive local equalization (requires OpenCV)."}),
            "clip_limit": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 16.0, "step": 0.5, "tooltip": "Contrast limit for CLAHE tiles. Raising it allows stronger local contrast boost (and noise); lowering it keeps equalization gentler."}),
            "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Blend between original RGB and equalized result. Raising it increases the contrast equalization effect; 0 bypasses."}),
        }}
    def execute(self, image, mode, clip_limit, mix):
        require_image_bhwc(image)
        rgb, a = _split(image)
        if _HAVE_CV2:
            out = torch.empty_like(rgb)
            arr = (rgb.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
            for i in range(arr.shape[0]):
                _c2c_check_interrupt()
                lab = cv2.cvtColor(arr[i], cv2.COLOR_RGB2LAB)
                L = lab[..., 0]
                lab[..., 0] = clahe.apply(L) if mode == "clahe" else cv2.equalizeHist(L)
                eq = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                out[i] = torch.from_numpy(eq.astype(np.float32) / 255.0).to(rgb.device, rgb.dtype)
        else:
            if mode == "clahe":
                # A22 L9.137: 'clahe' silently ran the global equalisation below
                raise RuntimeError("HistEQ mode 'clahe' needs opencv-python (pip install opencv-python, then restart "
                                   "ComfyUI); mode 'global' works without it.")
            # Pure-torch global equalisation on luma, applied as a gain to RGB.
            l = _luma(rgb)
            out = rgb.clone()
            for i in range(l.shape[0]):
                flat = l[i].reshape(-1)
                ranks = torch.argsort(torch.argsort(flat)).to(rgb.dtype) / max(1, flat.numel() - 1)
                eqL = ranks.reshape(l[i].shape)
                gain = (eqL / l[i].clamp(min=1e-4)).clamp(0, 4).unsqueeze(-1)
                out[i] = rgb[i] * gain
        out = (rgb * (1 - mix) + out * mix).clamp(0, 1)
        return (_join(out, a),)


NODE_CLASS_MAPPINGS = {
    "NukeMax_Blur": Blur, "NukeMax_EdgeDetect": EdgeDetect, "NukeMax_Emboss": Emboss,
    "NukeMax_Bilateral": Bilateral, "NukeMax_ZDefocus": ZDefocus, "NukeMax_MinMax": MinMax,
    "NukeMax_Position": Position, "NukeMax_ContactSheet": ContactSheet, "NukeMax_AppendClip": AppendClip,
    "NukeMax_Text": Text, "NukeMax_Grid": Grid, "NukeMax_Vignette": Vignette,
    "NukeMax_ChannelMixer": ChannelMixer, "NukeMax_HistEQ": HistEQ,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_Blur": "Blur (NukeMax)", "NukeMax_EdgeDetect": "EdgeDetect (NukeMax)",
    "NukeMax_Emboss": "Emboss (NukeMax)", "NukeMax_Bilateral": "Bilateral (NukeMax)",
    "NukeMax_ZDefocus": "ZDefocus (NukeMax)", "NukeMax_MinMax": "MinMax (NukeMax)",
    "NukeMax_Position": "Position (NukeMax)", "NukeMax_ContactSheet": "ContactSheet (NukeMax)",
    "NukeMax_AppendClip": "AppendClip (NukeMax)", "NukeMax_Text": "Text (NukeMax)",
    "NukeMax_Grid": "Grid (NukeMax)", "NukeMax_Vignette": "Vignette (NukeMax)",
    "NukeMax_ChannelMixer": "ChannelMixer (NukeMax)", "NukeMax_HistEQ": "HistEQ (NukeMax)",
}
