# PORTED FROM: ComfyUI_Detonate (third_party/ComfyUI_Detonate) by ComfyUI_Detonate Contributors
# Ported from ComfyUI_Detonate (MIT, https://github.com/aTanguay/ComfyUI_Detonate),
# files nodes/cryptomatte/cryptomatte_extract.py, nodes/matte/edgedefringe.py,
# nodes/matte/trimapgenerator.py, nodes/matte/mask_smoother.py (MaskFromColor + the
# smoother it calls). Copyright (c) 2025 ComfyUI_Detonate Contributors, MIT License;
# the MIT notice is kept in NOTICE.md. Logic copied; node shells follow NukeMax style.
"""Keying / matte batch A (L9.400): Cryptomatte, Edge Defringe, Trimap Generate, Color Key.

Each `_det_*` function is the upstream algorithm with the same arithmetic, so the
parity tests in tests/test_l9400_batch_a.py can run the original beside it.
"""
from __future__ import annotations

from ..._interrupt_check import check as _c2c_check_interrupt
import json
import logging
import os
import re
import struct
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs

log = logging.getLogger("NukeMax.DetonateMatte")

try:  # optional: every op below that needs it says so in words
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    cv2 = None


def _need_cv2(what: str):
    if cv2 is None:
        raise RuntimeError(f"{what} needs OpenCV (opencv-python), which is not installed in this Python.")


# ─────────────────────────── Cryptomatte ───────────────────────────
def _det_manifest_to_floats(manifest_dict: Dict[str, str]) -> Dict[str, float]:
    """Manifest {name: hex id} -> {name: id float} (upstream _parse_manifest tail)."""
    name_to_float: Dict[str, float] = {}
    unpacker = struct.Struct("=f")
    packer = struct.Struct("=I")
    for name, hex_id in manifest_dict.items():
        try:
            name_to_float[name] = unpacker.unpack(packer.pack(int(hex_id, 16)))[0]
        except (ValueError, struct.error) as e:
            log.warning("Cryptomatte: could not convert the id of %r: %s", name, e)
    return name_to_float


def _det_parse_manifest(attribs: Iterable[Tuple[str, object]], layer_name: str) -> Dict[str, float]:
    """Find the manifest attribute for `layer_name` in (name, value) pairs; upstream key search order."""
    attribs = list(attribs)
    manifest_key = None
    for name, _ in attribs:
        if name.startswith("cryptomatte/") and name.endswith("/manifest") and layer_name.lower() in name.lower():
            manifest_key = name
            break
    if not manifest_key:
        for name, _ in attribs:
            if "/manifest" in name:
                manifest_key = name
                break
    if not manifest_key:
        return {}
    manifest_json = next((v for n, v in attribs if n == manifest_key), None)
    if not manifest_json:
        return {}
    try:
        manifest_dict = json.loads(manifest_json)
    except json.JSONDecodeError:
        log.warning("Cryptomatte: the manifest JSON could not be parsed")
        return {}
    return _det_manifest_to_floats(manifest_dict)


def _det_find_crypto_channels(all_channels: List[str], layer_name: str) -> List[str]:
    pattern = re.compile(rf"^{re.escape(layer_name)}(\d{{2}})\.")
    nums = {m.group(1) for ch in all_channels if (m := pattern.match(ch))}
    return sorted(f"{layer_name}{n}" for n in nums)


def _det_extract_coverage(pixels: np.ndarray, channel_names: List[str], crypto_layers: List[str],
                          target_ids, width: int, height: int) -> np.ndarray:
    coverage = np.zeros((height, width), dtype=np.float32)
    ch_idx = {name: idx for idx, name in enumerate(channel_names)}
    for prefix in crypto_layers:
        r, g, b, a = (f"{prefix}.{c}" for c in "RGBA")
        if not all(ch in ch_idx for ch in (r, g, b, a)):
            log.warning("Cryptomatte: layer %s is missing some of its R/G/B/A channels", prefix)
            continue
        id1, cov1 = pixels[:, :, ch_idx[r]], pixels[:, :, ch_idx[g]]
        id2, cov2 = pixels[:, :, ch_idx[b]], pixels[:, :, ch_idx[a]]
        for tid in target_ids:
            coverage += np.where(np.abs(id1 - tid) < 1e-6, cov1, 0.0)
            coverage += np.where(np.abs(id2 - tid) < 1e-6, cov2, 0.0)
    return np.clip(coverage, 0.0, 1.0)


def _read_crypto_exr(path: str):
    try:
        import OpenImageIO as oiio  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Cryptomatte needs OpenImageIO, which is not installed in this Python.") from exc
    inp = oiio.ImageInput.open(path)
    if not inp:
        raise FileNotFoundError(f"Cryptomatte could not open the EXR file: {path}")
    try:
        spec = inp.spec()
        attribs = [(a.name, a.value) for a in spec.extra_attribs]
        pixels = inp.read_image(0, 0, 0, spec.nchannels, "float")
        if pixels is None:
            raise RuntimeError(f"Cryptomatte could not read pixels from {path}")
        pixels = np.asarray(pixels, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
        return pixels, list(spec.channelnames), attribs, spec.width, spec.height
    finally:
        inp.close()


def _crypto_select_names(patterns: List[str], manifest: Dict[str, float]) -> List[str]:
    """L9.81 s3: fnmatch patterns in order; '-pattern' removes matches. Case-sensitive like Nuke."""
    import fnmatch
    chosen: List[str] = []
    for pat in patterns:
        neg = pat.startswith("-")
        pat = pat[1:].strip() if neg else pat
        if not pat:
            continue
        hits = [n for n in manifest if fnmatch.fnmatchcase(n, pat)]
        if not hits:
            log.warning("Cryptomatte: '%s' matches no name in the manifest; skipped", pat)
        if neg:
            chosen = [n for n in chosen if n not in hits]
        else:
            chosen += [n for n in sorted(hits) if n not in chosen]
    return chosen


def _crypto_parse_points(text: str, w: int, h: int) -> List[Tuple[int, int]]:
    pts: List[Tuple[int, int]] = []
    for chunk in re.split(r"[;\n]+", text or ""):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p for p in re.split(r"[,\s]+", chunk) if p]
        try:
            if len(parts) != 2:
                raise ValueError
            x, y = (float(parts[0]), float(parts[1]))
            if not (np.isfinite(x) and np.isfinite(y)):
                raise ValueError
        except ValueError:
            raise ValueError(f"Cryptomatte: pick point {chunk!r} is not 'x,y'. Use pixel numbers like '120,64; 300,200'.")
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            raise ValueError(f"Cryptomatte: pick point ({xi},{yi}) is outside the {w}x{h} image.")
        pts.append((xi, yi))
    return pts


def _crypto_pick_ids(pixels: np.ndarray, channel_names: List[str], crypto_layers: List[str],
                     manifest: Dict[str, float], points: List[Tuple[int, int]]) -> set:
    """For each point, the manifest id with the largest summed coverage over all ranks."""
    ch_idx = {name: idx for idx, name in enumerate(channel_names)}
    known = list(manifest.values())
    out = set()
    for (x, y) in points:
        cov: Dict[float, float] = {}
        for prefix in crypto_layers:
            names = [f"{prefix}.{c}" for c in "RGBA"]
            if not all(n in ch_idx for n in names):
                continue
            r, g, b, a = (float(pixels[y, x, ch_idx[n]]) for n in names)
            for idv, c in ((r, g), (b, a)):
                if c > 0.0:
                    cov[idv] = cov.get(idv, 0.0) + c
        best = None
        for idv, c in sorted(cov.items(), key=lambda kv: -kv[1]):
            match = next((k for k in known if abs(k - idv) < 1e-6), None)
            if match is not None:
                best = match
                break
        if best is None:
            log.warning("Cryptomatte: nothing from the manifest at pick point (%d,%d)", x, y)
        else:
            out.add(best)
    return out


@resilient
class Cryptomatte:
    DESCRIPTION = ("Pull an ID matte for named objects/materials out of a Cryptomatte EXR "
                   "(port of Detonate Cryptomatte Extract). Pairs with EXR Channel Router.")
    CATEGORY = "NukeMax/Keying"
    FUNCTION = "execute"
    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("matte", "matte_rgb", "names")
    OUTPUT_TOOLTIPS = ("Coverage 0-1 of the selected names (anti-aliased).",
                       "The same matte as a grey IMAGE.",
                       "Every name in the layer's manifest, one per line.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "exr_path": ("STRING", {"default": "", "tooltip": "Absolute path of a Cryptomatte EXR."}),
            "cryptomatte_layer": (("CryptoObject", "CryptoMaterial", "CryptoAsset"),
                                  {"default": "CryptoObject", "tooltip": "Which Cryptomatte layer to read."}),
            "matte_list": ("STRING", {"default": "", "multiline": True,
                                      "tooltip": "Comma-separated names to keep, e.g. 'sphere_001, cube_002'."}),
        }, "optional": {
            # L9.81 s3 (appended; defaults keep the old result bit-identical)
            "wildcards": ("BOOLEAN", {"default": False,
                                      "tooltip": "On: names in matte_list may use * ? [abc] (e.g. 'tree_*'), and a name "
                                                 "starting with '-' removes matching names again (e.g. '*, -ground')."}),
            "pick_points": ("STRING", {"default": "",
                                       "tooltip": "Picker: pixel positions 'x,y; x,y' (0,0 = top-left). The object with the "
                                                  "most coverage at each point is added to the matte. Empty = off."}),
        }}

    def execute(self, exr_path, cryptomatte_layer="CryptoObject", matte_list="", wildcards=False, pick_points=""):
        path = (exr_path or "").strip().strip('"')
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Cryptomatte: no EXR file at {path!r}. Enter the full path of the file.")
        pixels, channels, attribs, w, h = _read_crypto_exr(path)
        manifest = _det_parse_manifest(attribs, cryptomatte_layer)
        if not manifest:
            raise ValueError(f"Cryptomatte: no manifest for layer '{cryptomatte_layer}' in this EXR.")
        layers = _det_find_crypto_channels(channels, cryptomatte_layer)
        if not layers:
            raise ValueError(f"Cryptomatte: no '{cryptomatte_layer}NN.R/G/B/A' channels in this EXR.")
        names = [n.strip() for n in (matte_list or "").split(",") if n.strip()]
        if wildcards:
            ids = {manifest[n] for n in _crypto_select_names(names, manifest)}
        else:
            ids = {manifest[n] for n in names if n in manifest}
            for n in names:
                if n not in manifest:
                    log.warning("Cryptomatte: '%s' is not in the manifest; skipped", n)
        if (pick_points or "").strip():
            ids |= _crypto_pick_ids(pixels, channels, layers, manifest, _crypto_parse_points(pick_points, w, h))
        cov = (_det_extract_coverage(pixels, channels, layers, ids, w, h) if ids
               else np.zeros((h, w), dtype=np.float32))
        m = torch.from_numpy(cov.astype(np.float32)).unsqueeze(0)
        return (m, m.unsqueeze(-1).repeat(1, 1, 1, 3), "\n".join(sorted(manifest)))


# ─────────────────────────── Edge Defringe ───────────────────────────
def _det_erode_matte(rgb: torch.Tensor, alpha: torch.Tensor, strength: float) -> torch.Tensor:
    if strength < 0.1:
        return rgb
    _need_cv2("Edge Defringe (Erode Matte)")
    out = []
    for b in range(rgb.shape[0]):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        rgb_np = rgb[b].cpu().numpy()
        a = alpha[b, :, :, 0].cpu().numpy()
        k = int(strength) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        a_er = cv2.erode(a, kernel, iterations=1)
        edge = (a > 0.01) & (a_er < 0.01)
        rgb_u8 = (np.clip(rgb_np, 0, 1) * 255).astype(np.uint8)
        dil = cv2.dilate(rgb_u8, kernel, iterations=1).astype(np.float32) / 255.0
        res = np.where(edge[..., None], dil, rgb_np)
        out.append(torch.from_numpy(res.astype(rgb_np.dtype)).to(rgb.device))
    return torch.stack(out, dim=0)


def _det_problem_vec(problem_color, cr, cg, cb, device):
    table = {"Green": [0.0, 1.0, 0.0], "Blue": [0.0, 0.0, 1.0], "Red": [1.0, 0.0, 0.0]}
    if problem_color == "Custom":
        return torch.tensor([cr, cg, cb], device=device)
    return torch.tensor(table.get(problem_color, [0.0, 1.0, 0.0]), device=device)  # Auto = green


def _det_color_suppress(rgb, alpha, strength, problem_color, cr, cg, cb):
    if strength < 0.1:
        return rgb
    vec = _det_problem_vec(problem_color, cr, cg, cb, rgb.device)
    edge = (alpha > 0.1) & (alpha < 0.9)
    sim = torch.sum(rgb * vec.view(1, 1, 1, 3), dim=-1, keepdim=True)
    amount = (strength / 10.0) * edge.float() * sim
    out = rgb.clone()
    for c in range(3):
        if vec[c] > 0.5:
            other = (torch.sum(rgb, dim=-1, keepdim=True) - rgb[..., c:c + 1]) / 2.0
            out[..., c:c + 1] = torch.clamp(rgb[..., c:c + 1] - amount * (rgb[..., c:c + 1] - other), 0.0, 1.0)
    return out


def _det_premult_fix(rgb, alpha, strength):
    if strength < 0.1:
        return rgb
    edge = (alpha > 0.1) & (alpha < 0.9)
    straight = rgb / (alpha + 1e-7)
    over = (straight > 1.0) & edge
    fixed = torch.where(over, torch.clamp(straight, 0.0, 1.0) * alpha, rgb)
    k = torch.clamp(torch.tensor(strength / 10.0, device=rgb.device), 0.0, 1.0)
    return rgb * (1.0 - k) + fixed * k


def _det_defringe(image, mode, strength, problem_color="Auto", cr=0.0, cg=1.0, cb=0.0):
    B, H, W, C = image.shape
    if C < 4:
        return torch.cat([image, torch.ones(B, H, W, 1, device=image.device, dtype=image.dtype)], dim=-1)
    rgb, alpha = image[..., :3], image[..., 3:4]
    if mode == "Erode Matte":
        out = _det_erode_matte(rgb, alpha, strength)
    elif mode == "Color Suppress":
        out = _det_color_suppress(rgb, alpha, strength, problem_color, cr, cg, cb)
    elif mode == "Premult Fix":
        out = _det_premult_fix(rgb, alpha, strength)
    else:
        out = _det_erode_matte(rgb, alpha, strength)
        out = _det_color_suppress(out, alpha, strength, problem_color, cr, cg, cb)
        out = _det_premult_fix(out, alpha, strength)
    return torch.cat([out, alpha], dim=-1)


@resilient
class EdgeDefringe:
    DESCRIPTION = ("Clean halos, fringes and screen spill on alpha edges: erode-matte colour "
                   "extend, edge colour suppress, premult fix (port of Detonate Edge Defringe).")
    CATEGORY = "NukeMax/Keying"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("RGBA with cleaned edge colour; alpha unchanged.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        f = lambda d, tip: ("FLOAT", {"default": d, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": tip})
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "RGBA image (straight). Without alpha the frame is returned with opaque alpha."}),
                "mode": (("Erode Matte", "Color Suppress", "Premult Fix", "All"), {"default": "Erode Matte",
                         "tooltip": "Erode Matte: spreads the solid inside colour over the edge. Color Suppress: removes "
                                    "the spill colour. Premult Fix: corrects edges darkened by premultiplied alpha. All: "
                                    "all three."}),
                "strength": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 10.0, "step": 0.1,
                                       "tooltip": "Pixels to process (Erode) / amount x10 (Suppress, Premult)."}),
            },
            "optional": {
                "problem_color": (("Auto", "Green", "Blue", "Red", "Custom"), {"default": "Auto",
                                  "tooltip": "Spill colour to suppress. Auto = green."}),
                "custom_color_r": f(0.0, "Custom spill colour, red."),
                "custom_color_g": f(1.0, "Custom spill colour, green."),
                "custom_color_b": f(0.0, "Custom spill colour, blue."),
                "alpha": ("MASK", {"tooltip": "Optional matte to use as alpha when the image has none."}),
            },
        }

    def execute(self, image, mode, strength, problem_color="Auto", custom_color_r=0.0,
                custom_color_g=1.0, custom_color_b=0.0, alpha=None):
        require_image_bhwc(image)
        if alpha is not None and image.shape[-1] < 4:
            a = alpha if alpha.ndim == 3 else alpha.unsqueeze(0)
            if a.shape[-2:] != image.shape[1:3]:
                raise ValueError(f"Edge Defringe: alpha is {tuple(a.shape[-2:])}, image is {tuple(image.shape[1:3])}.")
            a = a.expand(image.shape[0], -1, -1) if a.shape[0] == 1 else a
            image = torch.cat([image[..., :3], a.unsqueeze(-1).to(image)], dim=-1)
        return (_det_defringe(image, mode, strength, problem_color,
                              custom_color_r, custom_color_g, custom_color_b),)


# ─────────────────────────── Trimap ───────────────────────────
def _det_trimap_one(alpha: np.ndarray, fg: float, bg: float, width: float, mode: str) -> np.ndarray:
    trimap = np.full_like(alpha, 0.5, dtype=np.float32)
    if mode in ("Threshold Only", "Full Unknown"):
        trimap[alpha >= fg] = 1.0
        trimap[alpha <= bg] = 0.0
        return trimap
    fg_m = (alpha >= fg).astype(np.uint8)
    bg_m = (alpha <= bg).astype(np.uint8)
    if width < 0.1:
        trimap[fg_m == 1] = 1.0
        trimap[bg_m == 1] = 0.0
        return trimap
    _need_cv2("Trimap Generate (Edge Distance)")
    k = int(width * 2 + 1)
    if k % 2 == 0:
        k += 1
    k = max(3, k)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    it = max(1, int(width / 2))
    trimap[cv2.erode(fg_m, kernel, iterations=it) == 1] = 1.0
    trimap[cv2.dilate(bg_m, kernel, iterations=it) == 1] = 0.0
    return trimap


def _det_trimap_preview(trimap: np.ndarray) -> np.ndarray:
    p = np.zeros(trimap.shape + (3,), dtype=np.float32)
    p[trimap >= 0.9] = [0.0, 1.0, 0.0]
    p[trimap <= 0.1] = [1.0, 0.0, 0.0]
    p[(trimap > 0.1) & (trimap < 0.9)] = [0.0, 0.0, 1.0]
    return p


@resilient
class TrimapGenerate:
    DESCRIPTION = ("Trimap (1 = foreground, 0 = background, 0.5 = unknown) from a matte, for matting "
                   "and inpainting models (port of Detonate TriMap Generator).")
    CATEGORY = "NukeMax/Keying"
    FUNCTION = "execute"
    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("trimap", "preview")
    OUTPUT_TOOLTIPS = ("Trimap 0 / 0.5 / 1.", "Preview: green = fg, red = bg, blue = unknown.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mask": ("MASK", {"tooltip": "Alpha matte from a keyer, roto or segmenter."})},
                "optional": {
                    "foreground_threshold": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01,
                                             "tooltip": "Alpha at or above this is definite foreground."}),
                    "background_threshold": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01,
                                             "tooltip": "Alpha at or below this is definite background."}),
                    "unknown_width": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5,
                                      "tooltip": "Width of the unknown band around the edge, pixels."}),
                    "unknown_mode": (("Edge Distance", "Threshold Only", "Full Unknown"), {"default": "Edge Distance",
                                     "tooltip": "Edge Distance: an unknown band of unknown_width around the edge. "
                                                "Threshold Only: only the two thresholds decide; unknown_width is "
                                                "not used. Full Unknown gives the same result as Threshold Only."}),
                }}

    def execute(self, mask, foreground_threshold=0.95, background_threshold=0.05,
                unknown_width=10.0, unknown_mode="Edge Distance"):
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim != 3:
            raise ValueError(f"Trimap Generate: mask must be [B,H,W]; got shape {tuple(mask.shape)}.")
        tris, prevs = [], []
        for b in range(mask.shape[0]):
            _c2c_check_interrupt()
            t = _det_trimap_one(mask[b].float().cpu().numpy(), foreground_threshold, background_threshold,
                                unknown_width, unknown_mode)
            tris.append(torch.from_numpy(t))
            prevs.append(torch.from_numpy(_det_trimap_preview(t)))
        return (torch.stack(tris).to(mask.device), torch.stack(prevs).to(mask.device))


# ─────────────────────────── Color Key ───────────────────────────
def _det_apply_feather(mask: np.ndarray, radius: float, ftype: str = "Smooth") -> np.ndarray:
    if radius < 0.1:
        return mask
    binary = (mask > 0.5).astype(np.uint8)
    d_in = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    t = np.clip(((d_in - d_out) + radius) / (2 * radius), 0.0, 1.0)
    if ftype == "Linear":
        f = t
    elif ftype == "Gaussian":
        f = np.clip(np.exp(-0.5 * ((t - 0.5) * 6.0) ** 2), 0.0, 1.0)
    else:
        f = t * t * (3.0 - 2.0 * t)
    return f.astype(np.float32)


def _det_feather_mask(mask: torch.Tensor, feather: float) -> torch.Tensor:
    """Detonate MaskSmoother.smooth_mask with the arguments MaskFromColor passes
    (smooth 0, edge 0, feather_type Smooth, antialias Medium = 4x)."""
    _need_cv2("Color Key feather")
    B, H, W = mask.shape
    aa = 4
    out = []
    for i in range(B):
        _c2c_check_interrupt()
        m = mask[i].cpu().numpy()
        m = cv2.resize(m, (W * aa, H * aa), interpolation=cv2.INTER_LINEAR)
        if feather > 0.1:
            m = _det_apply_feather(m, feather * aa, "Smooth")
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        out.append(torch.from_numpy(np.clip(m, 0.0, 1.0)))
    return torch.stack(out, dim=0)


def _parse_hex(color: str) -> Tuple[float, float, float]:
    c = (color or "").strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", c):
        raise ValueError(f"Color Key: '{color}' is not a hex colour like #00FF00.")
    return int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0


def _det_mask_from_color(image, color, tolerance, feather=2.0, invert=False):
    r, g, b = _parse_hex(color)
    target = torch.tensor([r, g, b], device=image.device)
    dist = torch.sqrt(torch.sum((image[..., :3] - target.view(1, 1, 1, 3)) ** 2, dim=-1)) / 1.732
    mask = 1.0 - torch.clamp(dist / (tolerance + 0.001), 0.0, 1.0)
    if feather > 0.1:
        mask = _det_feather_mask(mask, feather)
    if invert:
        mask = 1.0 - mask
    return mask


@resilient
class ColorKey:
    DESCRIPTION = ("Matte from a colour range: RGB distance to a picked colour with tolerance and a "
                   "distance-field feather (port of Detonate Mask From Color).")
    CATEGORY = "NukeMax/Keying"
    FUNCTION = "execute"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("matte",)
    OUTPUT_TOOLTIPS = ("1 where the pixel matches the colour.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE", {"tooltip": "Image to select from."}),
                    "color": ("STRING", {"default": "#00FF00", "tooltip": "Colour to select, hex."}),
                    "tolerance": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "0 = exact match, 1 = everything."}),
                },
                "optional": {
                    "feather": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 50.0, "step": 0.5,
                                "tooltip": "Edge feather in pixels (0 = off)."}),
                    "invert": ("BOOLEAN", {"default": False, "tooltip": "On: selects everything except the colour."}),
                }}

    def execute(self, image, color, tolerance, feather=2.0, invert=False):
        require_image_bhwc(image)
        return (_det_mask_from_color(image, color, tolerance, feather, invert),)


NODE_CLASS_MAPPINGS = {
    "NukeMax_Cryptomatte": Cryptomatte,
    "NukeMax_EdgeDefringe": EdgeDefringe,
    "NukeMax_TrimapGenerate": TrimapGenerate,
    "NukeMax_ColorKey": ColorKey,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_Cryptomatte": "Cryptomatte (NukeMax)",
    "NukeMax_EdgeDefringe": "Edge Defringe (NukeMax)",
    "NukeMax_TrimapGenerate": "Trimap Generate (NukeMax)",
    "NukeMax_ColorKey": "Color Key (NukeMax)",
}
