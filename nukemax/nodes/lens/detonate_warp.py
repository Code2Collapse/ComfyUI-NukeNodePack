# PORTED FROM: ComfyUI_Detonate (third_party/ComfyUI_Detonate) by ComfyUI_Detonate Contributors
# Ported from ComfyUI_Detonate (MIT, https://github.com/aTanguay/ComfyUI_Detonate),
# files nodes/transform/gridwarp.py and nodes/transform/displacementmap.py.
# Copyright (c) 2025 ComfyUI_Detonate Contributors, MIT License; notice kept in NOTICE.md.
# GridWarp's per-pixel Python loop is vectorised per cell (same affine, same cell order,
# same bbox test), checked against the original in tests/test_l9400_batch_a.py.
"""Warp batch A (L9.400): GridWarp and IDisplace."""
from __future__ import annotations

from ..._interrupt_check import check as _c2c_check_interrupt
import json

import numpy as np
import torch

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    cv2 = None


def _need_cv2(what):
    if cv2 is None:
        raise RuntimeError(f"{what} needs OpenCV (opencv-python), which is not installed in this Python.")


def _border(edge_mode):
    return {"Black": cv2.BORDER_CONSTANT, "Wrap": cv2.BORDER_WRAP}.get(edge_mode, cv2.BORDER_REPLICATE)


# ─────────────────────────── GridWarp ───────────────────────────
def _det_grid_points(W, H, gx, gy, offsets, strength):
    xs = np.linspace(0, W - 1, gx, dtype=np.float32)
    ys = np.linspace(0, H - 1, gy, dtype=np.float32)
    src = np.zeros((gy, gx, 2), dtype=np.float32)
    src[..., 0] = xs[None, :]
    src[..., 1] = ys[:, None]
    dst = src.copy()
    for o in offsets:
        col, row = o.get("x", -1), o.get("y", -1)
        if 0 <= row < gy and 0 <= col < gx:
            dst[row, col, 0] += o.get("dx", 0.0) * strength
            dst[row, col, 1] += o.get("dy", 0.0) * strength
    return src, dst


def _det_grid_maps(H, W, src, dst):
    gy, gx = src.shape[:2]
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    map_x = np.zeros((H, W), dtype=np.float32)
    map_y = np.zeros((H, W), dtype=np.float32)
    for r in range(gy - 1):
        for c in range(gx - 1):
            sq = np.array([src[r, c], src[r, c + 1], src[r + 1, c + 1], src[r + 1, c]], dtype=np.float32)
            dq = np.array([dst[r, c], dst[r, c + 1], dst[r + 1, c + 1], dst[r + 1, c]], dtype=np.float32)
            x0, x1 = max(0, int(np.floor(sq[:, 0].min()))), min(W, int(np.ceil(sq[:, 0].max())))
            y0, y1 = max(0, int(np.floor(sq[:, 1].min()))), min(H, int(np.ceil(sq[:, 1].max())))
            if x1 <= x0 or y1 <= y0:
                continue
            M = cv2.getAffineTransform(sq[:3], dq[:3])
            sx, sy = xx[y0:y1, x0:x1], yy[y0:y1, x0:x1]
            inside = (sq[0, 0] <= sx) & (sx <= sq[1, 0]) & (sq[0, 1] <= sy) & (sy <= sq[2, 1])
            pts = np.stack([sx, sy, np.ones_like(sx)], axis=-1)        # float32, as upstream src_pt
            d = pts @ M.T                                               # float64, as upstream M @ src_pt
            map_x[y0:y1, x0:x1] = np.where(inside, d[..., 0], map_x[y0:y1, x0:x1])
            map_y[y0:y1, x0:x1] = np.where(inside, d[..., 1], map_y[y0:y1, x0:x1])
    un = (map_x == 0) & (map_y == 0)
    map_x[un] = xx[un]
    map_y[un] = yy[un]
    return map_x, map_y


def _det_grid_warp(image, gx, gy, grid_data, edge_mode="Clamp", strength=1.0):
    _need_cv2("GridWarp")
    try:
        offsets = json.loads(grid_data).get("offsets", [])
    except (json.JSONDecodeError, AttributeError) as exc:
        raise ValueError(f"GridWarp: grid_data is not valid JSON like {{\"offsets\": [...]}} ({exc}).") from exc
    if not offsets:
        return image
    B, H, W, C = image.shape
    src, dst = _det_grid_points(W, H, gx, gy, offsets, strength)
    mx, my = _det_grid_maps(H, W, src, dst)
    bm = cv2.BORDER_CONSTANT if edge_mode == "Black" else cv2.BORDER_REPLICATE
    out = [torch.from_numpy(np.ascontiguousarray(
        cv2.remap(image[b].cpu().numpy(), mx, my, interpolation=cv2.INTER_LINEAR, borderMode=bm, borderValue=0.0)
    ).reshape(H, W, C)) for b in range(B)]
    return torch.stack(out).to(image.device)


@resilient
class GridWarp:
    DESCRIPTION = ("Mesh warp: move control points of a grid and the image follows, piecewise-affine "
                   "per cell (port of Detonate GridWarp).")
    CATEGORY = "NukeMax/Transform"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Warped image.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "image": ("IMAGE", {"tooltip": "The picture or video to warp."}),
                    "grid_resolution_x": ("INT", {"default": 8, "min": 2, "max": 32, "tooltip": "Control points across."}),
                    "grid_resolution_y": ("INT", {"default": 8, "min": 2, "max": 32, "tooltip": "Control points down."}),
                    "grid_data": ("STRING", {"default": '{"offsets":[]}',
                                  "tooltip": "JSON {\"offsets\": [{\"x\": col, \"y\": row, \"dx\": px, \"dy\": px}, ...]}"}),
                },
                "optional": {
                    "edge_mode": (("Clamp", "Black"), {"default": "Clamp",
                                  "tooltip": "What fills areas from outside the picture: Clamp = the stretched edge, Black = black."}),
                    "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01,
                                 "tooltip": "Multiplier on every offset."}),
                }}

    def execute(self, image, grid_resolution_x, grid_resolution_y, grid_data, edge_mode="Clamp", strength=1.0):
        require_image_bhwc(image)
        return (_det_grid_warp(image, grid_resolution_x, grid_resolution_y, grid_data, edge_mode, strength),)


# ─────────────────────────── IDisplace ───────────────────────────
def _det_displace(image, disp_map, scale_x, scale_y, edge_mode="Clamp", center_neutral=True, use_alpha_as_y=False):
    _need_cv2("IDisplace")
    B, H, W, C = image.shape
    dB, dH, dW, _ = disp_map.shape
    if (dH, dW) != (H, W):
        disp_map = torch.nn.functional.interpolate(disp_map.permute(0, 3, 1, 2), size=(H, W),
                                                   mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    dev = image.device
    out = []
    for b in range(B):
        _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
        d = disp_map[b % dB]
        dx = d[..., 0]
        if use_alpha_as_y and d.shape[-1] >= 4:
            dy = d[..., 3]
        else:
            dy = d[..., 1] if d.shape[-1] >= 2 else torch.zeros_like(d[..., 0])
        if center_neutral:
            dx, dy = dx - 0.5, dy - 0.5
        dx, dy = dx * scale_x, dy * scale_y
        yc = torch.arange(H, dtype=torch.float32, device=dev).view(H, 1).repeat(1, W)
        xc = torch.arange(W, dtype=torch.float32, device=dev).view(1, W).repeat(H, 1)
        sx, sy = xc + dx.to(dev), yc + dy.to(dev)
        if edge_mode == "Clamp":
            sx, sy = torch.clamp(sx, 0, W - 1), torch.clamp(sy, 0, H - 1)
        elif edge_mode == "Wrap":
            sx, sy = sx % W, sy % H
        r = cv2.remap(image[b].cpu().numpy(), sx.cpu().numpy().astype(np.float32),
                      sy.cpu().numpy().astype(np.float32), interpolation=cv2.INTER_LINEAR,
                      borderMode=_border(edge_mode), borderValue=0.0)
        out.append(torch.from_numpy(np.ascontiguousarray(r).reshape(H, W, C)))
    return torch.stack(out).to(dev)


@resilient
class IDisplace:
    DESCRIPTION = ("IDistort-style warp: shift each pixel by a UV vector map (R = x, G = y) times a "
                   "pixel scale (port of Detonate Displacement Map).")
    CATEGORY = "NukeMax/Transform"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Displaced image.",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        s = lambda tip: ("FLOAT", {"default": 10.0, "min": -1000.0, "max": 1000.0, "step": 0.1, "tooltip": tip})
        return {"required": {
                    "image": ("IMAGE", {"tooltip": "The picture or video to warp."}),
                    "displacement_map": ("IMAGE", {"tooltip": "UV map: red = x, green = y. Resized to the image if needed."}),
                    "scale_x": s("Horizontal displacement in pixels for a full-range value."),
                    "scale_y": s("Vertical displacement in pixels for a full-range value."),
                },
                "optional": {
                    "edge_mode": (("Clamp", "Wrap", "Black"), {"default": "Clamp",
                                  "tooltip": "What fills areas from outside the picture: Clamp = the stretched edge, "
                                             "Wrap = the opposite side, Black = black."}),
                    "center_neutral": ("BOOLEAN", {"default": True, "tooltip": "0.5 = no shift (otherwise 0)."}),
                    "use_alpha_as_y": ("BOOLEAN", {"default": False, "tooltip": "Take y from the map's alpha."}),
                }}

    def execute(self, image, displacement_map, scale_x, scale_y, edge_mode="Clamp",
                center_neutral=True, use_alpha_as_y=False):
        require_image_bhwc(image)
        require_image_bhwc(displacement_map, "displacement_map")
        return (_det_displace(image, displacement_map, scale_x, scale_y, edge_mode, center_neutral, use_alpha_as_y),)


NODE_CLASS_MAPPINGS = {"NukeMax_GridWarp": GridWarp, "NukeMax_IDisplace": IDisplace}
NODE_DISPLAY_NAME_MAPPINGS = {"NukeMax_GridWarp": "GridWarp (NukeMax)", "NukeMax_IDisplace": "IDisplace (NukeMax)"}
