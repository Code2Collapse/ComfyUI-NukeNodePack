# PORTED FROM: radiance (third_party/radiance) by FXTD Studios
# Ported from radiance (GPL-3.0, https://github.com/fxtdstudios/radiance), files nodes/color/cdl.py
# (RadianceCDLImport, RadianceCDLExport), io/formats.py (build_cdl_xml) and nodes/color/colorspace.py
# (RadianceBitDepthDegrade). Same licence as this pack.
# PORTED FROM: ComfyUI-NKD-Basic-Tools (third_party/ComfyUI-NKD-Basic-Tools-git) by Nekodificador
# Ported from ComfyUI-NKD-Basic-Tools (GPL-3.0, LICENSE file in the -git checkout), files nkd_gradient_map.py,
# nkd_color_ramp.py (ramp parse / sample) and nkd_color_warp.py (engine in _nkd_color_core.py). Same licence.
# The upstream live-preview / vite mesh-editor UI is NOT copied: these nodes use plain widgets.
# Arithmetic is unchanged. Differences: CDL reads only accept .cdl/.cc/.ccc files inside ComfyUI's input or output
# folder (or, on a loopback-only server, an absolute path); writes go only under ComfyUI's output folder; XML with a
# DOCTYPE/ENTITY is refused (no defusedxml here); Bit-Depth Degrade's dither uses a seeded generator.
# Checked against the originals in tests/test_l9400_batch_c.py.
"""Grading and colour-file IO (L9.400 batch C): CDL Read / CDL Write, Gradient Map, Color Warp, Bit-Depth Degrade."""
from __future__ import annotations

import json
import math
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from . import _nkd_color_core as cc

_CDL_EXTS = (".cdl", ".cc", ".ccc")
ASC_CDL_NAMESPACE = "urn:ASC:CDL:v1.01"


def _split(image):
    return image[..., :3], (image[..., 3:] if image.shape[-1] > 3 else None)


def _join(rgb, rest):
    return rgb if rest is None else torch.cat([rgb, rest.to(rgb)], dim=-1)


# ───────────────────────── safe paths ─────────────────────────
def _input_root() -> str:
    import folder_paths  # type: ignore[import-not-found]
    return os.path.realpath(folder_paths.get_input_directory())


def _output_root() -> str:
    import folder_paths  # type: ignore[import-not-found]
    return os.path.realpath(folder_paths.get_output_directory())


def _inside(root: str, p: str) -> bool:
    try:
        return os.path.commonpath([root, p]) == root
    except ValueError:
        return False


def resolve_read_path(file_path: str, who: str, exts) -> str:
    """Relative -> ComfyUI input/ then output/ (may not climb out); absolute -> the readers' media-root rule."""
    raw = str(file_path or "").strip().strip('"')
    if not raw:
        raise ValueError(f"{who}: file_path is empty - give a {'/'.join(exts)} file.")
    if os.path.splitext(raw)[1].lower() not in exts:
        raise ValueError(f"{who}: {raw!r} is not a {'/'.join(exts)} file.")
    if os.path.isabs(raw):
        from ..io import _media_roots as MR
        why = MR.check_run_path(raw)
        if why:
            raise ValueError(f"{who}: {why}")
        p = os.path.realpath(raw)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{who}: file not found: {raw}")
        return p
    for root in (_input_root(), _output_root()):
        p = os.path.realpath(os.path.join(root, raw))
        if not _inside(root, p):
            raise ValueError(f"{who}: {raw!r} climbs out of ComfyUI's input/output folder.")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{who}: {raw!r} is not in ComfyUI's input or output folder.")


def resolve_write_path(file_path: str, who: str) -> str:
    """Only under ComfyUI's output folder; absolute paths and '..' escapes are refused."""
    raw = str(file_path or "").strip().strip('"')
    if not raw:
        raise ValueError(f"{who}: file_path is empty.")
    if os.path.isabs(raw) or re.match(r"^[A-Za-z]:", raw):
        raise ValueError(f"{who}: {raw!r} is absolute - give a path relative to ComfyUI's output folder.")
    root = _output_root()
    p = os.path.realpath(os.path.join(root, raw))
    if not _inside(root, p) or p == root:
        raise ValueError(f"{who}: {raw!r} climbs out of ComfyUI's output folder.")
    return p


def _display(path: str) -> str:
    try:
        root = _output_root()
        if _inside(root, path):
            return os.path.relpath(path, root).replace(os.sep, "/")
    except Exception:  # noqa: BLE001
        pass
    return path


# ───────────────────────── radiance: CDL read / write ─────────────────────────
def parse_cdl(text: str, cc_id: str = ""):
    """(slope, offset, power, saturation) of the first ColorCorrection, or the one with id ``cc_id``."""
    if re.search(r"<!\s*(DOCTYPE|ENTITY)", text, re.I):
        raise ValueError("CDL file contains a DOCTYPE/ENTITY declaration; refused.")
    root = ET.fromstring(text)
    scope = root
    if cc_id:
        found = [e for e in root.iter() if e.tag.split("}")[-1] == "ColorCorrection" and e.get("id") == cc_id]
        if not found:
            ids = [e.get("id") for e in root.iter() if e.tag.split("}")[-1] == "ColorCorrection"]
            raise ValueError(f"no ColorCorrection with id {cc_id!r}; the file has {ids}")
        scope = found[0]

    def vec3(tag):
        node = scope.find(f".//{{*}}{tag}")
        return [float(x) for x in node.text.split()] if node is not None else None

    slope = vec3("Slope") or [1.0, 1.0, 1.0]
    offset = vec3("Offset") or [0.0, 0.0, 0.0]
    power = vec3("Power") or [1.0, 1.0, 1.0]
    sat_node = scope.find(".//{*}Saturation")
    sat = float(sat_node.text) if sat_node is not None else 1.0
    return slope, offset, power, sat


def _cdl_triplet(name, values, *, positive=False, non_negative=False):
    vals = [float(v) for v in (values if isinstance(values, (list, tuple)) else [values] * 3)]
    if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"ASC CDL {name} must be three finite numbers, got {values!r}.")
    if positive and any(v <= 0 for v in vals):
        raise ValueError(f"ASC CDL {name} must be > 0, got {vals}.")
    if non_negative and any(v < 0 for v in vals):
        raise ValueError(f"ASC CDL {name} must be >= 0, got {vals}.")
    return vals


def build_cdl_xml(slope, offset, power, saturation, description="NukeMax grade", cc_id="nukemax_grade",
                  container="cdl") -> str:
    """ASC CDL v1.2 document (urn:ASC:CDL:v1.01); container cdl / cc / ccc picks the root element."""
    s = _cdl_triplet("Slope", slope, non_negative=True)
    o = _cdl_triplet("Offset", offset)
    p = _cdl_triplet("Power", power, positive=True)
    sat = float(saturation)
    if not math.isfinite(sat) or sat < 0:
        raise ValueError(f"ASC CDL Saturation must be a finite number >= 0, got {saturation!r}.")
    container = container.lower().lstrip(".")
    if container not in ("cdl", "cc", "ccc"):
        raise ValueError(f"ASC CDL container must be cdl, cc or ccc, got {container!r}.")
    cc_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", cc_id).strip("_") or "nukemax_grade"

    def _fmt(vals):
        return " ".join(f"{v:.6f}" for v in vals)

    def _cc(parent=None):
        attrs = {"id": cc_id}
        c = ET.SubElement(parent, "ColorCorrection", attrs) if parent is not None \
            else ET.Element("ColorCorrection", dict(attrs, xmlns=ASC_CDL_NAMESPACE))
        sop = ET.SubElement(c, "SOPNode")
        if description:
            ET.SubElement(sop, "Description").text = description
        ET.SubElement(sop, "Slope").text = _fmt(s)
        ET.SubElement(sop, "Offset").text = _fmt(o)
        ET.SubElement(sop, "Power").text = _fmt(p)
        ET.SubElement(ET.SubElement(c, "SatNode"), "Saturation").text = f"{sat:.6f}"
        return c

    if container == "cc":
        root = _cc()
    elif container == "ccc":
        root = ET.Element("ColorCorrectionCollection", {"xmlns": ASC_CDL_NAMESPACE})
        _cc(root)
    else:
        root = ET.Element("ColorDecisionList", {"xmlns": ASC_CDL_NAMESPACE})
        _cc(ET.SubElement(root, "ColorDecision"))
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


_CDL_OUT = ("FLOAT",) * 10
_CDL_NAMES = ("slope_r", "slope_g", "slope_b", "offset_r", "offset_g", "offset_b",
              "power_r", "power_g", "power_b", "saturation")


@resilient
class CDLRead:
    DESCRIPTION = ("Read an ASC CDL (.cdl / .cc / .ccc) file: slope, offset, power and saturation as numbers and as "
                   "a JSON string. Wire the numbers into OCIO CDLTransform (NukeMax) to apply the grade.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",) + _CDL_OUT
    RETURN_NAMES = ("cdl_data",) + _CDL_NAMES
    OUTPUT_TOOLTIPS = ("JSON {slope, offset, power, saturation, file, id}; feeds CDL Write's cdl_data.",) + tuple(
        f"{n} from the file." for n in _CDL_NAMES)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "file_path": ("STRING", {"default": "grading/shot_01.cdl", "tooltip":
                          "A .cdl, .cc or .ccc file. Relative paths are looked up in ComfyUI's input/ then output/ "
                          "folder; an absolute path must be inside the media roots when the server is reachable."}),
        }, "optional": {
            "cc_id": ("STRING", {"default": "", "tooltip":
                      "Pick the ColorCorrection with this id (a .ccc / .cdl with several). Empty = the first one."}),
        }}

    @classmethod
    def IS_CHANGED(cls, file_path="", cc_id=""):
        try:
            p = resolve_read_path(file_path, "CDL Read", _CDL_EXTS)
            stamp = os.path.getmtime(p)
        except Exception:  # noqa: BLE001 - execute reports the error in words
            stamp = 0
        return hash_args_and_kwargs(file_path=file_path, cc_id=cc_id, stamp=stamp)

    def execute(self, file_path, cc_id=""):
        p = resolve_read_path(file_path, "CDL Read", _CDL_EXTS)
        with open(p, "r", encoding="utf-8") as f:
            text = f.read()
        try:
            slope, offset, power, sat = parse_cdl(text, str(cc_id or "").strip())
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"CDL Read: failed to parse {os.path.basename(p)!r}: {e}") from e
        data = {"slope": slope, "offset": offset, "power": power, "saturation": sat,
                "file": os.path.basename(p), "id": str(cc_id or "")}
        return (json.dumps(data), *slope, *offset, *power, sat)


def _f(d, lo, hi, step, tt):
    return ("FLOAT", {"default": d, "min": lo, "max": hi, "step": step, "tooltip": tt})


@resilient
class CDLWrite:
    DESCRIPTION = ("Write slope / offset / power / saturation as an ASC CDL file (.cdl, .cc or .ccc by extension) "
                   "under ComfyUI's output folder - readable by Nuke, Resolve and OCIO.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    OUTPUT_TOOLTIPS = ("Written file, relative to ComfyUI's output folder.",)

    @classmethod
    def INPUT_TYPES(cls):
        req = {"file_path": ("STRING", {"default": "grading/shot_01_output.cdl", "tooltip":
                             "Destination relative to ComfyUI's output folder. .cdl / .cc / .ccc picks the document "
                             "type; any other extension becomes .cdl. Absolute paths are refused."})}
        for ch in "rgb":
            req[f"slope_{ch}"] = _f(1.0, 0.0, 4.0, 0.001, f"{ch.upper()} slope (gain). 1.0 = unity.")
        for ch in "rgb":
            req[f"offset_{ch}"] = _f(0.0, -1.0, 1.0, 0.0001, f"{ch.upper()} offset. 0.0 = no shift.")
        for ch in "rgb":
            req[f"power_{ch}"] = _f(1.0, 0.01, 4.0, 0.001, f"{ch.upper()} power (exponent). 1.0 = unity.")
        req["saturation"] = _f(1.0, 0.0, 4.0, 0.001, "Saturation written to SatNode. 1.0 = unity.")
        return {"required": req, "optional": {
            "cdl_data": ("STRING", {"forceInput": True, "tooltip":
                         "JSON from CDL Read; when connected its values replace the sliders."}),
        }}

    def execute(self, file_path, slope_r, slope_g, slope_b, offset_r, offset_g, offset_b,
                power_r, power_g, power_b, saturation, cdl_data=None):
        p = resolve_write_path(file_path, "CDL Write")
        slope, offset, power = [slope_r, slope_g, slope_b], [offset_r, offset_g, offset_b], [power_r, power_g, power_b]
        if cdl_data:
            try:
                d = json.loads(cdl_data)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"CDL Write: cdl_data is not valid JSON: {exc}") from exc
            slope, offset, power = d.get("slope", slope), d.get("offset", offset), d.get("power", power)
            saturation = d.get("saturation", saturation)
        if os.path.splitext(p)[1].lower() not in _CDL_EXTS:
            p = os.path.splitext(p)[0] + ".cdl"
        stem = os.path.splitext(os.path.basename(p))[0]
        xml = build_cdl_xml(slope, offset, power, saturation, cc_id=stem, container=os.path.splitext(p)[1])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + f".~{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(xml)
        os.replace(tmp, p)
        return {"ui": {"text": [_display(p)]}, "result": (_display(p),)}


# ───────────────────────── NKD: gradient map ─────────────────────────
DEFAULT_RAMP = json.dumps({"stops": [{"pos": 0.0, "color": "#000000"}, {"pos": 1.0, "color": "#ffffff"}]})
_INTERP_MODES = ("smooth", "bezier", "steps")


def _hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def parse_ramp(ramp_json):
    try:
        data = json.loads(ramp_json) if ramp_json else {}
        stops = []
        for s in data.get("stops", []):
            pos = max(0.0, min(1.0, float(s["pos"])))
            r, g, b = _hex_to_rgb(str(s["color"]))
            stops.append((pos, r, g, b, min(0.95, max(0.05, float(s.get("mid", 0.5))))))
        stops.sort(key=lambda s: s[0])
        if len(stops) >= 2:
            return stops
    except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        pass
    return [(0.0, 0.0, 0.0, 0.0, 0.5), (1.0, 1.0, 1.0, 1.0, 0.5)]


def parse_interp(ramp_json):
    try:
        mode = str(json.loads(ramp_json).get("interp", "smooth")) if ramp_json else "smooth"
    except (ValueError, TypeError, AttributeError, json.JSONDecodeError):
        mode = "smooth"
    return mode if mode in _INTERP_MODES else "smooth"


def sample_ramp(stops, t, interp="smooth"):
    positions = torch.tensor([s[0] for s in stops], device=t.device, dtype=t.dtype)
    colors = torch.tensor([[s[1], s[2], s[3]] for s in stops], device=t.device, dtype=t.dtype)
    mids = torch.tensor([(s[4] if len(s) > 4 else 0.5) for s in stops], device=t.device, dtype=t.dtype)
    tc = t.clamp(0.0, 1.0)
    if interp == "steps":
        idx = (torch.searchsorted(positions, tc, right=True) - 1).clamp(0, len(stops) - 1)
        return colors[idx]
    idx = torch.bucketize(tc, positions).clamp(1, len(stops) - 1)
    lo, hi = idx - 1, idx
    span = (positions[hi] - positions[lo]).clamp_min(1e-6)
    frac = ((tc - positions[lo]) / span).clamp(0.0, 1.0)
    m = mids[lo].clamp(0.05, 0.95)
    frac = frac.pow(torch.log(torch.tensor(0.5, device=t.device, dtype=t.dtype)) / torch.log(m))
    if interp == "bezier":
        frac = frac * frac * (3.0 - 2.0 * frac)
    return colors[lo] + (colors[hi] - colors[lo]) * frac.unsqueeze(-1)


def _luma(rgb):
    w = torch.tensor((0.2126, 0.7152, 0.0722), device=rgb.device, dtype=rgb.dtype)
    return (rgb[..., :3] * w).sum(-1)


def gradient_map(image, ramp, invert, strength, mask=None):
    rgb = image[..., :3]
    luma = _luma(rgb)
    if invert:
        luma = 1.0 - luma
    mapped = sample_ramp(parse_ramp(ramp), luma, parse_interp(ramp))
    blend = strength
    if mask is not None:
        b, oh, ow = image.shape[0], image.shape[1], image.shape[2]
        mm = mask if mask.dim() == 3 else mask.unsqueeze(0)
        mm = mm.to(rgb.device)
        if mm.shape[1] != oh or mm.shape[2] != ow:
            mm = F.interpolate(mm.unsqueeze(1).float(), size=(oh, ow), mode="bilinear",
                               align_corners=False).squeeze(1)
        mfull = mm.clamp(0.0, 1.0)
        fidx = torch.arange(b, device=rgb.device).clamp(max=mfull.shape[0] - 1)
        blend = strength * mfull[fidx].unsqueeze(-1)
    out = rgb * (1.0 - blend) + mapped * blend
    mask_out = _luma(out)
    if image.shape[-1] > 3:
        out = torch.cat([out, image[..., 3:]], dim=-1)
    return out, mask_out


@resilient
class GradientMap:
    DESCRIPTION = ("Recolour by brightness through a colour ramp (duotone / tritone looks): darks take one end of the "
                   "ramp, lights the other. Luminance is clipped to 0-1, so feed display-referred images.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    OUTPUT_TOOLTIPS = ("Recoloured image; alpha preserved.", "Rec.709 luminance of the result.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image to recolour."}),
            "ramp": ("STRING", {"default": DEFAULT_RAMP, "multiline": True, "tooltip":
                     'JSON ramp: {"stops":[{"pos":0,"color":"#102040"},{"pos":1,"color":"#ffd080","mid":0.5}],'
                     '"interp":"smooth|bezier|steps"}. Malformed input falls back to black->white.'}),
            "invert": ("BOOLEAN", {"default": False, "tooltip": "Swap which end of the ramp lands on darks."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "0 = original, 1 = full recolour."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Confine the recolour to the mask (soft edges blend)."}),
        }}

    def execute(self, image, ramp, invert, strength, mask=None):
        require_image_bhwc(image)
        return gradient_map(image, ramp, bool(invert), float(strength), mask)


# ───────────────────────── NKD: colour warp ─────────────────────────
def default_mesh():
    return cc.identity(hues=cc.DEFAULT_HUES)


def build_mesh(hue_shift, saturation_shift, lightness_shift, mesh_json=""):
    if mesh_json and str(mesh_json).strip():
        try:
            return cc.from_dict(json.loads(mesh_json))
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Color Warp: mesh_json is not a valid mesh ({e}).") from e
    m = default_mesh()
    m["offsets"][:, :, 0] = float(hue_shift)
    m["offsets"][:, :, 1] = float(saturation_shift)
    m["offsets"][:, :, 2] = float(lightness_shift)
    m["offsets"][0] = 0.0          # ring 0 (the neutral axis) is never edited upstream
    return m


@resilient
class ColorWarp:
    DESCRIPTION = ("OKLab polar-mesh colour warp baked to a 3D LUT: rotate hue, push saturation and lightness, "
                   "gamut-safe (chroma is compressed toward grey, never per-channel clipped). Advanced: paste a full "
                   "NKD mesh JSON. Optionally saves the baked .cube under the output folder. Input clipped to 0-1.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "lut_path")
    OUTPUT_TOOLTIPS = ("Warped image; alpha preserved.", "Saved .cube path (output-relative), or empty.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Display-referred image (0-1)."}),
            "hue_shift": _f(0.0, -180.0, 180.0, 0.5, "Hue rotation in OKLCh degrees for every chroma ring but grey."),
            "saturation_shift": _f(0.0, -1.0, 1.0, 0.01, "Added to normalised OKLCh saturation (0-1 radius)."),
            "lightness_shift": _f(0.0, -0.5, 0.5, 0.005, "Added to OKLab L; fades to zero toward grey."),
            "lut_size": ("INT", {"default": 33, "min": 9, "max": 65, "step": 1, "tooltip": "Baked 3D LUT size."}),
            "save_lut": ("BOOLEAN", {"default": False, "tooltip": "Also write the baked LUT as a .cube file."}),
            "lut_name": ("STRING", {"default": "luts/nukemax_color_warp", "tooltip":
                         "Name of the .cube, relative to ComfyUI's output folder."}),
        }, "optional": {
            "mesh_json": ("STRING", {"default": "", "multiline": True, "tooltip":
                          "Full NKD Color Warp mesh JSON (hue_segments, sat_rings, offsets[ring][seg]=[dh,ds,dl], "
                          "neutral, hues). When set it replaces the three shift sliders."}),
        }}

    def execute(self, image, hue_shift, saturation_shift, lightness_shift, lut_size=33, save_lut=False,
                lut_name="luts/nukemax_color_warp", mesh_json=""):
        require_image_bhwc(image)
        mesh = build_mesh(hue_shift, saturation_shift, lightness_shift, mesh_json)
        lut = cc.bake(mesh, size=int(lut_size))
        rgb, rest = _split(image)
        out = cc.apply(lut, rgb.detach().cpu().double().numpy())
        out_t = torch.from_numpy(out).to(device=image.device, dtype=image.dtype)
        path = ""
        if save_lut:
            p = resolve_write_path(str(lut_name).strip() + ".cube", "Color Warp")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(cc.cube_text(lut))
            path = _display(p)
        return (_join(out_t, rest), path)


# ───────────────────────── radiance: bit-depth degrade ─────────────────────────
def floyd_steinberg(img, levels):
    """radiance's diagonal-wavefront Floyd-Steinberg (bit-identical to the scan-line loop)."""
    step = 1.0 / (levels - 1)
    B, H, W, C = img.shape
    p = np.array(img.detach().cpu().float().numpy().transpose(1, 2, 0, 3).reshape(H, W, B * C), copy=True, order="C")
    ys_all, xs_all = np.mgrid[0:H, 0:W]
    key = (xs_all + 2 * ys_all).ravel()
    order = np.argsort(key, kind="stable")
    bounds = np.searchsorted(key[order], np.arange(W + 2 * H), side="left")
    flat_y = ys_all.ravel()[order]
    flat_x = xs_all.ravel()[order]
    calc_dtype = np.asarray(np.float32(0) / step).dtype
    f7, f3, f5, f1 = (calc_dtype.type(v) for v in (7, 3, 5, 1))
    f16 = calc_dtype.type(16)
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        if a == b:
            continue
        y = flat_y[a:b]
        x = flat_x[a:b]
        old = p[y, x].astype(calc_dtype)
        new = np.round(old / step) * step
        err = old - new
        p[y, x] = new
        dn = y + 1 < H
        sel = dn & (x > 0)
        if sel.any():
            p[y[sel] + 1, x[sel] - 1] += err[sel] * f3 / f16
        sel = x + 1 < W
        if sel.any():
            p[y[sel], x[sel] + 1] += err[sel] * f7 / f16
        if dn.any():
            p[y[dn] + 1, x[dn]] += err[dn] * f5 / f16
        sel = dn & (x + 1 < W)
        if sel.any():
            p[y[sel] + 1, x[sel] + 1] += err[sel] * f1 / f16
    out = p.reshape(H, W, B, C).transpose(2, 0, 1, 3)
    return torch.from_numpy(np.ascontiguousarray(out)).to(img.device)


def bit_depth_degrade(image, bit_depth=8, dither_mode="triangular", delta_gain=10.0, banding_threshold=0.004,
                      seed=0):
    img = image[..., :3].float()
    levels = (2 ** int(bit_depth)) - 1
    step = 1.0 / levels
    if dither_mode == "triangular":
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        n1 = torch.rand(img.shape, generator=g)
        n2 = torch.rand(img.shape, generator=g)
        dithered = img + ((n1 + n2 - 1.0) * (1.0 / levels)).to(img.device)
    elif dither_mode == "floyd-steinberg":
        dithered = floyd_steinberg(img, levels)
    else:
        dithered = img.clone()
    quantized = ((dithered / step).round() * step).clamp(0.0, 1.0)
    delta = (img - quantized).abs()
    delta_amp = (delta * delta_gain).clamp(0.0, 1.0)
    banding = (delta.max(dim=-1, keepdim=True).values > banding_threshold).float().expand_as(img)
    mse = ((img - quantized) ** 2).mean().item()
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse)
    dr = math.log2(max(levels, 1) / (2 ** 16 - 1) + 1e-9)
    metrics = json.dumps({"bit_depth": int(bit_depth), "levels": levels, "dither_mode": dither_mode,
                          "psnr_dB": round(psnr, 2), "max_error": round(delta.max().item(), 6),
                          "dynamic_range_loss_stops": round(abs(dr), 2)}, indent=2)

    def _re(x):
        return torch.cat([x, image[..., 3:4].to(x)], dim=-1) if image.shape[-1] == 4 else x

    return _re(quantized), _re(delta_amp), _re(banding), metrics


@resilient
class BitDepthDegrade:
    DESCRIPTION = ("QC: quantise to a lower bit depth (optional TPDF or Floyd-Steinberg dither) to preview banding in "
                   "8/10-bit deliveries; outputs the error, a threshold mask and PSNR metrics. Feed the display-"
                   "encoded image as delivered.")
    CATEGORY = "NukeMax/Color"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("quantized", "delta_amplified", "banding_mask", "metrics")
    OUTPUT_TOOLTIPS = ("Quantised image (alpha preserved).", "|original - quantised| x delta_gain, clipped to 1.",
                       "White where the largest channel error exceeds banding_threshold.", "JSON PSNR / max error.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Display-encoded 0-1 image; values outside 0-1 are clipped."}),
            "bit_depth": ("INT", {"default": 8, "min": 4, "max": 16, "step": 1,
                                  "tooltip": "Target bits per channel (2^bits - 1 steps)."}),
            "dither_mode": (["none", "triangular", "floyd-steinberg"], {"default": "triangular", "tooltip":
                            "none: plain rounding. triangular: TPDF noise of +/-1 step. floyd-steinberg: error "
                            "diffusion."}),
        }, "optional": {
            "delta_gain": _f(10.0, 1.0, 100.0, 0.5, "Multiplier on the absolute error for delta_amplified."),
            "banding_threshold": _f(0.004, 0.0005, 0.05, 0.0005,
                                    "Per-pixel error above which banding_mask is white (0.004 ~ one 8-bit code)."),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "tooltip":
                             "Seed of the triangular dither noise (repeatable results)."}),
        }}

    def execute(self, image, bit_depth=8, dither_mode="triangular", delta_gain=10.0, banding_threshold=0.004,
                seed=0):
        require_image_bhwc(image)
        return bit_depth_degrade(image, bit_depth, dither_mode, float(delta_gain), float(banding_threshold), seed)


NODE_CLASS_MAPPINGS = {
    "NukeMax_CDLRead": CDLRead,
    "NukeMax_CDLWrite": CDLWrite,
    "NukeMax_GradientMap": GradientMap,
    "NukeMax_ColorWarp": ColorWarp,
    "NukeMax_BitDepthDegrade": BitDepthDegrade,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_CDLRead": "CDL Read (NukeMax)",
    "NukeMax_CDLWrite": "CDL Write (NukeMax)",
    "NukeMax_GradientMap": "Gradient Map (NukeMax)",
    "NukeMax_ColorWarp": "Color Warp (NukeMax)",
    "NukeMax_BitDepthDegrade": "Bit-Depth Degrade (NukeMax)",
}
