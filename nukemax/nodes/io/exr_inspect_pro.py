"""NukeMax EXR Metadata Reader Pro and NukeMax EXR Pass Reader (owner Rev 3 Part 19.5 / 19.6; ledger L9.80 slice 2).

Both pick their file like NukeMax Read EXR Pro (the input folder with its Upload EXR button, or a server path held to
the C2C media roots) and run on the vendored C2C media engine.

- Metadata Reader Pro reads HEADERS ONLY (no pixel is decoded): size, display and data windows, channels with their
  types, compression, parts, bit depth, colour information, timecode / frame metadata - as JSON, as separate outputs,
  and as a readable summary on the node.
- Pass Reader loads a multipart / multilayer EXR (or its sequence): the beauty, every pass as one bundle (channel
  names, types and metadata kept; NukeMax Shuffle Pass takes any pass from it), the pass names, and up to four named
  passes as their own outputs - each decoded only when asked for.
Original nodes, GPL-3.0-only.
"""
from __future__ import annotations

import json

import torch

from ...vendor.c2c_core.video import exr as _exr
from . import read_exr_pro as RP
from .exr_metadata_reader import _parse_exr_header_pure, legacy_header

FILE_MODES = ("file (input folder)", "server path")


def _windows(path: str) -> list[dict]:
    """Per part: data window, display window, channel formats, compression, timecode, colour - header only."""
    import OpenImageIO as oiio  # type: ignore[import-not-found]
    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise RuntimeError(f"cannot open {path}: {oiio.geterror()}")
    out = []
    try:
        i = 0
        while inp.seek_subimage(i, 0):
            s = inp.spec()
            fmts = [str(f) for f in s.channelformats] if len(s.channelformats) == len(s.channelnames) \
                else [str(s.format)] * len(s.channelnames)
            get = lambda k: s.getattribute(k)  # noqa: E731
            out.append({
                "part": i, "name": str(get("name") or "") or None,
                "data_window": [int(s.x), int(s.y), int(s.x + s.width - 1), int(s.y + s.height - 1)],
                "display_window": [int(s.full_x), int(s.full_y), int(s.full_x + s.full_width - 1),
                                   int(s.full_y + s.full_height - 1)],
                "channels": [{"name": str(n), "type": f} for n, f in zip(s.channelnames, fmts)],
                "compression": str(get("compression") or "") or None,
                "timecode": str(get("smpte:TimeCode") or get("timeCode") or "") or None,
                "frame": get("frame") if get("frame") is not None else None,
                "colour": {k: _exr._json_value(get(k)) for k in ("oiio:ColorSpace", "chromaticities", "whiteLuminance")
                           if get(k) is not None},
                "deep": bool(s.deep),
            })
            i += 1
    finally:
        inp.close()
    return out


def header_report(path: str) -> dict:
    info = _exr.inspect_image(path)
    parts = _windows(path)
    first = parts[0] if parts else {}
    fmts = sorted({c["type"] for p in parts for c in p["channels"]})
    return {
        "file": info.path, "width": info.width, "height": info.height, "part_count": len(parts),
        "bit_depth": fmts, "data_window": first.get("data_window"), "display_window": first.get("display_window"),
        "compression": first.get("compression"), "timecode": first.get("timecode"), "frame": first.get("frame"),
        "colour": first.get("colour", {}), "deep": info.deep, "fps": str(info.fps) if info.fps else None,
        "parts": parts, "layers": [lay.to_dict() for lay in info.layers], "header": info.header,
    }


def summary(r: dict) -> str:
    lines = [f"{r['width']} x {r['height']}  |  parts {r['part_count']}  |  {', '.join(r['bit_depth'])}  |  "
             f"compression {r['compression'] or '-'}  |  timecode {r['timecode'] or '-'}",
             f"data window {r['data_window']}  |  display window {r['display_window']}"]
    for p in r["parts"]:
        lines.append(f"part {p['part']}{' ' + p['name'] if p['name'] else ''}: "
                     + ", ".join(f"{c['name']}({c['type']})" for c in p["channels"]))
    lines.append("layers: " + ", ".join(f"{lay['key']} [{lay['kind']}]" for lay in r["layers"]))
    return "\n".join(lines)


def _report_from_header(path: str, why: Exception) -> dict:
    """header_report()'s shape from the built-in header parser (first part only), when OpenImageIO cannot read it."""
    attrs = _parse_exr_header_pure(path)["attributes"]
    val = lambda k: (attrs.get(k) or {}).get("value")  # noqa: E731
    dw, disp = val("dataWindow"), val("displayWindow")
    w, h = (dw[2] - dw[0] + 1, dw[3] - dw[1] + 1) if isinstance(dw, list) and len(dw) == 4 else (0, 0)
    chans = [{"name": c.get("name", "?"), "type": str(c.get("pixel_type"))} for c in (val("channels") or [])]
    comp = val("compression")
    part = {"part": 0, "name": None, "data_window": dw, "display_window": disp, "channels": chans,
            "compression": str(comp).lower() if comp is not None else None, "timecode": None, "frame": None,
            "colour": {}, "deep": False}
    return {"file": path, "width": int(w), "height": int(h), "part_count": 1,
            "bit_depth": sorted({c["type"] for c in chans}), "data_window": dw, "display_window": disp,
            "compression": part["compression"], "timecode": None, "frame": None, "colour": {}, "deep": False,
            "fps": None, "parts": [part], "layers": [], "header": {k: v.get("value") for k, v in attrs.items()},
            "reader": f"built-in header parser ({type(why).__name__}: {why})"}


def _file_inputs():
    files = RP.input_exr_files() or [""]
    return {"file": (files, {"tooltip": "An EXR in the input folder (Upload EXR on NukeMax Read EXR Pro)."}),
            "mode": (list(FILE_MODES), {"default": FILE_MODES[0], "tooltip": "Choose between reading 'file' from ComfyUI's input folder or reading an explicit 'server_path'."})}


class NukeMax_EXRMetadataReaderPro:
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING", "INT", "INT", "INT", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("metadata", "width", "height", "part_count", "channels", "compression", "timecode",
                    "channels_csv", "metadata_json")
    OUTPUT_TOOLTIPS = (
        "Full JSON report of header attributes, parts, windows, and layers; connect to Write EXR Pro or Viewer Pro.",
        "Image width in pixels from the EXR header; connect to Reformat or Constant nodes.",
        "Image height in pixels from the EXR header; connect to Reformat or Constant nodes.",
        "Number of EXR parts/subimages in the file; connect to diagnostic or display nodes.",
        "Comma-separated list of all channel names across parts; connect to Shuffle or display nodes.",
        "Compression codec recorded in the EXR header; connect to display or routing nodes.",
        "SMPTE timecode string from the EXR header (empty if absent); connect to slate or display nodes.",
        "Channel names of the first part, comma-separated without spaces (the former EXR Metadata Reader output).",
        "The raw header attributes as JSON in the former EXR Metadata Reader's shape (attributes / library / file / "
        "bytes, plus oiio when include_oiio_attrs is on).",
    )
    OUTPUT_NODE = True
    DESCRIPTION = ("Reads an EXR's headers WITHOUT decoding pixels: size, display / data window, channels and their "
                   "types, compression, parts, bit depth, colour information, timecode - JSON, outputs and a summary.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _file_inputs(), "optional": {
            "server_path": ("STRING", {"default": "", "tooltip": "Explicit EXR file path on the server used when mode is 'server path'."}),
            # D0.48 slice 8: the former EXR Metadata Reader's options (appended; they shape channels_csv / metadata_json)
            "include_oiio_attrs": ("BOOLEAN", {"default": False, "tooltip": "metadata_json: also merge the OpenImageIO ImageSpec attributes (key 'oiio')."}),
            "force_pure_python": ("BOOLEAN", {"default": False, "tooltip": "metadata_json: parse the header with the built-in reader even when the OpenEXR package is installed."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, file=""):
        # "" is what a migrated EXR Metadata Reader carries (it always read a server path); any other name must be in
        # the input folder, as the list check this replaces required.
        if file in ("", None) or file in (RP.input_exr_files() or [""]):
            return True
        return f"NukeMax EXR Metadata Reader Pro: {file} is not in the input folder - upload it again."

    @classmethod
    def IS_CHANGED(cls, file="", mode=FILE_MODES[0], server_path="", **kw):
        # **kw: core passes every input here, the appended ones too
        try:
            fp = RP.fingerprint(RP.resolve(mode, file, server_path), "file (input folder)")
        except Exception as exc:  # noqa: BLE001
            return f"error|{exc}"
        extra = "|".join(f"{k}={bool(kw.get(k, False))}" for k in ("include_oiio_attrs", "force_pure_python"))
        return fp if extra == "include_oiio_attrs=False|force_pure_python=False" else f"{fp}|{extra}"

    def execute(self, file="", mode=FILE_MODES[0], server_path="", include_oiio_attrs=False, force_pure_python=False):
        path = RP.resolve(mode, file, server_path)
        try:
            legacy = legacy_header(path, force_pure_python=force_pure_python, include_oiio_attrs=include_oiio_attrs)
        except Exception as exc:  # noqa: BLE001 - the extra outputs never cost the node its report
            legacy = (json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2), 0, 0, "")
        try:
            r = header_report(path)
        except Exception as exc:  # noqa: BLE001
            if legacy[3] == "" and legacy[1] == 0:
                raise
            r = _report_from_header(path, exc)                   # no OpenImageIO here: the built-in header reader
        if mode != "server path":
            r["file"] = RP.rel_to_input(r["file"])            # the input-relative name, not this machine's path
        chans = ", ".join(c["name"] for p in r["parts"] for c in p["channels"])
        out = (json.dumps(r, indent=2, default=str), int(r["width"]), int(r["height"]), int(r["part_count"]), chans,
               str(r["compression"] or ""), str(r["timecode"] or ""), legacy[3], legacy[0])
        return {"ui": {"text": [summary(r)]}, "result": out}


def named_passes(passes, wanted, who: str) -> tuple[list[str], list[torch.Tensor]]:
    """The bundle's pass names, and each wanted pass as an RGB image (an empty name = 1x1 black, nothing is read)."""
    names = passes.layers() if hasattr(passes, "layers") else []
    outs = []
    for want in wanted:
        w = str(want or "").strip()
        if not w:
            outs.append(torch.zeros((1, 1, 1, 3)))
            continue
        match = w if w in names else next((k for k in names if k.lower() == w.lower()), None)
        if match is None:
            raise ValueError(f"{who}: no pass '{w}' - this EXR has: {', '.join(names) or 'none (not an EXR)'}.")
        arr = torch.from_numpy(passes.read(match)).float()             # raw float, every frame
        outs.append(arr[..., :3].contiguous() if arr.shape[-1] >= 3 else arr[..., :1].repeat(1, 1, 1, 3))
    return names, outs


class NukeMax_EXRPassReader:
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "C2C_EXR_PASSES", "STRING", "STRING", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("beauty", "passes", "pass_names", "metadata", "pass_1", "pass_2", "pass_3", "pass_4")
    OUTPUT_TOOLTIPS = (
        "Scene-linear beauty RGB image; connect to Color, Merge, Viewer Pro, or Write nodes.",
        "Lazy multi-layer pass bundle; connect to Shuffle Pass, Viewer Pro, or Write EXR Pro.",
        "Newline-separated list of available pass names in the EXR; connect to text display nodes.",
        "JSON metadata report of headers, layers, and value range; connect to Viewer Pro or Write EXR Pro.",
        "Decoded RGB image for pass_1 (1x1 black if blank); connect to comp, color, or Viewer nodes.",
        "Decoded RGB image for pass_2 (1x1 black if blank); connect to comp, color, or Viewer nodes.",
        "Decoded RGB image for pass_3 (1x1 black if blank); connect to comp, color, or Viewer nodes.",
        "Decoded RGB image for pass_4 (1x1 black if blank); connect to comp, color, or Viewer nodes.",
    )
    DESCRIPTION = ("Loads a multipart / multilayer EXR (or its sequence): the beauty, every pass as one bundle (Shuffle "
                   "Pass takes any of them), the pass names, and up to four named passes as their own outputs.")

    @classmethod
    def INPUT_TYPES(cls):
        req = {"file": RP.NukeMax_ReadEXRPro.INPUT_TYPES()["required"]["file"],
               "mode": (list(RP.MODES), {"default": RP.MODES[0], "tooltip": "Read a single EXR from the input folder, its full sequence, or an explicit server_path."})}
        for k in range(1, 5):
            req[f"pass_{k}"] = ("STRING", {"default": "", "tooltip": f"A pass name for output pass_{k} (pass_names "
                                                                     "lists them); empty = that output is not read."})
        return {"required": req, "optional": {"frame_range": ("STRING", {"default": "", "tooltip": "Frame range to load for sequences (e.g. 1001-1100); empty reads all frames."}),
                                              "server_path": ("STRING", {"default": "", "tooltip": "Explicit file, frame, or sequence pattern on the server used when mode is 'server path'."})}}

    @classmethod
    def IS_CHANGED(cls, file="", mode=RP.MODES[0], frame_range="", server_path="", **kw):
        return f"{RP.NukeMax_ReadEXRPro.IS_CHANGED(file, mode, 'auto', frame_range, server_path)}|" + \
            "|".join(str(kw.get(f"pass_{k}", "")) for k in range(1, 5))

    def execute(self, file="", mode=RP.MODES[0], pass_1="", pass_2="", pass_3="", pass_4="", frame_range="",
                server_path=""):
        res = RP.NukeMax_ReadEXRPro().execute(file=file, mode=mode, layer="auto", frame_range=frame_range,
                                              server_path=server_path)["result"]
        beauty, _alpha, passes, meta, _n = res
        names, outs = named_passes(passes, (pass_1, pass_2, pass_3, pass_4), "NukeMax EXR Pass Reader")
        return (beauty, passes, "\n".join(names), meta, *outs)


NODE_CLASS_MAPPINGS = {"NukeMax_EXRMetadataReaderPro": NukeMax_EXRMetadataReaderPro,
                       "NukeMax_EXRPassReader": NukeMax_EXRPassReader}
NODE_DISPLAY_NAME_MAPPINGS = {"NukeMax_EXRMetadataReaderPro": "NukeMax EXR Metadata Reader Pro",
                              "NukeMax_EXRPassReader": "NukeMax EXR Pass Reader"}

# L7.66 (owner D0.48): NukeMax Read does this node's job. It leaves the menu when web/nukemax_legacy_ids.json carries its
# row (saved workflows then switch over); until then it stays, so nothing can go missing.
from ...legacy_ids import BY_OLD as _MERGED  # noqa: E402

if "NukeMax_EXRPassReader" in _MERGED:
    del NODE_CLASS_MAPPINGS["NukeMax_EXRPassReader"], NODE_DISPLAY_NAME_MAPPINGS["NukeMax_EXRPassReader"]
