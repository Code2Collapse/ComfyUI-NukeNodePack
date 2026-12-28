"""L9.83 S8: VFX Doctor rules for NukeMax, registered into CNP's Workflow Doctor (workflow_doctor.register_rules).

Static checks only (no file is opened, no node runs). Each rule flags a widget combination that this pack's own
code rejects at run time, so the error shows up before a long render instead of at the Write at its end:

nmx_write_depth_unsupported (error): NukeMax Write takes bit_depth from one list for every format, but
    nukemax/nodes/io/write_pro.py _depth() only accepts the depths of STILLS[format] (EXR: half / 32-bit float,
    so EXR 8-bit is refused) and, for a movie, auto / 8-bit / 10-bit. Anything else raises WriteError.
nmx_write_convert_needs_target (error): convert_from set with colour_space empty raises WriteError in
    write_pro.py (NukeMax_Write.execute, non-EXR path) and write_exr_pro.py (NukeMax_WriteEXRPro.execute; also the
    EXR path of NukeMax Write, which delegates to it).

Optional dependency: registers only when CNP's workflow_doctor module can be found; otherwise does nothing.
"""
from __future__ import annotations

import importlib
import logging
import os
import sys
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger(__name__)

PROVIDER_ID = "nukemax_vfx"
WRITE_TYPE = "NukeMax_Write"
WRITE_EXR_TYPE = "NukeMax_WriteEXRPro"

# Mirror of write_pro.py STILLS[fmt][2] and the movie branch of _depth(); a test keeps them equal.
# Kept here so the Doctor never imports torch / OpenImageIO / PyAV to read a table.
STILL_DEPTHS: Dict[str, tuple] = {
    "exr": ("half float", "32-bit float"),
    "dpx": ("10-bit", "8-bit", "12-bit", "16-bit"),
    "tiff": ("16-bit", "8-bit", "32-bit float"),
    "png": ("8-bit", "16-bit"),
    "jpeg": ("8-bit",),
}
MOVIE_FORMATS = ("mov - ProRes 422 HQ", "mp4 - H.264", "mkv - FFV1 (lossless)")
MOVIE_DEPTHS = ("auto", "8-bit", "10-bit")
ALL_DEPTHS = ("auto", "8-bit", "10-bit", "12-bit", "16-bit", "half float", "32-bit float")

RULES: List[Dict[str, str]] = [
    {"id": "nmx_write_depth_unsupported", "severity": "error",
     "title": "NukeMax Write: bit depth not allowed for this format",
     "description": "NukeMax Write refuses a bit_depth the chosen format cannot hold (e.g. EXR 8-bit, a movie "
                    "16-bit) with an error at write time (write_pro.py _depth)."},
    {"id": "nmx_write_convert_needs_target", "severity": "error",
     "title": "NukeMax Write: convert_from without colour_space",
     "description": "convert_from names the source colour space but colour_space (the target) is empty; the "
                    "write fails with 'convert_from needs colour_space' (write_pro.py / write_exr_pro.py)."},
]


# Positional widgets_values layouts as the frontend saves them (widget inputs in INPUT_TYPES order, forceInput
# sockets have no slot). A test keeps them equal to the nodes' INPUT_TYPES. A list of another length (an older save)
# is not read: the rules stay silent rather than read the wrong slot.
LAYOUTS: Dict[str, tuple] = {
    WRITE_TYPE: ("format", "output_dir", "filename", "bit_depth", "compression", "quality", "frame_pattern",
                 "frame_start", "padding", "fps", "versioning", "overwrite", "sidecar", "frame_numbers",
                 "frame_range", "version", "colour_space", "convert_from", "ocio_config",
                 "colour_management", "layout", "passes_to_write", "data_passes_float", "alpha_mode", "embed_metadata"),
    WRITE_EXR_TYPE: ("output_dir", "filename", "frame_pattern", "frame_start", "padding", "bit_depth", "compression",
                     "layout", "versioning", "overwrite", "sidecar", "frame_numbers", "version", "passes_to_write",
                     "data_passes_float", "alpha_mode", "colour_space", "convert_from", "ocio_config", "fps",
                     "embed_metadata"),
}
# Lengths of earlier saves whose slots are the start of the layout above (later widgets were appended).
OLDER_LENGTHS: Dict[str, tuple] = {WRITE_TYPE: (19,)}


def widget_value(n: Dict[str, Any], name: str) -> Any:
    """dict widgets_values (by name), API-JSON inputs (non-link), or a positional list of the exact layout length."""
    wv = n.get("widgets_values")
    if isinstance(wv, dict):
        return wv.get(name)
    ins = n.get("inputs")
    if isinstance(ins, dict):
        v = ins.get(name)
        return None if isinstance(v, list) else v
    layout = LAYOUTS.get(str(n.get("type") or ""))
    if isinstance(wv, list) and layout and name in layout and \
            (len(wv) == len(layout) or len(wv) in OLDER_LENGTHS.get(str(n.get("type")), ())):
        i = layout.index(name)
        return wv[i] if i < len(wv) else None
    return None


def _linked(n: Dict[str, Any], name: str) -> bool:
    ins = n.get("inputs")
    if isinstance(ins, list):
        return any(isinstance(i, dict) and i.get("name") == name and i.get("link") is not None for i in ins)
    if isinstance(ins, dict):                     # API JSON: a link is [node_id, slot]
        return isinstance(ins.get(name), list)
    return False


def _text(v: Any) -> Optional[str]:
    return v.strip() if isinstance(v, str) else None


def check(nodes: List[Dict[str, Any]], links: List[Any],
          widget: Callable[[Dict[str, Any], str], Any] = widget_value) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for n in nodes:
        t = str(n.get("type") or "")
        if t not in (WRITE_TYPE, WRITE_EXR_TYPE) or n.get("mode") in (2, 4):
            continue
        nid = n.get("id")
        if t == WRITE_TYPE and not _linked(n, "format") and not _linked(n, "bit_depth"):
            fmt, depth = widget(n, "format"), widget(n, "bit_depth")
            # unknown value = wrong slot read (or an older save): stay silent
            if depth in ALL_DEPTHS and (fmt in STILL_DEPTHS or fmt in MOVIE_FORMATS):
                allowed = STILL_DEPTHS[fmt] if fmt in STILL_DEPTHS else MOVIE_DEPTHS
                if depth != "auto" and depth not in allowed:
                    good = allowed[0] if fmt in STILL_DEPTHS else "auto"
                    label = fmt.upper() if fmt in STILL_DEPTHS else fmt
                    out.append({
                        "id": "nmx_write_depth_unsupported", "node_id": nid, "node_type": t,
                        "detail": f"format '{fmt}' with bit_depth '{depth}': {label} is written "
                                  f"{', '.join(a for a in allowed if a != 'auto')} only; the write raises "
                                  f"WriteError (write_pro.py _depth).",
                        "fix_hint": f"Set bit_depth to 'auto' or '{good}'.",
                        "fix": {"kind": "set_widget", "node_id": nid, "widget": "bit_depth", "value": "auto",
                                "label": f"Set bit_depth=auto on {t} #{nid}"},
                    })
        if not _linked(n, "convert_from") and not _linked(n, "colour_space"):
            src, dst = _text(widget(n, "convert_from")), _text(widget(n, "colour_space"))
            auto = widget(n, "colour_management") == "auto (OCIO)" or _linked(n, "colour_management")
            if src and dst == "" and not auto:            # auto (OCIO) takes the target from the config's file rule
                out.append({
                    "id": "nmx_write_convert_needs_target", "node_id": nid, "node_type": t,
                    "detail": f"convert_from='{src}' but colour_space is empty: the write raises "
                              f"'convert_from needs colour_space'.",
                    "fix_hint": "Set colour_space to the space to convert to, or clear convert_from.",
                })
    return out


def register(register_rules: Callable[..., None]) -> None:
    register_rules(PROVIDER_ID, RULES, lambda nodes, links: check(nodes, links))


def _find_doctor() -> Any:
    """CNP's workflow_doctor if CNP is loaded (any module name ComfyUI gave it); None otherwise."""
    for name, mod in list(sys.modules.items()):
        if name.split(".")[-1] == "workflow_doctor" and callable(getattr(mod, "register_rules", None)) \
                and hasattr(mod, "_PROVIDERS"):
            return mod
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None) or ""
        if "." not in name and f and os.path.basename(os.path.dirname(f)) == "ComfyUI-CustomNodePacks":
            try:
                return importlib.import_module(name + ".nodes.workflow_doctor")
            except Exception:  # noqa: BLE001 - CNP present but its doctor is not importable
                return None
    return None


def try_register() -> bool:
    """Register with CNP's Workflow Doctor when it can be imported. Never raises."""
    try:
        wd = _find_doctor()
        if wd is None:
            return False
        register(wd.register_rules)
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("[NukeMax] VFX Doctor rules not registered: %s", exc)
        return False
