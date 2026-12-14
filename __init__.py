"""Node registration aggregator. Imports all ecosystem subpackages and
merges their `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS`.
"""
from __future__ import annotations

import importlib
import logging

log = logging.getLogger("nukemax")

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

# Each ecosystem subpackage exposes the same two dicts.
# Use relative imports so this works no matter what folder name
# ComfyUI loads us under (e.g. "ComfyUI-NukeMaxNodes" with a hyphen).
_ECOSYSTEMS = (
    ".nukemax.nodes.types_io",  # serialize/deserialize for custom types
    ".nukemax.nodes.roto",
    ".nukemax.nodes.fft",
    ".nukemax.nodes.relight",
    ".nukemax.nodes.audio",
    ".nukemax.nodes.flow",
    ".nukemax.nodes.edges",
    # Migrated from ComfyUI-CustomNodePacks (Apr 2026)
    ".nukemax.nodes.utils",
    ".nukemax.nodes.io",
    ".nukemax.nodes.passes",
    ".nukemax.nodes.plate",
    ".nukemax.nodes.geometry_ext",
    ".nukemax.nodes.metadata",
    ".nukemax.nodes.color",
    ".nukemax.nodes.viewer",
    # New (May 2026): deep compositing, shuffle, Nuke-style copy/paste.
    ".nukemax.nodes.deep",
    ".nukemax.nodes.shuffle",
    ".nukemax.nodes.nkscript",
    # New (May 2026): Mocha Pro tracking / shape / lens / project import.
    ".nukemax.nodes.mocha",
    # New (May 2026): STMap lens distortion + OCIO color transform.
    ".nukemax.nodes.lens",
    ".nukemax.nodes.ocio",
    # New (Jun 2026): chroma keyer + premult math (no more Nuke round-trip to pull a matte).
    ".nukemax.nodes.keying",
    # New (Jun 2026): everyday comp nodes — Reformat/Crop/ColorCorrect/Clamp/Saturation/Glow/Erode-Dilate.
    ".nukemax.nodes.comp",
    # New (Jun 2026): core Nuke daily-drivers — Grade/Merge/Transform/Mirror/Sharpen/Median/
    # Invert/Gamma/Multiply/Exposure/Dissolve/Keymix + generators (Constant/Checker/Bars/Ramp).
    ".nukemax.nodes.essentials",
    # Batch 2: Add/HueShift/Log2Lin/Posterize/ClipTest, Keyer/Difference/Despill,
    # Defocus/Soften, CornerPin/Tile/Switch, Noise/Radial/Rectangle.
    ".nukemax.nodes.essentials2",
    # Batch 3: Blur/EdgeDetect/Emboss/Bilateral/ZDefocus/MinMax (filter),
    # Position/ContactSheet/AppendClip (transform), Text/Grid/Vignette (generate),
    # ChannelMixer/HistEQ (color).
    ".nukemax.nodes.essentials3",
    # Comp-operator tier (Aug 2026): linear-float Grade / Transform+Filter /
    # Merge+Keying operators that the essentials batches did not cover.
    ".nukemax.nodes.nuke_grade",
    ".nukemax.nodes.nuke_transform",
    ".nukemax.nodes.nuke_merge",
    # Colour tier (Aug 2026): camera log curves + derived gamut matrices +
    # .cube LUTs + the OCIO CDL/File/Look transforms and config introspection.
    ".nukemax.nodes.ocio_color",
    # Batch 3 (Radiance): HDR / IBL scene-linear nodes.
    ".nukemax.nodes.hdr",
    # Plate-match tier (owner 2026-11-30, Varanasi doc B6): border-ring colour match.
    ".nukemax.nodes.plate_match",
)

for mod_name in _ECOSYSTEMS:
    try:
        mod = importlib.import_module(mod_name, package=__name__)
        NODE_CLASS_MAPPINGS.update(getattr(mod, "NODE_CLASS_MAPPINGS", {}))
        NODE_DISPLAY_NAME_MAPPINGS.update(getattr(mod, "NODE_DISPLAY_NAME_MAPPINGS", {}))
    except Exception as exc:  # noqa: BLE001
        log.warning("[NukeMax] failed to import %s: %s", mod_name, exc)

# L7.08: every node with a NukeMax custom-type input refuses a wrong object in words before its maths runs
# (@resilient nodes already do; this covers the rest). Guarded: the check must never cost the pack its nodes.
try:
    from .nukemax.types.guard import guard_class as _nm_guard_class

    for _nm_cls in list(NODE_CLASS_MAPPINGS.values()):
        try:
            _nm_guard_class(_nm_cls)
        except Exception as _nm_exc:  # noqa: BLE001
            log.warning("[NukeMax] input type check not installed on %s: %s", _nm_cls, _nm_exc)
except Exception as _nm_exc:  # noqa: BLE001
    log.warning("[NukeMax] input type checks not installed: %s", _nm_exc)

# D0.48: API prompts that still name a merged-away node id run on its successor (web/nukemax_legacy_ids.js does the
# same to saved workflows on load). Guarded: the migration must never cost the pack its nodes.
try:
    from server import PromptServer as _nm_PromptServer

    from .nukemax.legacy_ids import register_on_prompt as _nm_register_on_prompt

    _nm_register_on_prompt(getattr(_nm_PromptServer, "instance", None))
except Exception as _nm_exc:  # noqa: BLE001
    log.info("[NukeMax] legacy node id migration not registered: %s", _nm_exc)

# L9.83 S8: VFX Doctor rules (nukemax/doctor_rules.py) join CNP's Workflow Doctor when CNP is loaded; without CNP
# nothing happens. Guarded: the Doctor rules must never cost the pack its nodes.
try:
    from .nukemax.doctor_rules import try_register as _nm_doctor_register

    _nm_doctor_register()
except Exception as _nm_exc:  # noqa: BLE001
    log.info("[NukeMax] VFX Doctor rules not registered: %s", _nm_exc)

# Tell ComfyUI where to find our JS.
WEB_DIRECTORY = "./web"

# ── One menu root for every Code2Collapse pack ─────────────────────────────
# Every node lands under "🐺 C2C/<pack>/<family>" in the Add Node menu and the
# node library (see _c2c_menu.py). Node ids are untouched, so saved workflows
# are unaffected. Guarded: a menu placement must never cost the pack its nodes.
try:
    from ._c2c_menu import rebrand_v1 as _c2c_menu_rebrand

    _c2c_menu_rebrand(
        NODE_CLASS_MAPPINGS, "\U0001F3AC NukeMax",
        strip=("NukeMax", "C2C"),
        rename=None,
    )
except Exception as _c2c_menu_exc:  # noqa: BLE001
    import logging as _c2c_menu_log

    _c2c_menu_log.getLogger(__name__).warning("C2C menu root not applied: %s", _c2c_menu_exc)


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
