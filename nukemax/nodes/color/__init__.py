"""Color science nodes (migrated from ComfyUI-CustomNodePacks)."""
from .color_science import NODE_CLASS_MAPPINGS as _COLOR_C, NODE_DISPLAY_NAME_MAPPINGS as _COLOR_D
from .levels import NODE_CLASS_MAPPINGS as _LEVELS_C, NODE_DISPLAY_NAME_MAPPINGS as _LEVELS_D

NODE_CLASS_MAPPINGS = {**_COLOR_C, **_LEVELS_C}
NODE_DISPLAY_NAME_MAPPINGS = {**_COLOR_D, **_LEVELS_D}
# L9.400 batch C: grading / colour-file IO (radiance GPL-3.0, NKD-Basic-Tools GPL-3.0). Guarded so a failure never
# costs this family its nodes.
try:
    from .grade_io import NODE_CLASS_MAPPINGS as _l9400c_map, NODE_DISPLAY_NAME_MAPPINGS as _l9400c_names

    NODE_CLASS_MAPPINGS.update(_l9400c_map)
    NODE_DISPLAY_NAME_MAPPINGS.update(_l9400c_names)
except Exception as _l9400c_exc:  # noqa: BLE001
    import logging as _l9400c_log

    _l9400c_log.getLogger("nukemax").warning("[NukeMax] grade_io not loaded: %s", _l9400c_exc)
