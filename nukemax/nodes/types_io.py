"""Generic Serialize/Deserialize nodes for every NukeMax custom type.

These let workflow JSON survive across reloads by encoding the
dataclasses to a base64 payload string.
"""
from __future__ import annotations

import json

from ..types import TYPE_NAMES
from ..types import serialize as ser_mod
from ..utils.resilience import resilient


def _pretty(type_name: str) -> str:
    return type_name.title().replace("_", " ")


def _make_serialize(type_name: str):
    pretty = _pretty(type_name)

    @resilient
    class _Serialize:
        CATEGORY = "NukeMax/IO/Serialize"  # L9.542: one menu for all 13 types, not 13 one-type folders
        # Generated per type, because a node with no description shows a blank
        # tooltip in the menu - and these are the nodes someone reaches for
        # when they already do not know how to get a {pretty} across a reload.
        DESCRIPTION = (
            f"Encode a {pretty} into a JSON payload string so it survives a "
            "workflow save and reload. ComfyUI only persists wires between "
            f"nodes that both exist in one run; a {pretty} handed to Serialize "
            "becomes text you can store in the workflow, paste elsewhere, or "
            f"feed back through Deserialize {pretty}. This is a sink node, so "
            "it can end a chain the way Save Image does."
        )
        FUNCTION = "execute"
        RETURN_TYPES = ("STRING",)
        RETURN_NAMES = ("payload",)
        OUTPUT_TOOLTIPS = (f"JSON string encoding the {pretty}; store in the workflow or connect to Deserialize {pretty}.",)
        # Sink node — same convention as SaveImage/SaveLatent. Marking
        # Serialize as an output node is what allows it to terminate a
        # workflow chain (otherwise its STRING payload has nowhere to go
        # in vanilla Comfy).
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"obj": (type_name, {"tooltip": f"The {pretty} object to encode into a JSON payload string."})}}

        def execute(self, obj):
            d = ser_mod.serialize(obj)
            return (json.dumps(d),)

    _Serialize.__name__ = f"Serialize_{type_name}"
    return _Serialize


def _make_deserialize(type_name: str):
    pretty = _pretty(type_name)

    @resilient
    class _Deserialize:
        CATEGORY = "NukeMax/IO/Serialize"  # L9.542: one menu for all 13 types, not 13 one-type folders
        DESCRIPTION = (
            f"Rebuild a {pretty} from the JSON payload that Serialize "
            f"{pretty} produced. Paste the payload in, or wire it from a "
            "stored string, and carry on as if the original node were still "
            "upstream. The payload must have come from the matching Serialize "
            f"node - a payload for a different type will not read as a "
            f"{pretty}."
        )
        FUNCTION = "execute"
        RETURN_TYPES = (type_name,)
        RETURN_NAMES = ("obj",)
        OUTPUT_TOOLTIPS = (f"Rebuilt {pretty} object ready to connect to downstream {pretty} nodes.",)

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"payload": ("STRING", {"multiline": True, "default": "", "tooltip": f"JSON payload string produced by Serialize {pretty} to rebuild the object."})}}

        def execute(self, payload):
            # L7.87: an empty or broken payload raised a bare JSONDecodeError ("Expecting value: line 1 column 1")
            if not str(payload or "").strip():
                raise ValueError(f"Deserialize {type_name}: paste the JSON a Serialize {type_name} node produced "
                                 "into 'payload'.")
            try:
                d = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Deserialize {type_name}: 'payload' is not valid JSON ({exc.msg} at line "
                                 f"{exc.lineno}, column {exc.colno}).") from exc
            # A22 L9.124: a payload of another type came back as that type and failed later, far from here.
            tag = d.get("__type__") if isinstance(d, dict) else None
            if not isinstance(tag, str):
                raise ValueError(f"Deserialize {type_name}: 'payload' is JSON but not a Serialize payload (it has no "
                                 "'__type__'). Paste the text a Serialize node produced.")
            if tag.upper() != type_name.replace("_", ""):
                raise ValueError(f"Deserialize {type_name}: this payload holds a {tag}, not a {pretty}. Use the "
                                 f"Deserialize node for {tag}.")
            return (ser_mod.deserialize(d),)

    _Deserialize.__name__ = f"Deserialize_{type_name}"
    return _Deserialize


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _t in TYPE_NAMES:
    s = _make_serialize(_t)
    d = _make_deserialize(_t)
    skey = f"NukeMax_Serialize_{_t}"
    dkey = f"NukeMax_Deserialize_{_t}"
    NODE_CLASS_MAPPINGS[skey] = s
    NODE_CLASS_MAPPINGS[dkey] = d
    pretty = _pretty(_t)
    NODE_DISPLAY_NAME_MAPPINGS[skey] = f"Serialize {pretty}"
    NODE_DISPLAY_NAME_MAPPINGS[dkey] = f"Deserialize {pretty}"
