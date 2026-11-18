"""L7.08: refuse a wrong object on a NukeMax custom-type input, in words, before the node's maths runs.

ComfyUI only type-checks a link between two typed sockets; through a wildcard reroute, a switch or an API prompt any
object reaches a node. Without this a LATENT dict or an IMAGE tensor failed deep inside the maths ("'Tensor' object
has no attribute 'flow_bwd'"), and Serialize <TYPE> encoded another NukeMax type under the wrong name.

The check compares class NAMES, not identities: a second copy of the pack's modules (a reload) makes classes with the
same name and another identity, and those objects are fine. None (an unconnected optional input) passes; a socket
that accepts several types ("A,B") is not policed.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any

import torch

#: socket type -> the dataclass that travels on it
TYPE_CLASS = {
    "ROTO_SHAPE": "RotoShape", "TRACKING_DATA": "TrackingData", "FFT_TENSOR": "FFTTensor",
    "MATERIAL_SET": "MaterialSet", "LIGHT_PROBE": "LightProbe", "LIGHT_RIG": "LightRig",
    "AUDIO_FEATURES": "AudioFeatures", "FLOW_FIELD": "FlowField", "DEEP_IMAGE": "DeepImage",
    "NUKE_PASSES": "NukePasses", "MOCHA_TRACK": "MochaTrack", "MOCHA_LENS": "MochaLens",
    "MOCHA_PROJECT": "MochaProject",
}
_CLASS_TYPE = {v: k for k, v in TYPE_CLASS.items()}


def _describe(v: Any) -> str:
    name = type(v).__name__
    if name in _CLASS_TYPE:
        return f"a {_CLASS_TYPE[name]} ({name})"
    if isinstance(v, torch.Tensor):
        hint = " - an IMAGE" if v.dim() == 4 and v.shape[-1] in (1, 3, 4) else (" - a MASK" if v.dim() == 3 else "")
        return f"a tensor of shape {list(v.shape)}{hint}"
    if isinstance(v, dict):
        hint = " - a LATENT" if "samples" in v else ""
        return f"a dict with keys {sorted(map(str, v))[:6]}{hint}"
    return f"a {name}"


def custom_inputs(cls) -> list:
    """[(input name, socket type)] for every input of `cls` whose socket is exactly one NukeMax custom type."""
    cached = cls.__dict__.get("_nm_custom_inputs")
    if cached is not None:
        return cached
    out = []
    try:
        spec = cls.INPUT_TYPES()
    except Exception:  # noqa: BLE001 - a node whose spec cannot be built is not ours to police
        spec = {}
    for sec in ("required", "optional"):
        for name, s in ((spec or {}).get(sec) or {}).items():
            t = s[0] if isinstance(s, (tuple, list)) and s else None
            if isinstance(t, str) and t in TYPE_CLASS:
                out.append((name, t))
    try:
        setattr(cls, "_nm_custom_inputs", out)
    except Exception:  # noqa: BLE001
        pass
    return out


def check_inputs(cls, values: dict) -> None:
    node = getattr(cls, "__name__", "node")
    for name, t in custom_inputs(cls):
        if name not in values:
            continue
        v = values[name]
        if v is None or type(v).__name__ == TYPE_CLASS[t]:
            continue
        raise TypeError(f"{node}: input '{name}' needs a {t} ({TYPE_CLASS[t]}), but {_describe(v)} arrived. "
                        f"Connect a node that outputs {t} - a reroute, switch or 'any' socket can pass the wrong "
                        "kind of data.")


def bound_values(sig, self, args, kwargs) -> dict:
    values = dict(kwargs)
    if args and sig is not None:
        try:
            values = dict(sig.bind_partial(self, *args, **kwargs).arguments)
        except TypeError:
            pass
    return values


def guard_class(cls):
    """Check the custom-type inputs before the node's FUNCTION runs. Idempotent; leaves other nodes untouched."""
    fn_name = getattr(cls, "FUNCTION", None)
    if not fn_name or cls.__dict__.get("_nm_type_guarded"):
        return cls
    raw = None
    for k in cls.__mro__:
        if fn_name in k.__dict__:
            raw = k.__dict__[fn_name]
            break
    if raw is None or isinstance(raw, (classmethod, staticmethod)) or not callable(raw):
        return cls
    if not custom_inputs(cls):
        return cls
    try:
        sig = inspect.signature(raw)
    except (TypeError, ValueError):
        sig = None

    @functools.wraps(raw)
    def wrapped(self, *args, **kwargs):
        check_inputs(cls, bound_values(sig, self, args, kwargs))
        return raw(self, *args, **kwargs)

    setattr(cls, fn_name, wrapped)
    cls._nm_type_guarded = True
    return cls
