"""Serialize/deserialize custom types for workflow-JSON portability.

Tensor blobs go through `safetensors`-style raw bytes encoded with
base64. We avoid an external dep by using torch's own pickle-free
mechanism: `torch.save` to a BytesIO. This is acceptable because the
serialized blobs are only ever consumed by our own nodes.
"""
from __future__ import annotations

import base64
import io
from dataclasses import asdict, fields, is_dataclass
from typing import Any

import torch

from . import (
    RotoShape,
    TrackingData,
    FFTTensor,
    MaterialSet,
    LightProbe,
    LightRig,
    Light,
    AudioFeatures,
    FlowField,
    NukePasses,
    DeepImage,
    MochaTrack,
    MochaLens,
    MochaProject,
)


# A22 L9.124: DeepImage and the three Mocha types were missing here, so every Deserialize DEEP_IMAGE / MOCHA_* node
# raised KeyError and their Serialize nodes wrote payloads nothing could read back.
_TYPE_REGISTRY = {
    "DeepImage": DeepImage,
    "MochaTrack": MochaTrack,
    "MochaLens": MochaLens,
    "MochaProject": MochaProject,
    "RotoShape": RotoShape,
    "TrackingData": TrackingData,
    "FFTTensor": FFTTensor,
    "MaterialSet": MaterialSet,
    "LightProbe": LightProbe,
    "LightRig": LightRig,
    "Light": Light,
    "AudioFeatures": AudioFeatures,
    "FlowField": FlowField,
    "NukePasses": NukePasses,
}


def _enc_tensor(t: torch.Tensor) -> str:
    buf = io.BytesIO()
    # L7.08: clone - a view (one frame sliced from a batch) is contiguous, yet torch.save writes its whole storage
    torch.save(t.detach().cpu().clone(), buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _dec_tensor(s: str) -> torch.Tensor:
    raw = base64.b64decode(s.encode("ascii"))
    buf = io.BytesIO(raw)
    return torch.load(buf, map_location="cpu", weights_only=True)


def _enc_value(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return {"__tensor__": _enc_tensor(v)}
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v.keys()) and all(
            isinstance(x, torch.Tensor) for x in v.values()
        ):
            return {"__dict_tensor__": {k: _enc_value(x) for k, x in v.items()}}
        return {k: _enc_value(x) for k, x in v.items()}
    if is_dataclass(v):
        return _to_dict(v)
    if isinstance(v, (list, tuple)):
        return [_enc_value(x) for x in v]
    if isinstance(v, dict):
        return {"__dict__": {str(k): _enc_value(val) for k, val in v.items()}}
    return v


def _dec_value(v: Any) -> Any:
    if isinstance(v, dict) and "__tensor__" in v:
        return _dec_tensor(v["__tensor__"])
    if isinstance(v, dict) and "__dict_tensor__" in v:
        return {k: _dec_value(x) for k, x in v["__dict_tensor__"].items()}
    if isinstance(v, dict) and "__type__" in v:
        return _from_dict(v)
    if isinstance(v, dict) and "__dict__" in v:
        return {k: _dec_value(val) for k, val in v["__dict__"].items()}
    if isinstance(v, list):
        return [_dec_value(x) for x in v]
    if isinstance(v, dict):                    # a plain dict (e.g. a Mocha shape descriptor): decode what it holds
        return {k: _dec_value(x) for k, x in v.items()}
    return v


def _describe(obj: Any) -> str:
    if isinstance(obj, torch.Tensor):
        return f"a tensor of shape {list(obj.shape)} ({obj.dtype})"
    if isinstance(obj, dict):
        return f"a dict with keys {sorted(map(str, obj))[:6]}"
    return f"a {type(obj).__name__}"


def _to_dict(obj: Any) -> dict:
    if isinstance(obj, type) or not is_dataclass(obj) or type(obj).__name__ not in _TYPE_REGISTRY:
        raise TypeError(f"serialize() takes a NukeMax data object ({', '.join(sorted(_TYPE_REGISTRY))}); it got "
                        f"{_describe(obj)}. Wire the matching NukeMax output into it.")
    d: dict[str, Any] = {"__type__": type(obj).__name__}
    for f in fields(obj):
        d[f.name] = _enc_value(getattr(obj, f.name))
    return d


def _from_dict(d: dict) -> Any:
    # L7.08: never pop from the caller's payload (a second decode of the same dict returned plain dicts)
    tname = d.get("__type__")
    cls = _TYPE_REGISTRY.get(tname)
    if cls is None:
        raise ValueError(f"This payload is a {tname!r}, which is not a NukeMax type this version knows "
                         f"({', '.join(sorted(_TYPE_REGISTRY))}). Was it written by another pack or a newer NukeMax?")
    kwargs = {k: _dec_value(v) for k, v in d.items() if k != "__type__"}
    # Tuples that became lists need to round-trip as tuples for frozen dataclasses
    # that declare Tuple types.
    if cls is LightRig:
        kwargs["lights"] = tuple(_from_dict(x) if isinstance(x, dict) and "__type__" in x else x for x in kwargs.get("lights", []))
        kwargs["ambient"] = tuple(kwargs.get("ambient", (0.0, 0.0, 0.0)))
    if cls is Light:
        for tk in ("position", "direction", "color"):
            if tk in kwargs:
                kwargs[tk] = tuple(kwargs[tk])
    if cls is NukePasses:
        kwargs["channel_names"] = tuple(kwargs.get("channel_names", ()))
    if cls is MochaProject:                    # frozen dataclass with tuple fields; JSON turned them into lists
        kwargs["layers"] = tuple(tuple(x) if isinstance(x, list) else x for x in kwargs.get("layers", ()))
        kwargs["tracks"] = tuple(kwargs.get("tracks", ()))
        kwargs["shapes"] = tuple(kwargs.get("shapes", ()))
    return cls(**kwargs)


def serialize(obj: Any) -> dict:
    return _to_dict(obj)


def deserialize(d: dict) -> Any:
    # Don't mutate caller's dict.
    return _from_dict(dict(d))
