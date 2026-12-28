"""Merged-away NukeMax node ids -> their successor (owner D0.14 / D0.48: old nodes are removed, saved work migrates).

PORTED FROM: ComfyUI-MiniMax-H3-Suite mmx_utils/legacy_ids.py (GPL-3.0, same author; D0.48 slice 2), extended with
input renames, fixed values and output re-slotting.

API prompts: an on_prompt handler (core runs those before validation and before its own NodeReplace step) rewrites a
node that still names an old id, in place. Inputs are carried over BY NAME, so an optional input the prompt omits
simply stays omitted and the successor's default applies (core's apply_replacements indexes every mapped input and
raised KeyError on such prompts, measured in CNP L2.02). Links FROM a migrated node are re-slotted by the row's output
map. Saved workflows: web/nukemax_legacy_ids.js does the same to the graph JSON before it is configured, so the old
type is never "missing". Keep the two in step. Table and row keys: web/nukemax_legacy_ids_core.js.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

_LOG = logging.getLogger("nukemax.legacy")

# One table for both sides: web/nukemax_legacy_ids.json (the front end fetches the same file).
TABLE_PATH = Path(__file__).resolve().parents[1] / "web" / "nukemax_legacy_ids.json"


def load_rows(path: Path = TABLE_PATH) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


ROWS: list[dict[str, Any]] = load_rows()
BY_OLD = {r["old_node_id"]: r for r in ROWS}


def _is_link(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[1], int)


def migrate_api_prompt(prompt: Any, registered: Any = None, rows: Any = None) -> int:
    """Rewrite old ids in an API prompt in place; returns how many nodes changed. ``registered``: live node ids - an
    old id that is still registered runs as itself, a successor that is not registered is left alone."""
    if not isinstance(prompt, dict):
        return 0
    by_old = BY_OLD if rows is None else {r["old_node_id"]: r for r in rows}
    moved: dict[str, dict] = {}                                  # node id -> output map, for re-slotting links
    n = 0
    for nid, node in prompt.items():
        if not isinstance(node, dict):
            continue
        row = by_old.get(node.get("class_type"))
        if row is None:
            continue
        if registered is not None and (node["class_type"] in registered or row["new_node_id"] not in registered):
            continue
        rename = row.get("rename", {})
        old = dict(node.get("inputs") or {})
        inputs = {rename.get(k, k): v for k, v in old.items()}
        for name, table in row.get("values", {}).items():
            v = inputs.get(name)
            if not _is_link(v) and isinstance(v, (str, int, float, bool)) and str(v) in table:
                inputs[name] = table[str(v)]
        for name, d in row.get("derive", {}).items():           # a new input decided by one OLD value; "*" = any other
            v = old.get(d["from"])
            v = d["table"].get("*" if _is_link(v) else str("" if v is None else v), d["table"].get("*"))
            if v is not None:
                inputs[name] = v
        for name, v in row.get("set", {}).items():
            inputs[name] = v
        for name in row.get("fill_required", []):               # a REQUIRED successor input the old node had
            if name not in inputs:                               # as optional: an omitted one gets the row default
                inputs[name] = row["defaults"][name]
        node["class_type"] = row["new_node_id"]
        node["inputs"] = inputs
        n += 1
        if row.get("outputs"):
            moved[str(nid)] = row["outputs"]
    if moved:
        for node in prompt.values():
            if not isinstance(node, dict):
                continue
            for k, v in (node.get("inputs") or {}).items():
                if _is_link(v) and str(v[0]) in moved:
                    new_slot = moved[str(v[0])].get(str(v[1]))
                    if new_slot is not None:
                        node["inputs"][k] = [v[0], int(new_slot)]
    return n


def _on_prompt(json_data: Any) -> Any:
    try:
        import nodes as core_nodes

        registered = set(core_nodes.NODE_CLASS_MAPPINGS)
        n = migrate_api_prompt((json_data or {}).get("prompt"), registered)
        if n:
            _LOG.info("NukeMax: %d node(s) with a merged-away id run on their successor (D0.48)", n)
    except Exception as exc:  # noqa: BLE001 - a migration must never block a prompt
        _LOG.warning("NukeMax legacy id migration skipped: %s", exc)
    return json_data


_REGISTERED = False


def register_on_prompt(server: Any) -> bool:
    global _REGISTERED
    if _REGISTERED or server is None or not hasattr(server, "add_on_prompt_handler"):
        return _REGISTERED
    server.add_on_prompt_handler(_on_prompt)
    _REGISTERED = True
    return True
