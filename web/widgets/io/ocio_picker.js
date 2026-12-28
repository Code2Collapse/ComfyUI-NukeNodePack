// ocio_picker.js — "Pick colour space…" for NukeMax's OCIO-aware nodes (owner Rev 3 Part 19.10; ledger L9.80 slice 5a).
//
// The colour fields stay STRING inputs, so saved workflows keep their values and a show-config name is never refused
// by a list built from another config. The lists come from the node's OWN config, never from a hard-coded table:
//   the node's `config` choice, or the NukeMax OCIO Config Manager wired to its `ocio_config` socket, or its
//   `ocio_config` path text (Read / Write), else $OCIO / the built-in ACES studio config.
// GET /nukemax/ocio/lists?config=... answers roles, colour spaces by family, displays -> views and looks.
// The Config Manager node also gets "Reload config" (POST /nukemax/ocio/reload).

import { app } from "../../../../scripts/app.js";

const FIELDS = {
    NukeMax_OCIOColorTransform: ["src_colorspace", "dst_colorspace"],
    NukeMax_OCIODisplay: ["input_colorspace", "display", "view"],
    NukeMax_OCIOLookTransform: ["in_colorspace", "out_colorspace", "look"],
    NukeMax_Read: ["colour_space", "convert_to"],
    NukeMax_Write: ["convert_from", "colour_space"],
    // L7.11 slice 7: the sequence / video I/O nodes convert with apply_colorspace_convert, which reads $OCIO or the
    // built-in studio config - the same config the lists route answers for an empty `config`.
    NukeMax_EXRSequenceLoad: ["ocio_input_colorspace", "ocio_output_colorspace"],
    NukeMax_EXRSequenceSave: ["ocio_input_colorspace", "ocio_output_colorspace"],
    NukeMax_ProResSave: ["ocio_input_colorspace", "ocio_output_colorspace"],
};

let lastPointer = { clientX: 200, clientY: 200 };
window.addEventListener("pointerdown", (e) => { lastPointer = { clientX: e.clientX, clientY: e.clientY }; }, true);

function widget(node, name) {
    return (node.widgets || []).find((w) => w.name === name);
}

function setWidgetVis(node, w, visible) {
    if (!w) return;
    const show = !!visible;
    if (w.__c2cCard && !w.__c2cCard.disposed) {
        w.__c2cWanted = show;
        if (show) delete w.__mec_hidden; else w.__mec_hidden = true;
        w.__c2cCard.refreshSoon?.();
        return;
    }
    w.__c2cWanted = show;
    if (!("__nmOrigVis" in w)) {
        w.__nmOrigVis = { computeSize: w.computeSize, computeLayoutSize: w.computeLayoutSize, draw: w.draw };
    }
    if (show) {
        w.hidden = false;
        if (w.options) w.options.hidden = false;
        if (w.__nmOrigVis.computeSize === undefined) delete w.computeSize; else w.computeSize = w.__nmOrigVis.computeSize;
        if (w.__nmOrigVis.computeLayoutSize === undefined) delete w.computeLayoutSize; else w.computeLayoutSize = w.__nmOrigVis.computeLayoutSize;
        if (w.__nmOrigVis.draw === undefined) delete w.draw; else w.draw = w.__nmOrigVis.draw;
        if (w.element) w.element.style.display = "";
    } else {
        w.hidden = true;
        w.options = w.options || {};
        w.options.hidden = true;
        w.computeSize = () => [0, -4];
        w.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
        w.draw = () => {};
        if (w.element) w.element.style.display = "none";
    }
}

function syncReadWriteVisibility(node) {
    if (node.comfyClass === "NukeMax_Read") {
        for (const name of ["colour_space", "convert_to", "ocio_config"]) {
            setWidgetVis(node, widget(node, name), true);
        }
        const rf = String(widget(node, "range_from")?.value || "frame_range");
        const isFirstLast = rf === "first_frame - last_frame";
        setWidgetVis(node, widget(node, "first_frame"), isFirstLast);
        setWidgetVis(node, widget(node, "last_frame"), isFirstLast);
        setWidgetVis(node, widget(node, "frame_range"), rf === "frame_range");
        node.setDirtyCanvas?.(true, true);
    } else if (node.comfyClass === "NukeMax_Write") {
        const isExr = String(widget(node, "format")?.value || "").toLowerCase() === "exr";
        for (const name of ["layout", "passes_to_write", "data_passes_float", "alpha_mode", "embed_metadata"]) {
            setWidgetVis(node, widget(node, name), isExr);
        }
        node.setDirtyCanvas?.(true, true);
    }
}

/** The config this node's lists come from. */
function configOf(node) {
    const slot = (node.inputs || []).findIndex((i) => i.name === "ocio_config" || i.name === "ocio_config_obj");
    if (slot >= 0) {
        const link = node.getInputLink?.(slot) ?? (node.inputs[slot].link != null ? node.graph?.links?.[node.inputs[slot].link] : null);
        const src = link ? node.graph?.getNodeById?.(link.origin_id) : null;
        if (src) {
            const file = widget(src, "config_file")?.value;
            if (file) return String(file);
            const c = widget(src, "config")?.value;
            if (c) return String(c);
        }
    }
    const own = widget(node, "config")?.value ?? widget(node, "ocio_config")?.value;
    return own ? String(own) : "";
}

async function fetchLists(node) {
    const r = await fetch(`/nukemax/ocio/lists?config=${encodeURIComponent(configOf(node))}`);
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || `the server answered ${r.status}`);
    return j;
}

function setValue(node, field, value) {
    const w = widget(node, field);
    if (!w) return;
    w.value = value;
    w.callback?.(value);
    node.setDirtyCanvas?.(true, true);
}

function groupsFor(field, lists, node) {
    if (field === "display") return [["Displays", Object.keys(lists.displays || {})]];
    if (field === "view") {
        const d = widget(node, "display")?.value || Object.keys(lists.displays || {})[0] || "";
        return [[`Views of ${d || "the default display"}`, (lists.displays || {})[d] || []]];
    }
    if (field === "look") return [["Looks", lists.looks || []]];
    const roles = Object.keys(lists.roles || {}).map((r) => `${r}`);
    return [["Roles", roles], ...Object.entries(lists.families || {}).sort(([a], [b]) => a.localeCompare(b))];
}

function openMenu(node, lists) {
    const fields = (FIELDS[node.comfyClass] || []).filter((f) => widget(node, f));
    const title = `${lists.config} (${lists.source})${lists.missing_luts ? ` - ${lists.missing_luts} missing LUT(s)` : ""}`;
    const options = fields.map((field) => ({
        content: field,
        has_submenu: true,
        submenu: {
            options: groupsFor(field, lists, node).filter(([, names]) => names.length).map(([group, names]) => ({
                content: `${group} (${names.length})`,
                has_submenu: true,
                submenu: { options: names, callback: (v) => setValue(node, field, typeof v === "string" ? v : v?.content) },
            })),
        },
    }));
    if (!options.length) return;
    new LiteGraph.ContextMenu(options, { event: lastPointer, title });
}

async function pick(node) {
    try {
        openMenu(node, await fetchLists(node));
    } catch (e) {
        const st = widget(node, "nukemax_status");
        if (st?.element) st.element.textContent = `OCIO lists unavailable: ${e?.message || e}`;
    }
}

app.registerExtension({
    name: "NukeMax.OCIOPicker",
    nodeCreated(node) {
        if (node.comfyClass === "NukeMax_OCIOConfigManager") {
            const b = node.addWidget("button", "Reload config", null, async () => {
                await fetch("/nukemax/ocio/reload", { method: "POST" });
                const st = widget(node, "nukemax_status");
                if (st?.element) st.element.textContent = "Config reloaded - the next run reads it again.";
            }, { serialize: false });
            if (b) b.serialize = false;
            return;
        }
        if (!FIELDS[node.comfyClass]) return;
        // not saved: an extra saved widget would shift restored values (L9.102)
        const b = node.addWidget("button", "Pick colour space…", null, () => pick(node), { serialize: false });
        if (b) b.serialize = false;
        // a connected Config Manager wins over the node's own config choice: say so on that widget
        const cfgW = widget(node, "config");
        const slot = (node.inputs || []).findIndex((i) => i.name === "ocio_config" || i.name === "ocio_config_obj");
        if (cfgW && slot >= 0) {
            const plain = cfgW.label || cfgW.name;
            const mark = () => {
                const linked = node.inputs?.[slot]?.link != null;
                cfgW.label = linked ? "config (from Config Manager)" : plain;
                cfgW.disabled = linked;
                node.setDirtyCanvas?.(true, true);
            };
            const prev = node.onConnectionsChange;
            node.onConnectionsChange = function () {
                const r = prev?.apply(this, arguments);
                mark();
                return r;
            };
            requestAnimationFrame(mark);
        }
        if (node.comfyClass === "NukeMax_Read" || node.comfyClass === "NukeMax_Write") {
            const trigger = node.comfyClass === "NukeMax_Read" ? "range_from" : "format";
            const tw = widget(node, trigger);
            if (tw && !tw.__nmOcioVisHooked) {
                tw.__nmOcioVisHooked = true;
                const prevCb = tw.callback;
                tw.callback = function (...a) {
                    const r = prevCb?.apply(this, a);
                    syncReadWriteVisibility(node);
                    return r;
                };
            }
            const prevCfg = node.onConfigure;
            node.onConfigure = function (...a) {
                const r = prevCfg?.apply(this, a);
                syncReadWriteVisibility(this);
                return r;
            };
            syncReadWriteVisibility(node);
            queueMicrotask(() => syncReadWriteVisibility(node));
        }
    },
});

// for the live check: the same menu, opened for a node
window.__nukemaxOcioPick = pick;
