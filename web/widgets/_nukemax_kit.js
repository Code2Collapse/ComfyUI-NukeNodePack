// _nukemax_kit.js — the house UI layer applied to EVERY NukeMax node.
//
// WHY A SHARED LAYER: this pack has 179 nodes and seven widget files. Writing a
// bespoke UI per node does not finish, and most of these are single-op
// compositing nodes where a bespoke UI would be noise anyway. What every node
// DOES need is the same three things:
//
//   1. Errors in plain English. ComfyUI surfaces a raw Python traceback, which
//      tells a compositor nothing. CLAUDE.md's visual check lists this
//      explicitly: "Are error messages in plain English - no raw Python
//      tracebacks?" The translation table below is that rule, implemented once.
//   2. A family badge. 179 nodes across Color / Filter / Merge / Keying / Deep /
//      Mocha / OCIO read as an undifferentiated wall without one.
//   3. Run status - did this node actually execute, and how long did it take.
//      Nuke shows it; ComfyUI does not.
//
// Node-specific widgets (roto editor, EXR preview, mocha upload...) sit ON TOP
// of this and are unaffected: this only adds a strip, never replaces anything.
//
// Plain ES module, no Vue. Nothing touches `window` at import time, so a
// queue-only / headless run is unaffected.

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const PREFIX = "NukeMax_";
const ST = "_nmKit";

import { humaniseError } from "./_nukemax_errors.js";
export { humaniseError };

// ── nodes inside subgraphs (C2C L2.47) ──────────────────────────────────────
// `app.graph` is the ROOT graph only. A node inside a subgraph is named by the server with a composite id
// ("12:5", "12:5:7" when nested) - Number() of that is NaN - and is not in app.graph._nodes.

/** The node a server event names: a plain id, or "outer:inner[:deeper]" through (nested) subgraphs. */
export function findNodeByExecId(idLike) {
    const root = app.graph;
    if (!root || idLike == null || idLike === "") return null;
    const byId = (g, id) => (g?._nodes || []).find((n) => String(n.id) === String(id)) || null;
    const parts = String(idLike).split(":");
    let g = root;
    let node = null;
    for (let i = 0; i < parts.length; i++) {
      node = byId(g, parts[i]);
      if (!node) return null;
      if (i < parts.length - 1) {
        g = node.subgraph;
        if (!g) return null;
      }
    }
    return node;
}

/** Every node of the workflow, subgraphs included (each subgraph definition visited once). */
export function forEachNode(fn) {
    const seen = new Set();
    const stack = [app.graph];
    while (stack.length) {
      const g = stack.pop();
      if (!g || seen.has(g)) continue;
      seen.add(g);
      for (const n of g._nodes || []) {
        fn(n, g);
        if (n.subgraph) stack.push(n.subgraph);
      }
    }
}

// The badge hues used to be twenty-six literals here. They live in
// _nukemax_theme.js now, as PALETTE keys, so they move with the theme rather
// than clashing with whichever ground is behind them.
import { cssVar, familyColor, familyNames } from "./_nukemax_theme.js";

function familyOf(nodeData) {
  const cat = String(nodeData?.category || "");
  const tail = cat.split("/").pop() || "";
  const names = familyNames();
  if (names.includes(tail)) return tail;
  for (const k of names) if (cat.includes(k)) return k;
  return "";
}

// ── the strip ───────────────────────────────────────────────────────────────

function buildStrip(family) {
  const el = document.createElement("div");
  el.style.cssText =
    "display:flex;align-items:center;gap:6px;width:100%;" +
    `font:10px system-ui,sans-serif;color:${cssVar("text")};` +
    "padding:1px 2px;box-sizing:border-box;min-height:14px;";

  const badge = document.createElement("span");
  if (family) {
    badge.textContent = family;
    // a ghost chip: the family hue tints the text, edge and ground of the chip -
    // a solid pastel pill read as a stock tag on the night body.
    // L9.321 (matrix R4): the text was the bare hue at 9 px over a 14 % see-through tint (4.1-4.4:1 on the night
    // body, 1.1-1.9:1 on core's light palette). Now an opaque C2C ground and the hue mixed into the C2C ink:
    // >= 8:1 for every family hue (computed), 10 px.
    const hue = familyColor(family);
    const ink = "var(--c2c-fg, #e8e6f7)", ground = "var(--c2c-bg2, #0c0d23)";
    badge.style.cssText =
      "flex:0 0 auto;padding:0 6px;border-radius:4px;font-size:10px;font-weight:600;" +
      `letter-spacing:.06em;text-transform:uppercase;line-height:12px;color:color-mix(in srgb, ${hue} 40%, ${ink});` +
      `background:color-mix(in srgb, ${hue} 20%, ${ground});` +
      `border:1px solid color-mix(in srgb, ${hue} 55%, ${ground});`;
  }

  const status = document.createElement("span");
  status.style.cssText =
    "flex:1 1 auto;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;opacity:.7;";

  el.append(badge, status);
  return { el, badge, status };
}

function setStatus(st, text, tone) {
  st.status.textContent = text || "";
  st.status.style.color =
    tone === "error" ? cssVar("danger") : tone === "ok" ? cssVar("text") : "";
  st.status.style.opacity = tone === "error" ? "1" : ".7";
  st.status.title = st.fullError || "";
}

export function attachKit(node, nodeData) {
  if (node[ST]) return node[ST];
  const family = familyOf(nodeData);
  const ui = buildStrip(family);
  const st = { ui, t0: 0, fullError: "" };
  node[ST] = st;
  st.status = ui.status;

  const w = node.addDOMWidget("nukemax_status", "div", ui.el, { serialize: false, margin: 2 });
  // L9.102: options.serialize is not enough - the front end checks w.serialize. A saved status value made
  // widgets_values one longer, and on a node with exactly one forceInput that length matched the front end's
  // legacy test (migrateWidgetsValues), which then dropped a REAL value: every load shifted the widgets.
  w.serialize = false;
  // One compact row. It must never push the node taller than it needs.
  // ComfyUI insets a DOM widget by `margin` on every side (default 10), so a
  // 15px slot left the 14px strip -5px of room: it hung ~9px past the node's
  // bottom edge. A 2px margin in an 18px slot fits it exactly.
  w.computeSize = (width) => [width, 18];

  setStatus(st, "", "");
  return st;
}

// ── extension ───────────────────────────────────────────────────────────────

app.registerExtension({
  name: "NukeMax.HouseKit",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!String(nodeData?.name || "").startsWith(PREFIX)) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      try { attachKit(this, nodeData); } catch (e) { /* never break the node */ }
      return r;
    };

    // L9.102: workflows saved before the fix carry one trailing status value. Drop it BEFORE the front end's own
    // configure runs migrateWidgetsValues, so those saves restore every value in its place.
    const configure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info) {
      try {
        const vals = info?.widgets_values;
        if (Array.isArray(vals) && Array.isArray(this.widgets)) {
          const n = this.widgets.filter((w) => w && w.serialize !== false).length;
          if (vals.length === n + 1) info = { ...info, widgets_values: vals.slice(0, n) };
        }
      } catch (e) { /* never break a load */ }
      return configure.call(this, info);
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = onExecuted?.apply(this, arguments);
      const st = this[ST];
      if (st) {
        const ms = st.t0 ? Date.now() - st.t0 : 0;
        st.fullError = "";
        setStatus(st, ms ? `ran in ${(ms / 1000).toFixed(2)}s` : "ran", "ok");
      }
      return r;
    };
  },

  async setup() {
    // Execution start: stamp the node that is running.
    // L9.80 slice 5a: a node with no UI output never gets onExecuted, so its status stayed "running…" after the run.
    // The NEXT "executing" event (another node, or null = the prompt ended) closes the one before.
    let running = null;
    const finish = () => {
      const st = running && running[ST];
      if (st && st.t0 && !st.fullError && st.status?.textContent === "running…") {
        setStatus(st, `ran in ${((Date.now() - st.t0) / 1000).toFixed(2)}s`, "ok");
      }
      running = null;
    };
    api.addEventListener("executing", ({ detail }) => {
      const id = detail;
      finish();
      if (id == null) return;
      const node = findNodeByExecId(id);          // "12:5" inside a subgraph (L2.47)
      const st = node && node[ST];
      if (st) { st.t0 = Date.now(); st.fullError = ""; setStatus(st, "running…", ""); running = node; }
    });
    api.addEventListener("execution_success", finish);

    // L7.126: the end events can be lost (websocket reconnect, server restart). A queue that reports nothing left,
    // or the start of the next prompt, means nothing of ours is running any more: a chip still saying "running…"
    // is stale. The outcome is unknown, so it says "ended" and never claims success.
    const clearStale = () => {
      running = null;
      forEachNode((n) => {
        const st = n[ST];
        if (st && st.status?.textContent === "running…") setStatus(st, "ended", "");
      });
    };
    api.addEventListener("status", ({ detail }) => {
      if (detail?.exec_info?.queue_remaining === 0) clearStale();
    });
    api.addEventListener("execution_start", clearStale);

    // Execution error: this is the whole point of the kit.
    api.addEventListener("execution_error", ({ detail }) => {
      const node = findNodeByExecId(detail?.node_id);
      const st = node && node[ST];
      if (!st) return;
      const raw = [detail?.exception_message, ...(detail?.traceback || [])]
        .filter(Boolean).join("\n");
      st.fullError = raw;                       // full text on hover, for a report
      setStatus(st, humaniseError(raw, detail?.exception_message), "error");
      node.setDirtyCanvas(true, true);
    });

    // L7.126: only the node that was running is cancelled; nodes that finished before the interrupt keep "ran in".
    api.addEventListener("execution_interrupted", ({ detail } = {}) => {
      const node = running || (detail?.node_id != null ? findNodeByExecId(detail.node_id) : null);
      const st = node && node[ST];
      if (st) setStatus(st, "cancelled", "");
      running = null;
    });
  },
});
