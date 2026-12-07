/**
 * Merged-away NukeMax nodes migrate on load (owner D0.14 / D0.48). Table: nukemax_legacy_ids.json (shared with the
 * server's API-prompt migration, nukemax/legacy_ids.py); logic: nukemax_legacy_ids_core.js.
 * PORTED FROM: ComfyUI-MiniMax-H3-Suite web/mmx_legacy_ids.js (GPL-3.0, same author; D0.48 slice 2).
 */
import { app } from "../../scripts/app.js";
import { migrateWorkflow } from "./nukemax_legacy_ids_core.js";

let _rows = null;
async function rows() {
  if (_rows) return _rows;
  try {
    const r = await fetch(new URL("./nukemax_legacy_ids.json", import.meta.url));
    _rows = r.ok ? await r.json() : [];
  } catch (_e) {
    _rows = [];
  }
  return _rows;
}

app.registerExtension({
  name: "NukeMax.LegacyIds",
  async beforeConfigureGraph(graphData) {
    try {
      const table = await rows();
      if (!table.length) return;
      const registered = (t) => !!globalThis.LiteGraph?.registered_node_types?.[t];
      const r = migrateWorkflow(graphData, table, registered);
      if (r.migrated.length || r.problems.length) {
        const lines = [...r.notes];
        if (r.problems.length) lines.push(`Not migrated (unexpected saved layout): ${r.problems.join(", ")}`);
        console.info("[NukeMax] migrated old nodes:", r.migrated, r.problems);
        app.extensionManager?.toast?.add?.({
          severity: r.problems.length ? "warn" : "info",
          summary: `NukeMax: ${r.migrated.length} old node(s) updated`,
          detail: lines.join("\n"),
          life: 8000,
        });
      }
    } catch (e) {
      console.warn("[NukeMax] legacy id migration skipped", e);
    }
  },
});
