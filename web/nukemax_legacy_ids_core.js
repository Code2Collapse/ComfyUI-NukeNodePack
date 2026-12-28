/**
 * Saved-workflow migration for merged-away NukeMax node ids (owner D0.14 / D0.48) - the pure part, tested under Node.
 * PORTED FROM: ComfyUI-MiniMax-H3-Suite web/mmx_legacy_ids_core.js (GPL-3.0, same author; D0.48 slice 2), extended
 * with input renames, fixed values, a full successor widget order and output re-slotting.
 *
 * The table is web/nukemax_legacy_ids.json, shared with nukemax/legacy_ids.py (API prompts). Applied to the saved
 * JSON BEFORE the graph is configured, so the old type is never "missing". A node whose saved layout matches no
 * layout in its row is left alone and reported, never guessed at.
 *
 * Row keys (all but old/new optional):
 *   old_node_id, new_node_id, note        note is said once on load
 *   old_widget_layouts  [[names in saved widgets_values order], ...] - the saved length picks the layout
 *   new_widgets         the successor's widget order (widgets_values is rebuilt by name in this order)
 *   rename   {old input/widget name: new name}
 *   set      {new widget name: value}      values the old node had no widget for but the successor needs
 *   defaults {new widget name: value}      for successor widgets the old node lacked
 *   values   {new widget name: {old value: new value}}
 *   derive   {new widget name: {from: "OLD widget name", table: {oldValue: newValue, "*": anyOther}}}
 *   fill_required [new input names]          API prompts only (nukemax/legacy_ids.py): a required successor input the
 *                                           old node had as optional gets its `defaults` value when omitted
 *   outputs  {old output slot: new output slot};  new_outputs [{name, type}] - the successor's outputs, in order
 */

const linkArr = (l) => Array.isArray(l);
const lget = (l, k) => {
  const idx = { origin_id: 1, origin_slot: 2, target_id: 3, target_slot: 4 }[k];
  return linkArr(l) ? l[idx] : l?.[k];
};
const lset = (l, k, v) => {
  const idx = { origin_id: 1, origin_slot: 2, target_id: 3, target_slot: 4 }[k];
  if (linkArr(l)) l[idx] = v;
  else l[k] = v;
};
const has = (o, k) => !!o && Object.prototype.hasOwnProperty.call(o, k);

function pickLayout(row, vals) {
  const layouts = row.old_widget_layouts || [];
  return layouts.find((names) => names.length === vals.length) || null;
}

/** @returns {"migrated"|"problem"} */
export function migrateNode(node, row, links) {
  const rename = row.rename || {};
  const vals = Array.isArray(node.widgets_values) ? node.widgets_values : null;
  // Validate everything first; change nothing unless the whole node can be migrated.
  let names = null;
  if (row.new_widgets) {
    if (vals && vals.length) {
      names = pickLayout(row, vals);
      if (!names) return "problem";
    } else if (vals === null && node.widgets_values !== undefined) {
      return "problem"; // object-shaped widgets_values: not a layout this table knows
    }
  }
  const outMap = row.outputs || null;
  if (outMap && Array.isArray(node.outputs)) {
    for (let i = 0; i < node.outputs.length; i++) {
      const linked = (node.outputs[i]?.links || []).length > 0;
      if (linked && !has(outMap, String(i))) return "problem";
    }
  }

  if (row.new_widgets) {
    const saved = new Map();
    (names || []).forEach((n, i) => saved.set(rename[n] ?? n, vals[i]));
    for (const [w, table] of Object.entries(row.values || {})) {
      if (saved.has(w) && has(table, String(saved.get(w)))) saved.set(w, table[String(saved.get(w))]);
    }
    const raw = new Map((names || []).map((n, i) => [n, vals[i]]));
    for (const [w, d] of Object.entries(row.derive || {})) {
      const k = String(raw.get(d.from) ?? "");
      const v = has(d.table, k) ? d.table[k] : d.table["*"];
      if (v !== undefined) saved.set(w, v);
    }
    for (const [w, v] of Object.entries(row.set || {})) saved.set(w, v);
    node.widgets_values = row.new_widgets.map((n) => (saved.has(n) ? saved.get(n) : (row.defaults || {})[n]));
  }
  if (Array.isArray(node.inputs)) {
    for (const inp of node.inputs) {
      if (inp && has(rename, inp.name)) {
        const nn = rename[inp.name];
        if (inp.widget && inp.widget.name === inp.name) inp.widget.name = nn;
        if (inp.label === inp.name) inp.label = nn;
        inp.name = nn;
      }
    }
  }
  if (outMap) {
    const newOuts = (row.new_outputs || []).map((o) => ({ name: o.name, type: o.type, links: null }));
    const old = Array.isArray(node.outputs) ? node.outputs : [];
    old.forEach((o, i) => {
      const j = outMap[String(i)];
      if (j === undefined || !newOuts[j]) return;
      newOuts[j] = { ...o, name: newOuts[j].name, type: newOuts[j].type, slot_index: j };
      if (newOuts[j].label === o.name) delete newOuts[j].label;
    });
    for (const l of Array.isArray(links) ? links : []) {
      if (l && lget(l, "origin_id") === node.id && has(outMap, String(lget(l, "origin_slot")))) {
        lset(l, "origin_slot", outMap[String(lget(l, "origin_slot"))]);
      }
    }
    node.outputs = newOuts;
  }
  node.type = row.new_node_id;
  if (node.properties && node.properties["Node name for S&R"] === row.old_node_id) {
    node.properties["Node name for S&R"] = row.new_node_id;
  }
  return "migrated";
}

/** Migrates the root graph and every subgraph definition in place. */
export function migrateWorkflow(data, rows, isRegistered = () => false) {
  const out = { migrated: [], problems: [], notes: new Set() };
  if (!data || !Array.isArray(rows) || !rows.length) return out;
  const byOld = new Map(rows.map((r) => [r.old_node_id, r]));
  const graphs = [data, ...((data.definitions?.subgraphs) || [])];
  for (const g of graphs) {
    for (const node of Array.isArray(g?.nodes) ? g.nodes : []) {
      const row = byOld.get(node?.type);
      if (!row || isRegistered(node.type)) continue;
      const label = `#${node.id} ${node.type}`;
      if (migrateNode(node, row, g.links) === "migrated") {
        out.migrated.push(label);
        if (row.note) out.notes.add(row.note);
      } else {
        out.problems.push(label);
      }
    }
  }
  return out;
}
