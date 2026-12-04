// roto_svg.js - SVG <-> roto editor frames (L7.10). Pure: no DOM, no ComfyUI
// imports (tests/test_l710_roto_upgrade_js.py runs it through node). Same rules
// as nukemax/core/roto_svg.py: path (all commands), polygon, polyline, rect
// (rx/ry), circle, ellipse; transform on elements and ancestor groups; quads
// raised to cubics exactly, arcs split into <= 90 degree cubics.

const NUM = /[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g;
const TOKEN = /[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g;
const ISCMD = /^[MmLlHhVvCcSsQqTtAaZz]$/;
export const EXPORT_ID = "nm_roto_f";
const ID = [1, 0, 0, 1, 0, 0];

const nums = (s) => (String(s || "").match(NUM) || []).map(Number);

function mul(m, n) {
  const [a, b, c, d, e, f] = m, [A, B, C, D, E, F] = n;
  return [a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D, a * E + c * F + e, b * E + d * F + f];
}
const ap = (m, p) => [m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5]];

export function parseTransform(s) {
  let m = ID;
  const re = /([a-zA-Z]+)\s*\(([^)]*)\)/g;
  let g;
  while ((g = re.exec(s || ""))) {
    const v = nums(g[2]);
    const n = g[1].toLowerCase();
    let t = null;
    if (n === "matrix" && v.length === 6) t = v;
    else if (n === "translate" && v.length) t = [1, 0, 0, 1, v[0], v[1] ?? 0];
    else if (n === "scale" && v.length) t = [v[0], 0, 0, v[1] ?? v[0], 0, 0];
    else if (n === "rotate" && v.length) {
      const r = v[0] * Math.PI / 180, c = Math.cos(r), sn = Math.sin(r);
      t = [c, sn, -sn, c, 0, 0];
      if (v.length >= 3) t = mul(mul([1, 0, 0, 1, v[1], v[2]], t), [1, 0, 0, 1, -v[1], -v[2]]);
    } else if (n === "skewx" && v.length) t = [1, 0, Math.tan(v[0] * Math.PI / 180), 1, 0, 0];
    else if (n === "skewy" && v.length) t = [1, Math.tan(v[0] * Math.PI / 180), 0, 1, 0, 0];
    if (t) m = mul(m, t);
  }
  return m;
}

function arcToCubics(p0, rx, ry, phiDeg, large, sweep, p1) {
  const [x1, y1] = p0, [x2, y2] = p1;
  if (x1 === x2 && y1 === y2) return [];
  rx = Math.abs(rx); ry = Math.abs(ry);
  if (!rx || !ry) return [[[x1, y1], [x2, y2], [x2, y2]]];
  const phi = ((phiDeg % 360) + 360) % 360 * Math.PI / 180;
  const cp = Math.cos(phi), sp = Math.sin(phi);
  const dx = (x1 - x2) / 2, dy = (y1 - y2) / 2;
  const x1p = cp * dx + sp * dy, y1p = -sp * dx + cp * dy;
  const lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
  if (lam > 1) { const k = Math.sqrt(lam); rx *= k; ry *= k; }
  const num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p;
  const den = rx * rx * y1p * y1p + ry * ry * x1p * x1p;
  let co = den ? Math.sqrt(Math.max(0, num / den)) : 0;
  if (!!large === !!sweep) co = -co;
  const cxp = co * rx * y1p / ry, cyp = -co * ry * x1p / rx;
  const cx = cp * cxp - sp * cyp + (x1 + x2) / 2, cy = sp * cxp + cp * cyp + (y1 + y2) / 2;
  const ang = (ux, uy, vx, vy) => Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy);
  const t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry);
  let dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry);
  if (!sweep && dt > 0) dt -= 2 * Math.PI;
  else if (sweep && dt < 0) dt += 2 * Math.PI;
  const nseg = Math.max(1, Math.ceil(Math.abs(dt) / (Math.PI / 2) - 1e-9));
  const d = dt / nseg, k = 4 / 3 * Math.tan(d / 4);
  const pt = (t) => { const x = rx * Math.cos(t), y = ry * Math.sin(t); return [cp * x - sp * y + cx, sp * x + cp * y + cy]; };
  const der = (t) => { const x = -rx * Math.sin(t), y = ry * Math.cos(t); return [cp * x - sp * y, sp * x + cp * y]; };
  const out = [];
  for (let i = 0; i < nseg; i++) {
    const a = t1 + i * d, b = t1 + (i + 1) * d;
    const pa = pt(a), pb = pt(b), da = der(a), db = der(b);
    out.push([[pa[0] + k * da[0], pa[1] + k * da[1]], [pb[0] - k * db[0], pb[1] - k * db[1]], pb]);
  }
  out[out.length - 1][2] = [x2, y2];
  return out;
}

// Path data -> [{ start, segs: [[c1, c2, p]], closed }]
export function parsePathD(d) {
  const toks = String(d || "").match(TOKEN) || [];
  const subs = [];
  let cur = [0, 0], start = [0, 0], sub = null, lastC2 = null, lastQ = null, i = 0, cmd = null;
  const take = (k) => {
    const v = [];
    while (v.length < k) {
      if (i >= toks.length || ISCMD.test(toks[i])) throw new Error(`SVG path: command ${cmd} is missing numbers`);
      v.push(+toks[i++]);
    }
    return v;
  };
  const newSub = (p) => { sub = { start: [...p], segs: [], closed: false }; subs.push(sub); };
  while (i < toks.length) {
    if (ISCMD.test(toks[i])) cmd = toks[i++];
    else if (cmd === null) throw new Error("SVG path: data must start with a command (M)");
    const rel = cmd === cmd.toLowerCase();
    const C = cmd.toUpperCase();
    if (C === "Z") { if (sub) sub.closed = true; cur = [...start]; sub = null; lastC2 = lastQ = null; continue; }
    if (C === "M") {
      const [x, y] = take(2);
      cur = rel ? [cur[0] + x, cur[1] + y] : [x, y]; start = [...cur];
      newSub(cur); cmd = rel ? "l" : "L"; lastC2 = lastQ = null; continue;
    }
    if (!sub) newSub(cur);
    if (C === "L" || C === "H" || C === "V") {
      let p;
      if (C === "L") { const [x, y] = take(2); p = rel ? [cur[0] + x, cur[1] + y] : [x, y]; }
      else if (C === "H") { const [x] = take(1); p = [rel ? cur[0] + x : x, cur[1]]; }
      else { const [y] = take(1); p = [cur[0], rel ? cur[1] + y : y]; }
      sub.segs.push([[...cur], [...p], p]); cur = p; lastC2 = lastQ = null;
    } else if (C === "C") {
      let v = take(6);
      if (rel) v = v.map((x, k) => x + cur[k % 2]);
      const c2 = [v[2], v[3]], p = [v[4], v[5]];
      sub.segs.push([[v[0], v[1]], c2, p]); cur = p; lastC2 = c2; lastQ = null;
    } else if (C === "S") {
      let v = take(4);
      if (rel) v = v.map((x, k) => x + cur[k % 2]);
      const c1 = lastC2 ? [2 * cur[0] - lastC2[0], 2 * cur[1] - lastC2[1]] : [...cur];
      const c2 = [v[0], v[1]], p = [v[2], v[3]];
      sub.segs.push([c1, c2, p]); cur = p; lastC2 = c2; lastQ = null;
    } else if (C === "Q" || C === "T") {
      let q, p;
      if (C === "Q") {
        let v = take(4);
        if (rel) v = v.map((x, k) => x + cur[k % 2]);
        q = [v[0], v[1]]; p = [v[2], v[3]];
      } else {
        const v = take(2);
        p = rel ? [v[0] + cur[0], v[1] + cur[1]] : v;
        q = lastQ ? [2 * cur[0] - lastQ[0], 2 * cur[1] - lastQ[1]] : [...cur];
      }
      const c1 = [cur[0] + 2 / 3 * (q[0] - cur[0]), cur[1] + 2 / 3 * (q[1] - cur[1])];
      const c2 = [p[0] + 2 / 3 * (q[0] - p[0]), p[1] + 2 / 3 * (q[1] - p[1])];
      sub.segs.push([c1, c2, [...p]]); cur = [...p]; lastQ = q; lastC2 = null;
    } else if (C === "A") {
      const [rx, ry, rot, la, sw, x, y] = take(7);
      const p = rel ? [cur[0] + x, cur[1] + y] : [x, y];
      for (const s of arcToCubics(cur, rx, ry, rot, la !== 0, sw !== 0, p)) sub.segs.push(s);
      cur = p; lastC2 = lastQ = null;
    }
  }
  return subs.filter((s) => s.segs.length || s.closed);
}

function subToShape(sp, m) {
  const T = (p) => ap(m, p);
  const pts = [T(sp.start)], inn = [T(sp.start)], out = [T(sp.start)];
  for (const [c1, c2, p] of sp.segs) {
    out[out.length - 1] = T(c1);
    pts.push(T(p)); inn.push(T(c2)); out.push(T(p));
  }
  const closed = !!sp.closed;
  const a = pts[0], b = pts[pts.length - 1];
  if (closed && pts.length > 1 && Math.hypot(a[0] - b[0], a[1] - b[1]) <= 1e-6 * Math.max(1, Math.abs(a[0]) + Math.abs(a[1]))) {
    inn[0] = inn[inn.length - 1];
    pts.pop(); inn.pop(); out.pop();
  }
  return { points: pts, in: inn, out, closed };
}

function ellipseShape(cx, cy, rx, ry, m) {
  const k = 4 / 3 * (Math.SQRT2 - 1);
  const P = [[cx + rx, cy], [cx, cy + ry], [cx - rx, cy], [cx, cy - ry]];
  const TN = [[0, ry], [-rx, 0], [0, -ry], [rx, 0]];
  return {
    points: P.map((p) => ap(m, p)),
    out: P.map((p, i) => ap(m, [p[0] + k * TN[i][0], p[1] + k * TN[i][1]])),
    in: P.map((p, i) => ap(m, [p[0] - k * TN[i][0], p[1] - k * TN[i][1]])),
    closed: true,
  };
}

function attrs(s) {
  const o = {};
  const re = /([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let g;
  while ((g = re.exec(s))) o[g[1]] = (g[2] ?? g[3]).replace(/&quot;/g, '"').replace(/&apos;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
  return o;
}
const f1 = (a, k, d = 0) => { const v = nums(a[k]); return v.length ? v[0] : d; };
const SKIP = new Set(["defs", "clippath", "mask", "symbol", "marker", "pattern", "metadata", "title", "desc"]);

// SVG text -> { shapes, canvas: {h, w} | null, origin: [x, y] }
export function readSvg(text) {
  const src = String(text || "").replace(/<!--[\s\S]*?-->/g, "");
  if (/<!ENTITY/.test(src)) throw new Error("SVG with an internal DTD / entities is not read; save it without the DOCTYPE.");
  const tagRe = /<(\/?)([A-Za-z_][\w:.-]*)((?:[^>"']|"[^"]*"|'[^']*')*?)(\/?)>/g;
  const stack = [];   // { tag, m, skip }
  let canvas = null, origin = [0, 0], seenRoot = false;
  const shapes = [];
  let g;
  while ((g = tagRe.exec(src))) {
    const [, close, rawTag, rawAttrs, selfClose] = g;
    const tag = rawTag.split(":").pop().toLowerCase();
    if (close) { stack.pop(); continue; }
    const a = attrs(rawAttrs);
    const parent = stack[stack.length - 1];
    if (!seenRoot) {
      if (tag !== "svg") throw new Error("Not an SVG document (the root element is not <svg>)");
      seenRoot = true;
      const vb = nums(a.viewBox);
      let cw, ch;
      if (vb.length === 4 && vb[2] > 0 && vb[3] > 0) { origin = [vb[0], vb[1]]; cw = vb[2]; ch = vb[3]; }
      else { cw = f1(a, "width"); ch = f1(a, "height"); }
      canvas = cw > 0 && ch > 0 ? { h: Math.round(ch), w: Math.round(cw) } : null;
    }
    const skip = (parent && parent.skip) || SKIP.has(tag);
    const m = mul(parent ? parent.m : ID, parseTransform(a.transform));
    if (!skip) {
      const got = [];
      if (tag === "path") for (const sp of parsePathD(a.d)) got.push(subToShape(sp, m));
      else if (tag === "polygon" || tag === "polyline") {
        const v = nums(a.points);
        const pts = [];
        for (let k = 0; k + 1 < v.length; k += 2) pts.push(ap(m, [v[k], v[k + 1]]));
        if (pts.length) got.push({ points: pts, in: pts.map((p) => [...p]), out: pts.map((p) => [...p]), closed: tag === "polygon" });
      } else if (tag === "rect") {
        const x = f1(a, "x"), y = f1(a, "y"), w = f1(a, "width"), h = f1(a, "height");
        let rx = a.rx != null ? f1(a, "rx") : (a.ry != null ? f1(a, "ry") : 0);
        let ry = a.ry != null ? f1(a, "ry") : rx;
        rx = Math.min(rx, w / 2); ry = Math.min(ry, h / 2);
        if (w > 0 && h > 0) {
          if (rx > 0 && ry > 0) {
            const d = `M${x + rx},${y} H${x + w - rx} A${rx},${ry} 0 0 1 ${x + w},${y + ry} V${y + h - ry} `
              + `A${rx},${ry} 0 0 1 ${x + w - rx},${y + h} H${x + rx} A${rx},${ry} 0 0 1 ${x},${y + h - ry} `
              + `V${y + ry} A${rx},${ry} 0 0 1 ${x + rx},${y} Z`;
            for (const sp of parsePathD(d)) got.push(subToShape(sp, m));
          } else {
            const pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]].map((p) => ap(m, p));
            got.push({ points: pts, in: pts.map((p) => [...p]), out: pts.map((p) => [...p]), closed: true });
          }
        }
      } else if (tag === "circle" || tag === "ellipse") {
        const rx = tag === "circle" ? f1(a, "r") : f1(a, "rx");
        const ry = tag === "circle" ? f1(a, "r") : f1(a, "ry");
        if (rx > 0 && ry > 0) got.push(ellipseShape(f1(a, "cx"), f1(a, "cy"), rx, ry, m));
      }
      for (const s of got) {
        const sh = (p) => [p[0] - origin[0], p[1] - origin[1]];
        s.points = s.points.map(sh); s.in = s.in.map(sh); s.out = s.out.map(sh);
        s.id = a.id || "";
        s.feather = a["data-feather"] ? nums(a["data-feather"]) : null;
        s.frame = /^-?\d+$/.test((a["data-frame"] || "").trim()) ? parseInt(a["data-frame"], 10) : null;
        shapes.push(s);
      }
    }
    if (!selfClose) stack.push({ tag, m, skip });
  }
  if (!seenRoot) throw new Error("Not an SVG document (no <svg> element)");
  return { shapes, canvas, origin };
}

// SVG text -> { frames, closed, canvas, multi } in the editor's frame format.
// Our own multi-frame export (ids nm_roto_f####) comes back as every frame;
// anything else gives its first shape (shapeIndex) as one frame.
export function svgToFrames(text, shapeIndex = 0) {
  const { shapes, canvas } = readSvg(text);
  if (!shapes.length) throw new Error("The SVG holds no path, polygon, polyline, rect, circle or ellipse");
  const ours = shapes.filter((s) => s.id.startsWith(EXPORT_ID) || s.frame !== null);
  const multi = ours.length === shapes.length && shapes.length > 1;
  const chosen = multi
    ? [...shapes].sort((a, b) => (a.frame ?? 0) - (b.frame ?? 0))
    : [shapes[Math.min(Math.max(0, shapeIndex), shapes.length - 1)]];
  let cv = canvas;
  if (!cv) {
    let mx = 8, my = 8;
    for (const s of chosen) for (const p of s.points) { mx = Math.max(mx, Math.ceil(p[0] + 1)); my = Math.max(my, Math.ceil(p[1] + 1)); }
    cv = { h: my, w: mx };
  }
  const frames = chosen.map((s) => ({
    points: s.points, in: s.in, out: s.out,
    feather: s.feather && s.feather.length === s.points.length ? s.feather : s.points.map(() => 0),
  }));
  return { frames, closed: chosen[0].closed, canvas: cv, multi, count: shapes.length };
}

const fmt = (v) => { let s = (+v).toFixed(4).replace(/0+$/, "").replace(/\.$/, ""); return s === "-0" || s === "" ? "0" : s; };

export function frameToPathD(f, closed) {
  const n = f.points.length;
  if (!n) return "";
  const P = (p) => `${fmt(p[0])},${fmt(p[1])}`;
  const parts = [`M${P(f.points[0])}`];
  for (let i = 1; i < n; i++) parts.push(`C${P(f.out[i - 1] || f.points[i - 1])} ${P(f.in[i] || f.points[i])} ${P(f.points[i])}`);
  if (closed && n > 2) parts.push(`C${P(f.out[n - 1] || f.points[n - 1])} ${P(f.in[0] || f.points[0])} ${P(f.points[0])} Z`);
  return parts.join(" ");
}

// editor state -> SVG text (same layout as the Python exporter)
export function stateToSvg(state) {
  const w = state.canvas?.w || 512, h = state.canvas?.h || 512;
  const lines = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-nm-roto="2">`,
  ];
  state.frames.forEach((f, k) => {
    const d = frameToPathD(f, state.closed);
    if (!d) return;
    let style = state.closed ? "fill:#ffffff;stroke:none" : "fill:none;stroke:#ffffff";
    if (k > 0) style += ";display:none";
    const fe = (f.feather || []).map(fmt).join(",");
    lines.push(`  <path id="${EXPORT_ID}${String(k).padStart(4, "0")}" data-frame="${k}" data-feather="${fe}" style="${style}" d="${d}"/>`);
  });
  lines.push("</svg>");
  return lines.join("\n") + "\n";
}
