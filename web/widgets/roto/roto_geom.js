// roto_geom.js - pure geometry for the Roto Spline Editor (L7.09 / L9.04).
// No DOM, no ComfyUI imports: tests/test_roto_geom.py runs it through node.
//
// A frame is { points: [[x,y]], in: [[x,y]], out: [[x,y]], feather: [f] } in
// MODEL (roto canvas) pixels; handles are absolute positions. A view is
// { sx, sy, ox, oy }: screen = model * s + o, screen in CSS pixels of the canvas.

export function makeView(cssW, cssH, modelW, modelH, zoom = 1, panX = 0, panY = 0) {
  return { sx: (cssW / (modelW || 512)) * zoom, sy: (cssH / (modelH || 512)) * zoom, ox: panX, oy: panY };
}

// Uniform-scale fit of the model canvas inside cssW x cssH, centred (letterboxed):
// the editor must never stretch a 512x512 frame to the window's aspect.
export function fitBase(cssW, cssH, modelW, modelH) {
  const mw = modelW || 512, mh = modelH || 512;
  const s = Math.min(cssW / mw, cssH / mh);
  return { s, ox: (cssW - mw * s) / 2, oy: (cssH - mh * s) / 2 };
}

// screen = model * s * zoom + base offset + pan. Zoom at the cursor with
// zoomAt(zoom, panX, panY, f, mx - base.ox, my - base.oy).
export function makeFitView(cssW, cssH, modelW, modelH, zoom = 1, panX = 0, panY = 0) {
  const b = fitBase(cssW, cssH, modelW, modelH);
  return { sx: b.s * zoom, sy: b.s * zoom, ox: b.ox + panX, oy: b.oy + panY };
}

export function toScreen(v, p) {
  return [p[0] * v.sx + v.ox, p[1] * v.sy + v.oy];
}

export function toModel(v, x, y) {
  return [(x - v.ox) / v.sx, (y - v.oy) / v.sy];
}

// Zoom by `factor` keeping the model point under screen (mx, my) fixed.
// Returns { zoom, panX, panY } for the caller's view state.
export function zoomAt(zoom, panX, panY, factor, mx, my, minZoom = 0.1, maxZoom = 64) {
  const z = Math.min(maxZoom, Math.max(minZoom, zoom * factor));
  const f = z / zoom;
  return { zoom: z, panX: mx - (mx - panX) * f, panY: my - (my - panY) * f };
}

const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

// Hit-test in SCREEN pixels. Handles of `selIdx` win over points (they sit on
// top). Returns { kind: "in"|"out"|"point"|null, idx }.
export function hitTest(frame, v, mx, my, hitPx, selIdx = -1) {
  const m = [mx, my];
  const r2 = hitPx * hitPx;
  if (selIdx >= 0 && selIdx < frame.points.length) {
    // A handle wins only when it is strictly nearer than its own point: a
    // collapsed handle (in = out = point, every new point) used to win the tie,
    // so a selected point could not be dragged again or right-click deleted.
    const dp = d2(toScreen(v, frame.points[selIdx]), m);
    let hk = null, hd = r2;
    for (const kind of ["in", "out"]) {
      const h = frame[kind][selIdx];
      if (!h) continue;
      const d = d2(toScreen(v, h), m);
      if (d <= hd && d < dp - 1e-6) { hd = d; hk = kind; }
    }
    if (hk) return { kind: hk, idx: selIdx };
  }
  let best = -1;
  let bestD = r2;
  frame.points.forEach((p, i) => {
    const d = d2(toScreen(v, p), m);
    if (d <= bestD) { bestD = d; best = i; }
  });
  return best >= 0 ? { kind: "point", idx: best } : { kind: null, idx: -1 };
}

function bez(p0, p1, p2, p3, t) {
  const u = 1 - t;
  return [
    u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
    u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1],
  ];
}

export function segmentCount(frame, closed) {
  const n = frame.points.length;
  if (n < 2) return 0;
  return closed && n > 2 ? n : n - 1;
}

function segCtrl(frame, i) {
  const j = (i + 1) % frame.points.length;
  return [frame.points[i], frame.out[i] || frame.points[i], frame.in[j] || frame.points[j], frame.points[j]];
}

// Nearest segment to screen (mx, my) within hitPx: { seg, t } or null.
export function hitSegment(frame, closed, v, mx, my, hitPx, samples = 48) {
  const segs = segmentCount(frame, closed);
  const m = [mx, my];
  let best = null;
  let bestD = hitPx * hitPx;
  for (let i = 0; i < segs; i++) {
    const c = segCtrl(frame, i);
    for (let k = 1; k < samples; k++) {   // skip the end points: those are point hits
      const t = k / samples;
      const d = d2(toScreen(v, bez(c[0], c[1], c[2], c[3], t)), m);
      if (d <= bestD) { bestD = d; best = { seg: i, t }; }
    }
  }
  return best;
}

const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

// de Casteljau split of segment `seg` at t: inserts a point at index seg+1 and
// rewrites the neighbouring handles so the curve's shape is unchanged.
// Mutates `frame`; returns the new point's index.
export function splitSegment(frame, seg, t) {
  const n = frame.points.length;
  const j = (seg + 1) % n;
  const [p0, p1, p2, p3] = segCtrl(frame, seg).map((p) => [p[0], p[1]]);
  const a = lerp(p0, p1, t), b = lerp(p1, p2, t), c = lerp(p2, p3, t);
  const d = lerp(a, b, t), e = lerp(b, c, t);
  const m = lerp(d, e, t);
  frame.out[seg] = a;
  frame.in[j] = c;
  const fe = (frame.feather[seg] ?? 0) + ((frame.feather[j] ?? 0) - (frame.feather[seg] ?? 0)) * t;
  const at = seg + 1;
  frame.points.splice(at, 0, m);
  frame.in.splice(at, 0, d);
  frame.out.splice(at, 0, e);
  frame.feather.splice(at, 0, fe);
  if (Array.isArray(frame.keyed)) frame.keyed.splice(at, 0, true);
  return at;
}

export function deletePoint(frame, idx) {
  if (idx < 0 || idx >= frame.points.length) return false;
  for (const k of ["points", "in", "out", "feather"]) frame[k].splice(idx, 1);
  if (Array.isArray(frame.keyed)) frame.keyed.splice(idx, 1);
  return true;
}

// Move handle `which` ("in"|"out") of point idx to model (x, y).
// constrain (Shift): the handle stays on the point's horizontal or vertical axis.
// breakTangent (Alt): only this handle moves; otherwise the opposite handle
// mirrors the direction, keeping its own length (collapsed: mirrors the vector).
// symmetric (pulling a tangent out of a collapsed point): the opposite handle mirrors
// the full vector, else it kept the length of the first mouse-move step.
export function moveHandle(frame, idx, which, x, y, { breakTangent = false, constrain = false, symmetric = false } = {}) {
  const p = frame.points[idx];
  let vx = x - p[0], vy = y - p[1];
  if (constrain) { if (Math.abs(vx) >= Math.abs(vy)) vy = 0; else vx = 0; }
  frame[which][idx] = [p[0] + vx, p[1] + vy];
  if (breakTangent) return;
  const other = which === "in" ? "out" : "in";
  const o = frame[other][idx] || p;
  const olen = Math.hypot(o[0] - p[0], o[1] - p[1]);
  const vlen = Math.hypot(vx, vy);
  const k = !symmetric && olen > 1e-6 && vlen > 1e-6 ? olen / vlen : 1;
  frame[other][idx] = [p[0] - vx * k, p[1] - vy * k];
}

// Evaluate a segment (used by tests to prove a split keeps the shape).
export function evalSegment(frame, seg, t) {
  const c = segCtrl(frame, seg);
  return bez(c[0], c[1], c[2], c[3], t);
}

// ---- L7.10 per-point keyframes ---------------------------------------------
// frame.keyed (optional) = one bool per point: false = the point is NOT keyed on
// this frame and takes its values from its own keys on other frames (linear in
// frame index, held outside them) - exactly what RotoSplineEditor does in Python.
// Keys only apply while every frame has the same point count.

export function keysApply(frames) {
  if (!frames.length) return false;
  const n = frames[0].points.length;
  return n > 0 && frames.every((f) => f.points.length === n);
}

export function isKeyed(frame, idx) {
  return !Array.isArray(frame.keyed) || frame.keyed[idx] !== false;
}

export function setKeyed(frame, idx, on) {
  const n = frame.points.length;
  if (!Array.isArray(frame.keyed)) frame.keyed = new Array(n).fill(true);
  while (frame.keyed.length < n) frame.keyed.push(true);
  frame.keyed.length = n;
  frame.keyed[idx] = !!on;
  if (frame.keyed.every(Boolean)) delete frame.keyed;   // all keyed = the v1 layout
}

// Recompute every un-keyed (frame, point) from that point's keys. Mutates frames.
export function resolveKeys(frames) {
  if (!keysApply(frames)) return false;
  const T = frames.length, N = frames[0].points.length;
  const mix = (a, b, u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
  let any = false;
  for (let n = 0; n < N; n++) {
    const ks = [];
    for (let t = 0; t < T; t++) if (isKeyed(frames[t], n)) ks.push(t);
    if (!ks.length || ks.length === T) continue;
    any = true;
    for (let t = 0; t < T; t++) {
      if (isKeyed(frames[t], n)) continue;
      const prev = ks.filter((k) => k <= t), next = ks.filter((k) => k >= t);
      const a = prev.length ? prev[prev.length - 1] : next[0];
      const b = next.length ? next[0] : prev[prev.length - 1];
      const u = a === b ? 0 : (t - a) / (b - a);
      const fa = frames[a], fb = frames[b], f = frames[t];
      f.points[n] = mix(fa.points[n], fb.points[n], u);
      f.in[n] = mix(fa.in[n] || fa.points[n], fb.in[n] || fb.points[n], u);
      f.out[n] = mix(fa.out[n] || fa.points[n], fb.out[n] || fb.points[n], u);
      f.feather[n] = (fa.feather[n] ?? 0) + ((fb.feather[n] ?? 0) - (fa.feather[n] ?? 0)) * u;
    }
  }
  return any;
}

// Pointer -> canvas-local CSS px. The canvas can render at another size than the
// logical size it was drawn at (max-width / width:100% shrink, CSS zoom or transform),
// so scale by rendered rect / logical size, not only subtract the offset (L9.04).
export function eventToLocal(rect, clientX, clientY, logicalW, logicalH) {
  const kx = rect.width > 0 && logicalW > 0 ? logicalW / rect.width : 1;
  const ky = rect.height > 0 && logicalH > 0 ? logicalH / rect.height : 1;
  return [(clientX - rect.left) * kx, (clientY - rect.top) * ky];
}

// Logical CSS size the editor canvas is drawn at = the stage box itself (no floor above it: a floor
// larger than the box lets max-width / max-height shrink the canvas on ONE axis and distort the
// artboard). 0 / missing (not laid out yet) -> 640 x 480.
export function stageSize(clientW, clientH) {
  return [Math.max(1, Math.round(clientW || 0) || 640), Math.max(1, Math.round(clientH || 0) || 480)];
}
