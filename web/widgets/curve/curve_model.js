// curve_model.js - pure model of the roto curve viewer (L7.132). No DOM, no
// ComfyUI imports: tests/test_l7132_curve_viewer.py runs it under node.
//
// Frames are the roto editor's frames ({points, in, out, feather, keyed?});
// frame index = time. A point n is KEYED on frame t unless frame.keyed[n] is
// false (L7.10 schema v2). Channels: x, y (point position) and feather.

export const CHANNELS = ["x", "y", "feather"];

export function curvesApply(frames) {
  if (!Array.isArray(frames) || !frames.length) return false;
  const n = frames[0].points.length;
  return n > 0 && frames.every((f) => f.points.length === n);
}

export function isKeyed(frame, n) {
  return !Array.isArray(frame.keyed) || frame.keyed[n] !== false;
}

export function value(frame, n, ch) {
  if (ch === "x") return frame.points[n][0];
  if (ch === "y") return frame.points[n][1];
  return frame.feather?.[n] ?? 0;
}

export function keysOf(frames, n) {
  const out = [];
  for (let t = 0; t < frames.length; t++) if (isKeyed(frames[t], n)) out.push(t);
  return out;
}

// Frames on which ANY point is keyed (the summary row when no point is selected).
export function anyKeys(frames) {
  const out = [];
  for (let t = 0; t < frames.length; t++) {
    const f = frames[t];
    if (!Array.isArray(f.keyed) || f.keyed.some((k) => k !== false)) out.push(t);
  }
  return out;
}

function setKey(frame, n, on) {
  const N = frame.points.length;
  if (!Array.isArray(frame.keyed)) frame.keyed = new Array(N).fill(true);
  while (frame.keyed.length < N) frame.keyed.push(true);
  frame.keyed[n] = !!on;
  if (frame.keyed.every(Boolean)) delete frame.keyed;
}

function resolvePoint(frames, n) {
  const T = frames.length;
  const ks = keysOf(frames, n);
  if (!ks.length || ks.length === T) return;
  const mix = (a, b, u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
  for (let t = 0; t < T; t++) {
    if (isKeyed(frames[t], n)) continue;
    let a = -1, b = -1;
    for (const k of ks) { if (k <= t) a = k; if (k >= t && b < 0) b = k; }
    if (a < 0) a = b;
    if (b < 0) b = a;
    const u = a === b ? 0 : (t - a) / (b - a);
    const fa = frames[a], fb = frames[b], f = frames[t];
    f.points[n] = mix(fa.points[n], fb.points[n], u);
    f.in[n] = mix(fa.in[n] || fa.points[n], fb.in[n] || fb.points[n], u);
    f.out[n] = mix(fa.out[n] || fa.points[n], fb.out[n] || fb.points[n], u);
    f.feather[n] = (fa.feather[n] ?? 0) + ((fb.feather[n] ?? 0) - (fa.feather[n] ?? 0)) * u;
  }
}

// Move point n's key from frame `from` to frame `to` (Nuke: drag a key in time).
// The key's values (position, handles, feather) go to `to`, which becomes keyed
// (an existing key there is replaced); `from` is un-keyed and re-interpolated.
// Mutates frames; returns true when something moved.
export function moveKey(frames, n, from, to) {
  if (!curvesApply(frames) || from === to) return false;
  if (from < 0 || to < 0 || from >= frames.length || to >= frames.length) return false;
  if (!isKeyed(frames[from], n)) return false;
  const src = frames[from], dst = frames[to];
  const cp = (p) => [p[0], p[1]];
  dst.points[n] = cp(src.points[n]);
  dst.in[n] = cp(src.in[n] || src.points[n]);
  dst.out[n] = cp(src.out[n] || src.points[n]);
  dst.feather[n] = src.feather[n] ?? 0;
  setKey(dst, n, true);
  setKey(src, n, false);
  resolvePoint(frames, n);
  return true;
}

// ---- view: time on x, value on y --------------------------------------------
// view = { t0, t1, v0, v1, w, h, padL, padB }: t in [t0, t1] maps to
// [padL, w], v in [v0, v1] maps to [h - padB, padT].
export const PAD = { l: 44, r: 8, t: 8, b: 18 };

export function makeView(w, h, t0, t1, v0, v1) {
  return { w, h, t0, t1, v0, v1 };
}

export function tx(v, t) {
  return PAD.l + (t - v.t0) / Math.max(1e-9, v.t1 - v.t0) * (v.w - PAD.l - PAD.r);
}

export function xt(v, x) {
  return v.t0 + (x - PAD.l) / Math.max(1e-9, v.w - PAD.l - PAD.r) * (v.t1 - v.t0);
}

export function vy(v, val) {
  return v.h - PAD.b - (val - v.v0) / Math.max(1e-9, v.v1 - v.v0) * (v.h - PAD.t - PAD.b);
}

export function yv(v, y) {
  return v.v0 + (v.h - PAD.b - y) / Math.max(1e-9, v.h - PAD.t - PAD.b) * (v.v1 - v.v0);
}

// Zoom the time axis by `f` keeping time under screen x fixed; min span 4 frames.
export function zoomTime(v, f, x, T) {
  const tc = xt(v, x);
  let span = Math.max(4, Math.min(Math.max(8, T * 4), (v.t1 - v.t0) / f));
  const a = (tc - v.t0) / Math.max(1e-9, v.t1 - v.t0);
  return { ...v, t0: tc - a * span, t1: tc - a * span + span };
}

export function zoomValue(v, f, y) {
  const vc = yv(v, y);
  const span = Math.max(1e-3, (v.v1 - v.v0) / f);
  const a = (vc - v.v0) / Math.max(1e-9, v.v1 - v.v0);
  return { ...v, v0: vc - a * span, v1: vc - a * span + span };
}

// Value range of the shown channels of point n over frames [a, b], padded.
export function fitValues(frames, n, chans, a = 0, b = frames.length - 1) {
  let lo = Infinity, hi = -Infinity;
  if (n >= 0 && curvesApply(frames)) {
    const i0 = Math.max(0, Math.floor(a)), i1 = Math.min(frames.length - 1, Math.ceil(b));
    for (const ch of chans) {
      for (let t = i0; t <= i1; t++) {
        const val = value(frames[t], n, ch);
        if (val < lo) lo = val;
        if (val > hi) hi = val;
      }
    }
  }
  if (!isFinite(lo)) return [0, 1];
  if (hi - lo < 1e-6) { lo -= 1; hi += 1; }
  const p = (hi - lo) * 0.08;
  return [lo - p, hi + p];
}

// Fit view: every frame (+ half a frame margin) and the value range.
export function fitView(w, h, frames, n, chans) {
  const T = Math.max(1, frames.length);
  const [v0, v1] = fitValues(frames, n, chans);
  return makeView(w, h, -0.5, T - 0.5, v0, v1);
}

// Nice tick step for a span covered by ~`target` ticks (1, 2, 5 x 10^k).
export function niceStep(span, target = 8, minStep = 0) {
  const raw = Math.max(1e-9, span / Math.max(1, target));
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return Math.max(minStep, m * p);
  return Math.max(minStep, 10 * p);
}

// Nearest key of point n on a shown channel within hitPx of screen (x, y):
// { t, ch } or null. Linear in keys: fine for thousands of frames.
export function hitKey(v, frames, n, chans, x, y, hitPx = 7) {
  if (n < 0 || !curvesApply(frames)) return null;
  let best = null, bd = hitPx * hitPx;
  const lo = Math.max(0, Math.floor(xt(v, x - hitPx))), hi = Math.min(frames.length - 1, Math.ceil(xt(v, x + hitPx)));
  for (let t = lo; t <= hi; t++) {
    if (!isKeyed(frames[t], n)) continue;
    const sx = tx(v, t);
    for (const ch of chans) {
      const sy = vy(v, value(frames[t], n, ch));
      const d = (sx - x) ** 2 + (sy - y) ** 2;
      if (d <= bd) { bd = d; best = { t, ch }; }
    }
  }
  return best;
}

export function clampFrame(t, T) {
  return Math.min(Math.max(0, Math.round(t)), Math.max(0, T - 1));
}

// Pointer -> canvas-local CSS px. The canvas can render at another size than the
// logical size it was drawn at (max-width / width:100% shrink, CSS zoom or transform),
// so scale by rendered rect / logical size, not only subtract the offset (L9.04).
export function eventToLocal(rect, clientX, clientY, logicalW, logicalH) {
  const kx = rect.width > 0 && logicalW > 0 ? logicalW / rect.width : 1;
  const ky = rect.height > 0 && logicalH > 0 ? logicalH / rect.height : 1;
  return [(clientX - rect.left) * kx, (clientY - rect.top) * ky];
}
