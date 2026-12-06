// curve_viewer.js - roto curve viewer (L7.132, owner-approved D0.46). A panel
// inside the Roto Spline Editor overlay (no new node): the selected point's x,
// y and feather over every frame, key diamonds, the current-frame line.
// Click a key to jump to it, click / drag the timeline to scrub, drag a key in
// time (one undo step in the editor's own history), wheel zooms time (Shift:
// values), middle- or Space-drag pans, double-click fits. Thousands of frames:
// only the visible frame range is drawn and hit-tested.

import { button, statusLine, canvasBackingScale } from "../../c2c_ui/index.js";
import * as M from "./curve_model.js";

const COLOURS = { x: "#ff6b81", y: "#4cc9f0", feather: "#ffd166" };
const LABEL = { x: "x", y: "y", feather: "feather" };
const CANVAS_H = 168;

function themeColours() {
  const cs = getComputedStyle(document.documentElement);
  const g = (v, fb) => cs.getPropertyValue(v).trim() || fb;   // var() never reaches the canvas (black-paint trap)
  return {
    well: g("--cu-sunken", "#0c0d23"),
    grid: g("--cu-edge", "#2a2a57"),
    ink: g("--cu-ink-dim", "#9593c4"),
    accent: g("--cu-accent", "#b494ff"),
    warn: g("--cu-warn", "#ffd166"),
  };
}

// api: getWork() -> editor state, getFrame(), setFrame(t), getSel() -> point
// index or -1, commit(label, fn(frames)) -> editor pushes one undo step, runs fn,
// repaints (and calls our repaint).
export function mountCurveViewer(api) {
  const root = document.createElement("div");
  root.className = "nm-curve-viewer";
  root.style.cssText = "display:flex;flex-direction:column;gap:4px;padding:6px 8px 8px;border-top:1px solid var(--cu-edge,#2a2a57);"
    + "background:var(--cu-panel,#16163a);flex:0 0 auto;";
  const head = document.createElement("div");
  head.style.cssText = "display:flex;align-items:center;gap:6px;flex-wrap:wrap;";
  const title = document.createElement("span");
  title.textContent = "Curves";
  title.style.cssText = "font:600 11px system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase;color:var(--cu-ink-dim,#9593c4);margin-right:4px;";
  head.appendChild(title);

  const shown = { x: true, y: true, feather: true };
  const chips = {};
  for (const ch of M.CHANNELS) {
    const b = button(LABEL[ch], {
      onClick: () => { shown[ch] = !shown[ch]; styleChip(ch); fit(); },
    });
    b.dataset.nmCurveChannel = ch;
    chips[ch] = b;
    head.appendChild(b);
  }
  function styleChip(ch) {
    const b = chips[ch];
    b.style.borderColor = shown[ch] ? COLOURS[ch] : "";
    b.style.color = shown[ch] ? COLOURS[ch] : "";
    b.style.opacity = shown[ch] ? "1" : "0.55";
    b.setAttribute("aria-pressed", shown[ch] ? "true" : "false");
  }
  M.CHANNELS.forEach(styleChip);
  const fitBtn = button("Fit", { onClick: () => fit() });
  head.appendChild(fitBtn);
  // L9.04 live round 2: the status has its own one-line row of fixed height. In the head row (flex-wrap)
  // a longer text ("point 1 · 2 keys · frame 1 / 2" on selecting a point) wrapped to a new row in a
  // narrow editor, the stage above shrank mid-drag and the dragged point jumped away from the cursor.
  const status = statusLine();
  status.el.dataset.nmCurveStatus = "1";
  status.el.style.cssText += ";height:14px;line-height:14px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;";

  const wrap = document.createElement("div");
  wrap.style.cssText = `position:relative;width:100%;height:${CANVAS_H}px;`;
  const cv = document.createElement("canvas");
  cv.style.cssText = "display:block;width:100%;height:100%;cursor:default;touch-action:none;";
  cv.dataset.nmCurveCanvas = "1";
  wrap.appendChild(cv);
  root.append(head, status.el, wrap);

  let view = null;          // M.makeView
  let fittedFor = null;     // "<sel>:<T>" the view was fitted for
  let drag = null;          // { kind: "key"|"scrub"|"pan", ... }
  let hover = null;
  let spaceDown = false;

  const chans = () => M.CHANNELS.filter((c) => shown[c]);
  const size = () => [Math.max(120, wrap.clientWidth || 600), Math.max(60, wrap.clientHeight || CANVAS_H)];

  function fit() {
    const work = api.getWork();
    const [w, h] = size();
    view = M.fitView(w, h, work.frames, api.getSel(), chans());
    fittedFor = `${api.getSel()}:${work.frames.length}`;
    repaint();
  }

  function local(ev) {
    const [w, h] = size();   // drawn at >= 120x60 logical px; the rendered rect can differ
    return M.eventToLocal(cv.getBoundingClientRect(), ev.clientX, ev.clientY, w, h);
  }

  function repaint() {
    if (root.style.display === "none") return;
    const work = api.getWork();
    const frames = work.frames;
    const T = frames.length;
    const sel = api.getSel();
    const [w, h] = size();
    if (!view || fittedFor !== `${sel}:${T}`) {
      view = M.fitView(w, h, frames, sel, chans());
      fittedFor = `${sel}:${T}`;
    }
    view = { ...view, w, h };
    const scale = canvasBackingScale(w, h);
    const bw = Math.max(1, Math.round(w * scale)), bh = Math.max(1, Math.round(h * scale));
    if (cv.width !== bw || cv.height !== bh) { cv.width = bw; cv.height = bh; }
    const ctx = cv.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    const C = themeColours();
    ctx.fillStyle = C.well;
    ctx.fillRect(0, 0, w, h);
    const ok = M.curvesApply(frames);

    // time grid + frame numbers (1-based, as the editor's "frame k / T")
    const t0 = Math.max(-0.5, view.t0), t1 = Math.min(T - 0.5, view.t1);
    const pxPerFrame = (w - M.PAD.l - M.PAD.r) / Math.max(1e-9, view.t1 - view.t0);
    const tStep = M.niceStep(view.t1 - view.t0, Math.max(2, Math.floor(w / 70)), 1);
    ctx.font = "10px system-ui,sans-serif";
    ctx.textBaseline = "alphabetic";
    ctx.lineWidth = 1;
    for (let t = Math.ceil(Math.max(0, view.t0) / tStep) * tStep; t <= Math.min(T - 1, view.t1); t += tStep) {
      const x = Math.round(M.tx(view, t)) + 0.5;
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(x, M.PAD.t); ctx.lineTo(x, h - M.PAD.b); ctx.stroke();
      ctx.fillStyle = C.ink;
      ctx.textAlign = "center";
      ctx.fillText(String(t + 1), x, h - 5);
    }
    // value grid
    const vStep = M.niceStep(view.v1 - view.v0, Math.max(2, Math.floor(h / 40)));
    ctx.textAlign = "right";
    for (let v = Math.ceil(view.v0 / vStep) * vStep; v <= view.v1; v += vStep) {
      const y = Math.round(M.vy(view, v)) + 0.5;
      if (y < M.PAD.t || y > h - M.PAD.b) continue;
      ctx.strokeStyle = C.grid;
      ctx.globalAlpha = 0.6;
      ctx.beginPath(); ctx.moveTo(M.PAD.l, y); ctx.lineTo(w - M.PAD.r, y); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = C.ink;
      ctx.fillText(Math.abs(vStep) < 1 ? v.toFixed(1) : String(Math.round(v)), M.PAD.l - 4, y + 3);
    }

    const cur = api.getFrame();
    if (!ok) {
      msg(ctx, w, h, C, T < 1 ? "No frames" : "Curves need the same point count on every frame");
    } else if (sel < 0) {
      // summary: one tick per frame that holds any key; click a tick (or anywhere) to jump
      const keys = M.anyKeys(frames);
      ctx.fillStyle = C.accent;
      for (const t of keys) {
        if (t < t0 - 1 || t > t1 + 1) continue;
        const x = M.tx(view, t);
        ctx.fillRect(Math.round(x) - 1, h - M.PAD.b - 10, 2, 8);
      }
      msg(ctx, w, h, C, "Select a point to see its curves");
    } else {
      const i0 = Math.max(0, Math.floor(t0)), i1 = Math.min(T - 1, Math.ceil(t1));
      // polyline: at most ~2 vertices per pixel column (min / max) when zoomed out on long clips
      for (const ch of chans()) {
        ctx.strokeStyle = COLOURS[ch];
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        if (pxPerFrame >= 1) {
          for (let t = i0; t <= i1; t++) {
            const x = M.tx(view, t), y = M.vy(view, M.value(frames[t], sel, ch));
            if (t === i0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
        } else {
          let col = -1, lo = 0, hi = 0, first = true;
          const flush = () => {
            if (col < 0) return;
            if (first) { ctx.moveTo(col, M.vy(view, lo)); first = false; } else ctx.lineTo(col, M.vy(view, lo));
            ctx.lineTo(col, M.vy(view, hi));
          };
          for (let t = i0; t <= i1; t++) {
            const c = Math.round(M.tx(view, t));
            const val = M.value(frames[t], sel, ch);
            if (c !== col) { flush(); col = c; lo = val; hi = val; } else { lo = Math.min(lo, val); hi = Math.max(hi, val); }
          }
          flush();
        }
        ctx.stroke();
        // key diamonds (skipped when they would overlap: less than 3 px per frame)
        if (pxPerFrame >= 3 || M.keysOf(frames, sel).length <= (w / 4)) {
          for (let t = i0; t <= i1; t++) {
            if (!M.isKeyed(frames[t], sel)) continue;
            const isDrag = drag?.kind === "key" && drag.from === t;
            const isHover = hover && hover.t === t && hover.ch === ch;
            diamond(ctx, M.tx(view, t), M.vy(view, M.value(frames[t], sel, ch)), isHover || isDrag ? 6 : 4.5,
              t === cur ? C.warn : COLOURS[ch], C.well);
          }
        }
      }
      if (drag?.kind === "key" && drag.to !== drag.from) {   // ghost of the key at its drop frame
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = C.warn;
        const x = M.tx(view, drag.to);
        ctx.beginPath(); ctx.moveTo(x, M.PAD.t); ctx.lineTo(x, h - M.PAD.b); ctx.stroke();
        ctx.setLineDash([]);
        for (const ch of chans()) diamond(ctx, x, M.vy(view, M.value(frames[drag.from], sel, ch)), 5, C.warn, C.well);
      }
    }
    // current frame line
    if (T) {
      const x = Math.round(M.tx(view, cur)) + 0.5;
      ctx.strokeStyle = C.accent;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, M.PAD.t - 4); ctx.lineTo(x, h - M.PAD.b); ctx.stroke();
      ctx.lineWidth = 1;
    }
    // axis edge
    ctx.strokeStyle = C.grid;
    ctx.strokeRect(M.PAD.l + 0.5, M.PAD.t + 0.5, w - M.PAD.l - M.PAD.r - 1, h - M.PAD.t - M.PAD.b - 1);

    const nk = ok && sel >= 0 ? M.keysOf(frames, sel).length : 0;
    status.setText(!ok ? "" : sel < 0 ? `${T} frame${T === 1 ? "" : "s"}`
      : `point ${sel + 1} · ${nk} key${nk === 1 ? "" : "s"} · frame ${cur + 1} / ${T}`
        + (drag?.kind === "key" ? ` · move key ${drag.from + 1} → ${drag.to + 1}` : ""));
  }

  function msg(ctx, w, h, C, text) {
    ctx.fillStyle = C.ink;
    ctx.font = "600 12px system-ui,sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(text, (w + M.PAD.l) / 2, h / 2);
    ctx.font = "10px system-ui,sans-serif";
  }

  function diamond(ctx, x, y, r, fill, edge) {
    ctx.beginPath();
    ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath();
    ctx.fillStyle = fill; ctx.fill();
    ctx.strokeStyle = edge; ctx.lineWidth = 1; ctx.stroke();
  }

  const onDown = (ev) => {
    api.focus?.();
    if (!view) return;
    const [x, y] = local(ev);
    const frames = api.getWork().frames;
    const T = frames.length;
    if (ev.button === 1 || (ev.button === 0 && spaceDown)) {
      drag = { kind: "pan", x: ev.clientX, y: ev.clientY, v: { ...view } };
      cv.setPointerCapture?.(ev.pointerId);
      cv.style.cursor = "grabbing";
      ev.preventDefault();
      return;
    }
    if (ev.button !== 0 || !T) return;
    const hit = M.hitKey(view, frames, api.getSel(), chans(), x, y);
    if (hit) {
      api.setFrame(hit.t);                              // click a key = jump to it
      drag = { kind: "key", from: hit.t, to: hit.t, ch: hit.ch };
    } else {
      api.setFrame(M.clampFrame(M.xt(view, x), T));     // click / drag the timeline = scrub
      drag = { kind: "scrub" };
    }
    cv.setPointerCapture?.(ev.pointerId);
    repaint();
    ev.preventDefault();
  };

  const onMove = (ev) => {
    const [x, y] = local(ev);
    const frames = api.getWork().frames;
    if (!drag) {
      const h = view ? M.hitKey(view, frames, api.getSel(), chans(), x, y) : null;
      const changed = (h?.t ?? -1) !== (hover?.t ?? -1) || (h?.ch ?? "") !== (hover?.ch ?? "");
      hover = h;
      cv.style.cursor = spaceDown ? "grab" : h ? "ew-resize" : "default";
      if (changed) repaint();
      return;
    }
    if (drag.kind === "pan") {
      const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
      const dt = -dx / Math.max(1e-9, view.w - M.PAD.l - M.PAD.r) * (drag.v.t1 - drag.v.t0);
      const dv = dy / Math.max(1e-9, view.h - M.PAD.t - M.PAD.b) * (drag.v.v1 - drag.v.v0);
      view = { ...view, t0: drag.v.t0 + dt, t1: drag.v.t1 + dt, v0: drag.v.v0 + dv, v1: drag.v.v1 + dv };
      repaint();
    } else if (drag.kind === "key") {
      const to = M.clampFrame(M.xt(view, x), frames.length);
      if (to !== drag.to) { drag.to = to; repaint(); }
    } else if (drag.kind === "scrub") {
      const t = M.clampFrame(M.xt(view, x), frames.length);
      if (t !== api.getFrame()) api.setFrame(t);
    }
    ev.preventDefault();
  };

  const onUp = () => {
    if (!drag) return;
    const d = drag;
    drag = null;
    cv.style.cursor = spaceDown ? "grab" : "default";
    if (d.kind === "key" && d.to !== d.from) {
      const sel = api.getSel();
      api.commit(`move key ${d.from + 1} → ${d.to + 1}`, (frames) => M.moveKey(frames, sel, d.from, d.to));
      api.setFrame(d.to);
    }
    repaint();
  };

  const onWheel = (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    if (!view) return;
    const [x, y] = local(ev);
    const f = ev.deltaY < 0 ? 1.2 : 1 / 1.2;
    view = ev.shiftKey ? M.zoomValue(view, f, y) : M.zoomTime(view, f, x, api.getWork().frames.length);
    repaint();
  };
  const onDbl = (ev) => { ev.preventDefault(); fit(); };
  const onCtx = (ev) => ev.preventDefault();
  const onKeyDown = (ev) => { if (ev.code === "Space") spaceDown = true; };
  const onKeyUp = (ev) => { if (ev.code === "Space") { spaceDown = false; if (!drag) cv.style.cursor = "default"; } };

  cv.addEventListener("pointerdown", onDown);
  cv.addEventListener("pointermove", onMove);
  cv.addEventListener("pointerup", onUp);
  cv.addEventListener("pointercancel", onUp);
  cv.addEventListener("lostpointercapture", onUp);
  cv.addEventListener("wheel", onWheel, { passive: false });
  cv.addEventListener("dblclick", onDbl);
  cv.addEventListener("contextmenu", onCtx);

  let ro = null;
  if (typeof ResizeObserver !== "undefined") {
    ro = new ResizeObserver(() => repaint());
    ro.observe(wrap);
  }

  return {
    el: root,
    repaint,
    fit,
    keyDown: onKeyDown,
    keyUp: onKeyUp,
    setVisible(on) { root.style.display = on ? "flex" : "none"; if (on) requestAnimationFrame(() => fit()); },
    visible: () => root.style.display !== "none",
    destroy() {
      cv.removeEventListener("pointerdown", onDown);
      cv.removeEventListener("pointermove", onMove);
      cv.removeEventListener("pointerup", onUp);
      cv.removeEventListener("pointercancel", onUp);
      cv.removeEventListener("lostpointercapture", onUp);
      cv.removeEventListener("wheel", onWheel);
      cv.removeEventListener("dblclick", onDbl);
      cv.removeEventListener("contextmenu", onCtx);
      try { ro?.disconnect(); } catch (_e) { /* ignore */ }
    },
  };
}
