/**
 * cryptomatte_picker.js — Interactive Pixel Picker & Wildcard Studio Window for NukeMax Cryptomatte (L9.81 s3).
 *
 * Wired to Cryptomatte's append-only inputs (`wildcards` BOOLEAN, `pick_points` STRING "x,y; x,y"):
 *   - Click on the node's preview image to drop crosshair pins and append `x,y` to `pick_points`.
 *   - Right-click (or Undo) removes the last pin; Clear removes all pins.
 *   - Edit `matte_list` with glob wildcards (`*`, `?`, `-exclude`) and toggle `wildcards`.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { openEditor, registerWindowEditor, addOpenEditorButton, createWindowViewState } from "./c2c_ui/editor.js";
import { section, toggleRow, button } from "./c2c_ui/components.js";

const EXT_NAME = "NukeMax.CryptomattePicker";
const NODE_TYPE = "Cryptomatte";
const STYLE_ID = "nukemax-crypto-picker-v1";

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.nm-crypto-stage{display:flex;flex-direction:column;width:100%;height:100%;padding:10px;box-sizing:border-box;gap:8px;min-height:0}
.nm-crypto-view{flex:1 1 auto;min-height:0;position:relative;display:flex;align-items:center;justify-content:center;
  border-radius:8px;border:1px solid var(--cu-edge,#2e2c61);background:#05060e;overflow:hidden;cursor:crosshair}
.nm-crypto-img{max-width:100%;max-height:100%;object-fit:contain;display:block;user-select:none;pointer-events:none}
.nm-crypto-pin{position:absolute;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;
  border:2px solid #ff2a4b;background:rgba(255,42,75,0.28);box-shadow:0 0 6px rgba(0,0,0,0.8);pointer-events:none}
.nm-crypto-empty{color:var(--cu-ink-dim,#9c99cc);font:12px/1.45 var(--cu-font-ui,sans-serif);text-align:center;padding:24px}
.nm-crypto-input{width:100%;padding:5px 7px;border-radius:5px;border:1px solid var(--cu-edge,#2e2c61);
  background:var(--cu-ground,#07081a);color:var(--cu-ink,#eceaf8);font:11.5px var(--cu-font-mono,monospace);box-sizing:border-box}
.nm-crypto-list{font:11px/1.4 var(--cu-font-mono,monospace);color:var(--cu-ink-soft,#bab7db);max-height:140px;overflow:auto;
  padding:6px;border-radius:5px;border:1px solid var(--cu-edge,#2e2c61);background:var(--cu-ground,#07081a)}
`;
    document.head.appendChild(s);
}

function parsePoints(text) {
    const out = [];
    for (const part of String(text || "").split(";")) {
        const nums = part.trim().split(",").map((v) => Number(v.trim()));
        if (nums.length >= 2 && Number.isFinite(nums[0]) && Number.isFinite(nums[1])) {
            out.push([Math.round(nums[0]), Math.round(nums[1])]);
        }
    }
    return out;
}

function formatPoints(pts) {
    return pts.map(([x, y]) => `${Math.round(x)},${Math.round(y)}`).join("; ");
}

export function openCryptomattePicker(node) {
    ensureStyles();
    const getW = (name) => (node.widgets || []).find((w) => w?.name === name);
    const setW = (name, val) => {
        const w = getW(name);
        if (!w) return;
        w.value = val;
        w.callback?.(val);
        node.setDirtyCanvas?.(true, true);
    };

    const viewState = createWindowViewState(node, { windowMode: "floating" });
    const saved = viewState.read();
    let points = parsePoints(getW("pick_points")?.value || "");
    let ed = null;

    // Grab preview image from node.imgs if available
    const previewImgObj = Array.isArray(node.imgs) && node.imgs.length ? node.imgs[0] : null;
    const imgSrc = previewImgObj?.src || "";

    const centre = document.createElement("div");
    centre.className = "nm-crypto-stage";
    const view = document.createElement("div");
    view.className = "nm-crypto-view";

    const img = document.createElement("img");
    img.className = "nm-crypto-img";
    if (imgSrc) {
        img.src = imgSrc;
    } else {
        img.hidden = true;
    }

    const empty = document.createElement("div");
    empty.className = "nm-crypto-empty";
    empty.hidden = !!imgSrc;
    empty.textContent = "Run the Cryptomatte node once to show its preview here, then click objects to pick them into pick_points.";

    const pinLayer = document.createElement("div");
    pinLayer.style.cssText = "position:absolute; inset:0; pointer-events:none;";

    view.append(img, pinLayer, empty);
    centre.appendChild(view);

    const ptsBox = document.createElement("div");
    ptsBox.className = "nm-crypto-list";

    const syncUI = () => {
        setW("pick_points", formatPoints(points));
        ptsBox.textContent = points.length
            ? points.map(([x, y], i) => `#${i + 1}: (${x}, ${y})`).join("\n")
            : "(no points picked — click preview)";
        pinLayer.replaceChildren();
        if (!img.hidden && img.naturalWidth > 0 && img.naturalHeight > 0) {
            const vRect = view.getBoundingClientRect();
            const iRect = img.getBoundingClientRect();
            const ox = iRect.left - vRect.left;
            const oy = iRect.top - vRect.top;
            for (const [x, y] of points) {
                const pin = document.createElement("div");
                pin.className = "nm-crypto-pin";
                pin.style.left = `${ox + (x / img.naturalWidth) * iRect.width}px`;
                pin.style.top = `${oy + (y / img.naturalHeight) * iRect.height}px`;
                pinLayer.appendChild(pin);
            }
        }
    };

    img.addEventListener("load", syncUI);
    view.addEventListener("pointerdown", (e) => {
        if (img.hidden || !img.naturalWidth || !img.naturalHeight) return;
        if (e.button === 2) {
            if (points.length) { points.pop(); syncUI(); ed?.setDirty(true); }
            return;
        }
        if (e.button !== 0) return;
        const r = img.getBoundingClientRect();
        if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return;
        const px = Math.round(((e.clientX - r.left) / r.width) * img.naturalWidth);
        const py = Math.round(((e.clientY - r.top) / r.height) * img.naturalHeight);
        points.push([px, py]);
        syncUI();
        ed?.setDirty(true);
    });
    view.addEventListener("contextmenu", (e) => e.preventDefault());

    const right = document.createElement("div");
    right.style.cssText = "display:flex; flex-direction:column; gap:12px;";

    const matteInput = document.createElement("input");
    matteInput.type = "text";
    matteInput.className = "nm-crypto-input";
    matteInput.placeholder = "e.g. hero_*, -hero_glasses";
    matteInput.value = String(getW("matte_list")?.value || "");
    matteInput.addEventListener("change", () => {
        setW("matte_list", matteInput.value);
        ed?.setDirty(true);
    });

    const wcRow = toggleRow("Wildcards (* / ? / -negate)", {
        value: !!getW("wildcards")?.value,
        onChange: (v) => { setW("wildcards", !!v); ed?.setDirty(true); },
    });

    const undoBtn = button("Undo Last Pin", {
        onClick: () => { if (points.length) { points.pop(); syncUI(); ed?.setDirty(true); } },
    });
    const clearBtn = button("Clear All Pins", {
        danger: true,
        onClick: () => { points = []; syncUI(); ed?.setDirty(true); },
    });

    right.append(
        section("Matte List & Wildcards", matteInput, wcRow),
        section("Picked Pixels (pick_points)", ptsBox, undoBtn, clearBtn),
    );

    ed = openEditor({
        title: `${node.title || "Cryptomatte"} — Pixel Picker`,
        node,
        centre,
        right,
        windowMode: saved.windowMode || "floating",
        hints: ["Left-click: Pick object pixel", "Right-click: Undo last pin", "F: Fullscreen", "Esc: Close"],
        onUndo: () => { if (points.length) { points.pop(); syncUI(); ed?.setDirty(true); } },
        onResize: syncUI,
        onSave: () => true,
        onClose: () => {
            try {
                const isFull = ed?.el?.classList?.contains("c2c-ui-editor--fullscreen");
                viewState.write({ windowMode: isFull ? "fullscreen" : "floating" });
            } catch (_e) { /* ignore */ }
        },
    });
    requestAnimationFrame(syncUI);
}

registerWindowEditor(NODE_TYPE, openCryptomattePicker);

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    app.registerExtension({
        name: EXT_NAME,
        nodeCreated(node) {
            if (node?.comfyClass !== NODE_TYPE) return;
            setTimeout(() => {
                if (node.graph || node.widgets) addOpenEditorButton(node, "Open Cryptomatte Picker");
            }, 60);
        },
    });
}
