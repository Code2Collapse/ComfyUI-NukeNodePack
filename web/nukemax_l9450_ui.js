/**
 * L9.450 batch 3 (#10, #11, #12) — NukeMax Conditional Visibility & CA Report HUD.
 *
 *   - NukeMax_ThreePointRelight: hides shadow_height_scale, shadow_softness, ao_radius,
 *     ao_directional_bias while shadow_ao_passes is false.
 *   - NukeMax_ReLight2D: shows Fresnel params (fresnel_power, specular_strength,
 *     specular_roughness, light_elevation_deg, normals_green_up) only when rim_mode is Fresnel,
 *     and displays a subtle hint banner when light_direction !== "Behind Subject".
 *   - NukeMax_ChromaticAberration: shows measure_max_shift only when auto_measure is true,
 *     and renders ca_report shifts + per-channel confidence (warning in crimson at confidence 0).
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";

const THREE_PT = "NukeMax_ThreePointRelight";
const RELIGHT = "NukeMax_ReLight2D";
const CA_NODE = "NukeMax_ChromaticAberration";
const DIFF_NODE = "NukeMax_Difference";

const SHADOW_AO_WIDGETS = ["shadow_height_scale", "shadow_softness", "ao_radius", "ao_directional_bias"];
const FRESNEL_WIDGETS = ["fresnel_power", "specular_strength", "specular_roughness", "light_elevation_deg", "normals_green_up"];

function getW(node, name) {
    return (node.widgets || []).find((w) => w && w.name === name) || null;
}

function setHidden(w, hide) {
    if (!w) return;
    if (hide) {
        if (!w.__nmSaved) w.__nmSaved = { type: w.type, computeSize: w.computeSize };
        w.hidden = true;
        w.type = "converted-widget";
        w.computeSize = () => [0, -4];
    } else if (w.__nmSaved) {
        w.hidden = false;
        w.type = w.__nmSaved.type;
        if (w.__nmSaved.computeSize) w.computeSize = w.__nmSaved.computeSize;
        else delete w.computeSize;
        delete w.__nmSaved;
    } else {
        w.hidden = false;
    }
}

function hookWidget(node, name, fn) {
    const w = getW(node, name);
    if (!w || w.__nmL9450Hooked) return;
    w.__nmL9450Hooked = true;
    const orig = w.callback;
    w.callback = function (...args) {
        const r = orig?.apply(this, args);
        fn();
        return r;
    };
}

function syncThreePoint(node) {
    const on = Boolean(getW(node, "shadow_ao_passes")?.value);
    for (const name of SHADOW_AO_WIDGETS) setHidden(getW(node, name), !on);
    node.setDirtyCanvas?.(true, true);
}

function syncRelight(node) {
    const rim = String(getW(node, "rim_mode")?.value || "");
    const isFresnel = /fresnel/i.test(rim);
    for (const name of FRESNEL_WIDGETS) setHidden(getW(node, name), !isFresnel);
    const dir = String(getW(node, "light_direction")?.value || "");
    node.__nmFresnelHint = isFresnel && dir && !/behind/i.test(dir)
        ? `Fresnel rim works best with light_direction = Behind Subject (now: ${dir})`
        : "";
    node.setDirtyCanvas?.(true, true);
}

function setWidgetVis(w, visible) {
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

function syncDifference(node) {
    const metric = String(getW(node, "metric")?.value || "max");
    setWidgetVis(getW(node, "softness"), metric === "l2" || metric === "l1");
    setWidgetVis(getW(node, "gain"), metric === "max");
    node.setDirtyCanvas?.(true, true);
}

function syncCA(node) {
    const autoOn = Boolean(getW(node, "auto_measure")?.value);
    setHidden(getW(node, "measure_max_shift"), !autoOn);
    const mtfOn = Boolean(getW(node, "mtf_match")?.value);
    setHidden(getW(node, "mtf_max_blur"), !mtfOn);
    node.__nmMtfExp = mtfOn;
    node.setDirtyCanvas?.(true, true);
}

function formatCaReport(raw) {
    if (!raw) return null;
    let d = raw;
    if (typeof raw === "string") {
        try { d = JSON.parse(raw); } catch (_) { return { text: raw.slice(0, 90), warn: false }; }
    }
    if (!d || typeof d !== "object") return null;
    const shifts = d.shifts || d.measured_shifts || {};
    const conf = d.confidence || d.per_channel_confidence || {};
    const fmt = (v, n = 4) => (Number.isFinite(Number(v)) ? Number(v).toFixed(n) : "—");
    const rC = conf.R ?? conf.r, gC = conf.G ?? conf.g, bC = conf.B ?? conf.b;
    const vals = [rC, gC, bC].filter((v) => v != null && Number.isFinite(Number(v))).map(Number);
    const zeroConf = vals.some((v) => v <= 0);
    const sStr = `R:${fmt(shifts.R ?? shifts.r)} G:${fmt(shifts.G ?? shifts.g)} B:${fmt(shifts.B ?? shifts.b)}`;
    const cStr = vals.length ? ` · conf ${vals.map((v) => v.toFixed(2)).join("/")}` : "";
    let mtfStr = "";
    let mtfWarn = "";
    if (d.mtf_match && typeof d.mtf_match === "object") {
        const m = d.mtf_match;
        const pC = fmt(m.plate?.mtf50_corner, 2);
        const aC = fmt(m.input_after?.mtf50_corner, 2);
        const sig = fmt(m.corner_blur_sigma_applied, 2);
        mtfStr = ` · MTF50 ${aC}/${pC} σ${sig}px${m.clamped_by_mtf_max_blur ? " (clamp)" : ""}`;
        if (m.warning) mtfWarn = String(m.warning);
    }
    return {
        text: `${d.source ? d.source + " · " : ""}${sStr}${cStr}${zeroConf ? " · LOW CONF (0)" : ""}${mtfStr}`,
        warn: zeroConf,
        mtfWarn,
    };
}

app.registerExtension({
    name: "NukeMax.L9450Batch3UI",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        if (name !== THREE_PT && name !== RELIGHT && name !== CA_NODE && name !== DIFF_NODE) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (name === THREE_PT) {
                hookWidget(this, "shadow_ao_passes", () => syncThreePoint(this));
                syncThreePoint(this);
            } else if (name === RELIGHT) {
                hookWidget(this, "rim_mode", () => syncRelight(this));
                hookWidget(this, "light_direction", () => syncRelight(this));
                syncRelight(this);
            } else if (name === CA_NODE) {
                hookWidget(this, "auto_measure", () => syncCA(this));
                hookWidget(this, "mtf_match", () => syncCA(this));
                syncCA(this);
            } else if (name === DIFF_NODE) {
                hookWidget(this, "metric", () => syncDifference(this));
                syncDifference(this);
                queueMicrotask(() => syncDifference(this));
            }
            return r;
        };

        const origCfg = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origCfg?.apply(this, arguments);
            if (name === THREE_PT) syncThreePoint(this);
            else if (name === RELIGHT) syncRelight(this);
            else if (name === CA_NODE) syncCA(this);
            else if (name === DIFF_NODE) syncDifference(this);
            return r;
        };

        if (name === RELIGHT) {
            const origDraw = nodeType.prototype.onDrawForeground;
            nodeType.prototype.onDrawForeground = function (ctx) {
                const r = origDraw?.apply(this, arguments);
                if (this.__nmFresnelHint && !this.flags?.collapsed) {
                    ctx.save();
                    const w = Math.max(180, (this.size?.[0] || 280) - 16);
                    const y = (this.size?.[1] || 100) - 20;
                    ctx.fillStyle = "rgba(245, 194, 107, 0.14)";
                    ctx.strokeStyle = "rgba(245, 194, 107, 0.65)";
                    ctx.lineWidth = 1;
                    ctx.fillRect(8, y, w, 16);
                    ctx.strokeRect(8, y, w, 16);
                    ctx.fillStyle = "rgb(255, 220, 160)";
                    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
                    ctx.textBaseline = "middle";
                    ctx.fillText(this.__nmFresnelHint.slice(0, 62), 13, y + 8);
                    ctx.restore();
                }
                return r;
            };
        }

        if (name === CA_NODE) {
            const origExec = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (output) {
                const r = origExec?.apply(this, arguments);
                const raw = output?.ca_report?.[0] ?? output?.text?.[0];
                const parsed = formatCaReport(raw);
                if (parsed) {
                    this.__nmCaBadge = parsed;
                    this.setDirtyCanvas?.(true, true);
                }
                return r;
            };
            const origDraw = nodeType.prototype.onDrawForeground;
            nodeType.prototype.onDrawForeground = function (ctx) {
                const r = origDraw?.apply(this, arguments);
                if (!this.flags?.collapsed && this.__nmMtfExp) {
                    ctx.save();
                    const nw = this.size?.[0] || 280;
                    const bw = 64, bh = 15, bx = Math.max(8, nw - bw - 8), by = -22;
                    ctx.fillStyle = "rgba(155, 92, 255, 0.24)";
                    ctx.strokeStyle = "rgb(168, 85, 247)";
                    ctx.lineWidth = 1;
                    ctx.fillRect(bx, by, bw, bh);
                    ctx.strokeRect(bx, by, bw, bh);
                    ctx.fillStyle = "rgb(239, 226, 255)";
                    ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
                    ctx.textBaseline = "middle";
                    ctx.fillText("EXP · MTF", bx + 7, by + bh / 2 + 0.5);
                    ctx.restore();
                }
                const b = this.__nmCaBadge;
                if (b && !this.flags?.collapsed) {
                    ctx.save();
                    const w = Math.max(180, (this.size?.[0] || 280) - 16);
                    const y = (this.size?.[1] || 100) - 20;
                    ctx.fillStyle = b.warn ? "rgba(255, 42, 85, 0.18)" : "rgba(155, 92, 255, 0.14)";
                    ctx.strokeStyle = b.warn ? "rgb(255, 42, 85)" : "rgb(155, 92, 255)";
                    ctx.lineWidth = 1;
                    ctx.fillRect(8, y, w, 16);
                    ctx.strokeRect(8, y, w, 16);
                    ctx.fillStyle = b.warn ? "rgb(255, 154, 176)" : "rgb(229, 212, 255)";
                    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
                    ctx.textBaseline = "middle";
                    ctx.fillText(b.text.slice(0, 78), 13, y + 8);
                    if (b.mtfWarn) {
                        const wy = y + 18;
                        ctx.fillStyle = "rgba(245, 194, 107, 0.16)";
                        ctx.strokeStyle = "rgba(245, 194, 107, 0.72)";
                        ctx.fillRect(8, wy, w, 15);
                        ctx.strokeRect(8, wy, w, 15);
                        ctx.fillStyle = "rgb(255, 220, 160)";
                        ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
                        ctx.fillText(b.mtfWarn.slice(0, 82), 13, wy + 7.5);
                    }
                    ctx.restore();
                }
                return r;
            };
        }
    },
});
