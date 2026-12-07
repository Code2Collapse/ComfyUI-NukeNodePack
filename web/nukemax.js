// NukeMax — base ComfyUI web extension.
// Phase 0 ships only registration + a "hello" proof widget.
// Per-ecosystem widgets live under web/widgets/<eco>/ and are imported here.

import { app } from "../../scripts/app.js";

// The Code2Collapse house look on the canvas (night title bar and body, only
// where a node has no colour of its own). Same file ships in every pack.
import "./_c2c_brand.js";
import "./nukemax_settings.js";             // L3.02: NukeMax upload limits under C2C settings
import "./nukemax_legacy_ids.js";           // D0.48: merged-away node ids migrate on load

// Per-ecosystem widget modules. Each one self-registers via
// app.registerExtension when imported.
import "./widgets/_nukemax_kit.js";
import "./widgets/roto/roto_editor.js";
import "./widgets/relight/light_placer.js";
import "./widgets/relight/light_placer_2d.js";
import "./widgets/io/read_exr_pro.js";        // L9.80: Read EXR Pro upload / refresh
import "./widgets/io/ocio_picker.js";         // L9.80 slice 5a: OCIO lists from the node's own config
import "./widgets/audio/waveform_preview.js";
import "./widgets/nkscript/copy_paste.js";
import "./widgets/mocha/upload.js";
import "./widgets/io/exr_preview.js";
import "./widgets/hdr/hdr_scope.js";
import "./widgets/viewer/viewer_panel.js";
import "./widgets/viewer/viewer_pro.js";        // L9.80 slice 7a: NukeMax Viewer Pro (view only)

app.registerExtension({
    name: "NukeMax.Base",
    async setup() {
        console.log("[NukeMax] web extension loaded");
    },
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        // Hook point: per-ecosystem widget files attach themselves to specific
        // node types here by checking nodeData.name.
    },
});
