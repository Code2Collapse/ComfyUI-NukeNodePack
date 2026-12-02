# Credits

Several node families in this pack are ports of other people's open-source
work. They are named here, with the licence each upstream declares, because
someone fixing a bug in a node should be able to find out whose idea it was.

`NOTICE` and `NOTICE.md` carry the formal licence terms and the redistribution
conditions. This file is the human one: who wrote it, and where the original is.

Licences below were read from the clones in `../third_party/` on 2026-09-19,
not assumed. Where a project declares a licence only in its README or
`pyproject.toml` and ships no `LICENSE` file, that is said so.

---

## Node families ported into this pack

### radiance — FXTD Studios
<https://github.com/fxtdstudios/radiance> · **GPL-3.0**, declared in the README
badge and credits (a GPL-3.0 LICENSE file is present in the local checkout as of 2026-12-02)

L9.400: Lens Distortion (`nukemax/nodes/lens/radiance_lens.py`, from nodes/vfx/optics.py) and the
Keyer `refine = guided filter` mode (from nodes/vfx/masking.py RadianceLinearMatting).
L9.400 batch B: Chromatic Aberration, Anamorphic Streaks and the `film (radiance)` Grain model
(`nukemax/nodes/lens/optics_look.py`, from nodes/vfx/optics.py); parity in `tests/test_l9400_batch_b.py`.
L9.400 batch C: CDL Read / CDL Write (from nodes/color/cdl.py and io/formats.py), Bit-Depth Degrade
(from nodes/color/colorspace.py) in `nukemax/nodes/color/grade_io.py`, and the LUT Blend modes of LUT Apply
(`nukemax/nodes/ocio_color/__init__.py`, from color/lut.py); parity in `tests/test_l9400_batch_c.py`.
L7.11: Light Wrap (`nukemax/nodes/comp/wrap_time.py`, from nodes/vfx/multipass/relight_comp.py, the light-wrap
block of RadianceMultipassComposite and _blur_bhwc); parity in `tests/test_l711_slice1.py`.

The source for **`nukemax/nodes/hdr/`** and **`nukemax/utils/hdr_linear.py`** —
the nine `NukeMax/HDR` nodes: Image To Float32, Float32 Color Correct, Expand
Dynamic Range, Tone Map, Histogram, Exposure Blend, Shadow/Highlight Recovery,
Highlight Synthesis and 360 Panorama.

This is a **port, not a clean-room reimplementation**. An earlier header on
those files claimed otherwise; 301 of 847 lines were verbatim, with runs of up
to 13 consecutive identical lines, and the claim was removed. **This pack is
GPL-3.0 because of these files** — see `NOTICE.md`.

Radiance's own references, which its README credits and which this port
inherits: Reinhard et al. on colour transfer, Hable on filmic tone mapping,
Hill on HDR in Call of Duty, the ACES 2.0 RRT, and Troy Sobotka's AgX.

### nuke-nodes-comfyui — Sumit Chatterjee
<https://github.com/sumitchatterjee13/nuke-nodes-comfyui> · **MIT** (README)

Levels, ReadMultiPass, ShufflePass and the Viewer. The Viewer's backend came
from here; its front-end — the channel keys, the exposure scrub, the pixel
probe — is original, because the upstream has none.

### ComfyUI-ACES-IO — BISAM20
<https://github.com/BISAM20/ComfyUI-ACES-IO> · **MIT** (README)

EXR sequence I/O and the OCIO transforms in `nukemax/nodes/io/` and
`nukemax/nodes/ocio/`. The ACES configs it bundles are ASWF-licensed, and the
ACES 1.2 config is BSD via colour-science.

### ComfyUI-OCIO — Slava Sexton (AI VFX NEWS)
<https://github.com/SlavaSexton/ComfyUI-OCIO> · **Apache-2.0** (GitHub LICENSE, checked 2026-11-07; the README badge said MIT when ported)

The OCIO grade and curve work in `nukemax/nodes/ocio_color/`; L9.400: Clip Repair
(`nukemax/nodes/ocio_color/clip_repair.py`, from repair_nodes.py, LICENSE file Apache-2.0 confirmed 2026-12-02).

### ComfyUI_Detonate — ComfyUI_Detonate Contributors
<https://github.com/aTanguay/ComfyUI_Detonate> · **MIT** (LICENSE file)

L9.400 batch A part 2: the MatteControl erode/dilate, blur and black/white-point options
appended to Matte Density Adjust (`nukemax/nodes/edges/__init__.py`).

L9.400 batch A: Cryptomatte, Edge Defringe, Trimap Generate and Color Key in
`nukemax/nodes/keying/detonate_matte.py`; GridWarp and IDisplace in
`nukemax/nodes/lens/detonate_warp.py`. Logic ported; parity with the original is
tested in `tests/test_l9400_batch_a.py`.

L9.400 batch B: the film / digital / organic / halftone grain models of Grain
(`nukemax/nodes/lens/optics_look.py`, from nodes/filter/grain.py); parity in `tests/test_l9400_batch_b.py`.
L9.400 batch C: the HSV controls of HueCorrect (`nukemax/nodes/nuke_grade.py`, from
nodes/color/huesatval.py); parity in `tests/test_l9400_batch_c.py`.
L9.400 batch E: ZMerge (`nukemax/nodes/comp/filters_util.py`, from nodes/compositing/zmerge.py); parity in
`tests/test_l9400_batch_e.py`.

### ComfyUI-NKD-Basic-Tools — Nekodificador
<https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools> · **GPL-3.0** (LICENSE file in the local -git checkout)

L9.400 batch C: Gradient Map and Color Warp in `nukemax/nodes/color/grade_io.py` and the OKLab mesh engine in
`nukemax/nodes/color/_nkd_color_core.py` (from nkd_gradient_map.py, nkd_color_ramp.py, nkd_color_warp.py and
color_core/). Logic ported; the upstream live-preview / mesh-editor UI is not copied. Parity in
`tests/test_l9400_batch_c.py`.
L9.400 batch E: Field Blur and Path Blur in `nukemax/nodes/comp/filters_util.py` (from nkd_field_blur.py,
nkd_path_blur.py, blur_core.py); the pin / stroke editor UI is not copied (JSON widgets). Parity in
`tests/test_l9400_batch_e.py`.

### ComfyUI-ER-VFX-Nodepack — Héctor Gallego Fernández (ER Academy)
<https://github.com/esperandoelrender/ComfyUI-ER-VFX-Nodepack> · **MIT** (LICENSE file, Copyright (c) 2026)

L9.400 batch B: Lens Flare, Lens Dirt and Lens Blur (aperture bokeh) in
`nukemax/nodes/lens/optics_look.py`, from er_lens_fx/__init__.py. Logic ported; the upstream
WebGL panel UI is not copied (plain widgets). Parity in `tests/test_l9400_batch_b.py`.
L9.400 batch E: ColorCorrect temperature / hue / tone wheels (er_video_color_correct) and the Merge N-layer
stack (er_combine) in `nukemax/nodes/comp/_er_ports.py`. The ER Wedge Preview gallery is front-end only: its idea
(labelled wedge contact sheet) is re-implemented as the labels / title inputs of ContactSheet, no code taken.
Parity in `tests/test_l9400_batch_e.py`.

### ComfyUI-ReLight
**MIT** (README badge and LICENSE)

`nukemax/nodes/relight/light_paint.py` — the ReLight 2D light-painting node,
and the regression suite in `tests/test_relight_2d.py`. It complements this
pack's own PBR relight nodes rather than replacing them: those decompose an
image into albedo/normal/depth and shade it from geometry, this one paints
light onto the plate the way a comper does with a Radial and a Grade.

Changed on the way in: the node id is namespaced (`NukeMax_ReLight2D`) so it
cannot silently collide with the original if both are installed; the SciPy
import is guarded so its absence cannot take the whole relight package down;
and the tests now run against the real `comfy_api` instead of the upstream
stub, which is what caught the schema-introspection differences.

---

## Not ported — reference only

- **The Foundry's Nuke** — this pack takes its node vocabulary from a
  compositor's mental model of Nuke. No code, algorithms or assets from Nuke
  are here, and this project is not affiliated with The Foundry. See
  `NOTICE.md` for the trademark position.

---

## Bundled libraries

PyTorch, NumPy, OpenCV, SciPy, Pillow, librosa, SoundFile, imageio, OpenEXR /
Imath, OpenImageIO and PyOpenColorIO. Their copyrights and licences are in
`NOTICE.md`.

---

If your work is here and the attribution is wrong, thin, or you would rather it
were removed, open an issue — it will be fixed.
