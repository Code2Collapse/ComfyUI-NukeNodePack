# NOTICE — ComfyUI-NukeMaxNodes

Copyright (c) 2025-2026 Code2Collapse  
License: GNU General Public License v3.0 (see LICENSE)  
Relicensed from Apache-2.0 on 2026-09-19 — see the HDR note below.

---

## Trademark Disclaimer

**"Nuke"** is a registered trademark of **The Foundry Visionmongers Ltd**.
This project (ComfyUI-NukeMaxNodes) is an independent open-source ComfyUI
node pack. It is **not affiliated with, endorsed by, or associated with
The Foundry Visionmongers Ltd** in any way.

The name reflects conceptual inspiration from professional VFX compositing
workflows; no code, algorithms, or proprietary assets from The Foundry's
Nuke software are included or reproduced in this project.

---

## Ported Node Source

Some node families in this pack are **ports of other open-source ComfyUI node
packs**, not independent implementations. They are listed here so that anyone
reading, forking or redistributing this repository knows exactly what is
derived and from where. Where a file follows its source closely, the file
header says so.

| NukeMax family | Upstream project | Licence the upstream declares |
| --- | --- | --- |
| `NukeMax/HDR` (`nukemax/nodes/hdr/`, `nukemax/utils/hdr_linear.py`) | [radiance](https://github.com/fxtdstudios/radiance) by FXTD Studios; L9.400: `NukeMax_LensDistortion` (`nukemax/nodes/lens/radiance_lens.py`, from nodes/vfx/optics.py) and the Keyer `refine` guided filter (`nukemax/nodes/essentials2/__init__.py`, from nodes/vfx/masking.py); L9.400 batch B: `NukeMax_ChromaticAberration`, `NukeMax_AnamorphicStreaks` and the `film (radiance)` model of `NukeMax_Grain` (`nukemax/nodes/lens/optics_look.py`, from nodes/vfx/optics.py); L9.400 batch C: `NukeMax_CDLRead`, `NukeMax_CDLWrite`, `NukeMax_BitDepthDegrade` (`nukemax/nodes/color/grade_io.py`, from nodes/color/cdl.py, io/formats.py, nodes/color/colorspace.py) and the LUT Blend modes of `NukeMax_LUTApply` (from color/lut.py); L7.11: `NukeMax_LightWrap` (`nukemax/nodes/comp/wrap_time.py`, from nodes/vfx/multipass/relight_comp.py) | **GPL-3.0** (LICENSE file present in the local checkout 2026-12-02; README badge and credits; GitHub detects a GPL-3.0 LICENSE file as of 2026-11-07 - earlier the repository shipped none) |
| `NukeMax/IO` EXR sequence, `NukeMax/OCIO` transforms | [ComfyUI-ACES-IO](https://github.com/BISAM20/ComfyUI-ACES-IO) by BISAM20 | README says **MIT** |
| `NukeMax/OCIO` grade / curves; L9.400 `NukeMax_ClipRepair` (`nukemax/nodes/ocio_color/clip_repair.py`, from repair_nodes.py) | [ComfyUI-OCIO](https://github.com/SlavaSexton/ComfyUI-OCIO) by Slava Sexton (AI VFX NEWS) | **Apache-2.0** (GitHub LICENSE as of 2026-11-07; the README badge said MIT when ported - both are compatible with GPL-3.0) |
| `NukeMax` Nuke-parity operators (Levels, MultiPass, ShufflePass, Viewer) | [nuke-nodes-comfyui](https://github.com/sumitchatterjee13/nuke-nodes-comfyui) by Sumit Chatterjee | **MIT** (LICENSE file: "MIT License, Copyright (c) 2025 Sumit Chatterjee") |
| `NukeMax/Keying` Cryptomatte, Edge Defringe, Trimap Generate, Color Key (`nukemax/nodes/keying/detonate_matte.py`); `NukeMax/Transform` GridWarp, IDisplace (`nukemax/nodes/lens/detonate_warp.py`); MatteControl erode/blur/levels options of `NukeMax_MatteDensityAdjust` (`nukemax/nodes/edges/__init__.py`); L9.400 batch B: the film / digital / organic / halftone models of `NukeMax_Grain` (`nukemax/nodes/lens/optics_look.py`, from nodes/filter/grain.py); L9.400 batch C: the HSV controls of `NukeMax_HueCorrect` (`nukemax/nodes/nuke_grade.py`, from nodes/color/huesatval.py); L9.400 batch E: `NukeMax_ZMerge` (`nukemax/nodes/comp/filters_util.py`, from nodes/compositing/zmerge.py) | [ComfyUI_Detonate](https://github.com/aTanguay/ComfyUI_Detonate) by ComfyUI_Detonate Contributors | **MIT** (LICENSE file: "MIT License, Copyright (c) 2025 ComfyUI_Detonate Contributors"; the full MIT permission notice applies to those files) |
| `NukeMax/Color` Gradient Map, Color Warp (`nukemax/nodes/color/grade_io.py`, `nukemax/nodes/color/_nkd_color_core.py`, L9.400 batch C); `NukeMax/Filter` Field Blur, Path Blur (`nukemax/nodes/comp/filters_util.py`, L9.400 batch E) | [ComfyUI-NKD-Basic-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools) by Nekodificador | **GPL-3.0** (LICENSE file in the local -git checkout, 2026-12-02; the plain copy's pyproject says MIT - either way compatible; ported from the -git copy; upstream UI not copied) |
| `NukeMax/Lens` Lens Flare, Lens Dirt, Lens Blur (`nukemax/nodes/lens/optics_look.py`, L9.400 batch B); L9.400 batch E: temperature / hue / tone-wheel controls of `NukeMax_ColorCorrect` (from er_video_color_correct) and the stack_1..4 layer stack of `NukeMax_Merge` (from er_combine), in `nukemax/nodes/comp/_er_ports.py` | [ComfyUI-ER-VFX-Nodepack](https://github.com/esperandoelrender/ComfyUI-ER-VFX-Nodepack) er_lens_fx by Héctor Gallego Fernández (ER Academy) | **MIT** (LICENSE file: "MIT License, Copyright (c) 2026 Héctor Gallego Fernández (ER Academy)"; the full MIT permission notice applies to those parts; the upstream WebGL panel UI was not copied) |
| `web/c2c_ui/` shared UI kit: widget card, scrub input, help badge, brush helpers (`widget_card_core.js`, `widget_card.js`, `scrub_input.js`, `help_card.js`, `brush_core.js`) | [ComfyUI-AusBoss](https://github.com/ausboss/ComfyUI-AusBoss) by ausboss | **MIT** (`web/c2c_ui/LICENSE-AUSBOSS.txt`, shipped beside the files) |
| `web/c2c_ui/nodes2.js` Nodes 2.0 renderer detection / resize helpers | [ComfyUI-Pixaroma](https://github.com/pixaroma/ComfyUI-Pixaroma) by pixaroma | **MIT** (`web/c2c_ui/LICENSE-PIXAROMA.txt`, shipped beside the file) |
| Saved-workflow id migration (`web/nukemax_legacy_ids.js`, `web/nukemax_legacy_ids_core.js`) | [ComfyUI-MiniMax-H3-Suite](https://github.com/Code2Collapse/ComfyUI-MiniMax-H3-Suite) `web/mmx_legacy_ids*.js`, same author | **GPL-3.0** (same licence as this pack) |

radiance, nuke-nodes-comfyui, ComfyUI_Detonate, ComfyUI-ER-VFX-Nodepack,
ComfyUI-OCIO and ComfyUI-NKD-Basic-Tools ship a `LICENSE` file; ComfyUI-ACES-IO
ships none, so its row gives the licence its README declares. The MIT and
Apache-2.0 texts (with the ComfyUI-OCIO `NOTICE`) are copied in
[`THIRD_PARTY_LICENSES/`](THIRD_PARTY_LICENSES/); the GPL-3.0 upstreams are
covered by this pack's own `LICENSE`.

Front-ends are **not** ported. Every node in this pack carries a NukeMax
front-end written for this pack (`web/widgets/`), because the upstream UIs are
either absent or thinner than what these nodes need.

### The HDR family, and why this pack is GPL-3

`radiance` is GPL-3.0 (README, and a LICENSE file as of 2026-11-07), and
`nukemax/nodes/hdr/` is a port of it, not an independent implementation — an
earlier header on those files claimed "clean-room" and that claim was false.
GPL-3 code cannot be redistributed inside an Apache-2.0 work, so on 2026-09-19
the owner chose to relicense this pack to GPL-3.0 rather than rewrite the port
or drop it. `LICENSE`, `NOTICE` and `pyproject.toml` all say GPL-3.0 now; the
last of those previously said MIT, which was a separate pre-existing error.

Practical consequence for anyone building on this pack: the GPL-3 is viral, so
a derivative work that includes any part of it must also be GPL-3. If you need
a permissive subset, the families listed above as MIT-derived (ACES-IO, OCIO,
nuke-nodes-comfyui) are ports of MIT sources and you are better off going to
those upstreams directly.

---

## Third-Party Libraries

The following open-source libraries are used by this project. Their
copyrights and licenses are reproduced for compliance.

### 1. PyTorch

**Repository**: <https://github.com/pytorch/pytorch>  
**Copyright**: Copyright (c) 2016-2024 Facebook, Inc. and its affiliates  
**License**: BSD-style license  
<https://github.com/pytorch/pytorch/blob/main/LICENSE>

### 2. NumPy

**Repository**: <https://github.com/numpy/numpy>  
**Copyright**: Copyright (c) 2005-2024 NumPy Developers  
**License**: BSD 3-Clause  
<https://github.com/numpy/numpy/blob/main/LICENSE.txt>

### 3. librosa

**Repository**: <https://github.com/librosa/librosa>  
**Copyright**: Copyright (c) 2013-2024 librosa development team  
**License**: ISC License  
<https://github.com/librosa/librosa/blob/main/LICENSE.md>

### 4. SoundFile (PySoundFile)

**Repository**: <https://github.com/bastibe/python-soundfile>  
**Copyright**: Copyright (c) 2013 Bastian Bechtold  
**License**: BSD 3-Clause  
<https://github.com/bastibe/python-soundfile/blob/master/LICENSE>

### 5. imageio

**Repository**: <https://github.com/imageio/imageio>  
**Copyright**: Copyright (c) 2014-2024 imageio contributors  
**License**: BSD 2-Clause  
<https://github.com/imageio/imageio/blob/master/LICENSE>

### 6. OpenCV

**Repository**: <https://github.com/opencv/opencv>  
**License**: Apache License 2.0 (since OpenCV 4.5)  
<https://github.com/opencv/opencv/blob/master/LICENSE>

### 7. SciPy

**Repository**: <https://github.com/scipy/scipy>  
**Copyright**: Copyright (c) 2001-2024 SciPy Developers  
**License**: BSD 3-Clause  
<https://github.com/scipy/scipy/blob/main/LICENSE.txt>

### 8. OpenEXR / Imath (optional dependency)

**Repository**: <https://github.com/AcademySoftwareFoundation/openexr>  
**Copyright**: Copyright (c) Contributors to the OpenEXR Project  
**License**: BSD 3-Clause  
<https://github.com/AcademySoftwareFoundation/openexr/blob/main/LICENSE.md>

---

## FFT Algorithms

The FFT routines in `nukemax/nodes/fft/fft_tensor.py` use PyTorch's built-in
`torch.fft` module which is based on the FFTPACK / cuFFT libraries included
in PyTorch under its own BSD license.

---

## Optical Flow

Optical-flow estimation in `nukemax/nodes/flow/flow_field.py` uses standard
PyTorch and OpenCV algorithms. No code is copied from proprietary sources.

## Vendored: c2c_core (Apache-2.0)

`nukemax/vendor/c2c_core/` is a byte-identical copy of `c2c_core/` from ComfyUI-CustomNodePacks (Code2Collapse,
Apache-2.0; licence text in `nukemax/vendor/c2c_core-LICENSE.txt`). It is the media engine: lazy video and EXR
sequence handles, the probe, the window reader and EXR passes. Apache-2.0 code may be included in this GPL-3.0-only
pack. See `nukemax/vendor/VENDORED.md`.

`nukemax/nodes/io/_media_roots.py` is ported from ComfyUI-CustomNodePacks `nodes/c2c_video/media_roots.py`
(Code2Collapse, Apache-2.0, same author), so the server-path rule is the same for every C2C pack.
