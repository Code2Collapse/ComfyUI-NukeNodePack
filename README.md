# ComfyUI-NukeMaxNodes

> **Recent changes (2026-12-22).** **Chromatic Aberration** can now also match the corner softness of a `reference_plate` (`mtf_match`, `mtf_max_blur`; opt-in, EXPERIMENTAL): it measures the plate's edge blur from the centre to the corners and adds a matching radial blur, and the measured and applied values go into `ca_report`. With `mtf_match` off, the output is byte-identical to the previous release. `ca_report.mtf_match` now also says whether the match `converged` (achieved corner blur within 15 % of the target) and gives a plain-English `warning` when it did not or when refinement stopped early (e.g. a plate whose corner softness is not Gaussian); pixels are unchanged. Also: Three opt-in EXPERIMENTAL extensions to existing nodes (no new nodes; defaults and existing outputs unchanged, tested byte-identical against the previous release): **3-Point Relight** can output `shadow_mask` and `ao_pass` masks (a screen-space height-field cast shadow and horizon AO from the material depth, keyed by the strongest light), and the image is unchanged; **ReLight 2D** gains a Fresnel rim mode for 'Behind Subject' (uses an optional normal map, or normals derived from the matte, plus an optional specular lobe) and a `rim_pass` output; **Chromatic Aberration** can auto-measure the R/B radial shift from a `reference_plate` and reports the shifts as JSON (`ca_report`). Tested on synthetic data only, not yet on production footage.
>
> **Recent changes (2026-11-30).** New Plate Tools: **Border-Ring Color Match** (measures a generator's colour shift only on untouched background around the subject; gain/offset, 3x3 affine or Oklab chroma), **Plate Grain Match, Masked**, **Two-Shot Pass Comp** (back-to-front two-character composite with holdout) and **Flow-Warp Ornament Comp** (carries the plate's real beads onto a body that changed shape). Linear float, HDR-safe; tested on synthetic data, not yet on production footage.
>
> **Recent changes (2026-11-29).** Every node now has input + output tooltips. Read Multi-Pass fails loudly on a missing/unreadable file (was a silent black frame). NkScript canvas menu moved to the supported hook (no deprecation warning). ProRes 4444 alpha round-trip verified.

> ### 📖 Full node & parameter reference
> **[NODE_REFERENCE.md](NODE_REFERENCE.md)** documents **every node in this pack**:
> each input's type, default, valid range and what it actually does, plus every
> output, the file that defines it and where it came from (its `PORTED FROM` header, or the
> CREDITS.md / NOTICE.md section that names its folder). It is generated from the live
> registration by the workspace tool `tools/c2c_node_reference.py`, so the descriptions there
> are the *same strings* you see as tooltips in ComfyUI. 211 nodes as of 2026-11-12. Start there
> when you want to know what a knob does; read on here for how the pieces fit together.


> **Trademark Notice**: "Nuke" is a registered trademark of **The Foundry Visionmongers Ltd**.
> This project is an independent open-source ComfyUI node pack and is **not affiliated with,
> endorsed by, or associated with The Foundry or its Nuke software** in any way.
> No Foundry code or proprietary assets are used. See [NOTICE.md](NOTICE.md).

Hybrid VFX × AI bridge nodes for ComfyUI. 211 nodes (measured from registration, 2026-11-12); the family sections below describe the original core families — every traditional VFX operation also exposes an AI-consumable side output (SAM prompts, latent guidance, conditioning curves, EXR metadata) so you can bridge a Nuke/Blender-style compositing flow into a Flux / Qwen-Image / Wan / Z-Image graph without round-tripping to disk.

Foundation: strict custom datatypes (`ROTO_SHAPE`, `FFT_DATA`, `MATERIAL_PBR`, `LIGHT_PROBE`, `AUDIO_TENSOR`, `FLOW_VECTOR`, `EDGE_MAP`, `MEC_RENDER_PASSES`, …), vectorized PyTorch math (BCHW with batch dim = time), per-batch temporal execution, and an optional JS web-extension layer (`web/`) for interactive editors.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone <this-repo> ComfyUI-NukeMaxNodes
pip install -r ComfyUI-NukeMaxNodes/requirements.txt
```

Embedded-Python (ComfyUI portable):

```bash
..\..\python_embeded\python.exe -m pip install -r ComfyUI-NukeMaxNodes\requirements.txt
```

`requirements.txt`: `torch>=2.0`, `numpy>=1.24`, `librosa>=0.10`, `soundfile>=0.12`, `imageio>=2.31` (and optionally `OpenEXR` for native EXR I/O — `imageio` is the cross-platform fallback).

`WEB_DIRECTORY` is set to `./web`, so JS extensions for the interactive bezier editor and curve viewer load automatically. Restart ComfyUI; nodes appear under `NukeMax/<category>`.

## Nodes

NukeMaxNodes registers **238 nodes**. Every node's parameters, defaults and tooltips are in [NODE_REFERENCE.md](NODE_REFERENCE.md), generated from the code, so it cannot drift. This list is generated from the same registration (`tools/c2c_readme_nodes.py` in the C2C workspace).

### 🐺 C2C/🎬 NukeMax/Audio

| Node | id | What it does |
|---|---|---|
| Audio Drive Mask | [`NukeMax_AudioDriveMask`](NODE_REFERENCE.md#nukemax_audiodrivemask) | Modulate a per-frame mask by an audio-driven float curve via intensity scaling, dilation, or feathering. |
| Audio Drive Schedule | [`NukeMax_AudioDriveSchedule`](NODE_REFERENCE.md#nukemax_audiodriveschedule) | Map an audio float curve to a per-frame value schedule (e.g. |
| Audio Load & Analyze | [`NukeMax_AudioLoadAnalyze`](NODE_REFERENCE.md#nukemax_audioloadanalyze) | Load an audio file and compute STFT magnitude, onset envelope, BPM, spectral centroid and RMS as AUDIO_FEATURES. |
| Audio Spectrogram | [`NukeMax_AudioSpectrogram`](NODE_REFERENCE.md#nukemax_audiospectrogram) | Render an STFT magnitude spectrogram from AUDIO_FEATURES as an RGB image, optionally on a log magnitude scale. |
| Audio → Float Curve | [`NukeMax_AudioToFloatCurve`](NODE_REFERENCE.md#nukemax_audiotofloatcurve) | Convert an audio feature band (bass/mid/treble/onsets/centroid/full) into a per-frame float curve and 1D viz mask. |

### 🐺 C2C/🎬 NukeMax/Channel

| Node | id | What it does |
|---|---|---|
| Copy (NukeMax) | [`NukeMax_Copy`](NODE_REFERENCE.md#nukemax_copy) | Nuke Copy: build an output from B's format by routing each of R/G/B/A from either input. |
| Shuffle (NukeMax) | [`NukeMax_ShuffleImage`](NODE_REFERENCE.md#nukemax_shuffleimage) | Remap RGBA channels Nuke-style. |
| Shuffle Latent (NukeMax) | [`NukeMax_ShuffleLatent`](NODE_REFERENCE.md#nukemax_shufflelatent) | Remap latent channels by index. |

### 🐺 C2C/🎬 NukeMax/Color

| Node | id | What it does |
|---|---|---|
| Add (NukeMax) | [`NukeMax_Add`](NODE_REFERENCE.md#nukemax_add) | Add a constant to RGB (per-channel optional). |
| Bit-Depth Degrade (NukeMax) | [`NukeMax_BitDepthDegrade`](NODE_REFERENCE.md#nukemax_bitdepthdegrade) | QC: quantise to a lower bit depth (optional TPDF or Floyd-Steinberg dither) to preview banding in 8/10-bit deliveries; outputs the error, a threshold mask and PSNR metrics. |
| Border-Ring Color Match (NukeMax) | [`NukeMax_BorderRingColorMatch`](NODE_REFERENCE.md#nukemax_borderringcolormatch) | Match a generated frame to its plate by measuring the colour shift ONLY on a ring of untouched background just outside the subject (the body never biases the fit), then correcting the whole frame. |
| Camera Gamut Convert | [`NukeMax_CameraGamutConvert`](NODE_REFERENCE.md#nukemax_cameragamutconvert) | Convert scene-linear RGB between gamuts (ARRI Wide Gamut 3/4, Sony S-Gamut3(.Cine), Panasonic V-Gamut, Canon Cinema Gamut, RED Wide Gamut RGB, DaVinci Wide Gamut, Blackmagic Gen5, ACES AP0/AP1, Rec.709, Rec.2020, P3, AdobeRGB). |
| Camera Log Convert | [`NukeMax_CameraLogConvert`](NODE_REFERENCE.md#nukemax_cameralogconvert) | Decode or encode a camera log transfer curve: Cineon, ACEScct, ACEScc, ARRI LogC3/LogC4, Sony S-Log3, Panasonic V-Log, Canon Log 3, RED Log3G10, Blackmagic DaVinci Intermediate. |
| CDL Read (NukeMax) | [`NukeMax_CDLRead`](NODE_REFERENCE.md#nukemax_cdlread) | Read an ASC CDL (.cdl / .cc / .ccc) file: slope, offset, power and saturation as numbers and as a JSON string. |
| CDL Write (NukeMax) | [`NukeMax_CDLWrite`](NODE_REFERENCE.md#nukemax_cdlwrite) | Write slope / offset / power / saturation as an ASC CDL file (.cdl, .cc or .ccc by extension) under ComfyUI's output folder - readable by Nuke, Resolve and OCIO. |
| ChannelMixer (NukeMax) | [`NukeMax_ChannelMixer`](NODE_REFERENCE.md#nukemax_channelmixer) | RGB channel mixer — each output channel is a weighted sum of input R/G/B (e.g. |
| Clamp (NukeMax) | [`NukeMax_Clamp`](NODE_REFERENCE.md#nukemax_clamp) | Clamp pixel values into a [minimum, maximum] range. |
| Clip Repair (NukeMax) | [`NukeMax_ClipRepair`](NODE_REFERENCE.md#nukemax_cliprepair) | Composite an HDR reconstruction (SDR-to-HDR pass) into a plate's clipped highlights and/or crushed shadows only; everything else stays the plate, so tone, texture and frame-to-frame stability are kept. |
| ClipTest (NukeMax) | [`NukeMax_ClipTest`](NODE_REFERENCE.md#nukemax_cliptest) | Diagnostic: tint pixels below 'low' blue and above 'high' red (zebra over/under check). |
| Color Matrix (Nuke) | [`NukeMax_ColorMatrix`](NODE_REFERENCE.md#nukemax_colormatrix) | Apply a custom 3x3 (RGB) or 4x4 (RGBA) colour matrix with an optional offset. |
| Color Space Convert (C2C) | [`ColorSpaceConvertMEC`](NODE_REFERENCE.md#colorspaceconvertmec) | Convert IMAGE between sRGB, linear, Rec.709, ACEScg and the ARRI LogC3 curve. |
| Color Warp (NukeMax) | [`NukeMax_ColorWarp`](NODE_REFERENCE.md#nukemax_colorwarp) | OKLab polar-mesh colour warp baked to a 3D LUT: rotate hue, push saturation and lightness, gamut-safe (chroma is compressed toward grey, never per-channel clipped). |
| ColorCorrect (NukeMax) | [`NukeMax_ColorCorrect`](NODE_REFERENCE.md#nukemax_colorcorrect) | Nuke-style ColorCorrect: gain (multiply), offset (add), gamma, contrast (around mid-grey) and saturation, applied in that order. |
| ColorLookup (NukeMax) | [`NukeMax_ColorLookup`](NODE_REFERENCE.md#nukemax_colorlookup) | Nuke ColorLookup: a master lookup curve followed by per-channel R/G/B/A curves. |
| Exposure (NukeMax) | [`NukeMax_Exposure`](NODE_REFERENCE.md#nukemax_exposure) | Adjust exposure in stops (out = in * 2^stops). |
| Exposure Grade (C2C) | [`ExposureGradeMEC`](NODE_REFERENCE.md#exposuregrademec) | Exposure (stops), WB (temp/tint), and contrast around a pivot. |
| Gamma (NukeMax) | [`NukeMax_Gamma`](NODE_REFERENCE.md#nukemax_gamma) | Apply gamma correction (out = in ^ (1/gamma)); >1 brightens mids. |
| Grade (NukeMax) | [`NukeMax_Grade`](NODE_REFERENCE.md#nukemax_grade) | Nuke Grade: blackpoint/whitepoint remap to lift/gain, multiply, offset and gamma, exactly as Nuke computes it: A = multiply*(gain-lift)/(whitepoint-blackpoint), B = offset+lift-A*blackpoint, out = (A*in+B)^(1/gamma) (gamma leaves values <= 0 alone). |
| Gradient Map (NukeMax) | [`NukeMax_GradientMap`](NODE_REFERENCE.md#nukemax_gradientmap) | Recolour by brightness through a colour ramp (duotone / tritone looks): darks take one end of the ramp, lights the other. |
| HistEQ (NukeMax) | [`NukeMax_HistEQ`](NODE_REFERENCE.md#nukemax_histeq) | Histogram equalisation / CLAHE on luma — boost local contrast (cv2 if available). |
| HueCorrect (NukeMax) | [`NukeMax_HueCorrect`](NODE_REFERENCE.md#nukemax_huecorrect) | Nuke HueCorrect: six hue buckets (red/yellow/green/cyan/blue/magenta) each drive a gain on either saturation or luminance. |
| HueShift (NukeMax) | [`NukeMax_HueShift`](NODE_REFERENCE.md#nukemax_hueshift) | Rotate hue (degrees) and scale saturation/value (HSV). |
| Invert (NukeMax) | [`NukeMax_Invert`](NODE_REFERENCE.md#nukemax_invert) | Invert RGB (1 - value). |
| Levels (NukeMax) | [`NukeMax_Levels`](NODE_REFERENCE.md#nukemax_levels) | Remap input black/white through gamma to output black/white with mix, Nuke ColorLookup-style. |
| Log2Lin (NukeMax) | [`NukeMax_Log2Lin`](NODE_REFERENCE.md#nukemax_log2lin) | Nuke Log2Lin: Kodak Cineon log <-> linear with black / white code values and film gamma (0.002 density per code value). |
| LUT Apply (.cube) | [`NukeMax_LUTApply`](NODE_REFERENCE.md#nukemax_lutapply) | Apply an Iridas/Adobe .cube LUT (1D or 3D) with tetrahedral or trilinear interpolation. |
| Multiply (NukeMax) | [`NukeMax_Multiply`](NODE_REFERENCE.md#nukemax_multiply) | Multiply RGB by a constant (per-channel optional). |
| NukeMax OCIO Config Manager | [`NukeMax_OCIOConfigManager`](NODE_REFERENCE.md#nukemax_ocioconfigmanager) | The active OCIO config for the graph: built-in ACES, $OCIO, models/ocio_configs or a file. |
| OCIO Apply Grade (Nuke) | [`NukeMax_OCIOApplyGrade`](NODE_REFERENCE.md#nukemax_ocioapplygrade) | Apply a grade_info JSON string from OCIO Grade or Grade Match to a new image, with optional strength lerp toward identity. |
| OCIO CDLTransform (Nuke) | [`NukeMax_OCIOCDLTransform`](NODE_REFERENCE.md#nukemax_ociocdltransform) | ASC CDL grade through OpenColorIO: per-channel slope / offset / power plus saturation, forward or inverse. |
| OCIO Color Transform | [`NukeMax_OCIOColorTransform`](NODE_REFERENCE.md#nukemax_ociocolortransform) | Industry-standard OpenColorIO v2 color transform. |
| OCIO Config Info | [`NukeMax_OCIOConfigInfo`](NODE_REFERENCE.md#nukemax_ocioconfiginfo) | Introspect an OCIO config: colourspaces, roles, displays, views, looks and named transforms. |
| OCIO Display (Nuke) | [`NukeMax_OCIODisplay`](NODE_REFERENCE.md#nukemax_ociodisplay) | Apply the config's display/view pipeline (e.g. |
| OCIO FileTransform (Nuke) | [`NukeMax_OCIOFileTransform`](NODE_REFERENCE.md#nukemax_ociofiletransform) | Apply a LUT or grade file through OpenColorIO: .cube, .3dl, .spi1d, .spi3d, .csp, .ccc, .cdl, .clf, .ctf and more. |
| OCIO Grade (Nuke) | [`NukeMax_OCIOGrade`](NODE_REFERENCE.md#nukemax_ociograde) | Lift/gamma/gain/offset grade with contrast-about-pivot and luminance-preserving saturation; emits grade_info JSON for stamping the same correction elsewhere. |
| OCIO Grade Match (Nuke) | [`NukeMax_OCIOGradeMatch`](NODE_REFERENCE.md#nukemax_ociogradematch) | Shot-to-shot color match via Reinhard-style CIE Lab mean/std transfer, expressed as grade_info gain/offset for stamping across a sequence. |
| OCIO Log Convert (Nuke) | [`NukeMax_OCIOLogConvert`](NODE_REFERENCE.md#nukemax_ociologconvert) | Convert between the config's scene_linear and compositing_log roles (ACES: ACEScg ↔ ACEScct) — mirrors Nuke's OCIOLogConvert. |
| OCIO LookTransform (Nuke) | [`NukeMax_OCIOLookTransform`](NODE_REFERENCE.md#nukemax_ociolooktransform) | Apply a creative look defined by the OCIO config (e.g. |
| Posterize (NukeMax) | [`NukeMax_Posterize`](NODE_REFERENCE.md#nukemax_posterize) | Quantise each channel to N levels (banding / cel-shade). |
| Saturation (NukeMax) | [`NukeMax_Saturation`](NODE_REFERENCE.md#nukemax_saturation) | Adjust saturation around Rec.709 luminance (0 = greyscale, 1 = unchanged, >1 = more saturated). |
| SoftClip (NukeMax) | [`NukeMax_SoftClip`](NODE_REFERENCE.md#nukemax_softclip) | Nuke SoftClip: roll highlights off asymptotically toward a ceiling instead of clipping them flat. |

### 🐺 C2C/🎬 NukeMax/Deep

| Node | id | What it does |
|---|---|---|
| Deep Flatten (NukeMax) | [`NukeMax_DeepFlatten`](NODE_REFERENCE.md#nukemax_deepflatten) | Flatten a DEEP_IMAGE to a regular IMAGE + front-depth MASK using front-to-back over compositing. |
| Deep From Image (NukeMax) | [`NukeMax_DeepFromImage`](NODE_REFERENCE.md#nukemax_deepfromimage) | Build a single-sample DEEP_IMAGE from an IMAGE and a depth MASK (or alpha). |
| Deep Holdout (NukeMax) | [`NukeMax_DeepHoldout`](NODE_REFERENCE.md#nukemax_deepholdout) | Use the front-most opaque sample of `holdout` to mask all `subject` samples behind it (true deep holdout). |
| Deep Merge (NukeMax) | [`NukeMax_DeepMerge`](NODE_REFERENCE.md#nukemax_deepmerge) | Merge two DEEP_IMAGE streams sample-wise. |
| Deep Recolor (NukeMax) | [`NukeMax_DeepRecolor`](NODE_REFERENCE.md#nukemax_deeprecolor) | Tint samples deeper than (or shallower than) a Z threshold. |

### 🐺 C2C/🎬 NukeMax/Edges

| Node | id | What it does |
|---|---|---|
| Hair-Aware Choke | [`NukeMax_HairAwareChoke`](NODE_REFERENCE.md#nukemax_hairawarechoke) | Choke a matte adaptively, applying less choke in high-frequency 'hair' regions and more in smooth regions. |
| Matte Density Adjust | [`NukeMax_MatteDensityAdjust`](NODE_REFERENCE.md#nukemax_mattedensityadjust) | Adjust gamma and contrast only on the semi-transparent edge band of a matte; opaque and clear regions are preserved exactly. |
| Normal-Aware Edge Blur | [`NukeMax_NormalAwareEdgeBlur`](NODE_REFERENCE.md#nukemax_normalawareedgeblur) | Cross-bilateral mask blur gated by a normal map; smooths within surfaces while preserving normal discontinuities. |
| Sub-Pixel Edge Detect | [`NukeMax_SubPixelEdgeDetect`](NODE_REFERENCE.md#nukemax_subpixeledgedetect) | Sobel edge detector with sub-pixel localization; emits an edge magnitude mask and the top-K edge points as tracking data. |

### 🐺 C2C/🎬 NukeMax/FFT

| Node | id | What it does |
|---|---|---|
| FFT Analyze | [`NukeMax_FFTAnalyze`](NODE_REFERENCE.md#nukemax_fftanalyze) | Compute the centered 2D FFT of an image batch and return its magnitude/phase as an FFT_TENSOR. |
| FFT Synthesize | [`NukeMax_FFTSynthesize`](NODE_REFERENCE.md#nukemax_fftsynthesize) | Inverse-FFT an FFT_TENSOR back into an image batch. |
| FFT Texture Synthesis | [`NukeMax_FFTTextureSynthesis`](NODE_REFERENCE.md#nukemax_ffttexturesynthesis) | Synthesize a same-spectrum texture from an exemplar by cloning its magnitude and randomizing phase. |
| Frequency Mask | [`NukeMax_FrequencyMask`](NODE_REFERENCE.md#nukemax_frequencymask) | Apply a soft radial band-pass filter to an FFT_TENSOR, keeping frequencies between low and high. |
| Latent Frequency Match | [`NukeMax_LatentFrequencyMatch`](NODE_REFERENCE.md#nukemax_latentfrequencymatch) | Reshape a noise latent's ring-averaged frequency spectrum to match a context image while preserving phase. |

### 🐺 C2C/🎬 NukeMax/Filter

| Node | id | What it does |
|---|---|---|
| Bilateral (NukeMax) | [`NukeMax_Bilateral`](NODE_REFERENCE.md#nukemax_bilateral) | Edge-preserving (bilateral) smoothing — clean noise while keeping edges crisp. |
| Blur (NukeMax) | [`NukeMax_Blur`](NODE_REFERENCE.md#nukemax_blur) | Gaussian blur with independent horizontal / vertical size (Nuke Blur). |
| Defocus (NukeMax) | [`NukeMax_Defocus`](NODE_REFERENCE.md#nukemax_defocus) | Disc-bokeh defocus blur (circular kernel) — softer, rounder out-of-focus than gaussian. |
| EdgeDetect (NukeMax) | [`NukeMax_EdgeDetect`](NODE_REFERENCE.md#nukemax_edgedetect) | Edge detection (Sobel / Prewitt / Laplacian / Roberts) on luma → matte. |
| Emboss (NukeMax) | [`NukeMax_Emboss`](NODE_REFERENCE.md#nukemax_emboss) | Directional emboss (relief) filter. |
| Erode/Dilate (NukeMax) | [`NukeMax_ErodeDilate`](NODE_REFERENCE.md#nukemax_erodedilate) | Morphological erode/dilate. |
| Field Blur (NukeMax) | [`NukeMax_FieldBlur`](NODE_REFERENCE.md#nukemax_fieldblur) | Field Blur: pins each carry a blur amount and the amount in between is interpolated (inverse distance) - fake a shallow depth of field or push a background back without a depth map. |
| Glow (NukeMax) | [`NukeMax_Glow`](NODE_REFERENCE.md#nukemax_glow) | Bloom/Glow: isolate pixels above a brightness threshold, blur them, and add the halo back over the image. |
| Grain (NukeMax) | [`NukeMax_Grain`](NODE_REFERENCE.md#nukemax_grain) | Synthesise film / digital grain (Nuke Grain). |
| Matrix (NukeMax) | [`NukeMax_Matrix`](NODE_REFERENCE.md#nukemax_matrix) | Nuke Matrix: convolve every channel with an arbitrary 3x3 or 5x5 kernel you type in. |
| Median (NukeMax) | [`NukeMax_Median`](NODE_REFERENCE.md#nukemax_median) | Median filter (salt-and-pepper / grain denoise). |
| MinMax (NukeMax) | [`NukeMax_MinMax`](NODE_REFERENCE.md#nukemax_minmax) | Morphological min / max / range filter (grow or shrink bright regions). |
| MotionBlur (NukeMax) | [`NukeMax_MotionBlur`](NODE_REFERENCE.md#nukemax_motionblur) | Motion blur by accumulated resampling: linear (angle + distance in pixels), rotational (degrees about a centre) or zoom (scale about a centre). |
| Path Blur (NukeMax) | [`NukeMax_PathBlur`](NODE_REFERENCE.md#nukemax_pathblur) | Path Blur: strokes say which way things move and every pixel smears along the direction the nearest strokes imply (curved motion blur). |
| Sharpen (NukeMax) | [`NukeMax_Sharpen`](NODE_REFERENCE.md#nukemax_sharpen) | Unsharp-mask sharpen: amount * (image - blurred), added back. |
| Soften (NukeMax) | [`NukeMax_Soften`](NODE_REFERENCE.md#nukemax_soften) | Gentle gaussian soften (mix of blurred + original). |
| ZDefocus (NukeMax) | [`NukeMax_ZDefocus`](NODE_REFERENCE.md#nukemax_zdefocus) | Depth-driven defocus — blur scales with distance from the focal plane (a depth map drives it). |

### 🐺 C2C/🎬 NukeMax/Flow

| Node | id | What it does |
|---|---|---|
| Clean Plate Merge | [`NukeMax_CleanPlateMerge`](NODE_REFERENCE.md#nukemax_cleanplatemerge) | Warp a clean plate along the flow chain and merge it under the object mask to remove a moving object from footage. |
| Compute Optical Flow | [`NukeMax_ComputeOpticalFlow`](NODE_REFERENCE.md#nukemax_computeopticalflow) | Compute forward and backward optical flow plus a forward-backward consistency occlusion mask for an image batch. |
| Flow Backward Warp | [`NukeMax_FlowBackwardWarp`](NODE_REFERENCE.md#nukemax_flowbackwardwarp) | Backward-warp an image batch using a precomputed flow field in either the forward or backward direction. |
| Flow Forward Warp | [`NukeMax_FlowForwardWarp`](NODE_REFERENCE.md#nukemax_flowforwardwarp) | Splat-style forward warp of an image batch using the forward flow; also returns the splat weight as a mask. |
| Flow Occlusion Mask | [`NukeMax_FlowOcclusionMask`](NODE_REFERENCE.md#nukemax_flowocclusionmask) | Extract the occlusion mask from a flow bundle, computing it from forward-backward consistency if missing. |
| Flow Visualize | [`NukeMax_FlowVisualize`](NODE_REFERENCE.md#nukemax_flowvisualize) | Render a Middlebury-style HSV color visualization of the forward flow vectors. |

### 🐺 C2C/🎬 NukeMax/Generate

| Node | id | What it does |
|---|---|---|
| CheckerBoard (NukeMax) | [`NukeMax_CheckerBoard`](NODE_REFERENCE.md#nukemax_checkerboard) | Generate a checkerboard test pattern (size = square size in px). |
| ColorBars (NukeMax) | [`NukeMax_ColorBars`](NODE_REFERENCE.md#nukemax_colorbars) | Generate SMPTE-style vertical colour bars. |
| Constant (NukeMax) | [`NukeMax_Constant`](NODE_REFERENCE.md#nukemax_constant) | Generate a solid-colour image at a chosen resolution. |
| Grid (NukeMax) | [`NukeMax_Grid`](NODE_REFERENCE.md#nukemax_grid) | Generate a grid / graph-paper pattern (line spacing, width, colours). |
| Noise (NukeMax) | [`NukeMax_Noise`](NODE_REFERENCE.md#nukemax_noise) | Generate uniform/fractal noise (greyscale or RGB), seeded. |
| Radial (NukeMax) | [`NukeMax_Radial`](NODE_REFERENCE.md#nukemax_radial) | Generate a radial gradient (centre -> edge) — soft vignette / falloff source. |
| Ramp (NukeMax) | [`NukeMax_Ramp`](NODE_REFERENCE.md#nukemax_ramp) | Generate a linear gradient ramp (horizontal/vertical) between two values. |
| Rectangle (NukeMax) | [`NukeMax_Rectangle`](NODE_REFERENCE.md#nukemax_rectangle) | Generate a filled rectangle on black (normalised x,y,w,h) — a quick garbage-matte / mask source. |
| Text (NukeMax) | [`NukeMax_Text`](NODE_REFERENCE.md#nukemax_text) | Burn text onto the image (slate / annotation). |
| Vignette (NukeMax) | [`NukeMax_Vignette`](NODE_REFERENCE.md#nukemax_vignette) | Radial vignette — darken (or brighten) toward the frame edges. |

### 🐺 C2C/🎬 NukeMax/Geometry

| Node | id | What it does |
|---|---|---|
| Depth Warp (C2C) | [`DepthWarpMEC`](NODE_REFERENCE.md#depthwarpmec) | Horizontal parallax warp driven by a depth pass. |
| Normal → Curvature (C2C) | [`NormalToCurvatureMEC`](NODE_REFERENCE.md#normaltocurvaturemec) | Compute curvature mask from a tangent-space normal pass. |
| Position Pass Splitter (C2C) | [`PositionPassSplitterMEC`](NODE_REFERENCE.md#positionpasssplittermec) | Split position pass into X/Y/Z masks (auto- or manually-ranged). |

### 🐺 C2C/🎬 NukeMax/HDR

| Node | id | What it does |
|---|---|---|
| Generated HDR Decode (log → linear) | [`NukeMax_GeneratedHDRDecode`](NODE_REFERENCE.md#nukemax_generatedhdrdecode) | Decode a model's [0,1] output as a log encoding to get scene-linear HDR - and check that the claim holds. |
| HDR 360 Panorama (NukeMax) | [`NukeMax_HDR360Generate`](NODE_REFERENCE.md#nukemax_hdr360generate) | Project a source image into an equirectangular HDRI panorama (scene-linear, may exceed 1.0). |
| HDR Expand Dynamic Range (NukeMax) | [`NukeMax_HDRExpandDynamicRange`](NODE_REFERENCE.md#nukemax_hdrexpanddynamicrange) | Expand SDR to scene-linear HDR by highlight rolloff (output may exceed 1.0). |
| HDR Exposure Blend (NukeMax) | [`NukeMax_HDRExposureBlend`](NODE_REFERENCE.md#nukemax_hdrexposureblend) | Fuse exposure brackets into scene-linear HDR (output may exceed 1.0). |
| HDR Float32 Color Correct (NukeMax) | [`NukeMax_HDRFloat32ColorCorrect`](NODE_REFERENCE.md#nukemax_hdrfloat32colorcorrect) | Scene-linear grade with lift/gain/exposure; clamp_output off preserves HDR super-whites. |
| HDR Highlight Synthesis (NukeMax) | [`NukeMax_HDRHighlightSynthesis`](NODE_REFERENCE.md#nukemax_hdrhighlightsynthesis) | Expand clipped highlights with procedural grain (scene-linear output may exceed 1.0). |
| HDR Histogram (NukeMax) | [`NukeMax_HDRHistogram`](NODE_REFERENCE.md#nukemax_hdrhistogram) | HDR histogram and stops stats; input may exceed 1.0. |
| HDR Image To Float32 (NukeMax) | [`NukeMax_HDRImageToFloat32`](NODE_REFERENCE.md#nukemax_hdrimagetofloat32) | Promote images to float32 scene-linear; optional per-frame normalize (HDR values may exceed 1.0). |
| HDR Shadow/Highlight Recovery (NukeMax) | [`NukeMax_HDRShadowHighlightRecovery`](NODE_REFERENCE.md#nukemax_hdrshadowhighlightrecovery) | Lift shadows and compress super-whites in scene-linear HDR without hard clamp. |
| HDR Tone Map (NukeMax) | [`NukeMax_HDRToneMap`](NODE_REFERENCE.md#nukemax_hdrtonemap) | Map scene-linear HDR to display-referred SDR [0,1] via filmic or Reinhard operators. |

### 🐺 C2C/🎬 NukeMax/IO

| Node | id | What it does |
|---|---|---|
| EXR Channel Router | [`NukeMax_EXRChannelRouter`](NODE_REFERENCE.md#nukemax_exrchannelrouter) | Load a multilayer EXR and auto-route common AOVs into separate outputs: beauty IMAGE, raw depth IMAGE, normalized depth MASK, normal IMAGE, position IMAGE, motion IMAGE, plus a custom CSV channel pick. |
| EXR Sequence Read (Nuke) | [`NukeMax_EXRSequenceLoad`](NODE_REFERENCE.md#nukemax_exrsequenceload) | Nuke Read: load an EXR sequence (render.####.exr, %04d, or any frame file of the sequence) or a single EXR. |
| EXR Sequence Write (Nuke) | [`NukeMax_EXRSequenceSave`](NODE_REFERENCE.md#nukemax_exrsequencesave) | Nuke Write: save an IMAGE batch as an EXR sequence (filename %04d → frame numbers) — half/float, all standard compressions. |
| NukeMax EXR Metadata Reader Pro | [`NukeMax_EXRMetadataReaderPro`](NODE_REFERENCE.md#nukemax_exrmetadatareaderpro) | Reads an EXR's headers WITHOUT decoding pixels: size, display / data window, channels and their types, compression, parts, bit depth, colour information, timecode - JSON, outputs and a summary. |
| NukeMax EXR Pass Reader | [`NukeMax_EXRPassReader`](NODE_REFERENCE.md#nukemax_exrpassreader) | Loads a multipart / multilayer EXR (or its sequence): the beauty, every pass as one bundle (Shuffle Pass takes any of them), the pass names, and up to four named passes as their own outputs. |
| NukeMax Handoff (Nuke / Resolve) | [`NukeMax_Handoff`](NODE_REFERENCE.md#nukemax_handoff) | Hands rendered outputs to Nuke and Resolve: re-checks every written file against its manifest, then writes a versioned package - handoff.json (frame range, channels, colour interpretation, OCIO), a Nuke script, an OpenTimelineIO timeline, a contact sheet and the OCIO config. |
| NukeMax OCIO Read | [`NukeMax_OCIORead`](NODE_REFERENCE.md#nukemax_ocioread) | Reads stills, sequences and video into the OCIO working space: the source space from you, the file's header or the config's file rules (said which), converted to scene_linear or your working space; alpha kept; a native VIDEO of the source clip with its sound. |
| NukeMax OCIO Write | [`NukeMax_OCIOWrite`](NODE_REFERENCE.md#nukemax_ociowrite) | Writes IMAGE or a native VIDEO through OCIO: from the working space (or your input space) to the output space you type or the config's file rule for the format, then NukeMax Write; the OCIO facts go into the manifest sidecar. |
| NukeMax Read | [`NukeMax_Read`](NODE_REFERENCE.md#nukemax_read) | Reads stills, numbered sequences and video (EXR, DPX, TIFF, PNG, JPEG, HDR, TGA, BMP, WebP, MOV, MP4, MKV ...): a sequence from one frame or a pattern, frame range and step, missing-frame policy, frame shift, OCIO on read, the video's sound, a contact sheet of the range. |
| NukeMax Read EXR Pro | [`NukeMax_ReadEXRPro`](NODE_REFERENCE.md#nukemax_readexrpro) | Reads an EXR - a file you upload or pick from the input folder, a whole sequence from one of its frames, or a server path - as scene-linear float (never clamped), its alpha, every layer for Shuffle Pass, and a header / layer report. |
| NukeMax Write | [`NukeMax_Write`](NODE_REFERENCE.md#nukemax_write) | Writes stills, numbered sequences (EXR, DPX, TIFF, PNG, JPEG) or a movie (ProRes, H.264, FFV1 - what this machine can write) with sound: versioned, never a silent overwrite, atomic, a manifest with SHA-256, the exact files listed. |
| NukeMax Write EXR Pro | [`NukeMax_WriteEXRPro`](NODE_REFERENCE.md#nukemax_writeexrpro) | Writes EXR frames safely: half / float (data passes stay float), any compression, single part or multipart with passes, OCIO colour conversion, a new version folder by default and overwrite only when asked, atomic writes, a manifest with SHA-256 - and it lists exactly the files it wrote. |
| ProRes / MP4 Write | [`NukeMax_ProResSave`](NODE_REFERENCE.md#nukemax_proressave) | Export an IMAGE batch as Apple ProRes MOV (422 / 422 HQ / 4444 / 4444 XQ via PyAV prores_ks; 4444 keeps alpha on RGBA input) or H.264 MP4. |
| Read MultiPass (NukeMax) | [`NukeMax_ReadMultiPass`](NODE_REFERENCE.md#nukemax_readmultipass) | Load all EXR layers into a NUKE_PASSES bundle plus a beauty IMAGE preview and pass list. |
| Shuffle Pass (NukeMax) | [`NukeMax_ShufflePass`](NODE_REFERENCE.md#nukemax_shufflepass) | Extract one named pass from a NUKE_PASSES bundle as a standard IMAGE. |
| Video Sequence Load (NukeMax) | [`NukeMax_VideoSequenceLoad`](NODE_REFERENCE.md#nukemax_videosequenceload) | Load frames from a video file (ProRes, H.264, DNxHD, etc.) as an IMAGE batch via PyAV. |

### 🐺 C2C/🎬 NukeMax/IO/Serialize

| Node | id | What it does |
|---|---|---|
| Deserialize Audio Features | [`NukeMax_Deserialize_AUDIO_FEATURES`](NODE_REFERENCE.md#nukemax_deserialize_audio_features) | Rebuild a Audio Features from the JSON payload that Serialize Audio Features produced. |
| Deserialize Deep Image | [`NukeMax_Deserialize_DEEP_IMAGE`](NODE_REFERENCE.md#nukemax_deserialize_deep_image) | Rebuild a Deep Image from the JSON payload that Serialize Deep Image produced. |
| Deserialize Fft Tensor | [`NukeMax_Deserialize_FFT_TENSOR`](NODE_REFERENCE.md#nukemax_deserialize_fft_tensor) | Rebuild a Fft Tensor from the JSON payload that Serialize Fft Tensor produced. |
| Deserialize Flow Field | [`NukeMax_Deserialize_FLOW_FIELD`](NODE_REFERENCE.md#nukemax_deserialize_flow_field) | Rebuild a Flow Field from the JSON payload that Serialize Flow Field produced. |
| Deserialize Light Probe | [`NukeMax_Deserialize_LIGHT_PROBE`](NODE_REFERENCE.md#nukemax_deserialize_light_probe) | Rebuild a Light Probe from the JSON payload that Serialize Light Probe produced. |
| Deserialize Light Rig | [`NukeMax_Deserialize_LIGHT_RIG`](NODE_REFERENCE.md#nukemax_deserialize_light_rig) | Rebuild a Light Rig from the JSON payload that Serialize Light Rig produced. |
| Deserialize Material Set | [`NukeMax_Deserialize_MATERIAL_SET`](NODE_REFERENCE.md#nukemax_deserialize_material_set) | Rebuild a Material Set from the JSON payload that Serialize Material Set produced. |
| Deserialize Mocha Lens | [`NukeMax_Deserialize_MOCHA_LENS`](NODE_REFERENCE.md#nukemax_deserialize_mocha_lens) | Rebuild a Mocha Lens from the JSON payload that Serialize Mocha Lens produced. |
| Deserialize Mocha Project | [`NukeMax_Deserialize_MOCHA_PROJECT`](NODE_REFERENCE.md#nukemax_deserialize_mocha_project) | Rebuild a Mocha Project from the JSON payload that Serialize Mocha Project produced. |
| Deserialize Mocha Track | [`NukeMax_Deserialize_MOCHA_TRACK`](NODE_REFERENCE.md#nukemax_deserialize_mocha_track) | Rebuild a Mocha Track from the JSON payload that Serialize Mocha Track produced. |
| Deserialize Nuke Passes | [`NukeMax_Deserialize_NUKE_PASSES`](NODE_REFERENCE.md#nukemax_deserialize_nuke_passes) | Rebuild a Nuke Passes from the JSON payload that Serialize Nuke Passes produced. |
| Deserialize Roto Shape | [`NukeMax_Deserialize_ROTO_SHAPE`](NODE_REFERENCE.md#nukemax_deserialize_roto_shape) | Rebuild a Roto Shape from the JSON payload that Serialize Roto Shape produced. |
| Deserialize Tracking Data | [`NukeMax_Deserialize_TRACKING_DATA`](NODE_REFERENCE.md#nukemax_deserialize_tracking_data) | Rebuild a Tracking Data from the JSON payload that Serialize Tracking Data produced. |
| Serialize Audio Features | [`NukeMax_Serialize_AUDIO_FEATURES`](NODE_REFERENCE.md#nukemax_serialize_audio_features) | Encode a Audio Features into a JSON payload string so it survives a workflow save and reload. |
| Serialize Deep Image | [`NukeMax_Serialize_DEEP_IMAGE`](NODE_REFERENCE.md#nukemax_serialize_deep_image) | Encode a Deep Image into a JSON payload string so it survives a workflow save and reload. |
| Serialize Fft Tensor | [`NukeMax_Serialize_FFT_TENSOR`](NODE_REFERENCE.md#nukemax_serialize_fft_tensor) | Encode a Fft Tensor into a JSON payload string so it survives a workflow save and reload. |
| Serialize Flow Field | [`NukeMax_Serialize_FLOW_FIELD`](NODE_REFERENCE.md#nukemax_serialize_flow_field) | Encode a Flow Field into a JSON payload string so it survives a workflow save and reload. |
| Serialize Light Probe | [`NukeMax_Serialize_LIGHT_PROBE`](NODE_REFERENCE.md#nukemax_serialize_light_probe) | Encode a Light Probe into a JSON payload string so it survives a workflow save and reload. |
| Serialize Light Rig | [`NukeMax_Serialize_LIGHT_RIG`](NODE_REFERENCE.md#nukemax_serialize_light_rig) | Encode a Light Rig into a JSON payload string so it survives a workflow save and reload. |
| Serialize Material Set | [`NukeMax_Serialize_MATERIAL_SET`](NODE_REFERENCE.md#nukemax_serialize_material_set) | Encode a Material Set into a JSON payload string so it survives a workflow save and reload. |
| Serialize Mocha Lens | [`NukeMax_Serialize_MOCHA_LENS`](NODE_REFERENCE.md#nukemax_serialize_mocha_lens) | Encode a Mocha Lens into a JSON payload string so it survives a workflow save and reload. |
| Serialize Mocha Project | [`NukeMax_Serialize_MOCHA_PROJECT`](NODE_REFERENCE.md#nukemax_serialize_mocha_project) | Encode a Mocha Project into a JSON payload string so it survives a workflow save and reload. |
| Serialize Mocha Track | [`NukeMax_Serialize_MOCHA_TRACK`](NODE_REFERENCE.md#nukemax_serialize_mocha_track) | Encode a Mocha Track into a JSON payload string so it survives a workflow save and reload. |
| Serialize Nuke Passes | [`NukeMax_Serialize_NUKE_PASSES`](NODE_REFERENCE.md#nukemax_serialize_nuke_passes) | Encode a Nuke Passes into a JSON payload string so it survives a workflow save and reload. |
| Serialize Roto Shape | [`NukeMax_Serialize_ROTO_SHAPE`](NODE_REFERENCE.md#nukemax_serialize_roto_shape) | Encode a Roto Shape into a JSON payload string so it survives a workflow save and reload. |
| Serialize Tracking Data | [`NukeMax_Serialize_TRACKING_DATA`](NODE_REFERENCE.md#nukemax_serialize_tracking_data) | Encode a Tracking Data into a JSON payload string so it survives a workflow save and reload. |

### 🐺 C2C/🎬 NukeMax/Keying

| Node | id | What it does |
|---|---|---|
| Chroma Keyer (NukeMax) | [`NukeMax_ChromaKeyer`](NODE_REFERENCE.md#nukemax_chromakeyer) | Screen-colour difference keyer with softness and despill. |
| Color Key (NukeMax) | [`NukeMax_ColorKey`](NODE_REFERENCE.md#nukemax_colorkey) | Matte from a colour range: RGB distance to a picked colour with tolerance and a distance-field feather (port of Detonate Mask From Color). |
| Cryptomatte (NukeMax) | [`NukeMax_Cryptomatte`](NODE_REFERENCE.md#nukemax_cryptomatte) | Pull an ID matte for named objects/materials out of a Cryptomatte EXR (port of Detonate Cryptomatte Extract). |
| Despill (NukeMax) | [`NukeMax_Despill`](NODE_REFERENCE.md#nukemax_despill) | Suppress green/blue screen spill: limit the screen channel to max (default) or average of the other two. |
| Difference (NukeMax) | [`NukeMax_Difference`](NODE_REFERENCE.md#nukemax_difference) | Difference keyer: matte = where image differs from a clean plate (/img-plate/), with gain + threshold. |
| Edge Defringe (NukeMax) | [`NukeMax_EdgeDefringe`](NODE_REFERENCE.md#nukemax_edgedefringe) | Clean halos, fringes and screen spill on alpha edges: erode-matte colour extend, edge colour suppress, premult fix (port of Detonate Edge Defringe). |
| HueKeyer (NukeMax) | [`NukeMax_HueKeyer`](NODE_REFERENCE.md#nukemax_huekeyer) | Pull a matte from a hue range with a saturation floor — the fast way to isolate 'everything green' or 'that red jacket' without a screen. |
| Keyer (NukeMax) | [`NukeMax_Keyer`](NODE_REFERENCE.md#nukemax_keyer) | Luminance/channel keyer: build a matte from a value range with soft edges. |
| Premult (NukeMax) | [`NukeMax_Premult`](NODE_REFERENCE.md#nukemax_premult) | Premultiply: multiply RGB by an alpha matte (straight → premultiplied), as required before a Merge (over). |
| Trimap Generate (NukeMax) | [`NukeMax_TrimapGenerate`](NODE_REFERENCE.md#nukemax_trimapgenerate) | Trimap (1 = foreground, 0 = background, 0.5 = unknown) from a matte, for matting and inpainting models (port of Detonate TriMap Generator). |
| Unpremult (NukeMax) | [`NukeMax_Unpremult`](NODE_REFERENCE.md#nukemax_unpremult) | Unpremultiply: divide RGB by an alpha matte (premultiplied → straight) so colour ops act on un-darkened edges. |

### 🐺 C2C/🎬 NukeMax/Lens

| Node | id | What it does |
|---|---|---|
| Anamorphic Streaks (NukeMax) | [`NukeMax_AnamorphicStreaks`](NODE_REFERENCE.md#nukemax_anamorphicstreaks) | Anamorphic lens streaks (Nuke 'Streak' / glint look): highlights above the threshold are smeared by cascaded exponential 1-D blurs, tinted and added back. |
| Chromatic Aberration (NukeMax) | [`NukeMax_ChromaticAberration`](NODE_REFERENCE.md#nukemax_chromaticaberration) | Lateral chromatic aberration: scales R, G and B radially about the optical centre by separate amounts (colour fringes toward the edges). |
| Lens Blur (NukeMax) | [`NukeMax_LensBlur`](NODE_REFERENCE.md#nukemax_lensblur) | Camera lens blur: aperture-shaped bokeh (disc or N-blade polygon, rotatable), highlight boost so speculars bloom into bright bokeh, optional chromatic fringe. |
| Lens Dirt (NukeMax) | [`NukeMax_LensDirt`](NODE_REFERENCE.md#nukemax_lensdirt) | Lens dirt on the front element: procedural dust specks and smudges (deterministic by seed), revealed by the plate's blurred highlights. |
| Lens Flare (NukeMax) | [`NukeMax_LensFlare`](NODE_REFERENCE.md#nukemax_lensflare) | Procedural lens flare: core glow, starburst rays, anamorphic streak, ghost trail along the light-to-centre axis and a halo ring. |
| STMap Apply (Lens Distortion) | [`NukeMax_STMapApply`](NODE_REFERENCE.md#nukemax_stmapapply) | Apply a Nuke-style STMap to an IMAGE. |
| STMap Identity | [`NukeMax_STMapIdentity`](NODE_REFERENCE.md#nukemax_stmapidentity) | Build an identity STMap at the given resolution (R=U, G=V, B=0). |
| STMap Invert | [`NukeMax_STMapInvert`](NODE_REFERENCE.md#nukemax_stmapinvert) | Numerically invert an STMap (e.g. |

### 🐺 C2C/🎬 NukeMax/Merge

| Node | id | What it does |
|---|---|---|
| Dissolve (NukeMax) | [`NukeMax_Dissolve`](NODE_REFERENCE.md#nukemax_dissolve) | Cross-dissolve between A and B by 'which' (0 = A, 1 = B). |
| Keymix (NukeMax) | [`NukeMax_Keymix`](NODE_REFERENCE.md#nukemax_keymix) | Keymix: A where mask=1, B where mask=0 (A*mask + B*(1-mask)). |
| Light Wrap (NukeMax) | [`NukeMax_LightWrap`](NODE_REFERENCE.md#nukemax_lightwrap) | Nuke-style Light Wrap: the background is box-blurred and added to the foreground inside the soft inner edge of its alpha, then the foreground goes over the background. |
| Merge (NukeMax) | [`NukeMax_Merge`](NODE_REFERENCE.md#nukemax_merge) | Nuke Merge: A merged with B by the chosen operation (over, under, atop, in, out, mask, stencil, plus, minus, from, multiply, screen, overlay, difference, max, min, average, divide, conjoint / disjoint over, ...). |
| Switch (NukeMax) | [`NukeMax_Switch`](NODE_REFERENCE.md#nukemax_switch) | Pass through input A or B selected by 'which' (0 = A, 1 = B). |
| ZMerge (NukeMax) | [`NukeMax_ZMerge`](NODE_REFERENCE.md#nukemax_zmerge) | Nuke ZMerge: merge two renders by depth - at every pixel the closer one wins. |

### 🐺 C2C/🎬 NukeMax/Metadata

| Node | id | What it does |
|---|---|---|
| Frame Range Router (C2C) | [`FrameRangeRouterMEC`](NODE_REFERENCE.md#framerangeroutermec) | Slice a video batch by [start:end:step]. |
| Metadata Writer (C2C) | [`MetadataWriterMEC`](NODE_REFERENCE.md#metadatawritermec) | Write a JSON sidecar; pass the image through. |
| Shot Metadata Reader (C2C) | [`ShotMetadataNodeMEC`](NODE_REFERENCE.md#shotmetadatanodemec) | Read a shot.json descriptor; missing fields return empty defaults. |

### 🐺 C2C/🎬 NukeMax/Mocha

| Node | id | What it does |
|---|---|---|
| Mocha — Apply / Remove Lens Distortion | [`NukeMax_MochaApplyLens`](NODE_REFERENCE.md#nukemax_mochaapplylens) | Apply or remove Mocha-estimated lens distortion to an IMAGE batch (Brown-Conrady model). |
| Mocha — Apply Tracking (Warp) | [`NukeMax_MochaApplyTracking`](NODE_REFERENCE.md#nukemax_mochaapplytracking) | Warp the source IMAGE batch onto the tracked plane defined by a MOCHA_TRACK. |
| Mocha — Import (Auto: paste / upload) | [`NukeMax_MochaImportAuto`](NODE_REFERENCE.md#nukemax_mochaimportauto) | One importer for Mocha/Nuke tracking exports: paste the .nk text OR upload a file. |
| Mocha — Import Corner Pin (file path) | [`NukeMax_MochaImportCornerPin`](NODE_REFERENCE.md#nukemax_mochaimportcornerpin) | Load a Mocha Pro corner-pin tracking export (.nk Nuke or ASCII .txt) into a MOCHA_TRACK socket. |
| Mocha — Import Corner Pin (paste / upload) | [`NukeMax_MochaImportCornerPinPaste`](NODE_REFERENCE.md#nukemax_mochaimportcornerpinpaste) | Paste Mocha's tracking data straight from the clipboard: supports Mocha Pro's 'Copy to Clipboard' After Effects Keyframe Data (Corner Pin AND CC Power Pin), the Nuke .nk CornerPin2D export, and plain ASCII 'frame x1 y1 … x4 y4' rows. |
| Mocha — Import Lens Calibration | [`NukeMax_MochaImportLens`](NODE_REFERENCE.md#nukemax_mochaimportlens) | Load a Mocha Pro lens calibration export (key/value .txt) into a MOCHA_LENS socket. |
| Mocha — Import Shapes → MASK (file path) | [`NukeMax_MochaImportShapesAsMask`](NODE_REFERENCE.md#nukemax_mochaimportshapesasmask) | Load a Mocha Pro Shape Data export (.nk) and rasterize all contained shapes to a per-frame MASK batch. |
| Mocha — Import Shapes → MASK (paste / upload) | [`NukeMax_MochaImportShapesAsMaskPaste`](NODE_REFERENCE.md#nukemax_mochaimportshapesasmaskpaste) | Mocha shape → MASK. |
| Mocha — Import Transform (file path) | [`NukeMax_MochaImportTransform`](NODE_REFERENCE.md#nukemax_mochaimporttransform) | Load a Mocha Pro transform tracking export (.nk Transform/Tracker4 or ASCII frame/tx/ty/rot/sx/sy) as MOCHA_TRACK. |
| Mocha — Import Transform (paste / upload) | [`NukeMax_MochaImportTransformPaste`](NODE_REFERENCE.md#nukemax_mochaimporttransformpaste) | Same as Mocha Import Transform, but accepts the .nk export pasted directly into the text box OR uploaded via the Upload .nk button. |
| Mocha — Invert Track (Stabilize) | [`NukeMax_MochaInvertTrack`](NODE_REFERENCE.md#nukemax_mochainverttrack) | Invert a MOCHA_TRACK so applying it stabilizes the plate (locks the tracked plane). |
| Mocha — Open .mocha Project | [`NukeMax_MochaImportProject`](NODE_REFERENCE.md#nukemax_mochaimportproject) | Open a Mocha Pro .mocha project (zipped XML) and extract canvas size, fps, and a layer/shape/track summary. |

### 🐺 C2C/🎬 NukeMax/NkScript

| Node | id | What it does |
|---|---|---|
| NkScript Parse (NukeMax) | [`NukeMax_NkScriptParse`](NODE_REFERENCE.md#nukemax_nkscriptparse) | Parse a Nuke-style text block (.nk syntax) and emit a JSON description of the encoded subgraph. |
| NkScript Serialize (NukeMax) | [`NukeMax_NkScriptSerialize`](NODE_REFERENCE.md#nukemax_nkscriptserialize) | Convert a JSON subgraph description (same shape produced by NkScriptParse) into Nuke-style text. |

### 🐺 C2C/🎬 NukeMax/PlateTools

| Node | id | What it does |
|---|---|---|
| Clean Plate Extractor (C2C) | [`CleanPlateExtractorMEC`](NODE_REFERENCE.md#cleanplateextractormec) | Median across a batch (with optional mask exclusion) → clean plate. |
| Difference Matte (C2C) | [`DifferenceMatteMEC`](NODE_REFERENCE.md#differencemattemec) | Difference matte: /a-b/ → MASK with threshold + softness. |
| Flow-Warp Ornament Comp (NukeMax) | [`NukeMax_FlowWarpOrnamentComp`](NODE_REFERENCE.md#nukemax_flowwarpornamentcomp) | Moved-geometry ornaments (Varanasi doc A4, scenario 2): beads / threads / wounds sat on a body that changed shape, so pasting the original pixels back gives double or floating beads. |
| Grain Match (C2C) | [`GrainMatchMEC`](NODE_REFERENCE.md#grainmatchmec) | Extract grain from a reference plate and re-apply it to target. |
| Plate Grain Match, Masked (NukeMax) | [`NukeMax_PlateGrainMatchMasked`](NODE_REFERENCE.md#nukemax_plategrainmatchmasked) | Re-grain a generated subject to match the camera plate: the plate's grain (per channel and brightness, measured robustly on smooth ring pixels) is added INSIDE the mask only, fresh every frame and mostly common to R, G, B like real grain - the background keeps its own grain, never doubled. |
| Plate Stabilizer (C2C) | [`PlateStabilizerMEC`](NODE_REFERENCE.md#platestabilizermec) | Stabilize a video batch to frame 0 (or smooth the camera path) via ORB+affine (cv2) or FFT translation; optional HDR-safe detection. |
| Two-Shot Pass Comp (NukeMax) | [`NukeMax_TwoShotPassComp`](NODE_REFERENCE.md#nukemax_twoshotpasscomp) | Back-to-front two-shot composite (Varanasi doc section 2): pass 1 = the BACKGROUND character, pass 2 = the FOREGROUND character over it (pass 1 is held out under pass 2). |

### 🐺 C2C/🎬 NukeMax/Relight

| Node | id | What it does |
|---|---|---|
| 3-Point Relight | [`NukeMax_ThreePointRelight`](NODE_REFERENCE.md#nukemax_threepointrelight) | Relight a MATERIAL_SET with a LIGHT_RIG using a Lambert+Phong shader and optional Reinhard tonemap; optionally add image-based light from an environment (a chrome-ball photo unwrapped by HDR 360 Generate, or an HDRI). |
| Light Probe Estimator | [`NukeMax_LightProbeEstimator`](NODE_REFERENCE.md#nukemax_lightprobeestimator) | Estimate an HDR equirectangular light probe by dividing the image by albedo and binning radiance by surface normal. |
| Light Probe → EXR | [`NukeMax_LightProbeToEXR`](NODE_REFERENCE.md#nukemax_lightprobetoexr) | Write a LIGHT_PROBE to a 32-bit float EXR file (or .npy fallback) for use in external DCC apps. |
| Light Rig Builder | [`NukeMax_LightRigBuilder`](NODE_REFERENCE.md#nukemax_lightrigbuilder) | Build a LIGHT_RIG from a JSON state or key/fill/rim parameters with a global ambient term. |
| Material Decomposer (Heuristic) | [`NukeMax_MaterialDecomposerHeuristic`](NODE_REFERENCE.md#nukemax_materialdecomposerheuristic) | Heuristic albedo/normal/depth/roughness decomposition from a single image, using local-mean albedo and luminance gradients. |
| Material Decomposer (Models) | [`NukeMax_MaterialDecomposerModels`](NODE_REFERENCE.md#nukemax_materialdecomposermodels) | Model-backed material decomposition (Marigold/StableNormal); falls back to heuristic decomposer if weights are unavailable. |
| ReLight 2D (Light Paint) | [`NukeMax_ReLight2D`](NODE_REFERENCE.md#nukemax_relight2d) | Creates realistic lighting effects with multiple light sources, colored lights, and 3D lighting simulation with subject occlusion |

### 🐺 C2C/🎬 NukeMax/Render

| Node | id | What it does |
|---|---|---|
| Depth-of-Field Mask (C2C) | [`DepthOfFieldMaskMEC`](NODE_REFERENCE.md#depthoffieldmaskmec) | Convert depth pass → CoC mask (defocus alpha) and in-focus mask. |
| Merge Render Passes (C2C) | [`MergeRenderPassesMEC`](NODE_REFERENCE.md#mergerenderpassesmec) | Composite beauty + auxiliary render passes. |

### 🐺 C2C/🎬 NukeMax/Roto

| Node | id | What it does |
|---|---|---|
| Roto Keyframe Interp | [`NukeMax_RotoKeyframeInterp`](NODE_REFERENCE.md#nukemax_rotokeyframeinterp) | Interpolate sparse-keyframe roto data to a dense per-frame ROTO_SHAPE using smoothstep tweening between keyframes. |
| Roto Shape From File | [`NukeMax_RotoShapeFromFile`](NODE_REFERENCE.md#nukemax_rotoshapefromfile) | Load a ROTO_SHAPE from a JSON file on disk using the same schema as the spline editor. |
| Roto Shape Renderer | [`NukeMax_RotoShapeRenderer`](NODE_REFERENCE.md#nukemax_rotoshaperenderer) | Rasterize a ROTO_SHAPE to a per-frame mask with optional flow-driven directional motion blur. |
| Roto Shape Stack | [`NukeMax_RotoShapeStack`](NODE_REFERENCE.md#nukemax_rotoshapestack) | Composite up to 6 animated ROTO_SHAPE inputs into a single MASK. |
| Roto Shape → AI Tracker | [`NukeMax_RotoShapeToAITracker`](NODE_REFERENCE.md#nukemax_rotoshapetoaitracker) | Propagate a frame-0 roto shape across a frame batch using a flow field or per-vertex NCC tracking. |
| Roto Shape → Diffusion Guidance | [`NukeMax_RotoShapeToDiffusionGuidance`](NODE_REFERENCE.md#nukemax_rotoshapetodiffusionguidance) | Convert a roto shape into hard, soft, and latent-resolution masks plus SAM-style box+point prompts as JSON. |
| Roto Spline Editor | [`NukeMax_RotoSplineEditor`](NODE_REFERENCE.md#nukemax_rotosplineeditor) | Parse a JSON spline state from the interactive bezier editor into a ROTO_SHAPE on the given canvas. |

### 🐺 C2C/🎬 NukeMax/Time

| Node | id | What it does |
|---|---|---|
| FrameHold (NukeMax) | [`NukeMax_FrameHold`](NODE_REFERENCE.md#nukemax_framehold) | Nuke FrameHold: freeze one frame of an image batch and repeat it. |
| Retime (NukeMax) | [`NukeMax_Retime`](NODE_REFERENCE.md#nukemax_retime) | Nuke Retime / OFlow on a clip (batch = frames): plays the input range at 'speed' (0.5 = slow motion with twice the frames, 2 = twice as fast). |
| Time Offset (NukeMax) | [`NukeMax_TimeOffset`](NODE_REFERENCE.md#nukemax_timeoffset) | Nuke TimeOffset on a clip (batch = frames): output frame t shows input frame t - offset. |

### 🐺 C2C/🎬 NukeMax/Transform

| Node | id | What it does |
|---|---|---|
| AppendClip (NukeMax) | [`NukeMax_AppendClip`](NODE_REFERENCE.md#nukemax_appendclip) | Concatenate two image batches along the frame (batch) axis — A then B. |
| ContactSheet (NukeMax) | [`NukeMax_ContactSheet`](NODE_REFERENCE.md#nukemax_contactsheet) | Lay every image in the batch out into a single rows×cols contact sheet. |
| CornerPin (NukeMax) | [`NukeMax_CornerPin`](NODE_REFERENCE.md#nukemax_cornerpin) | 4-corner perspective pin: map the image corners to (x,y) destinations (normalised 0..1). |
| Crop (NukeMax) | [`NukeMax_Crop`](NODE_REFERENCE.md#nukemax_crop) | Crop a rectangular region (x,y,width,height); optionally keep the canvas size (black outside) instead of shrinking. |
| GridWarp (NukeMax) | [`NukeMax_GridWarp`](NODE_REFERENCE.md#nukemax_gridwarp) | Mesh warp: move control points of a grid and the image follows, piecewise-affine per cell (port of Detonate GridWarp). |
| IDisplace (NukeMax) | [`NukeMax_IDisplace`](NODE_REFERENCE.md#nukemax_idisplace) | IDistort-style warp: shift each pixel by a UV vector map (R = x, G = y) times a pixel scale (port of Detonate Displacement Map). |
| Lens Distortion (NukeMax) | [`NukeMax_LensDistortion`](NODE_REFERENCE.md#nukemax_lensdistortion) | Apply or remove Brown-Conrady radial lens distortion (k1 barrel/pincushion, k2 corners) about an optical centre; also outputs the ST-map (R=U, G=V) for NukeMax STMap Apply / Nuke STMap. |
| Mirror (NukeMax) | [`NukeMax_Mirror`](NODE_REFERENCE.md#nukemax_mirror) | Flop (mirror horizontal) and/or Flip (mirror vertical). |
| PAR Desqueeze (anamorphic → square px) | [`NukeMax_PARDesqueeze`](NODE_REFERENCE.md#nukemax_pardesqueeze) | Anamorphic plate → SQUARE pixels for AI processing (Nuke: 4448x3840 @ PAR 1.7266 → 7680x3840 at 2:1). |
| PAR Resqueeze (back to plate) | [`NukeMax_PARResqueeze`](NODE_REFERENCE.md#nukemax_parresqueeze) | Square-pixel AI output → the plate's original pixel dimensions (reapply PAR in Nuke's format). |
| Position (NukeMax) | [`NukeMax_Position`](NODE_REFERENCE.md#nukemax_position) | Integer pixel translate (no interpolation), with black / wrap edges (Nuke Position). |
| Reformat (NukeMax) | [`NukeMax_Reformat`](NODE_REFERENCE.md#nukemax_reformat) | Nuke-style Reformat: fit (letterbox), fill (crop), width, height, or explicit distort. |
| Tile (NukeMax) | [`NukeMax_Tile`](NODE_REFERENCE.md#nukemax_tile) | Tile / repeat the image in a grid (columns x rows). |
| Transform (NukeMax) | [`NukeMax_Transform`](NODE_REFERENCE.md#nukemax_transform) | 2D Transform: translate (px), rotate (deg), scale, around a center, with a chosen filter. |

### 🐺 C2C/🎬 NukeMax/Utils

| Node | id | What it does |
|---|---|---|
| Universal Reroute / Dot (NukeMax) | [`UniversalRerouteMEC`](NODE_REFERENCE.md#universalreroutemec) | Drop onto any connection to reroute it. |

### 🐺 C2C/🎬 NukeMax/Viewer

| Node | id | What it does |
|---|---|---|
| NukeMax Viewer Pro | [`NukeMax_ViewerPro`](NODE_REFERENCE.md#nukemax_viewerpro) | A professional viewer on the node: fit / 100% / zoom / pan, R G B A luma, exposure in stops, gamma, gain, checkerboard alpha, exact pixel values, timeline with timecode. |
| Viewer (NukeMax) | [`NukeMax_Viewer`](NODE_REFERENCE.md#nukemax_viewer) | Preview an IMAGE with Nuke-style channel isolation (R G B A L, M = matte overlay), gain, gamma and an optional mask overlay. |

## Node groups

Organised by source file under `nukemax/nodes/`. Counts are exact; class names listed for traceability.

### Smart Roto (`roto/`) — 5 nodes

`NukeMax_RotoShapeCreate`, `NukeMax_RotoShapeEdit`, `NukeMax_RotoShapeRender`, `NukeMax_RotoTrack`, `NukeMax_RotoToDiffusionGuidance`.

- **Custom type:** `ROTO_SHAPE` (per-frame bezier control points + tangents).
- **Inputs (typical):** initial keyframe shape (JSON), source IMAGE batch, optional tracker model.
- **Outputs:** `ROTO_SHAPE`, `MASK` (rasterised), and on `RotoToDiffusionGuidance` a CONDITIONING-style guidance bundle.
- **Use case:** classical bezier roto with sub-pixel rasterisation; the `RotoToDiffusionGuidance` bridge converts shapes into spatial conditioning consumable by ControlNet / inpaint nodes downstream.

### Frequency-Guided Generation (`fft/`) — 5 nodes

`NukeMax_FFTAnalyze`, `NukeMax_FFTSynthesize`, `NukeMax_FFTSpectrumViewer`, `NukeMax_FFTLatentMatch`, `NukeMax_FFTBandFilter`.

- **Custom type:** `FFT_DATA` (complex spectrum, log magnitude, phase).
- **Inputs:** IMAGE / LATENT, frequency band specs, optional reference latent.
- **Outputs:** `FFT_DATA`, IMAGE preview, LATENT (frequency-matched).
- **Use case:** seamless inpaint by matching the frequency profile of a generation to surrounding plate; band-isolated noise injection; debugging tile/seam artefacts on Flux/Qwen-Image upscales.

### PBR Relight (`relight/`) — 6 nodes

`NukeMax_MaterialDecompose`, `NukeMax_LightProbeEstimate`, `NukeMax_ThreePointLight`, `NukeMax_PBRRelight`, `NukeMax_MaterialEdit`, `NukeMax_EXRMaterialBridge`.

- **Custom types:** `MATERIAL_PBR` (albedo / normal / roughness / metalness), `LIGHT_PROBE` (HDR environment).
- **Inputs:** IMAGE (or EXR via the bridge), light positions/colors/intensities.
- **Outputs:** decomposed PBR channels, relit IMAGE, exportable EXR.
- **Use case:** estimate a light probe from a single still, relight under three-point lighting, or hand a `MATERIAL_PBR` bundle to Blender/Nuke through `EXRMaterialBridge`. Useful as an upstream stage before Flux/Qwen-Image refines.

### Audio-Reactive (`audio/`) — 5 nodes

`NukeMax_AudioLoad`, `NukeMax_AudioFeatureExtract`, `NukeMax_AudioToCurve`, `NukeMax_AudioMaskModulate`, `NukeMax_AudioCFGModulate`.

- **Custom types:** `AUDIO_TENSOR`, `CURVE` (per-frame floats aligned to a target FPS).
- **Inputs:** audio file path or AUDIO tensor, FPS, frame count, feature ('rms' / 'onset' / 'spectral_centroid' / band energies).
- **Outputs:** `AUDIO_TENSOR`, per-frame `CURVE`, modulated MASK, modulated CFG schedule.
- **Use case:** drive mask intensity or sampler CFG from beat/onset for music-reactive Wan or AnimateDiff renders.

### Sub-Pixel Flow Compositing (`flow/`) — 6 nodes

`NukeMax_FlowEstimate`, `NukeMax_FlowForwardWarp`, `NukeMax_FlowBackwardWarp`, `NukeMax_FlowOcclusion`, `NukeMax_FlowVisualize`, `NukeMax_CleanPlateMerge`.

- **Custom type:** `FLOW_VECTOR` (B×2×H×W).
- **Inputs:** IMAGE batch (T frames), optional reference plate.
- **Outputs:** `FLOW_VECTOR`, warped IMAGE, occlusion MASK, RGB flow viz, clean-plate composite.
- **Use case:** temporal coherence for Wan/AnimateDiff; clean-plate generation for inpaint-anything plates that downstream Flux fills.

### Smart Edge Tools (`edges/`) — 4 nodes

`NukeMax_NormalAwareBlur`, `NukeMax_MatteDensityAdjust`, `NukeMax_SubPixelEdgeDetect`, `NukeMax_HairAwareChoke`.

- **Custom type:** `EDGE_MAP`.
- **Inputs:** IMAGE, optional NORMAL or MATTE.
- **Outputs:** IMAGE / MASK with edge-respecting filtering.
- **Use case:** clean compositing-grade edges before/after a diffusion pass — particularly hair where standard chokes destroy detail.

### Utilities (`utils/`) — 1 node

`UniversalRerouteMEC` — typed reroute node for the MEC type system. Keeps long graphs readable without forcing scalar collapse.

### EXR I/O (`io/`) — 3 nodes

`LoadEXRMEC`, `SaveEXRMEC`. (`EXRMetadataReaderMEC` merged into NukeMax EXR Metadata Reader Pro, D0.48; saved
workflows migrate on load.)

- **Custom type:** `MEC_EXR_METADATA`.
- **Inputs:** filepath, channel selection, optional metadata to embed on save.
- **Outputs:** IMAGE (with optional alpha / Z / multi-channel split), full EXR metadata dict.
- **Use case:** read multi-channel EXRs from Nuke / Blender renders, ingest as IMAGE batches for diffusion preprocessing, write back round-trip with metadata preserved.

**Shuffle Pass (NukeMax)** takes Read MultiPass's bundle (one frame), or CustomNodePacks' **Load Video (C2C)**
`exr_passes`. That one is a lazy bundle of every EXR layer over all the loaded frames, so Shuffle Pass gives the
chosen layer (depth, N, diffuse, ...) for the whole selection:
- raw float values, unclamped;
- layer names matched case-insensitively;
- a missing layer is black or refused, by `on_missing`.

### Render Passes (`passes/`) — 2 nodes

`MergeRenderPassesMEC`, `DepthOfFieldMaskMEC`.

- **Custom type:** `MEC_RENDER_PASSES`.
- **Inputs:** beauty + diffuse + specular + normal + depth IMAGEs, focus distance / aperture.
- **Outputs:** merged IMAGE, DoF MASK.
- **Use case:** bring 3D render passes into the diffusion graph; build per-region masks (in-focus subject vs out-of-focus background) for targeted inpainting.

### Plate Tools (`plate/`) — 4 nodes

`GrainMatchMEC`, `PlateStabilizerMEC`, `CleanPlateExtractorMEC`, `DifferenceMatteMEC`.

- **Inputs:** plate IMAGE, generated IMAGE, motion estimate.
- **Outputs:** grain-matched IMAGE, stabilised IMAGE batch, clean plate, difference MASK.
- **Use case:** make Flux/Qwen/Wan output composite cleanly into live-action plates — match grain, stabilise jitter, extract clean plates for set extension.

### Geometry Extensions (`geometry_ext/`) — 3 nodes

`DepthWarpMEC`, `NormalToCurvatureMEC`, `PositionPassSplitterMEC`.

- **Inputs:** DEPTH / NORMAL / POSITION IMAGEs.
- **Outputs:** warped IMAGE, curvature MASK, X/Y/Z split IMAGEs.
- **Use case:** turn a depth pass into camera-relative warps; convert normals into curvature masks for ControlNet conditioning; split P-pass for region masking.

### Metadata (`metadata/`) — 3 nodes

`MetadataWriterMEC`, `FrameRangeRouterMEC`, `ShotMetadataNodeMEC`.

- **Inputs:** IMAGE batch, key/value pairs, frame range spec.
- **Outputs:** IMAGE (with metadata attached), routed IMAGE batches per range, shot metadata bundle.
- **Use case:** keep shot codes, frame numbers, and scene/take info traveling with the tensors — pair with `ComfyUI-FolderIncrementer` for fully-versioned saves.

### Color (`color/`) — 2 nodes

`ColorSpaceConvertMEC`, `ExposureGradeMEC`. (`LUTApplyMEC` merged into NukeMax LUT Apply (.cube), D0.48; saved
workflows migrate on load with interpolation `linear (per channel)`, which gives the old result bit for bit.)

- **Inputs:** IMAGE, source/target color space, `.cube` LUT path, exposure / lift / gamma / gain.
- **Outputs:** color-managed IMAGE.
- **Use case:** convert sRGB ↔ ACEScg for diffusion (always do diffusion in linear/sRGB, then grade via LUT/exposure on the way out).

## Use in image/video generation pipelines (Flux / Qwen-Image / Wan / Z-Image / ERNIE-VL)

| Model family | Key bridges from this pack |
|---|---|
| **Flux** | `RotoToDiffusionGuidance` → ControlNet/inpaint conditioning. `FFTLatentMatch` for tile-seamless upscale. `GrainMatchMEC` for live-action composites. `ColorSpaceConvertMEC` + `NukeMax_LUTApply` to keep the look consistent. |
| **Qwen-Image** | Same pattern as Flux. Use `NormalToCurvatureMEC` outputs as ControlNet hints if a Qwen-compatible curvature ControlNet is loaded. |
| **Wan 2.x** | `FlowEstimate` + `FlowForwardWarp` give per-frame flow conditioning that can be wired into Wan-Animate or AnimateDiff temporal nodes. `AudioToCurve` + `AudioCFGModulate` for music-reactive video. `LoadEXRMEC` for video frame ingest from a renderer. `PlateStabilizerMEC` to denoise camera jitter before sampling. |
| **Z-Image** | Use the FFT and edge tools for refinement passes; same Flux-style ControlNet/inpaint bridges apply where Z-Image exposes them. |
| **GLM-Image** | The IMAGE outputs are model-agnostic and feed cleanly back into the GLM-Image sampler I2I path (via `denoise_strength`). |
| **ERNIE-VL** | Not directly applicable (LLM, not a sampler). The metadata nodes can still be useful for cataloguing ERNIE-VL described frames. |

The strict typing means a `MASK` produced by, for example, `RotoShapeRender` is a normal ComfyUI MASK and connects to any node that accepts MASK — only the *bundle* types (`ROTO_SHAPE`, `FFT_DATA`, `MATERIAL_PBR`, …) are pack-internal.

## Fixes 2026-10-24 (comp basics)

From an audit of the pack against Nuke's behaviour (the full list, with file and line for each finding, is in the
C2C workspace: `docs/evidence/L9.39/`):

- **Merge** follows Nuke's maths. The operation runs on alpha too, so `over` gives a + b(1 - a) where it used to
  give max(a, b). `minus` is now A - B, with the new `from` for B - A; `divide` is now A / B; `matte` is
  A·a + B(1 - a). The output takes B's format (A is resized to it), B's alpha is kept, nothing is clamped, and a
  connected mask no longer crashes. New: `invert_mask`, `conjoint_over`, `disjoint_over`, `geometric`.
  Workflows saved with `minus` or `divide` now get Nuke's result.
- **Premult / Unpremult** keep the alpha (`output` = rgba, the default; rgb for the old 3-channel result) and use
  the image's own alpha when no mask is connected. Not clamped.
- **Viewer** is an output node: it runs with nothing after it. `rgba` keeps alpha, luminance uses Rec.709 weights,
  M (`matte`) shows alpha as a red overlay. The IMAGE output is not clamped; only the preview is.
- **Color Space Convert (C2C):** sRGB -> ACEScg now uses the AP1 matrix (it was sRGB -> AP0), and alpha passes through.
- **Log2Lin** is Kodak Cineon (black / white / film gamma): code 1023 is about 13.5 linear, and it is not clamped.
- **LUTs:** `.3dl` (blue fastest) and `.spi3d` (indexed) tables are now read in the right order, so red and blue
  are no longer swapped. LUT Apply (C2C) keeps alpha.
- **ProRes / MP4 Write:** "MP4 (H.264)" writes real H.264 (it wrote MPEG-4 Part 2). 23.976 / 29.97 are exact
  rates. ProRes and H.264 are converted with the BT.709 matrix and tagged with it.
- **EXR:** channels are read by name (an R, G, B, Z render no longer gives Z as alpha). EXR Channel Router and Light
  Probe to EXR work through OpenImageIO.
- **HDR Tone Map:** new nodes start on their own settings (a preset overrides every setting). **STMap Identity /
  Invert** use pixel centres, like STMap Apply, so Identity -> Apply reproduces the image.

## Fixes 2026-10-24 (batch 2: linear float, Grade, Transform, channels)

- **No more hidden clamps.** About 40 colour operations clipped their result to 0-1 although the pack works in
  linear float: Multiply, Gamma, Invert, Dissolve, Keymix, Transform, Sharpen, Median, Add, Hue Shift, Despill,
  Defocus, Soften, Blur, Emboss, Bilateral, Z Defocus, Min/Max, Vignette, Channel Mixer, Reformat, Color Correct,
  Saturation, Glow, Erode/Dilate, the keyer's despilled colour, Shuffle, Pixel Aspect, Mocha warps, Grain Match, the
  flow warps and the sRGB / Rec.709 conversions. Values above 1 now survive. Mattes, masks and generators still clamp;
  use **Clamp** (or Grade's `white_clamp`) where you want 0-1. Exposure's `preserve_highlights` now defaults to on
  (older workflows keep the value they were saved with).
- **Grade** is Nuke's formula (`lift` was multiplied by `multiply` too). It has Nuke's `black_clamp` (on) and
  `white_clamp` (off), plus `reverse` (undo the grade) and `mix`. Gamma leaves values at or below 0 alone, and a mask
  of another size is resized instead of ignored.
- **Transform** no longer shears non-square frames when it rotates: a 30 px square rotated 45° on a 16:9 frame came
  out 58×32, now 42×42. Square frames give exactly the same result as before. New `invert`.
- **Shuffle:** `output` = rgba keeps the shuffled alpha in the image, and channels 5-8 (Ch4-Ch7) of multi-channel
  images can be picked. **Shuffle Latent** works on video latents (5-D) and keeps the noise mask; a wrong channel is
  an error instead of a silent clamp. **Copy** keeps B's channels beyond RGBA.
- **HDR Histogram** runs on its own (output node), `rgb` really shows R, G and B (it showed red only), and
  `axis = stops` plots exposure in stops around 18% grey over `stops_range`.
- **Mocha Invert Track** for corner pins is the real stabilising homography (it was a point reflection), and the
  corner-pin warp samples pixel centres (it was up to half a pixel off). The Mocha nodes no longer fail to import
  when the server is not up yet.
- **EXR Sequence Save with passes** writes each frame's own image as R, G, B, A next to the passes, uses per-frame
  passes by frame, and writes half floats when `oiio_bit_depth` is 16f.
- **Latent Frequency Match** works on video latents.

## Tests

The test suite stays on the developer's machine and is not in this repository (owner rule 2026-10-23). CI boots
ComfyUI with this pack and fails on an import failure, no registered node, or a traceback from the pack
(`.github/c2c_boot_check.py`).

## Notes

- `types_io.py` intentionally exposes empty mappings; types are registered by their owning category modules.
- Serialize / Deserialize (fixed 2026-11-03): every custom type round-trips through workflow JSON, including Deep
  Image and the Mocha track, lens and project types. Before, their Deserialize nodes always failed.
- Transform (fixed 2026-11-03): a rotation with a centre, skew or per-axis scale set now rotates the picture. Before,
  it squashed the picture, collapsing it entirely at 45 degrees. With only a centre set, the result equals the plain
  path.
- Transform keyframes (new 2026-12-07): the optional `keyframes` input animates any Transform value over the batch,
  e.g. `{"translate_x": {"0": 0, "24": 200}}`, with linear / smooth / constant interpolation. Motion blur then
  follows the real move between frames. Empty (the default) gives exactly the old output.
- CornerPin keyframes (new 2026-12-07): the same optional `keyframes` input on CornerPin animates any of the 16 corner
  values (`to1_x`..`to4_y`, `from1_x`..`from4_y`). Empty (the default) gives exactly the old output.
- Keyframe checks (2026-12-07): keyframe values must be finite and inside each widget's range; NaN/Inf or
  out-of-range values stop with a message naming the key and frame. A CornerPin whose four corners collapse (three
  in a line, or two on top of each other) now stops with an error instead of producing a broken warp.
- Mocha transform tracks (fixed 2026-11-04): Apply Tracking moves the insert with the track (it moved it the opposite
  way), so Invert Track + Apply Tracking now stabilises a transform track as it already did for corner pins. The
  output mask shows where the warp has picture (it was all white), and an output size different from the source is
  handled. A track longer or shorter than the plate is used frame for frame and holds its last frame (it was
  stretched in time). Apply Lens with zero distortion leaves the image unchanged (the border was darkened).
- Text (fixed 2026-11-04) no longer clamps the plate, so a slate on an EXR keeps its highlights and negative values.
- Median (fixed 2026-11-04) works one frame at a time in row strips, so large sizes on HD/4K plates no longer run out
  of memory (size 8 on one 1080p frame needed about 7 GB). The result is unchanged.
- Median temporal denoise (2026-12-05, opt-in): `temporal_mode` median/mean combines up to 4 frames on each side,
  aligned to the current frame by optical flow (`motion_compensate`), with a `temporal_threshold` ghost guard and a
  `spatial` switch for temporal-only use. Defaults (off) give the old output exactly. On a synthetic 1 px/frame pan
  the aligned 3-frame median cut the noise error from 0.050 to 0.041 (0.047 without alignment); not tested on real plates.
- Merge screen (fixed 2026-11-04) follows Foundry's formula exactly: A+B-AB only where both A and B lie between 0
  and 1, otherwise the larger one. Negative (footroom) values used to blend.
- Sharpen and Median (fixed 2026-11-04) run on images smaller than their size (they raised a padding error).
  The same fix now covers every NukeMax filter that mirrors the image edge (2026-11-05): blurs, edge detect,
  flow, relight, plate tools and the rest repeat the edge where the image is too small to mirror.
- 2026-11-05: Corner Pin, and HistEQ in `clahe` mode, stop with an install message when opencv is missing (they
  returned the input, or ran global equalisation, without a word). Vignette with a negative amount no longer
  pulls values above 1.0 down. The Mocha file nodes re-run when the file is re-exported under the same name.
  HDR Exposure Blend's Laplacian Pyramid no longer leaks colour between channels.
- HDR Color Correct, Expand Dynamic Range, Tone Map, Shadow/Highlight Recovery and Highlight Synthesis
  (fixed 2026-11-05) leave alpha alone on an RGBA image (for example from Multipass Read in `rgba` mode).
  Before, exposure +1 doubled the alpha, and the tone map and saturation changed it too.
- Mocha Apply Tracking / Apply Lens and Defocus (fixed 2026-11-05) take half-precision images, and build their
  sampling grids and kernel on the image's device (a GPU image failed; the GPU case is not yet run here).
  Text's `size` works without Arial installed (most Linux systems ignored it).
- Difference and ZDefocus (fixed 2026-11-05) explain mismatched frame counts (same count, or one frame on one
  side); HDR Exposure Blend explains brackets of different sizes. Both used to fail with a raw tensor error.
- Contact Sheet has a new `tile_scale` input (last; 1.0 = as before) and stops with a message when the sheet does
  not fit in free memory. Mocha Apply Tracking: an output size of 0 uses the track's canvas, and a different
  size is reported in the log (the pins are in canvas pixels).
- HDR Histogram (2026-11-05) measures one frame at a time: same scope and numbers, much less memory
  (24 frames of 960x540: 748 MB extra before, 26 MB now).
- Defocus (2026-11-05) uses an FFT for sizes from 16: same picture, size 128 on a 1080p frame in 0.06 s (was 11.2 s, measured on this CPU).
- Mocha file nodes (2026-11-05): on a server reachable from other machines (`--listen`), the file must be inside
  the C2C media roots (input, output, temp, or a folder in `C2C_MEDIA_ROOTS` / `c2c_media_roots.txt`), as for
  C2C Load Video. A local server reads any path, as before.
- Constant and Text colours (fixed 2026-11-04): a mistyped hex colour such as `#ff00zz` now stops with a message.
  It used to turn black (or white) without a word.
- Deserialize (fixed 2026-11-04) refuses a payload of another type and names the node to use.
- Dissolve and Keymix (fixed 2026-11-04) accept an RGB B under an RGBA A (the missing alpha counts as 1). Different
  frame counts now get a plain message; a still plate with an animated mask still works. Grade's mask gets the
  same frame check.
- RGBA input (fixed 2026-11-06): Compute Optical Flow, Hair-Aware Choke, Sub-Pixel Edge Detect, Material
  Decomposer and Light Probe Estimator use the colour channels and no longer crash on an image with alpha.
- One-frame clips (fixed 2026-11-06): with no frame pair there is no motion, so the flow warps return the image
  unchanged and Flow Visualize / Occlusion Mask give one frame instead of none (the warps used to crash).
- Deep Flatten (fixed 2026-11-06) keeps HDR colour (a 3.0 pixel used to flatten to 1.0); only alpha is limited
  to 0..1. Clean Plate Extractor: a pixel masked out in every frame now takes the first frame's value, as
  documented, instead of turning infinite.
- Roto and Mocha shapes render about 900x faster (2026-11-07): a 1080p frame took 29-45 s on the CPU and now takes
  0.03-0.05 s, with the same mask values (checked against the old code on random, self-intersecting and off-canvas
  shapes, open and closed, every feather mode).
- Editors (Roto, and every panel built on the shared C2C UI): Ctrl+Shift+Z redoes again; Caps Lock no longer breaks
  Ctrl+Z (2026-11-07).
- Very small images (fixed 2026-11-06): an image 1, 3 or 4 pixels tall is no longer mistaken for channels-first data
  (FFT Texture Synthesis returned the wrong channel count; Hair-Aware Choke and Normal-Aware Edge Blur crashed).
- All temporal nodes operate batch-first (B = T), no per-frame Python loops in the hot path.
- Dual-output convention: where a node has both a classical VFX output and an AI-consumable output, the classical socket comes first (left) and the AI one after it. A registry test checks the order, that no output mixes two types (such as IMAGE,LATENT) and that output names match the outputs. The keyers have no AI-side output yet.
- Works inside subgraphs: each node's run status and plain-English error, NkScript copy / paste and the Mocha file drop all follow nodes that live inside (nested) subgraphs.
- NkScript (Ctrl+Shift+C / V, NkScript Parse / Serialize) reads braced values as Nuke does: numbers are a list, words are text. It also took over ComfyUI-CustomNodePacks' TCL Parse / Serialize: saved ones load as the NkScript nodes.
- EXR Sequence Read / Write took over ComfyUI-CustomNodePacks' Load / Save EXR: `single_file` on Read and `file_path` on Write run that engine unchanged. That is OpenImageIO first, named AOV channels, compression, metadata, an alpha channel and an `info_json` output. Saved ones load as these nodes and write the same files (only OpenImageIO's write time stamp differs).

## Keying and warp nodes from ComfyUI_Detonate (2026-12-02)

Six nodes ported from ComfyUI_Detonate (MIT; see NOTICE.md). Each one was checked against the original Detonate code on the same inputs:

- **Cryptomatte**: pick objects by name from a Cryptomatte EXR (`exr_path`); outputs a MASK, an IMAGE of the matte and the manifest names. Optional `wildcards` (names like `tree_*`, `-name` removes) and `pick_points` (`x,y; x,y` pixels: the object with most coverage there is added).
- **Edge Defringe**: removes coloured fringes on matte edges (Erode Matte / Color Suppress / Premult Fix / All); takes a separate `alpha` MASK for images without alpha.
- **Trimap Generate**: builds a foreground / unknown / background trimap from a mask for matting.
- **Color Key**: keys a chosen colour into a mask, with tolerance and feather.
- **GridWarp**: warps an image by moving grid points (JSON offsets); invalid JSON gives a plain error.
- **IDisplace**: displaces pixels by a displacement map (Clamp / Wrap / Black edges).

## Clip repair, lens distortion, matte and keyer options (2026-12-02)

- **Clip Repair** (from ComfyUI-OCIO, Apache-2.0): rebuilds clipped highlights of a plate from a reconstruction, with optional shadow handling and level matching.
- **Lens Distortion** (from radiance, GPL-3.0): applies or removes a k1/k2 lens model, with padding modes and an ST-map output.
- **Matte Density Adjust** gained `erode_dilate`, `blur`, `black_point` and `white_point` (from Detonate's Matte Control). Their defaults leave saved workflows' output unchanged.
- **Keyer** gained `refine` (off / guided filter), `refine_radius` and `refine_eps` (from radiance's Linear Matting) for cleaner hair edges. Default off = unchanged.

## Lens and optics looks (2026-12-02)

Ported from radiance (GPL-3.0), ComfyUI-ER-VFX-Nodepack (MIT) and ComfyUI_Detonate (MIT); each one was checked against its original on the same inputs. All six keep the alpha channel.

- **Chromatic Aberration**: radial colour fringing, add or remove.
- **Anamorphic Streaks**: horizontal / vertical / cross streaks from bright highlights.
- **Lens Flare**: one flare from widgets, up to 3 more via `extra_flares_json`; `blend` screen (default) or add (linear / HDR plates).
- **Lens Dirt**: procedural lens dirt lit by the image's highlights, or a scanned plate via `dirt_texture`.
- **Lens Blur**: disc or N-blade bokeh with optional colour fringe.
- **Grain**: generate film / digital / organic / halftone grain with a fixed seed (use Grain Match to copy a plate's grain).

## Grading and colour files (2026-12-02)

Ported from radiance (GPL-3.0), NKD-Basic-Tools (GPL-3.0) and ComfyUI_Detonate (MIT); each one was checked against its original.

- **CDL Read / CDL Write**: read and write ASC CDL files (.cdl / .cc / .ccc). CDL Read's slope / offset / power / saturation outputs wire straight into OCIO CDL Transform. Writes go only into ComfyUI's output folder.
- **Gradient Map**: map luminance through a colour ramp.
- **Color Warp**: hue / saturation / lightness shifts, or a full colour mesh via `mesh_json`; can save the result as a .cube LUT in the output folder.
- **Bit-Depth Degrade**: quantise to a lower bit depth with none / triangular / Floyd-Steinberg dither and a fixed `seed`.
- **LUT Apply** gained `lut_file_b`, `blend_factor` and `blend_mode` (Linear / Luminosity / Saturation / Hue) to blend two LUTs. With `lut_file_b` = none the output is unchanged.
- **Hue Correct** gained HSV controls (`hsv_hue`, `hsv_saturation`, `hsv_value`, `hsv_range`, `hsv_softness`, `hsv_preserve_luminance`). At their defaults the output is unchanged; changing value clips V to 1, so it is not HDR-safe.

## Depth merge, field / path blur, colour and merge options (2026-12-02)

Ported from ComfyUI_Detonate (MIT), NKD-Basic-Tools (GPL-3.0) and ComfyUI-ER-VFX-Nodepack (MIT); each one was checked against its original.

- **ZMerge**: merge two images by depth, from an image channel or from `depth_a` / `depth_b` MASK inputs; `larger_is_closer` for disparity maps; outputs the merged depth too. It stops with a clear message when no depth is connected.
- **Field Blur**: blur strength set by pins across the frame (JSON); optional protect mask.
- **Path Blur**: motion blur along drawn strokes (JSON), with per-point speed; optional protect mask.
- **Color Correct** gained `temperature`, `hue` and `tone_wheels`.
- **Merge** gained `stack_1`..`stack_4` and `stack_params` to stack up to four more layers over the result.
- **Contact Sheet** gained `labels` and `title` for labelled wedge sheets.

The new inputs on existing nodes leave saved workflows' output unchanged at their defaults.

## Light wrap, time offset, retime and grading upgrades (2026-12-02)

- **Light Wrap** (from radiance, GPL-3.0): wraps background light onto the foreground edge; outputs the composite, the wrapped foreground, the wrap alone and alpha.
  New 2026-12-07: optional `edge_extend` (pixels, default 0 = off) decontaminates soft alpha edges by spreading core colour outward, removing green/blue backing fringe; alpha is unchanged.
- **Time Offset**: shift a clip by N frames with hold / loop / black ends, optionally reversed.
- **Retime**: change speed over a frame range with nearest, blend or motion (optical-flow) frames; no model download.
  New 2026-12-10: optional `timewarp_curve` ("output:input" keys, e.g. `0:0,4:2,9:9`) retimes with a TimeWarp curve; frames before the first key hold; empty keeps the old output bit for bit. Keys that are not finite numbers, or a last key above 100,000 output frames, give a plain error.
- **Grade** gained per-channel `*_rgba` values ("r g b a", "r,g,b,a" or one number); empty keeps the old behaviour.
- **Color Correct** gained shadows / midtones / highlights rows (saturation, contrast, gamma, gain, offset) with `shadows_end` and `highlights_start`; defaults leave the output unchanged.
- **Glow** threshold now goes up to 1000 for HDR plates (it was capped at 1.0, and values near 1 over-amplified the glow).

## Roto editor, viewers and shortcuts (2026-12-02)

- **Roto editor**: drag the bezier tangent handles (Alt breaks the symmetry, Shift keeps them straight); click a segment to insert a point without changing the curve; the Delete tool, Delete / Backspace and right-click delete points; wheel zooms at the cursor, middle-drag or Space-drag pans, double-click fits; + / − frame buttons; undo stays on the current frame. Frames may have different point counts.
- **Viewer Pro**: keys while the picture has focus - R / G / B / A / L channels (press again for full colour), Space play, Left / Right step, F fit, H 1:1, comma / period exposure ±0.25 stops, slash resets exposure / gamma / gain; drag the wipe line directly in split compare.
- **Viewer**: large frames fit the panel and the pixel probe reads the right coordinates.
- **NkScript copy / paste** (Ctrl+Shift+C / V) no longer fires while typing in a text field.

## Viewer pixel readout (2026-12-08)

NukeMax Viewer has a new `readout` text output (slot 1, after `image`). It reports the unclipped scene-linear values of the input, before gain, gamma and channel isolation:
- `probe_x` / `probe_y` set to -1 (the default): whole-frame min / mean / max per channel.
- A probe position: that pixel, or min / mean / max of a box when `probe_radius` > 0. `probe_frame` picks the frame.

The `image` output and existing inputs are unchanged. The readout is not shown on the node panel; connect it to a text display node.

## Viewer panel fits its slot in Nodes 2.0 (2026-12-10)

On recent frontends (seen on 1.61.13) with Nodes 2.0, the NukeMax Viewer channel bar covered the `probe_frame` row and the readout strip covered the status line. The panel now stays inside its own slot, and the picture takes the height that is left. In Nodes 2.0 the picture area is smaller than before (about 120 px instead of 200 px high on a 380 px wide node). Inputs, outputs and saved workflows are unchanged.

## LUT Apply (.cube) absorbs LUT Apply (C2C) (2026-12-09)

Saved workflows with the old LUT Apply (C2C) (`LUTApplyMEC`) load as NukeMax LUT Apply (.cube) with interpolation `linear (per channel)` (the old maths, bit for bit): the .cube path moves to `native_lut_path`, `strength` becomes `mix`, links are kept. A `lut_path` that was fed by a link keeps working.

## Plate Stabilizer: reference frame and T/R/S (2026-12-09)

`PlateStabilizerMEC` has four new optional inputs, added after the old ones:
- `reference_frame`: in `lock_to_first` mode, every frame is pinned to this frame instead of frame 0 (clamped to the clip). `smooth` mode gives the same result for any value.
- `stabilize_translate` / `stabilize_rotate` / `stabilize_scale`: choose which parts of the motion are removed, like Nuke Stabilize T / R / S. Rotation and scale are taken about the image centre.

`info_json` from these paths also lists each frame's 2x3 correction matrix. With the defaults (frame 0, all three on) the output is unchanged.

## Video load, HDR blend and writer fixes (2026-12-14, L9.111)

- **Video Sequence Load**: in `range` mode only the requested frames are converted to float (decoding stops after
  `last_frame`), so a short range of a long or 4K clip no longer holds the whole clip in RAM. An empty range now
  gives a clear message (first_frame past the end, or last_frame before first_frame) instead of a raw numpy error,
  the reported `last_frame` is clamped to the frames really loaded, Stop is honoured while decoding, and the file is
  closed even when decoding fails. Valid ranges return the same frames as before.
- **HDR Exposure Blend**: Laplacian Pyramid accepts RGBA brackets; brackets with different channel counts get a
  clear error; Stop is honoured per frame (also in the HDR scope).
- **ProRes Save** closes the .mov on an encode error; **EXR Sequence Save** honours Stop per frame.

## Example workflow

`example_workflows/master_workflow.json`: EXR plate -> optical flow -> clean plate -> stabilise -> grain match -> EXR write. It uses only ComfyUI core and NukeMax nodes (EXR Sequence Read / Write), so it loads without any other pack (re-saved 2026-10-31; it used to need ComfyUI-CustomNodePacks' old Load / Save EXR).

## Fix 2026-12-10: settings read fresh, video tags that are not UTF-8

- C2C settings: two quick saves of the settings file that carry the same file time are both picked up, instead of the first one sticking.
- Video reading: a file whose title or other tags are not UTF-8 loads instead of failing, also with PyAV 19. ProRes colour tags are kept on PyAV 19.

## Shared editor window and text size (2026-12-11)

- The shared C2C interface files match ComfyUI-CustomNodePacks again: the smallest labels are 11 px instead of 10 px (chart ticks, help badge, chips).
- The shared editor window can now belong to a node: Cancel puts the old values back, Save is one undo step, and a node deleted while the window is open is reported instead of written. No node of this pack uses that yet. Saved workflows are unchanged.

## License

GPL-3.0 (see `LICENSE`).

Relicensed from Apache-2.0 on 2026-09-19: the `NukeMax/HDR` family is a
port of [radiance](https://github.com/fxtdstudios/radiance), which
declares GPL-3.0. See `NOTICE.md` for the full provenance of every ported
family.

## Vendored engine (2026-11-02)

`nukemax/vendor/c2c_core` is the C2C shared media engine (CustomNodePacks, Apache-2.0), copied byte for byte and
kept equal by the workspace sync and the pre-push gate. NukeMax's coming Read EXR Pro and the readers after it use it
for EXR, sequences, passes and safe server paths, the same engine as Load Video (C2C) and the MiniMax Suite (Rev 3
Part 19). Nothing changes for existing nodes. See `nukemax/vendor/VENDORED.md` and `NOTICE.md`.

## NukeMax Read EXR Pro (2026-11-02)

A production EXR reader (Rev 3 Part 19.4), not a typed path.

**Picking the file**
- *Upload EXR…*: one file, or every frame of a sequence (multi-select). The content is checked (EXR magic number),
  the name is cleaned, and the files are stored in `input/nukemax_exr/` as one batch.
  - An identical file is reused.
  - When a name is taken by a DIFFERENT file, the whole batch gets a version before the frame number
    (`shot_1.1001.exr`, `shot_1.1002.exr` …): a re-uploaded sequence stays a sequence, and nothing is overwritten.
- `mode`: *file*, *sequence* (the whole sequence from any one of its frames, with `frame_range` such as
  `1001-1100`), or *server path*. A server path is held to the C2C media roots when other machines can reach this
  server.
- `layer`: `auto` (RGB(A)) or a layer name.

**Outputs**
- scene-linear float, never clamped;
- the alpha as a MASK;
- every layer as `passes` for NukeMax Shuffle Pass;
- `metadata`: header, layers, sequence and value range;
- a preview made on the server, since browsers do not show EXR.

A changed file or sequence member re-runs the node.

It runs on the vendored C2C media engine, so it reads EXR exactly as Load Video (C2C) does.

**NukeMax EXR Metadata Reader Pro** (Part 19.5) reads an EXR's headers without decoding a pixel.
- Outputs: size, data and display windows, channels with their types, compression, parts, bit depth, colour
  information and timecode, as separate values and as JSON.
- A summary is shown on the node.

**NukeMax EXR Pass Reader** (Part 19.6) loads a multipart / multilayer EXR or its sequence.
- Outputs: the beauty, every pass as one bundle (NukeMax Shuffle Pass takes any of them), the pass names, and up to
  four named passes as their own outputs (`pass_1`…`pass_4`). Each is decoded only when named.

For uploaded files, every output names the input-relative file, never this machine's path.

## NukeMax Write EXR Pro (2026-11-02)

A safe EXR writer (Part 19.7). It takes the image (one frame or a sequence), an optional alpha, an optional pass bundle
(from Read EXR Pro or EXR Pass Reader) and optional metadata.

- **Never a silent overwrite.** By default every write goes into a new `name_v###/` folder and never touches an
  earlier version. With plain names, a write that would replace a file is refused and names the file; `overwrite`
  must be turned on to replace files.
- **Atomic.** A new version is written into a hidden folder and renamed into place whole. A replaced file is written
  beside the old one and renamed over it. A failed or interrupted write leaves no half version and no half file.
- **Formats:** half or float. Data passes (depth, position, normal, motion …) stay 32-bit float when the beauty is
  half. Values above 65504 cannot be stored in half; they are counted and reported, never hidden. Every OpenEXR
  compression is available, in single part (layers as channels) or multipart (one part per layer).
- **Frames:** `frame_start` + `padding`, `name.####.exr` or `name_####.exr`, or an explicit mapping
  (`1001-1010, 1020`, `1001-1019x2`).
- **Colour:** an optional OCIO conversion of the colour channels (data passes are never converted). The colour space
  is written in the header; OpenImageIO 3 stores its own interop id in `oiio:ColorSpace`, so the exact name is also
  kept in `nukemax:colourSpace`.
- **Metadata:** the source header (camera, owner, custom keys) is carried over; the frame rate comes from the
  metadata or the `fps` input.
- **Proof:** a manifest (files, frames, SHA-256, channels, colour, source) is returned and written as
  `<name>.manifest.json`. The node re-opens every file it wrote, checks its hash, and lists exactly those files on
  the node.

A relative `output_dir` lives inside ComfyUI's output folder. An absolute folder follows the readers' rule: any folder
on a server that only listens on this machine, only the C2C media roots on a server reachable from other machines.

## NukeMax Read (2026-11-02)

One reader for stills, numbered sequences and video (Part 19.8 / 19.9), on the same engine as Read EXR Pro.

- **Formats:** EXR, DPX, TIFF, PNG, JPEG, HDR, TGA, BMP, WebP, and the video containers PyAV opens (MOV, MP4, MKV,
  WebM, AVI, MXF). 16-bit TIFF / DPX keep their precision; EXR keeps values above 1.0, its alpha and its passes.
- **Sequences:** detected from one frame you pick, or written as a pattern (`shot.####.exr`, `shot.%04d.dpx`,
  `shot.$F4.png`). A frame range with a step (`1001-1100`, `1001-1100x2`) and a frame shift are available.
  - A gap is refused by default, naming the frame. You can choose to fill it black, hold the previous frame, use the
    nearest frame, or skip it.
  - A range reaching past the ends holds, goes black, loops, bounces or is refused.
- **Video:** frames count from 0, as Load Video (C2C) does. The `audio` output carries the clip's sound for the frames
  read (silence for stills and sequences).
- **Frame numbers:** `frame_numbers` gives them as a range string (`1001-1003, 1005-1007x2`). Write EXR Pro's
  `frame_numbers` reads that string, so the numbering survives a read → write round trip.
- **On the node:** a contact sheet of the range with frame numbers (one preview for a still), and the upload status.
- **Upload media…** takes one file, every frame of a sequence or a video. Files are streamed to disk, checked by their
  content and stored in `input/nukemax_media/`. A different file with the same name becomes a new version, never an
  overwrite. A server path is held to the C2C media roots on a server reachable from other machines.
- Optional OCIO conversion on read (`colour_space` → `convert_to`).

## NukeMax Write (2026-11-02)

One writer for stills, numbered sequences and movies (Part 19.8). It uses the same safety rules as Write EXR Pro:
versioned by default, never a silent overwrite, atomic, a manifest with SHA-256, and the exact files listed on the
node.

- **Formats:** only the ones this machine can write are offered.
  - Stills and sequences: EXR (handed to Write EXR Pro), DPX 8/10/12/16-bit, TIFF 8/16-bit or 32-bit float
    (none / lzw / zip), PNG 8/16-bit, JPEG with a quality setting.
  - Movies: ProRes 422 HQ (.mov), H.264 (.mp4), FFV1 lossless (.mkv). DNxHR, HEVC and ProRes 4444 will follow once
    the shared C2C writer supports them.
- **Honest output:** values outside 0..1 are clipped for the integer formats, and the clipped count is reported.
  JPEG and the movie codecs have no alpha; the node says so rather than dropping it silently. An odd size for H.264 or
  ProRes is refused in words.
- **Numbering:** `frame_start` + `padding`, or a mapping (connect NukeMax Read's `frame_numbers`). `frame_range`
  writes only a subset.
- **Movies:** the `audio` input is muxed in (connect NukeMax Read's `audio` to keep a clip's sound). The rate is exact
  (23.976 = 24000/1001). A new version is a new file, `name_v###.mov`.
- Optional OCIO conversion before writing; the colour space is recorded.

## NukeMax OCIO Config Manager (2026-11-02)

One active OCIO config for the graph (Part 19.10). Connect its `ocio_config` to any NukeMax OCIO node (Color
Transform, Display, Log Convert, Look Transform, Config Info): it wins over that node's own config choice, and the
node says so on its `config` field.

- **Sources:** the built-in ACES configs, `$OCIO`, a config in `models/ocio_configs/`, or any `.ocio` file
  (`config_file`).
- **Report** (on the node and as JSON): source, OCIO version, working space (role `scene_linear`), roles, colour
  spaces, displays and views, looks, the LUT formats this OCIO reads, and **missing LUTs**. Every colour space's and
  look's transforms are checked against the config's search path.
- **Reload:** a config edited on disk is read again on the next run, with no restart. "Reload config" empties the
  cache for every OCIO node.
- **Pick colour space…** on the OCIO nodes and on Read / Write lists the colour spaces (by family), roles,
  displays, views and looks of the node's own config, never a fixed list. The fields stay text, so a saved workflow
  keeps its values and a name from a show config is never refused.

All NukeMax OCIO nodes now load configs through this one cache.

## NukeMax OCIO Read / OCIO Write (2026-11-02)

Colour-managed I/O on NukeMax Read / Write and the OCIO Config Manager (Part 19.10).

- **OCIO Read** reads stills, sequences and video into the working space.
  - The source space is, in order: what you type; a space the file itself declares (NukeMax's own tag, or an EXR's
    colour space); or the config's file rules. The metadata says which one was used.
  - The working space is the one you type, or the config's `scene_linear` role.
  - Alpha is kept. Passes stay as stored, and the metadata says so.
  - The native `video` output carries the clip in its source space with its sound, for ComfyUI's own video nodes.
- **OCIO Write** writes an IMAGE or a native VIDEO (its frames, sound, rate and alpha).
  - It converts from the working space (or the input space you type) to the output space you type, or else to the
    config's file rule for that format. Then NukeMax Write writes it.
  - The config, both spaces and how each was chosen are recorded in the manifest sidecar.
- Measured live: an sRGB PNG read into ACEScg and written back matches the source to within 6e-8.

## Gamut matrices match OCIO (2026-11-11, L9.187)

Gamut conversion (`NukeMax/Color` gamut node, log-curve plates) adapted every gamut with Bradford. OCIO's ACES
configs, following the camera vendors' IDTs, use CAT02 for ARRI Wide Gamut 3 / 4, Sony S-Gamut3 / .Cine, DaVinci
Wide Gamut and Blackmagic Gen5, so those matrices were 4-5e-3 off what Nuke / OCIO compute. Each gamut now uses the
adaptation OCIO uses, through the ACES white:
- every pair of the 13 gamuts with an OCIO counterpart matches it to 1e-6;
- Bradford-only pairs are unchanged;
- Canon Cinema Gamut D55 still differs, because OCIO uses Canon's own matrix.

## Float / HDR path (2026-11-02)

Every NukeMax image node that runs without a model was measured on an HDR ramp (−0.5 … 4.0), looking for clamps to
0..1 and 8-bit hops (Part 19.11; the table is in the C2C workspace, `docs/evidence/L9.80/HDR_AUDIT.md`).

- **Fixed:**
  - Corner Pin and Bilateral no longer pass the image through 8-bit; highlights, negatives and precision survive.
  - Levels has a `clamp` toggle. On (the default) is the classic behaviour; off keeps HDR and negatives. Whites can be
    set above 1.0.
  - FFT Texture Synthesis keeps the example's own range.
- **Clamping on purpose:**
  - Grade's `black_clamp` (on by default, as in Nuke) and `white_clamp` (off).
  - Keyers, display transforms, tone mapping, posterize and ST maps output 0..1 by definition.
  - Hue Shift works in HSV, which has no negative values.
- **Measured live:** Read EXR Pro → Levels (clamp off) → Corner Pin → Bilateral → Write EXR Pro (float) keeps 3, 6
  and 9 exactly.
- **Stock ComfyUI:** VAE Decode clamps to 0..1 (`comfy/sd.py`), and Save / Preview Image write 8-bit. Use Write EXR
  Pro or NukeMax Write to keep float.

## NukeMax Viewer Pro (2026-11-02)

A viewer on the node (Part 19.12). **It views; it never processes.** Its output is its input, untouched. Exposure,
gamma, gain, channel and display change only what you see; they are saved with the workflow but never sent to the
graph. To bake a view into the output, press **Apply view to output**: it copies exposure, gamma and gain into the
node's inputs and turns `apply_view_adjustment` on. The panel says VIEW ONLY or APPLIED.

- **View:** Fit, 1:1 (one source pixel per screen pixel), zoom (wheel at the cursor), pan (drag), double-click to fit.
- **Channels:** RGB, R, G, B, A, luma. Alpha is shown over a checkerboard.
- **Adjust the view:** exposure in stops, gamma, gain; the display is sRGB or raw.
- **Exact values:** hovering shows the proxy value; a click returns the exact full-resolution value (HDR and
  negatives included).
- **Timeline:** first / previous / play / next / last, loop and scrub, with frame number, timecode, fps and duration.
  Frame numbers come from NukeMax Read or Read EXR Pro.
- **Frame info:** size, peak and floor values, and how many pixels are above 1.0 or below 0.
- **Performance:**
  - It writes float16 proxies (long side ≤ 960) and the full-resolution frames (for exact values) to ComfyUI's temp
    folder.
  - A disk budget (`NUKEMAX_VIEWER_CACHE_MB`, default 2048) removes the oldest stores first.
  - The browser keeps at most 64 frames.
- **Measure** (all of it view only):
  - Scopes: histogram, luma waveform, RGB parade, vectorscope, and the exposure distribution in stops from 18 % grey.
    Opening a scope makes room for it instead of shrinking the picture.
  - **False colour:** scene-linear luma in stops, nine bands, legend shown.
  - **Zebra:** stripes where the displayed value reaches 95 %.
  - **Focus peaking:** marks stay visible below 100 %.
  - **Shift-drag** a region: exact full-resolution min / max / mean, and the pixels above 1.0 and below 0.
  - Under the picture: peak luma, its stops over 18 % grey, the share above 1.0 and below 0, and the mean.
- **Compare** (connect `image_b`): A, B, A | B wipe (divider position adjustable), difference, difference heatmap
  (scaled to its own maximum, which is shown), blink.
- **EXR layers** (connect Read EXR Pro's `passes`): pick any layer to view (up to 8).
- **EXR inspector:** source, kind, size, data and display windows, compression, bit depth, colour, fps, every layer's
  channels and types, and the file header.
- **Sound** (connect a native `video`, or `audio`): it plays with the timeline, follows scrubbing, and can be muted.
- **OCIO Player:** the display picker lists the active config's displays and views. OCIO bakes the chosen one into a
  33³ LUT behind a log2 shaper (−12 … +12 stops), and the panel applies it. At 18 % grey it matches OCIO's own
  processor to 1e-4.

The older **Viewer (NukeMax)** is unchanged: its output carries its gain / gamma / channel. Use Viewer Pro when the
output must stay the input.

## NukeMax Handoff (Nuke / Resolve) (2026-11-03)

Hands rendered outputs to Nuke and DaVinci Resolve (Part 19.16). Writing an EXR is not a finished handoff: the node
first re-checks every file each writer manifest names (size and SHA-256). A changed or missing file stops it, named in
words, before anything is written.

- **Inputs:** up to four writer manifests (Write EXR Pro, Write, OCIO Write), the `ocio_config` socket, and shot facts
  (project, sequence, shot, artist, notes).
- **Package:** `nukemax_handoff/<name>_handoff_v###/`, versioned and written atomically.
  - `handoff.json`: for each output, its kind, pattern, frame range, fps, size, channels, pixel type, compression,
    colour interpretation and OCIO config. Also the shot facts and the tool versions.
  - `<name>.nk`: a Nuke script. The Root sets the frame range, fps, format and OCIO colour management (a built-in
    `ocio://` config needs Nuke 15 or later); there is one Read per output, with its colorspace.
  - `<name>.otio`: an OpenTimelineIO timeline. Resolve imports it with File > Import > Timeline.
  - `contact_sheet.png`: the first, middle and last frame of each output, read back from disk.
  - `ocio/`: a file-based OCIO config and its LUT folders, copied.
  - `README.txt`.
- **Shot context (2026-12-10):** connect Shot Metadata Reader (C2C) `shot_context` to fill the empty shot facts from a
  `shot.json` and record the shot's resolution, frame rate, frame range and version. Typed facts win. The reader has
  `resolution_preset` (HD, UHD, DCI 2K / 4K, PAL, NTSC ...) and `fps_preset` (exact rates: 23.976 = 24000/1001). They
  override the file; the default, "from shot.json", keeps it. Nothing is resized or retimed: these are recorded facts.
  An unreadable `fps` or frame number stops with the field and the file named; an unreadable size or version is left
  out, logged, and listed under `warnings` in the shot context. `fps` may also be written as `"24000/1001"`.
- **Checked here:** the `.otio` loads in OpenTimelineIO 0.18. The `.nk` has been checked for structure, but not yet
  opened in Nuke.

**Versions and ComfyUI's cache.** By default ComfyUI 0.39 re-runs every node on each queue: its RAM-pressure cache drops
the previous run's results. A versioned writer (Write EXR Pro, Write, Handoff) therefore writes a new version every
time you queue, as ComfyUI's own Save Image saves a new file. To reuse unchanged results, start ComfyUI with
`--cache-classic`. To replace instead of versioning, set `versioning` to plain names and turn `overwrite` on.

## Fixes 2026-11-02 (status line)

- A NukeMax node with no preview kept "running…" after the run. It now shows how long it ran.

## Fixes 2026-11-02 (saved widget values)

- On frontend 1.53, four NukeMax nodes (Audio Drive Mask, Audio Drive Schedule, PAR Resqueeze and the new Write EXR
  Pro) lost or shifted a widget value on every save → load and on Convert to Subgraph.
  - Cause: the status line under every NukeMax node was saved as an extra value. On a node with exactly one
    connection-only text input, that extra value made the frontend take the workflow for an old format and drop a
    real value.
  - Fixed: the status line is no longer saved, and a workflow saved before the fix loads with every value in its
    place.
  - Not recoverable: a workflow that was loaded and saved again while the bug was there was saved with the moved
    values. Check those four nodes in older workflows.
- An error on a NukeMax node now shows the node's own message, not a line of the Python traceback.

## Accessibility update (2026-11-18)

The sliders, number boxes, drop-downs, colour pickers and switches in this pack's node panels now carry their row
label, so screen readers announce them by name. Typing 0 into a number box whose range starts below zero keeps 0
(it used to jump to the minimum).

## Upload limits in Settings (2026-11-18)

The largest file **Read EXR Pro** and **Read** accept for upload is now a setting: *Settings > C2C > NukeMax > Upload*
(EXR: 4096 MB, other media: 16384 MB, the same limits as before). The `NUKEMAX_UPLOAD_MAX_MB` environment variable
still overrides both when it is set. The setting works without CustomNodePacks installed.

## Shared C2C interface files synced (2026-12-12)

- Nodes 2.0: C2C panels fill their row, a new node keeps the height it is shown with, and the ? help button sits in the node header instead of over the first control (shared files match ComfyUI-CustomNodePacks, L9.516). Saved workflows are unchanged.

## Bug fix (2026-12-12, L9.517)

- NkScript Serialize reads the JSON written by NkScript Parse (it stopped with KeyError 'id'), so Parse -> Serialize round-trips. The serializer's own shape (nodes with id, links) works as before.

## Bug fix (2026-12-12, L9.520)

- Audio Load & Analyze: a path to a file that does not exist no longer throws an error in the browser. The waveform panel says "No preview: file not found on the server" (or that the file cannot be decoded). Real audio files preview as before.

## Fix 2026-12-14: Cancel stops long per-frame loops (L9.525)

The ComfyUI Cancel/Stop button now interrupts the per-frame loops in `nukemax/nodes/essentials/__init__.py`, `nukemax/nodes/io/exr_sequence.py`, `nukemax/nodes/keying/detonate_matte.py`, `nukemax/nodes/lens/detonate_warp.py`, `nukemax/nodes/lens/optics_look.py`, `nukemax/nodes/lens/radiance_lens.py`, `nukemax/nodes/mocha/__init__.py`, `nukemax/nodes/roto/__init__.py`
(each loop now runs ComfyUI's interrupt check once per frame).
Outputs are unchanged: measured bit-identical against the previous code.
2026-12-22 (f2b2905): Stop also reaches 56 more heavy loops in 30 files (blur, height-field shadow/AO, spline raster, Retime blend, Two-Shot Pass Comp, EXR/Pro writers, Handoff, viewer frame store, roto, HDR, lens, relight and others); outputs measured equal on CPU (6 probed nodes).
