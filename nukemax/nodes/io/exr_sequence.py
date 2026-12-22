"""EXR sequence Read/Write + ProRes MOV export — Nuke Read/Write parity.

Sequence detection, missing-frame policies (error/black/hold), EXR half/float
write with the full compression set, and ProRes 422/422HQ/4444/4444XQ export
via PyAV (alpha preserved on 4444 profiles).

Adapted from ComfyUI-ACES-IO — Copyright (c) 2025 Bishoy Samaan,
MIT License, https://github.com/BISAM20/ComfyUI-ACES-IO
Changes for NukeMax: house IS_CHANGED (content/fs hash, never nan),
@resilient registration, plain path widgets instead of ACES_PATH custom
types, NukeMax categories, and file-mtime cache keys on the loader.
"""
from __future__ import annotations

from ..._interrupt_check import check as _c2c_check_interrupt
import json
import os
import re

import numpy as np
import torch

# Must be set before cv2 is imported or its EXR support stays disabled.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

_CV2_EXR_HINT = (
    "OpenCV only handles EXR when OPENCV_IO_ENABLE_OPENEXR=1 is set BEFORE cv2 is "
    "first imported anywhere in the process. If another extension imported cv2 "
    "first, set that variable in the environment before starting ComfyUI, or "
    "install the OpenEXR bindings instead."
)

try:
    import OpenEXR  # type: ignore[import-not-found]
    import Imath    # type: ignore[import-not-found]
    _HAVE_OPENEXR = True
except ImportError:
    _HAVE_OPENEXR = False

# L7.87 (2026-10-12): without the OpenEXR bindings the writer fell back to OpenCV, which only handles EXR when
# OPENCV_IO_ENABLE_OPENEXR=1 was set before ANY pack imported cv2 - on a real install that is too late, so EXR Sequence
# Save failed. OpenImageIO (installed with the OCIO stack) reads and writes EXR natively; it is the middle path.
try:
    import OpenImageIO as _oiio  # type: ignore[import-not-found]
    _HAVE_OIIO = True
except ImportError:
    _oiio = None
    _HAVE_OIIO = False
_OIIO_COMPRESSION = {
    "ZIP_COMPRESSION": "zip", "ZIPS_COMPRESSION": "zips", "PIZ_COMPRESSION": "piz", "PXR24_COMPRESSION": "pxr24",
    "RLE_COMPRESSION": "rle", "B44_COMPRESSION": "b44", "DWAA_COMPRESSION": "dwaa", "NO_COMPRESSION": "none",
    "DWAB_COMPRESSION": "dwab",
}

from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs

COMPRESSIONS = {
    "ZIP  (lossless, recommended)": "ZIP_COMPRESSION",
    "ZIPS (lossless, scanline)":    "ZIPS_COMPRESSION",
    "PIZ  (lossless, wavelet)":     "PIZ_COMPRESSION",
    "PXR24 (lossy, 24-bit)":        "PXR24_COMPRESSION",
    "RLE  (lossless, run-length)":  "RLE_COMPRESSION",
    "B44  (lossy, fixed ratio)":    "B44_COMPRESSION",
    "DWAA (lossy, DCT, fast)":      "DWAA_COMPRESSION",
    "None (uncompressed)":          "NO_COMPRESSION",
    "DWAB (lossy, DCT, 256 lines)": "DWAB_COMPRESSION",      # L7.65 P30: Save EXR (CustomNodePacks) offered it
}
# L7.65 P30: the codec names of CustomNodePacks' Save EXR, which file_path mode writes through (exr_c2c.save_path)
_C2C_CODEC = {"ZIPS_COMPRESSION": "zips", "ZIP_COMPRESSION": "zip", "PIZ_COMPRESSION": "piz",
              "DWAA_COMPRESSION": "dwaa", "DWAB_COMPRESSION": "dwab", "RLE_COMPRESSION": "rle",
              "NO_COMPRESSION": "none"}
BIT_DEPTHS = ["16f (half-float)", "32f (float)"]

_PRORES_PROFILES = {
    "MOV ProRes 422":     (2, False),
    "MOV ProRes 422 HQ":  (3, False),
    "MOV ProRes 4444":    (4, True),
    "MOV ProRes 4444 XQ": (5, True),
}


def _require_cv2():
    """cv2 is the EXR fallback used when the OpenEXR bindings are absent.

    A bare `import cv2` here surfaced a raw ModuleNotFoundError, and cv2.imwrite
    signals failure by RETURNING False rather than raising, so a failed EXR write
    was silent. Both are routed through this helper instead.
    """
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading or writing EXR needs either the OpenEXR bindings or OpenCV, "
            "and neither is installed. Install one of them: "
            "'pip install OpenEXR' or 'pip install opencv-python'."
        ) from exc
    return cv2


# ── EXR single-frame helpers ─────────────────────────────────────────


def _save_exr_frame(img_hwc: np.ndarray, path: str, use_half: bool, compression_key: str) -> None:
    H, W, C = img_hwc.shape
    if _HAVE_OPENEXR:
        comp_name = COMPRESSIONS.get(compression_key, "ZIP_COMPRESSION")
        header = OpenEXR.Header(W, H)
        header["compression"] = Imath.Compression(getattr(Imath.Compression, comp_name))
        ptype = Imath.PixelType(Imath.PixelType.HALF if use_half else Imath.PixelType.FLOAT)
        names = ["R", "G", "B", "A"][:C] if C in (3, 4) else [f"c{i}" for i in range(C)]
        header["channels"] = {ch: Imath.Channel(ptype) for ch in names}
        out = OpenEXR.OutputFile(path, header)
        dt = np.float16 if use_half else np.float32
        out.writePixels({ch: img_hwc[:, :, i].astype(dt).tobytes() for i, ch in enumerate(names)})
        out.close()
        return
    if _HAVE_OIIO:
        spec = _oiio.ImageSpec(W, H, C, "half" if use_half else "float")
        spec.attribute("compression", _OIIO_COMPRESSION.get(COMPRESSIONS.get(compression_key, "ZIP_COMPRESSION"), "zip"))
        spec.channelnames = tuple(["R", "G", "B", "A"][:C] if C in (3, 4) else [f"c{i}" for i in range(C)])
        out = _oiio.ImageOutput.create(path)
        if out is None or not out.open(path, spec):
            raise IOError("Could not write " + repr(path) + " via OpenImageIO: " + _oiio.geterror())
        ok = out.write_image(np.ascontiguousarray(img_hwc, dtype=np.float32))
        out.close()
        if not ok:
            raise IOError("Could not write " + repr(path) + " via OpenImageIO: " + _oiio.geterror())
        return
    cv2 = _require_cv2()
    if C == 3:
        buf = img_hwc[:, :, ::-1]
    elif C == 4:
        buf = img_hwc[:, :, [2, 1, 0, 3]]
    else:
        buf = img_hwc
    # imwrite reports failure by returning False, never by raising.
    if not cv2.imwrite(path, buf.astype(np.float32)):
        raise IOError("Could not write " + repr(path) + " via OpenCV. " + _CV2_EXR_HINT)


def _load_exr_frame(path: str) -> torch.Tensor:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"EXR file not found: {path!r}")
    if _HAVE_OPENEXR:
        f = OpenEXR.InputFile(path)
        dw = f.header()["dataWindow"]
        W, H = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        PT = Imath.PixelType(Imath.PixelType.FLOAT)
        chans = list(f.header().get("channels", {}).keys())
        ordered = [c for c in ("R", "G", "B", "A") if c in chans] or chans[:4]
        img = np.stack([np.frombuffer(f.channel(c, PT), dtype=np.float32).reshape(H, W)
                        for c in ordered], axis=-1)
        return torch.from_numpy(img.copy()).unsqueeze(0)
    if _HAVE_OIIO:
        inp = _oiio.ImageInput.open(path)
        if inp is None:
            raise IOError("OpenImageIO could not open " + repr(path) + ": " + _oiio.geterror())
        try:
            spec = inp.spec()
            img = inp.read_image(0, 0, 0, spec.nchannels, "float")
            names = list(spec.channelnames)
        finally:
            inp.close()
        if img is None:
            raise IOError("OpenImageIO could not read " + repr(path) + ": " + _oiio.geterror())
        img = np.asarray(img, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
        # by NAME, as the OpenEXR path does: an R,G,B,Z render returned Z as alpha when read by position (L9.39)
        idx = [names.index(c) for c in ("R", "G", "B", "A") if c in names] or list(range(min(4, len(names))))
        return torch.from_numpy(np.ascontiguousarray(img[..., idx])).unsqueeze(0)
    cv2 = _require_cv2()
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise IOError("OpenCV could not read " + repr(path) + ". " + _CV2_EXR_HINT)
    img = img.astype(np.float32)
    if img.ndim == 2:
        img = img[:, :, None]
    elif img.shape[2] == 3:
        img = img[:, :, ::-1].copy()
    elif img.shape[2] == 4:
        img = img[:, :, [2, 1, 0, 3]].copy()
    return torch.from_numpy(img).unsqueeze(0)


# ── Nuke-style sequence detection (render.####.exr / %04d / _0001) ──


def _detect_sequence(path: str):
    """Return (printf_template, sorted_frames) or (path, None) for a plain file."""
    import glob as _glob
    path = os.path.expanduser(path.strip())
    dirpath = os.path.dirname(os.path.abspath(path))
    bname = os.path.basename(path)
    hash_m = re.search(r"(#+)", bname)
    printf_m = re.search(r"(%0*\d*d)", bname)
    if hash_m:
        pad = len(hash_m.group(1))
        template = os.path.join(dirpath, re.sub(r"#+", f"%0{pad}d", bname, count=1))
        glob_pat = os.path.join(_glob.escape(dirpath), re.sub(r"#+", "*", bname, count=1))
    elif printf_m:
        template = os.path.join(dirpath, bname)
        glob_pat = os.path.join(_glob.escape(dirpath), re.sub(r"%0*\d*d", "*", bname, count=1))
    else:
        root, ext = os.path.splitext(bname)
        digit_ms = list(re.finditer(r"\d+", root))
        if not digit_ms:
            return path, None
        last = digit_ms[-1]        # LAST digit group = frame (handles v01 tokens)
        pad = len(last.group())
        prefix, suffix = root[:last.start()], root[last.end():]
        template = os.path.join(dirpath, f"{prefix}%0{pad}d{suffix}{ext}")
        glob_pat = os.path.join(_glob.escape(dirpath),
                                f"{_glob.escape(prefix)}*{_glob.escape(suffix)}{_glob.escape(ext)}")
    tb = os.path.basename(template)
    fmt = re.search(r"%0*\d*d", tb)
    frame_re = re.compile(
        "^" + re.escape(tb[:fmt.start()]) + r"(\d+)" + re.escape(tb[fmt.end():]) + "$",
        re.IGNORECASE) if fmt else None
    frames = []
    for f in sorted(_glob.glob(glob_pat)):
        m = frame_re.match(os.path.basename(f)) if frame_re else None
        if m:
            frames.append(int(m.group(1)))
    if not frames:
        return path, None
    return template, sorted(set(frames))


@resilient
class EXRSequenceLoad:
    DESCRIPTION = ("Nuke Read: load an EXR sequence (render.####.exr, %04d, or any "
                   "frame file of the sequence) or a single EXR. Missing frames can "
                   "error, insert black, or hold the previous frame.")
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("image", "frame_count", "width", "height", "info_json")
    OUTPUT_TOOLTIPS = (
        "Loaded EXR image or sequence batch in float32; connect to Color, Merge, Viewer, or Save nodes.",
        "Number of frames loaded in the batch; connect to frame-count or schedule nodes.",
        "Frame width in pixels; connect to Reformat, Constant, or other sizing nodes.",
        "Frame height in pixels; connect to Reformat, Constant, or other sizing nodes.",
        "JSON summary of backend, resolved path, frame span, dimensions, and channel count; connect to text inspection nodes.",
    )

    @classmethod
    def IS_CHANGED(cls, path="", **kwargs):
        # fs-aware: re-run when the resolved first frame changes on disk.
        template, frames = _detect_sequence(path or "")
        probe = template % frames[0] if frames else template
        try:
            st = os.stat(probe)
            fs = (st.st_mtime_ns, st.st_size, len(frames or []))
        except OSError:
            fs = ("missing",)
        return hash_args_and_kwargs(path=path, fs=fs, **kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "path": ("STRING", {"default": "", "tooltip":
                     "Any frame of the sequence, a ####/%04d pattern, or a single .exr"}),
            "missing_frames": (("error", "black", "hold"), {"default": "error", "tooltip": "Policy when a frame in the requested range is missing: error raises, black inserts a zero frame, hold repeats the previous good frame."}),
        }, "optional": {
            "start_frame": ("INT", {"default": -1, "min": -1, "max": 10_000_000,
                            "tooltip": "-1 = first detected frame"}),
            "end_frame": ("INT", {"default": -1, "min": -1, "max": 10_000_000,
                          "tooltip": "-1 = last detected frame"}),
            "every_nth": ("INT", {"default": 1, "min": 1, "max": 1000, "tooltip": "Frame step interval when loading a sequence. Raising it skips intermediate frames (e.g. 2 loads every second frame)."}),
            "use_oiio_reader": ("BOOLEAN", {"default": False,
                "tooltip": "When off (default), legacy EXR-only loader. When on, OIIO reads TIFF/PNG/DPX/etc."}),
            "ocio_input_colorspace": ("STRING", {"default": "",
                "tooltip": "ACES/OCIO: file colorspace on load. Empty = no conversion (legacy)."}),
            "ocio_output_colorspace": ("STRING", {"default": "",
                "tooltip": "ACES/OCIO: working colorspace after load. Empty = no conversion."}),
            # L7.65 P30: appended - CustomNodePacks' Load EXR loads as this node with it on
            "single_file": ("BOOLEAN", {"default": False,
                "tooltip": "Read exactly this one file (no sequence detection), OpenImageIO first then OpenEXR then "
                           "imageio, RGB out; info_json lists every channel, the compression and the metadata."}),
        }}

    def execute(self, path, missing_frames, start_frame=-1, end_frame=-1, every_nth=1,
                use_oiio_reader=False, ocio_input_colorspace="", ocio_output_colorspace="", single_file=False):
        from ...utils.ocio_convert import apply_colorspace_convert
        if single_file:
            from .exr_c2c import load_single
            t, info = load_single(path)
            t = apply_colorspace_convert(t, ocio_input_colorspace, ocio_output_colorspace)
            return (t, 1, t.shape[2], t.shape[1], info)
        template, frames = _detect_sequence(path)
        if frames is None:
            if use_oiio_reader:
                from ...utils.sumit_io import read_image as _oiio_read
                import numpy as _np
                arr = _oiio_read(template)
                if arr is None:
                    raise FileNotFoundError(f"Could not read image: {template!r}")
                t = torch.from_numpy(_np.ascontiguousarray(arr)).float().unsqueeze(0)
                if t.shape[-1] == 1:
                    t = t.repeat(1, 1, 1, 3)
                from ...utils.ocio_convert import apply_colorspace_convert
                t = apply_colorspace_convert(t, ocio_input_colorspace, ocio_output_colorspace)
                return (t, 1, t.shape[2], t.shape[1], _seq_info(template, None, t, "OpenImageIO"))
            t = _load_exr_frame(template)
            t = apply_colorspace_convert(t, ocio_input_colorspace, ocio_output_colorspace)
            return (t, 1, t.shape[2], t.shape[1], _seq_info(template, None, t, "EXR"))
        lo = frames[0] if start_frame < 0 else start_frame
        hi = frames[-1] if end_frame < 0 else end_frame
        wanted = list(range(lo, hi + 1, max(1, every_nth)))
        frame_set = set(frames)
        tensors, last_good, ref_shape = [], None, None
        for i in wanted:
            _c2c_check_interrupt()
            if i in frame_set:
                last_good = _load_exr_frame(template % i)
                ref_shape = ref_shape or last_good.shape[1:]
                tensors.append(last_good)
                continue
            if missing_frames == "error":
                raise FileNotFoundError(
                    f"EXRSequenceLoad: frame {i} missing (available {frames[0]}–{frames[-1]}).")
            if ref_shape is None:
                ref = _load_exr_frame(template % frames[0])
                ref_shape = ref.shape[1:]
            if missing_frames == "black" or last_good is None:
                tensors.append(torch.zeros(1, *ref_shape))
            else:
                tensors.append(last_good)
        out = torch.cat(tensors, dim=0)
        out = apply_colorspace_convert(out, ocio_input_colorspace, ocio_output_colorspace)
        return (out, out.shape[0], out.shape[2], out.shape[1], _seq_info(template, wanted, out, "EXR"))


def _seq_info(template, frames, t, reader):
    """info_json of a sequence (or plain-file) read: what was read, its size and channel count."""
    import json as _json
    return _json.dumps({"backend": reader, "path": str(template).replace("\\", "/"),
                        "frames": [int(frames[0]), int(frames[-1])] if frames else None,
                        "frame_count": int(t.shape[0]), "width": int(t.shape[2]), "height": int(t.shape[1]),
                        "n_channels": int(t.shape[-1])}, indent=2)


def _writer_dir(output_dir: str, who: str, default: str) -> str:
    """L9.291: where EXR Sequence Save / ProRes Save write. They joined output_dir to the server's WORKING directory, so
    the default 'output/exr' landed wherever ComfyUI was started from. Now a relative folder lives under ComfyUI's
    output folder (a leading 'output/' means that folder, so saved defaults keep landing where they did on a standard
    install) and may not climb out; an absolute folder follows the readers' rule (_safe_write.resolve_dir)."""
    from ._safe_write import resolve_dir
    raw = str(output_dir or "").strip() or default
    if not os.path.isabs(raw):
        parts = raw.replace("\\", "/").split("/")
        if parts and parts[0].lower() == "output":
            raw = "/".join(parts[1:]) or "."
    path = resolve_dir(raw, who, default=".")
    os.makedirs(path, exist_ok=True)
    return path


@resilient
class EXRSequenceSave:
    DESCRIPTION = ("Nuke Write: save an IMAGE batch as an EXR sequence (filename %04d "
                   "→ frame numbers) — half/float, all standard compressions.")
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "last_path", "info_json")
    OUTPUT_TOOLTIPS = (
        "Written image batch (after any OCIO conversion) passed through; connect to downstream preview or comp nodes.",
        "Filesystem path of the last EXR frame written; connect to EXR Metadata Reader or display nodes.",
        "JSON report of written frame count, last path, and any pass-broadcast notes; connect to text inspection nodes.",
    )
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image batch to write as an EXR sequence."}),
            "output_dir": ("STRING", {"default": "output/exr", "tooltip": "Output directory (relative to ComfyUI's output folder, or absolute path) where frames are saved."}),
            "filename": ("STRING", {"default": "render_%04d",
                         "tooltip": "%04d is replaced by the frame number"}),
            "bit_depth": (BIT_DEPTHS, {"default": BIT_DEPTHS[0], "tooltip": "Pixel precision for OpenEXR output: 16f half-float (smaller files) or 32f full float (maximum precision)."}),
            "compression": (tuple(COMPRESSIONS.keys()),
                            {"default": next(iter(COMPRESSIONS)), "tooltip": "OpenEXR compression codec (lossless ZIP/ZIPS/PIZ/RLE or lossy DWAA/DWAB/B44/PXR24)."}),
        }, "optional": {
            "start_frame": ("INT", {"default": 1, "min": 0, "max": 10_000_000, "tooltip": "Starting frame number for the first frame in the batch. Raising it shifts all output frame numbers up."}),
            "use_oiio_writer": ("BOOLEAN", {"default": False,
                "tooltip": "When off (default), legacy OpenEXR writer. When on, OIIO writes multi-format."}),
            "oiio_bit_depth": (("16f", "32f", "16", "8"), {"default": "16f", "tooltip": "Bit depth passed to OpenImageIO when use_oiio_writer is enabled (16f/32f float or 16/8 integer)."}),
            "oiio_compression": ("STRING", {"default": "zip", "tooltip": "Compression name passed to OpenImageIO when use_oiio_writer is enabled (e.g. zip, zips, piz, dwaa)."}),
            "passes": ("NUKE_PASSES", {"tooltip": "Optional multi-pass bundle; used only with use_oiio_writer. "
                       "Each frame gets the image's own frame as its R G B A layer plus the passes: per-frame "
                       "passes ([frames, H, W, C]) by frame, a single-frame bundle on every frame."}),
            "ocio_input_colorspace": ("STRING", {"default": "",
                "tooltip": "Working colorspace before write. Empty = no conversion (legacy)."}),
            "ocio_output_colorspace": ("STRING", {"default": "",
                "tooltip": "File colorspace to encode. Empty = no conversion."}),
            "colorspace_in_filename": ("BOOLEAN", {"default": False,
                "tooltip": "Append a short colorspace tag to the output filename (OCIO Write style)."}),
            # L7.65 P30: appended - CustomNodePacks' Save EXR loads as this node with file_path set
            "file_path": ("STRING", {"default": "",
                "tooltip": "One path instead of output_dir + filename: a single frame is written to exactly this "
                           "file, a batch as _0001, _0002... OpenImageIO first; writes metadata_json and aov_alpha. "
                           "Codecs: ZIPS, ZIP, PIZ, DWAA, DWAB, RLE, None."}),
            "metadata_json": ("STRING", {"default": "", "multiline": True,
                "tooltip": "With file_path: a JSON object of EXR attributes to embed, e.g. "
                           "{\"comment\": \"shot_0010\", \"camera\": \"ARRI\"}."}),
            "aov_alpha": ("MASK", {"tooltip": "With file_path: a MASK written as a named A channel next to RGB."}),
        }}

    def execute(self, image, output_dir, filename, bit_depth, compression, start_frame=1,
                use_oiio_writer=False, oiio_bit_depth="16f", oiio_compression="zip", passes=None,
                ocio_input_colorspace="", ocio_output_colorspace="", colorspace_in_filename=False,
                file_path="", metadata_json="", aov_alpha=None):
        require_image_bhwc(image)
        from ...utils.ocio_convert import apply_colorspace_convert
        image = apply_colorspace_convert(image, ocio_input_colorspace, ocio_output_colorspace)
        if str(file_path or "").strip():
            codec = _C2C_CODEC.get(COMPRESSIONS.get(compression, ""), None)
            if codec is None:
                raise ValueError(f"EXR Sequence Save: with file_path the codec is one of ZIPS, ZIP, PIZ, DWAA, DWAB, "
                                 f"RLE or None ({compression!r} is not).")
            from .exr_c2c import save_path
            (info,) = save_path(image, file_path, half_float="16f" in bit_depth, compression=codec,
                                metadata_json=metadata_json, aov_alpha=aov_alpha)
            last = json.loads(info)["frames"][-1]["path"] if image.shape[0] else ""
            return {"ui": {"text": [last]}, "result": (image, last, info)}
        out_dir = _writer_dir(output_dir, "EXR Sequence Save", "output/exr")
        use_half = "16f" in bit_depth
        last = ""
        notes = []
        cs_tag = ""
        if colorspace_in_filename and ocio_output_colorspace.strip():
            cs_tag = "_" + ocio_output_colorspace.strip().lower().replace(" ", "_")[:24]
        for b in range(image.shape[0]):
            _c2c_check_interrupt()  # L9.111 Stop-button check per frame
            n = start_frame + b
            base = re.sub(r"%0(\d+)d", lambda m: f"{n:0{int(m.group(1))}d}", filename)
            if cs_tag and cs_tag not in base:
                base = base.replace(".exr", f"{cs_tag}.exr") if base.lower().endswith(".exr") else base + cs_tag
            if not base.lower().endswith(".exr"):
                base += ".exr"
            last = os.path.join(out_dir, base)
            if use_oiio_writer and passes is not None and getattr(passes, "passes", None):
                # L9.39: the beauty was not written at all, every frame got the bundle's (single-frame) passes
                # without saying so, and the file was always 32-bit float whatever oiio_bit_depth said.
                from ...utils.sumit_multipass import channel_suffix_for_pass
                from ...utils.sumit_io import _require_oiio
                oiio = _require_oiio()
                beauty = image[b].cpu().float().numpy()
                hw = beauty.shape[:2]
                chans = [beauty[..., ci] for ci in range(min(beauty.shape[-1], 4))]
                names = ["R", "G", "B", "A"][:len(chans)]
                for pname, tensor in passes.passes.items():
                    if str(pname).upper() in ("RGBA", "RGB", "BEAUTY"):
                        continue                     # the image above is this frame's beauty
                    t = tensor.detach().cpu().float()
                    if t.ndim == 4:
                        t = t[min(b, t.shape[0] - 1)]
                    elif b == 0 and image.shape[0] > 1:
                        notes.append(f"pass {pname} has one frame: written on all {image.shape[0]} frames")
                    if t.ndim == 2:
                        t = t.unsqueeze(-1)
                    t = t.numpy()
                    if t.shape[:2] != hw:
                        raise ValueError(f"EXR Sequence Save: pass {pname} is {t.shape[1]}x{t.shape[0]}, the image "
                                         f"is {hw[1]}x{hw[0]} - every layer of an EXR has the same size.")
                    suf = channel_suffix_for_pass(pname, t.shape[-1])
                    for ci in range(t.shape[-1]):
                        chans.append(t[..., ci])
                        names.append(f"{pname}.{suf[ci]}" if len(suf) > ci else f"{pname}.ch{ci}")
                stacked = np.stack(chans, axis=-1)
                fmt = oiio.HALF if str(oiio_bit_depth).startswith("16f") else oiio.FLOAT
                spec = oiio.ImageSpec(stacked.shape[1], stacked.shape[0], stacked.shape[2], fmt)
                spec.channelnames = names
                spec.attribute("compression", oiio_compression)
                os.makedirs(os.path.dirname(last) or ".", exist_ok=True)
                out = oiio.ImageOutput.create(last)
                if out is None or not out.open(last, spec) or not out.write_image(stacked.astype(np.float32)):
                    raise IOError(f"OIIO could not write multipass EXR {last!r}")
                out.close()
            elif use_oiio_writer:
                from ...utils.sumit_io import write_image_oiio
                if not write_image_oiio(last, image[b].cpu().float().numpy(),
                                        bit_depth=oiio_bit_depth, compression=oiio_compression):
                    raise IOError(f"OIIO could not write {last!r}")
            else:
                _save_exr_frame(image[b].cpu().float().numpy(), last, use_half, compression)
        text = last + ("\n" + "\n".join(dict.fromkeys(notes)) if notes else "")
        info = json.dumps({"frames": image.shape[0], "last_path": last.replace("\\", "/"), "notes": notes}, indent=2)
        return {"ui": {"text": [text]}, "result": (image, last, info)}


def _exact_rate(fps: float):
    """fps as a Fraction, NTSC rates exact: 23.976 -> 24000/1001, 29.97 -> 30000/1001, 59.94 -> 60000/1001."""
    from fractions import Fraction
    fps = float(fps)
    base = round(fps * 1.001)
    if base and abs(fps * 1.001 / base - 1) < 5e-4:
        return Fraction(base * 1000, 1001)
    return Fraction(fps).limit_denominator(1_000_000)


def _tag_bt709(stream) -> None:
    """BT.709 primaries / transfer / matrix and limited range in the stream header (libavutil enum values)."""
    cc = stream.codec_context
    try:
        cc.colorspace, cc.color_range, cc.color_primaries, cc.color_trc = 1, 1, 1, 1
    except Exception:  # noqa: BLE001 - an older PyAV without these setters writes untagged
        pass


@resilient
class ProResSave:
    DESCRIPTION = ("Export an IMAGE batch as Apple ProRes MOV (422 / 422 HQ / 4444 / "
                   "4444 XQ via PyAV prores_ks; 4444 keeps alpha on RGBA input) "
                   "or H.264 MP4.")
    CATEGORY = "NukeMax/IO"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "saved_path")
    OUTPUT_TOOLTIPS = (
        "Encoded image batch (after any OCIO conversion) passed through; connect to preview or downstream nodes.",
        "Filesystem path of the saved MOV, MP4, WebP, or GIF file; connect to display or logging nodes.",
    )
    OUTPUT_NODE = True

    FORMATS = ["MOV ProRes 4444", "MOV ProRes 4444 XQ",
               "MOV ProRes 422 HQ", "MOV ProRes 422", "MP4 (H.264)",
               "Animated WebP", "Animated GIF"]

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Image batch of frames to encode into the output movie or animation."}),
            "output_dir": ("STRING", {"default": "output/mov", "tooltip": "Output directory (relative to ComfyUI's output folder, or absolute path) where the file is saved."}),
            "filename": ("STRING", {"default": "output", "tooltip": "Output file name (the matching .mov, .mp4, .webp, or .gif extension is appended if omitted)."}),
            "format": (tuple(cls.FORMATS), {"default": "MOV ProRes 4444", "tooltip": "Container and codec: Apple ProRes profiles (4444/4444 XQ keep alpha), H.264 MP4, Animated WebP, or Animated GIF."}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001,
                    "tooltip": "23.976 / 29.97 / 59.94 are written as exact NTSC rates (24000/1001 ...)."}),
        }, "optional": {
            "ocio_input_colorspace": ("STRING", {"default": "",
                "tooltip": "Working colorspace before encode. Empty = no conversion (legacy)."}),
            "ocio_output_colorspace": ("STRING", {"default": "",
                "tooltip": "Encode colorspace. Empty = no conversion."}),
        }}

    def execute(self, images, output_dir, filename, format, fps,
                ocio_input_colorspace="", ocio_output_colorspace=""):
        require_image_bhwc(images)
        from ...utils.ocio_convert import apply_colorspace_convert
        images = apply_colorspace_convert(images, ocio_input_colorspace, ocio_output_colorspace)
        out_dir = _writer_dir(output_dir, "ProRes Save", "output/mov")
        if format == "Animated WebP":
            ext = ".webp"
        elif format == "Animated GIF":
            ext = ".gif"
        else:
            ext = ".mp4" if format.startswith("MP4") else ".mov"
        fname = filename if filename.lower().endswith(ext) else filename + ext
        path = os.path.join(out_dir, fname)
        if format in _PRORES_PROFILES:
            profile, is_4444 = _PRORES_PROFILES[format]
            self._write_prores(images, path, fps, profile, is_4444)
        elif format == "Animated WebP":
            self._write_webp(images, path, fps)
        elif format == "Animated GIF":
            self._write_gif(images, path, fps)
        else:
            self._write_mp4(images, path, fps)
        return {"ui": {"text": [path]}, "result": (images, path)}

    @staticmethod
    def _write_prores(t: torch.Tensor, path: str, fps: float, profile: int, is_4444: bool):
        """ProRes via prores_ks, converted with the BT.709 matrix (limited range) and tagged so (L9.39: the
        conversion used swscale's BT.601 default with no tags)."""
        try:
            import av
        except ImportError as exc:
            raise ImportError("ProResSave needs PyAV: pip install av") from exc
        from fractions import Fraction
        B, H, W, C = t.shape
        has_alpha = is_4444 and C == 4
        src_fmt = "rgba64le" if has_alpha else "rgb48le"
        pix_fmt = "yuva444p10le" if is_4444 else "yuv422p10le"
        container = av.open(path, mode="w", format="mov")
        try:  # L9.111: an encode error left the .mov open (locked on Windows)
            stream = container.add_stream("prores_ks", rate=_exact_rate(fps))
            stream.width, stream.height, stream.pix_fmt = W, H, pix_fmt
            stream.options = {"profile": str(profile)}
            _tag_bt709(stream)
            for i in range(B):
                _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
                f16 = (t[i].cpu().float().numpy() * 65535.0).clip(0, 65535).astype(np.uint16)
                arr = f16 if has_alpha else f16[:, :, :3]
                frame = av.VideoFrame.from_ndarray(arr, format=src_fmt).reformat(
                    format=pix_fmt, dst_colorspace=1, dst_color_range=1)
                frame.pts = i
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        finally:
            container.close()

    @staticmethod
    def _write_mp4(t: torch.Tensor, path: str, fps: float):
        """H.264 (libx264, yuv420p, CRF 18) through PyAV, BT.709 limited range, tagged; odd sizes are padded by
        one edge pixel (4:2:0 needs even sizes). It wrote MPEG-4 Part 2 through OpenCV's mp4v before (L9.39)."""
        try:
            import av
        except ImportError as exc:
            raise ImportError("ProResSave needs PyAV: pip install av") from exc
        B, H, W, _ = t.shape
        Wp, Hp = W + (W % 2), H + (H % 2)
        container = av.open(path, mode="w", format="mp4", options={"movflags": "+faststart"})
        try:
            stream = container.add_stream("libx264", rate=_exact_rate(fps))
            stream.width, stream.height, stream.pix_fmt = Wp, Hp, "yuv420p"
            stream.options = {"crf": "18", "preset": "medium"}
            _tag_bt709(stream)
            for i in range(B):
                _c2c_check_interrupt()  # L9.525 Stop-button check per iteration
                u8 = (t[i, :, :, :3].cpu().float().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
                if (Wp, Hp) != (W, H):
                    u8 = np.pad(u8, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="edge")
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(u8), format="rgb24").reformat(
                    format="yuv420p", dst_colorspace=1, dst_color_range=1)
                frame.pts = i
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        finally:
            container.close()

    @staticmethod
    def _tensor_to_pil_frames(t: torch.Tensor):
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Animated WebP/GIF export needs Pillow: pip install pillow") from exc
        frames = []
        for i in range(t.shape[0]):
            u8 = (t[i, :, :, :3].cpu().float().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            frames.append(Image.fromarray(u8, mode="RGB"))
        return frames

    @staticmethod
    def _write_webp(t: torch.Tensor, path: str, fps: float):
        frames = ProResSave._tensor_to_pil_frames(t)
        duration_ms = max(1, int(1000.0 / float(fps)))
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)

    @staticmethod
    def _write_gif(t: torch.Tensor, path: str, fps: float):
        from PIL import Image
        frames = ProResSave._tensor_to_pil_frames(t)
        palette_frames = [
            f.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames
        ]
        duration_ms = max(1, int(1000.0 / float(fps)))
        palette_frames[0].save(
            path, save_all=True, append_images=palette_frames[1:],
            duration=duration_ms, loop=0, optimize=False,
        )


NODE_CLASS_MAPPINGS = {
    "NukeMax_EXRSequenceLoad": EXRSequenceLoad,
    "NukeMax_EXRSequenceSave": EXRSequenceSave,
    "NukeMax_ProResSave": ProResSave,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NukeMax_EXRSequenceLoad": "EXR Sequence Read (Nuke)",
    "NukeMax_EXRSequenceSave": "EXR Sequence Write (Nuke)",
    "NukeMax_ProResSave": "ProRes / MP4 Write",
}
