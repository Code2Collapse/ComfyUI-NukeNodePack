"""PBR Lighting Extraction & Relight — Concept 3.

Note: the *decomposition* nodes (`Material Decomposer`,
`Light Probe Estimator`) require external models (depth + normal +
albedo). To keep this pack importable without those models, we ship:

  * a math-only `Material Decomposer (Heuristic)` that estimates a
    naive albedo via local mean and a fake normal from luminance gradients;
  * `Material Decomposer (Models)`, which takes the depth and normal maps
    of any depth / normal node and estimates only what is not connected.

The relighting nodes (`3-Point Relight`, `Light Probe to EXR`) are
fully math-driven and work on any `MATERIAL_SET`, regardless of source.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from ...core import blur, heightfield, shading
from ...core.color import to_bchw, to_bhwc, luminance, srgb_to_linear, linear_to_srgb
from ...types import Light, LightProbe, LightRig, MaterialSet
from ...utils.resilience import resilient
from ..._tensor_util import require_image_bhwc
from ..._is_changed_util import hash_args_and_kwargs
from ..._tensor_util import reflect_pad


@resilient
class MaterialDecomposerHeuristic:
    """Math-only decomposition. Albedo = local mean of linear image,
    normal = gradient of luminance lifted to z, depth = inverse luminance.
    Useful for demos and for testing the relight math without ML models.
    """
    DESCRIPTION = "Heuristic albedo/normal/depth/roughness decomposition from a single image, using local-mean albedo and luminance gradients."
    CATEGORY = "NukeMax/Relight"
    FUNCTION = "execute"
    RETURN_TYPES = ("MATERIAL_SET",)
    RETURN_NAMES = ("materials",)
    OUTPUT_TOOLTIPS = ("Material set bundle (albedo, normal, depth, roughness).",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image to decompose into materials."}),
                "albedo_blur_sigma": ("FLOAT", {"default": 8.0, "min": 0.5, "max": 64.0, "tooltip": "Gaussian sigma in pixels used to estimate albedo as a local mean."}),
                "depth_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 4.0, "tooltip": "Strength of luminance-gradient lift used to fake the normal map."}),
            },
        }

    def execute(self, image, albedo_blur_sigma, depth_strength):
        require_image_bhwc(image)
        x = srgb_to_linear(to_bchw(image).clamp(0, 1))
        albedo = blur.gaussian_blur(x, albedo_blur_sigma)
        Y = luminance(x)
        kx = torch.tensor([[-0.5, 0, 0.5]], dtype=x.dtype, device=x.device).view(1, 1, 1, 3)
        ky = kx.transpose(-1, -2)
        gx = F.conv2d(reflect_pad(Y, (1, 1, 0, 0)), kx)
        gy = F.conv2d(reflect_pad(Y, (0, 0, 1, 1)), ky)
        nz = torch.ones_like(Y)
        n = torch.cat([-gx * depth_strength, -gy * depth_strength, nz], dim=1)
        n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-6)
        depth = (1.0 - Y).clamp(0.05, 1.0)
        roughness = (1.0 - Y).clamp(0.1, 0.95)
        return (MaterialSet(albedo=albedo.clamp(0, 1), normal=n, depth=depth, roughness=roughness),)


@resilient
class MaterialDecomposerModels:
    """Material set from the maps of real depth / normal models (L7.157). The maps come in as pictures, so any
    depth or normal node works; what is not connected is estimated by the heuristic decomposer and named in `info`.
    """
    DESCRIPTION = ("Material maps from a picture plus the depth and normal maps of any depth / normal node. "
                   "A map that is not connected is estimated from brightness (approximate, no model). "
                   "This node loads no model itself.")
    CATEGORY = "NukeMax/Relight"
    FUNCTION = "execute"
    RETURN_TYPES = ("MATERIAL_SET", "STRING")
    RETURN_NAMES = ("materials", "info")
    OUTPUT_TOOLTIPS = ("Material set bundle (albedo, normal, depth, roughness).", "Status message describing which backend was used.")


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image to decompose."}),
                "depth_model": ("STRING", {"default": "marigold", "tooltip": "Name of the depth model, for your notes only. Connect its picture to depth_map."}),
                "normal_model": ("STRING", {"default": "stable_normal", "tooltip": "Name of the normal model, for your notes only. Connect its picture to normal_map."}),
            },
            "optional": {
                "depth_map": ("IMAGE", {"tooltip": "Depth picture from any depth node, white = near. One frame or one per image."}),
                "normal_map": ("IMAGE", {"tooltip": "Normal map from any normal node, OpenGL style (green = up). One frame or one per image."}),
            },
        }

    @staticmethod
    def _fit(m, image, name):
        require_image_bhwc(m)
        B, H, W = image.shape[:3]
        if m.shape[0] not in (1, B):
            raise ValueError(f"Material Decomposer: {name} has {m.shape[0]} frames and image has {B}. Give one frame or {B}.")
        x = to_bchw(m)[:, :3].to(image.device, torch.float32)
        if x.shape[-2:] != (H, W):
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        return x.expand(B, -1, -1, -1)

    def execute(self, image, depth_model, normal_model, depth_map=None, normal_map=None):
        require_image_bhwc(image)
        ms = MaterialDecomposerHeuristic().execute(image, 8.0, 0.5)[0]
        depth, normal, guessed = ms.depth, ms.normal, ["albedo", "roughness"]
        if depth_map is None:
            guessed.append("depth")
        else:                                            # MaterialSet depth is a distance: near = small
            depth = (1.0 - self._fit(depth_map, image, "depth_map").mean(1, keepdim=True)).clamp(0.05, 1.0).to(depth)
        if normal_map is None:
            guessed.append("normal")
        else:                                            # green = up in the picture, y runs down in the shader
            n = self._fit(normal_map, image, "normal_map") * 2.0 - 1.0
            n = n * torch.tensor([1.0, -1.0, 1.0], device=n.device).view(1, 3, 1, 1)
            normal = (n / n.norm(dim=1, keepdim=True).clamp_min(1e-6)).to(normal)
        ms = MaterialSet(albedo=ms.albedo, normal=normal, depth=depth, roughness=ms.roughness)
        return (ms, "INFO: estimated from brightness (approximate, no model): " + ", ".join(guessed) + ".")


@resilient
class LightRigBuilder:
    """Build a LIGHT_RIG from key/fill/rim parameters. The JS widget
    posts a JSON state into `rig_state`.
    """
    DESCRIPTION = "Build a LIGHT_RIG from a JSON state or key/fill/rim parameters with a global ambient term."
    CATEGORY = "NukeMax/Relight"
    FUNCTION = "execute"
    RETURN_TYPES = ("LIGHT_RIG",)
    RETURN_NAMES = ("rig",)
    OUTPUT_TOOLTIPS = ("Light rig bundle (lights tuple plus ambient color).",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rig_state": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional JSON string describing lights and ambient; overrides the simple sliders."}),
                "key_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "tooltip": "Intensity of the key light when no JSON state is provided."}),
                "fill_intensity": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 10.0, "tooltip": "Intensity of the fill light when no JSON state is provided."}),
                "rim_intensity": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 10.0, "tooltip": "Intensity of the rim/back light when no JSON state is provided."}),
                "ambient": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "tooltip": "Greyscale ambient term added to all surfaces."}),
            },
        }

    def execute(self, rig_state, key_intensity, fill_intensity, rim_intensity, ambient):
        import json
        try:
            data = json.loads(rig_state) if rig_state.strip() else {}
        except json.JSONDecodeError:
            data = {}
        if data.get("lights"):
            lights = tuple(
                Light(
                    position=tuple(L.get("position", (0, 0, 1))),
                    direction=tuple(L.get("direction", (0, 0, -1))),
                    color=tuple(L.get("color", (1, 1, 1))),
                    intensity=float(L.get("intensity", 1.0)),
                    type=L.get("type", "directional"),
                    radius=float(L.get("radius", 0.0)),
                    falloff=float(L.get("falloff", 2.0)),
                )
                for L in data["lights"]
            )
        else:
            # Default 3-point: key from upper right, fill from upper left, rim from behind.
            lights = (
                Light(direction=(-0.6, -0.6, -0.5), color=(1.0, 0.95, 0.85), intensity=key_intensity, type="directional"),
                Light(direction=(0.6, -0.3, -0.5), color=(0.6, 0.7, 1.0), intensity=fill_intensity, type="directional"),
                Light(direction=(0.0, 0.6, 0.8), color=(1.0, 1.0, 1.0), intensity=rim_intensity, type="directional"),
            )
        amb = float(data.get("ambient", ambient))
        return (LightRig(lights=lights, ambient=(amb, amb, amb)),)


@resilient
class ThreePointRelight:
    DESCRIPTION = ("Relight a MATERIAL_SET with a LIGHT_RIG using a Lambert+Phong shader and optional Reinhard tonemap; "
                   "optionally add image-based light from an environment (a chrome-ball photo unwrapped by HDR 360 "
                   "Generate, or an HDRI).")
    CATEGORY = "NukeMax/Relight"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("image", "shadow_mask", "ao_pass")
    OUTPUT_TOOLTIPS = ("Relit sRGB image of the materials under the rig.",
                       "EXPERIMENTAL (shadow_ao_passes): shadow the depth map casts away from the strongest rig "
                       "light, 1 = in shadow - a shadow-catcher matte to grade the plate with. Black when off.",
                       "EXPERIMENTAL (shadow_ao_passes): directional ambient occlusion from the depth map, "
                       "1 = open, 0 = occluded - multiply or grade with it. White when off.")


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "materials": ("MATERIAL_SET", {"tooltip": "Albedo/normal/depth/roughness bundle."}),
                "rig": ("LIGHT_RIG", {"tooltip": "Light rig describing the lights and ambient."}),
                "fov_deg": ("FLOAT", {"default": 50.0, "min": 5.0, "max": 170.0, "tooltip": "Camera vertical field-of-view in degrees used to reconstruct view rays."}),
                "tonemap": ("BOOLEAN", {"default": True, "tooltip": "Apply a Reinhard tonemap before returning sRGB."}),
            },
            # L7.63 (owner 2026-10-08, "chromeball (light probe) type"): image-based light, appended - old saves and
            # prompts without it render as before.
            "optional": {
                "environment": ("IMAGE", {"tooltip": "Light the subject with a real environment: an equirectangular "
                                          "panorama in LINEAR light, e.g. a chrome-ball photo unwrapped by HDR 360 "
                                          "Generate (projection Mirror_Ball), or an HDRI. Adds diffuse light from "
                                          "every direction (9-term spherical harmonics) on top of the rig. An sRGB "
                                          "photo: convert it to linear first (Color Space Convert)."}),
                "environment_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 64.0, "step": 0.01,
                                                   "tooltip": "Multiplier on the environment light (1 = as captured)."}),
                "environment_rotation": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0,
                                                   "tooltip": "Turn the environment around the vertical axis, in "
                                                              "degrees."}),
                # L9.450 #10 (appended): shadow-catcher + directional AO passes from the material depth.
                "shadow_ao_passes": ("BOOLEAN", {"default": False,
                                                 "tooltip": "EXPERIMENTAL. Fill the shadow_mask and ao_pass outputs "
                                                            "from the materials' depth, lit by the strongest rig "
                                                            "light (2.5D height field - a compositing matte, not a "
                                                            "render). Off = no extra cost; the image is the same "
                                                            "either way."}),
                "shadow_height_scale": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 2.0, "step": 0.01,
                                                  "tooltip": "How tall the nearest depth stands above the farthest, "
                                                             "as a fraction of the image's longer side. Higher = "
                                                             "longer shadows, deeper AO."}),
                "shadow_softness": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.5, "step": 0.005,
                                              "tooltip": "Shadow edge ramp, as a fraction of the longer side "
                                                         "(0 = hard)."}),
                "ao_radius": ("FLOAT", {"default": 0.05, "min": 0.005, "max": 0.5, "step": 0.005,
                                        "tooltip": "How far AO looks for occluders, as a fraction of the longer "
                                                   "side."}),
                "ao_directional_bias": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                                  "tooltip": "0 = plain AO; 1 = occluders on the key light's side "
                                                             "count double."}),
            },
        }

    def execute(self, materials, rig, fov_deg, tonemap, environment=None, environment_strength=1.0,
                environment_rotation=0.0, shadow_ao_passes=False, shadow_height_scale=0.1, shadow_softness=0.02,
                ao_radius=0.05, ao_directional_bias=0.5):
        rgb = shading.shade_lambert_phong(
            albedo=materials.albedo, normal=materials.normal, depth=materials.depth,
            rig=rig, roughness=materials.roughness, fov_deg=fov_deg,
        )
        if environment is not None and float(environment_strength) > 0.0:
            require_image_bhwc(environment)
            E = shading.environment_irradiance(environment[..., :3], materials.normal, float(environment_rotation))
            rgb = rgb + materials.albedo * E * (float(environment_strength) / math.pi)
        if tonemap:
            # Reinhard
            rgb = rgb / (1 + rgb)
        rgb = linear_to_srgb(rgb.clamp(0, 1))
        B, _, H, W = materials.depth.shape
        dev = materials.depth.device
        if not shadow_ao_passes:
            shadow = torch.zeros(B, H, W, device=dev, dtype=torch.float32)
            ao = torch.ones(B, H, W, device=dev, dtype=torch.float32)
        else:
            toward = _key_light_toward(rig)
            if toward is None:
                shadow = torch.zeros(B, H, W, device=dev, dtype=torch.float32)
            else:
                shadow = heightfield.heightfield_shadow(materials.depth, toward, float(shadow_height_scale),
                                                        float(shadow_softness))
            ao = heightfield.directional_ao(materials.depth, toward, float(shadow_height_scale), float(ao_radius),
                                            float(ao_directional_bias))
        return (to_bhwc(rgb), shadow, ao)


def _key_light_toward(rig):
    """Unit vector toward the rig's strongest light (shader frame), or None for an empty rig.

    Directional lights: -direction. Point/spot lights: their position from the camera origin - an approximation
    (the true direction varies per pixel)."""
    lights = tuple(getattr(rig, "lights", ()) or ())
    if not lights:
        return None
    key = max(lights, key=lambda L: float(L.intensity))
    v = [-float(c) for c in key.direction] if key.type == "directional" else [float(c) for c in key.position]
    n = math.sqrt(sum(c * c for c in v))
    return None if n < 1e-8 else tuple(c / n for c in v)


@resilient
class LightProbeEstimator:
    """Naive light-probe estimation: divide image by albedo to leave
    incoming radiance, then bin by world-space normal direction onto an
    equirectangular environment map.
    """
    DESCRIPTION = "Estimate an HDR equirectangular light probe by dividing the image by albedo and binning radiance by surface normal."
    CATEGORY = "NukeMax/Relight"
    FUNCTION = "execute"
    RETURN_TYPES = ("LIGHT_PROBE",)
    RETURN_NAMES = ("probe",)
    OUTPUT_TOOLTIPS = ("Equirectangular HDR light probe bundle.",)


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Source image (sRGB) to extract incoming radiance from."}),
                "materials": ("MATERIAL_SET", {"tooltip": "Material set providing albedo and normal for the same image."}),
                "probe_height": ("INT", {"default": 256, "min": 32, "max": 4096, "tooltip": "Height of the output equirect probe in pixels."}),
                "probe_width": ("INT", {"default": 512, "min": 32, "max": 8192, "tooltip": "Width of the output equirect probe in pixels."}),
            },
        }

    def execute(self, image, materials, probe_height, probe_width):
        require_image_bhwc(image)
        import math
        # L7.07: colour channels only - an RGBA image used to crash against the 3-channel albedo
        x = srgb_to_linear(to_bchw(image)[:, :3].clamp(1e-4, 1))
        radiance = (x / materials.albedo.clamp_min(0.05)).clamp(0, 8)
        n = materials.normal
        B, _, H, W = n.shape
        # Convert each pixel's normal to (theta, phi) on the env map.
        nx, ny, nz = n.unbind(dim=1)
        theta = torch.atan2(nx, nz)
        phi = torch.asin(ny.clamp(-1, 1))
        u = ((theta / math.pi + 1) * 0.5 * (probe_width - 1)).clamp(0, probe_width - 1).long()
        v = ((-phi / (math.pi * 0.5) + 1) * 0.5 * (probe_height - 1)).clamp(0, probe_height - 1).long()
        env = torch.zeros(B, 3, probe_height, probe_width, device=x.device, dtype=x.dtype)
        cnt = torch.zeros(B, 1, probe_height, probe_width, device=x.device, dtype=x.dtype)
        for c in range(3):
            env[:, c].view(B, -1).scatter_add_(
                1,
                (v * probe_width + u).view(B, -1),
                radiance[:, c].reshape(B, -1),
            )
        cnt.view(B, -1).scatter_add_(
            1, (v * probe_width + u).view(B, -1),
            torch.ones_like(u, dtype=x.dtype).view(B, -1),
        )
        env = env / cnt.clamp_min(1)
        # Smooth holes
        env = blur.gaussian_blur(env, 4.0)
        return (LightProbe(env_map=env, exposure=0.0),)


@resilient
class LightProbeToEXR:
    """Bridge output: write the HDR probe to a 32-bit EXR (or fallback
    to a Radiance .hdr if OpenEXR isn't installed) so the user can
    match lighting in Blender/Nuke.
    """
    DESCRIPTION = "Write a LIGHT_PROBE to a 32-bit float EXR file (or .npy fallback) for use in external DCC apps."
    CATEGORY = "NukeMax/Relight"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    OUTPUT_TOOLTIPS = ("Filesystem path of the written probe file (forward slashes).",)
    OUTPUT_NODE = True


    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "probe": ("LIGHT_PROBE", {"tooltip": "Light probe to write to disk."}),
                "out_dir": ("STRING", {"default": "output", "tooltip": "Output directory (created if missing)."}),
                "filename": ("STRING", {"default": "probe.exr", "tooltip": "Output file name; .exr if OpenEXR is available."}),
            },
        }

    def execute(self, probe, out_dir, filename):
        out_path = Path(out_dir) / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        env = probe.env_map[0].permute(1, 2, 0).cpu().contiguous().float().numpy()
        try:                                    # L9.39: OpenImageIO (shipped) first; it wrote .npy without OpenEXR
            import OpenImageIO as oiio  # type: ignore
            import numpy as np
            h, w, _ = env.shape
            spec = oiio.ImageSpec(w, h, 3, oiio.FLOAT)
            spec.channelnames = ("R", "G", "B")
            spec.attribute("compression", "zip")
            out = oiio.ImageOutput.create(str(out_path))
            if out is None or not out.open(str(out_path), spec):
                raise ImportError(oiio.geterror())
            try:
                if not out.write_image(np.ascontiguousarray(env[:, :, :3], dtype=np.float32)):
                    raise ValueError(out.geterror())
            finally:
                out.close()
            return (str(out_path).replace("\\", "/"),)
        except ImportError:
            pass
        try:
            import OpenEXR  # type: ignore
            import Imath  # type: ignore
            import numpy as np
            h, w, _ = env.shape
            header = OpenEXR.Header(w, h)
            half = Imath.PixelType(Imath.PixelType.FLOAT)
            header["channels"] = {c: Imath.Channel(half) for c in ("R", "G", "B")}
            exr = OpenEXR.OutputFile(str(out_path), header)
            exr.writePixels({
                "R": env[:, :, 0].astype(np.float32).tobytes(),
                "G": env[:, :, 1].astype(np.float32).tobytes(),
                "B": env[:, :, 2].astype(np.float32).tobytes(),
            })
            exr.close()
            written = out_path
        except ImportError:
            # Fallback: numpy .npy
            import numpy as np
            written = out_path.with_suffix(".npy")
            np.save(str(written), env)
        return (str(written).replace("\\", "/"),)


# The 2D light-painting node lives in its own module. Its import is guarded
# separately: it needs SciPy and PIL, and if those are missing the five
# math-only PBR nodes below must still register.
try:
    from .light_paint import (
        NODE_CLASS_MAPPINGS as _LIGHTPAINT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LIGHTPAINT_DISPLAY,
    )
except Exception as _lp_exc:  # noqa: BLE001
    import logging as _lg
    _LIGHTPAINT_MAPPINGS, _LIGHTPAINT_DISPLAY = {}, {}
    _lg.getLogger("nukemax").warning(
        "[NukeMax] ReLight 2D unavailable: %s", _lp_exc)


NODE_CLASS_MAPPINGS = {
    **_LIGHTPAINT_MAPPINGS,
    "NukeMax_MaterialDecomposerHeuristic": MaterialDecomposerHeuristic,
    "NukeMax_MaterialDecomposerModels": MaterialDecomposerModels,
    "NukeMax_LightRigBuilder": LightRigBuilder,
    "NukeMax_ThreePointRelight": ThreePointRelight,
    "NukeMax_LightProbeEstimator": LightProbeEstimator,
    "NukeMax_LightProbeToEXR": LightProbeToEXR,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **_LIGHTPAINT_DISPLAY,
    "NukeMax_MaterialDecomposerHeuristic": "Material Decomposer (Heuristic)",
    "NukeMax_MaterialDecomposerModels": "Material Decomposer (Models)",
    "NukeMax_LightRigBuilder": "Light Rig Builder",
    "NukeMax_ThreePointRelight": "3-Point Relight",
    "NukeMax_LightProbeEstimator": "Light Probe Estimator",
    "NukeMax_LightProbeToEXR": "Light Probe → EXR",
}