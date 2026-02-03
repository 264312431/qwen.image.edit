import os
import re
import gc
import traceback
import os
import pathlib
import tempfile

# ------------------------------------------------------------
# ZeroGPU fix: make Gradio's temp/upload dir live on shared disk
# instead of /tmp (which may not be shared with the GPU worker).
# ------------------------------------------------------------
_SHARED_TMP = os.environ.get("GRADIO_TEMP_DIR", "/home/user/.cache/gradio_tmp")
pathlib.Path(_SHARED_TMP).mkdir(parents=True, exist_ok=True)

# Gradio uses GRADIO_TEMP_DIR for caching/uploads
os.environ["GRADIO_TEMP_DIR"] = _SHARED_TMP

# Some libs also rely on TMPDIR/tempfile
os.environ.setdefault("TMPDIR", _SHARED_TMP)
tempfile.tempdir = _SHARED_TMP
import gradio as gr
import numpy as np
import spaces
import torch
import random
import cv2
from PIL import Image, ImageDraw
from typing import Iterable, Optional

from transformers import (
    AutoProcessor,
    RTDetrForObjectDetection,
    AutoImageProcessor,
    AutoModelForDepthEstimation,
)

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as safetensors_load_file

from gradio.themes import Soft
from gradio.themes.utils import colors, fonts, sizes

# ============================================================
# Theme
# ============================================================

colors.orange_red = colors.Color(
    name="orange_red",
    c50="#FFF0E5",
    c100="#FFE0CC",
    c200="#FFC299",
    c300="#FFA366",
    c400="#FF8533",
    c500="#FF4500",
    c600="#E63E00",
    c700="#CC3700",
    c800="#B33000",
    c900="#992900",
    c950="#802200",
)


class OrangeRedTheme(Soft):
    def __init__(
        self,
        *,
        primary_hue: colors.Color | str = colors.gray,
        secondary_hue: colors.Color | str = colors.orange_red,
        neutral_hue: colors.Color | str = colors.slate,
        text_size: sizes.Size | str = sizes.text_lg,
        font: fonts.Font | str | Iterable[fonts.Font | str] = (
            fonts.GoogleFont("Outfit"),
            "Arial",
            "sans-serif",
        ),
        font_mono: fonts.Font | str | Iterable[fonts.Font | str] = (
            fonts.GoogleFont("IBM Plex Mono"),
            "ui-monospace",
            "monospace",
        ),
    ):
        super().__init__(
            primary_hue=primary_hue,
            secondary_hue=secondary_hue,
            neutral_hue=neutral_hue,
            text_size=text_size,
            font=font,
            font_mono=font_mono,
        )
        super().set(
            background_fill_primary="*primary_50",
            background_fill_primary_dark="*primary_900",
            body_background_fill="linear-gradient(135deg, *primary_200, *primary_100)",
            body_background_fill_dark="linear-gradient(135deg, *primary_900, *primary_800)",
            button_primary_text_color="white",
            button_primary_text_color_hover="white",
            button_primary_background_fill="linear-gradient(90deg, *secondary_500, *secondary_600)",
            button_primary_background_fill_hover="linear-gradient(90deg, *secondary_600, *secondary_700)",
            button_primary_background_fill_dark="linear-gradient(90deg, *secondary_600, *secondary_700)",
            button_primary_background_fill_hover_dark="linear-gradient(90deg, *secondary_500, *secondary_600)",
            button_secondary_text_color="black",
            button_secondary_text_color_hover="white",
            button_secondary_background_fill="linear-gradient(90deg, *primary_300, *primary_300)",
            button_secondary_background_fill_hover="linear-gradient(90deg, *primary_400, *primary_400)",
            button_secondary_background_fill_dark="linear-gradient(90deg, *primary_500, *primary_600)",
            button_secondary_background_fill_hover_dark="linear-gradient(90deg, *primary_500, *primary_500)",
            slider_color="*secondary_500",
            slider_color_dark="*secondary_600",
            block_title_text_weight="600",
            block_border_width="3px",
            block_shadow="*shadow_drop_lg",
            button_primary_shadow="*shadow_drop_lg",
            button_large_padding="11px",
            color_accent_soft="*primary_100",
            block_label_background_fill="*primary_200",
        )


orange_red_theme = OrangeRedTheme()

# ============================================================
# Device
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch.__version__ =", torch.__version__)
print("torch.version.cuda =", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("current device:", torch.cuda.current_device())
    print("device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
print("Using device:", device)

# ============================================================
# AIO version (Space variable)
# ============================================================

AIO_REPO_ID = "Pr0f3ssi0n4ln00b/Phr00t-Qwen-Rapid-AIO"
DEFAULT_AIO_VERSION = "v19"

_VER_RE = re.compile(r"^v\d+$")
_DIGITS_RE = re.compile(r"^\d+$")


def _normalize_version(raw: str) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if _VER_RE.fullmatch(s):
        return s
    if _DIGITS_RE.fullmatch(s):
        return f"v{s}"
    return None


_AIO_ENV_RAW = os.environ.get("AIO_VERSION", "")
_AIO_ENV_NORM = _normalize_version(_AIO_ENV_RAW)

AIO_VERSION = _AIO_ENV_NORM or DEFAULT_AIO_VERSION
AIO_VERSION_SOURCE = "env" if _AIO_ENV_NORM else "default(v19)"

print(f"AIO_VERSION (env raw) = {_AIO_ENV_RAW!r}")
print(f"AIO_VERSION (normalized) = {_AIO_ENV_NORM!r}")
print(f"Using AIO_VERSION = {AIO_VERSION} ({AIO_VERSION_SOURCE})")

# ============================================================
# Pipeline
# ============================================================

from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: F401
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

dtype = torch.bfloat16


def _load_pipe_with_version(version: str) -> QwenImageEditPlusPipeline:
    sub = f"{version}/transformer"
    print(f"📦 Loading AIO transformer: {AIO_REPO_ID} / {sub}")
    p = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        transformer=QwenImageTransformer2DModel.from_pretrained(
            AIO_REPO_ID,
            subfolder=sub,
            torch_dtype=dtype,
            device_map="cuda",
        ),
        torch_dtype=dtype,
    ).to(device)
    return p


try:
    pipe = _load_pipe_with_version(AIO_VERSION)
except Exception:
    print("❌ Failed to load requested AIO_VERSION. Falling back to v19.")
    print("---- exception ----")
    print(traceback.format_exc())
    print("-------------------")
    AIO_VERSION = DEFAULT_AIO_VERSION
    AIO_VERSION_SOURCE = "fallback_to_v19"
    pipe = _load_pipe_with_version(AIO_VERSION)

try:
    pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
    print("Flash Attention 3 Processor set successfully.")
except Exception as e:
    print(f"Warning: Could not set FA3 processor: {e}")

MAX_SEED = np.iinfo(np.int32).max

# ============================================================
# Derived conditioning: DWPose + Depth
# ============================================================

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

# Lazy caches keyed by device string ("cpu" / "cuda")
_DWPOSE_CACHE = {}
_DEPTH_CACHE = {}


def _derived_device(use_gpu: bool) -> torch.device:
    return torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")


def _load_depth_models(dev: torch.device):
    key = str(dev)
    if key in _DEPTH_CACHE:
        return _DEPTH_CACHE[key]
    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(dev)
    model.eval()
    _DEPTH_CACHE[key] = (proc, model)
    return _DEPTH_CACHE[key]


def _load_dwpose(use_gpu: bool, *, to_openpose: bool = True, mode: str = "balanced", backend: str = "onnxruntime"):
    """
    DWPose-ish wholebody via rtmlib Wholebody (RTMW-DW by default in rtmlib downloads).
    """
    key = ("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu", bool(to_openpose), str(mode), str(backend))
    if key in _DWPOSE_CACHE:
        return _DWPOSE_CACHE[key]

    try:
        from rtmlib import Wholebody
    except Exception as e:
        raise gr.Error(
            "rtmlib not available. Add `rtmlib` to requirements.txt.\n"
            f"Import error: {e}"
        )

    device_str = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    try:
        model = Wholebody(
            to_openpose=bool(to_openpose),
            mode=str(mode),
            backend=str(backend),
            device=device_str,
        )
    except Exception as e:
        if device_str == "cuda":
            print(f"⚠️ rtmlib Wholebody CUDA init failed: {e} -> falling back to CPU")
            model = Wholebody(
                to_openpose=bool(to_openpose),
                mode=str(mode),
                backend=str(backend),
                device="cpu",
            )
        else:
            raise

    _DWPOSE_CACHE[key] = model
    return model


def make_dwpose_map_debug(
    img: Image.Image,
    *,
    use_gpu: bool,
    kp_thresh: float = 0.20,
    to_openpose: bool = True,
    openpose_skeleton: Optional[bool] = None,
) -> Image.Image:
    """
    Run rtmlib Wholebody and attempt to draw with rtmlib.draw_skeleton,
    BUT includes verbose debugging prints so we can see shapes / K.

    IMPORTANT:
      - If to_openpose=True, outputs commonly have K=134 (openpose wholebody).
      - If to_openpose=False, outputs commonly have K=133 (coco wholebody).
      - rtmlib.draw_skeleton needs correct openpose_skeleton flag AND correct shape.
    """
    img = img.convert("RGB")
    wb = _load_dwpose(use_gpu=bool(use_gpu), to_openpose=bool(to_openpose))
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    keypoints, scores = wb(bgr)

    # -------------------- DEBUGGER --------------------
    kps = np.asarray(keypoints)
    sc = np.asarray(scores)

    print("[DWPose debug] keypoints type:", type(keypoints), "scores type:", type(scores))
    print("[DWPose debug] kps.shape:", getattr(kps, "shape", None), "dtype:", getattr(kps, "dtype", None))
    print("[DWPose debug] sc.shape :", getattr(sc, "shape", None), "dtype:", getattr(sc, "dtype", None))

    if isinstance(keypoints, list):
        print("[DWPose debug] keypoints list len:", len(keypoints))
    if isinstance(scores, list):
        print("[DWPose debug] scores list len:", len(scores))

    try:
        if hasattr(kps, "shape") and len(kps.shape) >= 2:
            K = kps.shape[-2]  # works for (K,2) and (N,K,2)
            print("[DWPose debug] inferred K (num keypoints):", int(K))
    except Exception as e:
        print("[DWPose debug] could not infer K:", e)

    try:
        if kps.ndim == 3:
            print("[DWPose debug] first person first 3 kpts:", kps[0, :3, :])
            if sc.ndim >= 2:
                print("[DWPose debug] first person first 3 scores:", sc[0, :3])
        elif kps.ndim == 2:
            print("[DWPose debug] first 3 kpts:", kps[:3, :])
            if sc.ndim >= 1:
                print("[DWPose debug] first 3 scores:", sc[:3])
    except Exception as e:
        print("[DWPose debug] sample print failed:", e)
    # ------------------ END DEBUGGER ------------------

    # Attempt to draw (this is what currently errors for you)
    try:
        from rtmlib import draw_skeleton
    except Exception as e:
        raise gr.Error(f"rtmlib draw_skeleton import failed: {e}")

    canvas = np.zeros_like(bgr, dtype=np.uint8)

    # IMPORTANT: draw_skeleton in your pasted code infers skeleton by num_keypoints,
    # but also needs correct openpose_skeleton flag depending on whether K is openpose-style.
    # For debug run, we allow:
    #   - openpose_skeleton override if provided
    #   - else: default to 'to_openpose' (best guess)
    if openpose_skeleton is None:
        openpose_skeleton = bool(to_openpose)

    # Normalize shapes BEFORE calling draw_skeleton so it doesn't mis-read K as 2
    kps2 = np.asarray(keypoints)
    sc2 = np.asarray(scores)

    # If single instance comes back as (K,2) we must expand before draw_skeleton reads shape[1]
    if kps2.ndim == 2 and kps2.shape[-1] == 2:
        kps2 = kps2[None, :, :]
    if sc2.ndim == 1:
        sc2 = sc2[None, :]

    # Now call rtmlib's draw
    out = draw_skeleton(
        canvas,
        kps2,
        sc2,
        openpose_skeleton=bool(openpose_skeleton),
        kpt_thr=float(kp_thresh),
    )

    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    return Image.fromarray(out_rgb)


def make_depth_map(img: Image.Image, *, use_gpu: bool) -> Image.Image:
    """Return a grayscale (RGB) depth map using Depth Anything V2 Small."""
    img = img.convert("RGB")
    dev = _derived_device(use_gpu)
    proc, model = _load_depth_models(dev)

    inputs = proc(images=img, return_tensors="pt")
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs)

    pred = out.predicted_depth
    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1),
        size=(img.height, img.width),
        mode="bicubic",
        align_corners=False,
    ).squeeze(1)[0]

    arr = pred.detach().float().cpu().numpy()
    arr = arr - float(arr.min())
    denom = float(arr.max()) + 1e-8
    arr = arr / denom

    depth8 = (arr * 255.0).clip(0, 255).astype(np.uint8)
    depth_img = Image.fromarray(depth8, mode="L").convert("RGB")
    return depth_img


def _append_to_gallery(existing, new_img: Image.Image):
    items = []
    if existing:
        for it in existing:
            pil = _to_pil_rgb(it)
            if pil is not None:
                items.append(pil)
    items.append(new_img)
    return items


# ============================================================
# LoRA adapters + presets
# ============================================================

NONE_LORA = "None"

ADAPTER_SPECS = {
    "Consistance": {
        "type": "single",
        "repo": "Pr0f3ssi0n4ln00b/QIE_2511_Consistency_Lora",
        "weights": "qe2511_consis_alpha_patched.safetensors",
        "adapter_name": "Consistency",
        "strength": 0.6,
    },
    "Semirealistic-photo-detailer": {
        "type": "single",
        "repo": "rzgar/Qwen-Image-Edit-semi-realistic-detailer",
        "weights": "Qwen-Image-Edit-Anime-Semi-Realistic-Detailer-v1.safetensors",
        "adapter_name": "semirealistic",
        "strength": 1.0,
    },
    "AnyPose": {
        "type": "package",
        "requires_two_images": True,
        "image2_label": "Upload Pose Reference (Image 2)",
        "parts": [
            {
                "repo": "lilylilith/AnyPose",
                "weights": "2511-AnyPose-base-000006250.safetensors",
                "adapter_name": "anypose-base",
                "strength": 0.7,
            },
            {
                "repo": "lilylilith/AnyPose",
                "weights": "2511-AnyPose-helper-00006000.safetensors",
                "adapter_name": "anypose-helper",
                "strength": 0.7,
            },
        ],
    },
    "Any2Real_2601": {
        "type": "single",
        "repo": "lrzjason/Anything2Real_2601",
        "weights": "anything2real_2601_A_final_patched.safetensors",
        "adapter_name": "photoreal",
        "strength": 1.0,
    },
    "Hyperrealistic-Portrait": {
        "type": "single",
        "repo": "prithivMLmods/Qwen-Image-Edit-2511-Hyper-Realistic-Portrait",
        "weights": "HRP_20.safetensors",
        "adapter_name": "HRPortrait",
        "strength": 1.0,
    },
    "Ultrarealistic-Portrait": {
        "type": "single",
        "repo": "prithivMLmods/Qwen-Image-Edit-2511-Ultra-Realistic-Portrait",
        "weights": "URP_20.safetensors",
        "adapter_name": "URPortrait",
        "strength": 1.0,
    },
    "BFS-Best-FaceSwap": {
        "type": "single",
        "requires_two_images": True,
        "image2_label": "Upload Head/Face Donor (Image 2)",
        "repo": "Alissonerdx/BFS-Best-Face-Swap",
        "weights": "bfs_head_v5_2511_original.safetensors",
        "adapter_name": "BFS-Best-Faceswap",
        "strength": 1.0,
        "needs_alpha_fix": True,
    },
    "BFS-Best-FaceSwap-merge": {
        "type": "single",
        "requires_two_images": True,
        "image2_label": "Upload Head/Face Donor (Image 2)",
        "repo": "Alissonerdx/BFS-Best-Face-Swap",
        "weights": "bfs_head_v5_2511_merged_version_rank_32_fp32.safetensors",
        "adapter_name": "BFS-Best-Faceswap-merge",
        "strength": 1.1,
        "needs_alpha_fix": True,
    },
    "F2P": {
        "type": "single",
        "repo": "DiffSynth-Studio/Qwen-Image-Edit-F2P",
        "weights": "edit_0928_lora_step40000.safetensors",
        "adapter_name": "F2P",
        "strength": 1.0,
    },
    "Multiple-Angles": {
        "type": "single",
        "repo": "dx8152/Qwen-Edit-2509-Multiple-angles",
        "weights": "镜头转换.safetensors",
        "adapter_name": "multiple-angles",
        "strength": 1.0,
    },
    "Light-Restoration": {
        "type": "single",
        "repo": "dx8152/Qwen-Image-Edit-2509-Light_restoration",
        "weights": "移除光影.safetensors",
        "adapter_name": "light-restoration",
        "strength": 1.0,
    },
    "Relight": {
        "type": "single",
        "repo": "dx8152/Qwen-Image-Edit-2509-Relight",
        "weights": "Qwen-Edit-Relight.safetensors",
        "adapter_name": "relight",
        "strength": 1.0,
    },
    "Multi-Angle-Lighting": {
        "type": "single",
        "repo": "dx8152/Qwen-Edit-2509-Multi-Angle-Lighting",
        "weights": "多角度灯光-251116.safetensors",
        "adapter_name": "multi-angle-lighting",
        "strength": 1.0,
    },
    "Edit-Skin": {
        "type": "single",
        "repo": "tlennon-ie/qwen-edit-skin",
        "weights": "qwen-edit-skin_1.1_000002750.safetensors",
        "adapter_name": "edit-skin",
        "strength": 1.0,
    },
    "Next-Scene": {
        "type": "single",
        "repo": "lovis93/next-scene-qwen-image-lora-2509",
        "weights": "next-scene_lora-v2-3000.safetensors",
        "adapter_name": "next-scene",
        "strength": 1.0,
    },
    "Flat-Log": {
        "type": "single",
        "repo": "tlennon-ie/QwenEdit2509-FlatLogColor",
        "weights": "QwenEdit2509-FlatLogColor.safetensors",
        "adapter_name": "flat-log",
        "strength": 1.0,
    },
    "Upscale-Image": {
        "type": "single",
        "repo": "vafipas663/Qwen-Edit-2509-Upscale-LoRA",
        "weights": "qwen-edit-enhance_64-v3_000001000.safetensors",
        "adapter_name": "upscale-image",
        "strength": 1.0,
    },
    "Upscale2K": {
        "type": "single",
        "repo": "valiantcat/Qwen-Image-Edit-2509-Upscale2K",
        "weights": "qwen_image_edit_2509_upscale.safetensors",
        "adapter_name": "upscale-2k",
        "strength": 1.0,
        "target_long_edge": 2048,
    },
}

LORA_PRESET_PROMPTS = {
    "Any2Real_2601": "change the picture 1 to realistic photograph",
    "Semirealistic-photo-detailer": "transform the image to semi-realistic image",
    "AnyPose": "Make the person in image 1 do the exact same pose of the person in image 2. Changing the style and background of the image of the person in image 1 is undesirable, so don't do it. The new pose should be pixel accurate to the pose we are trying to copy. The position of the arms and head and legs should be the same as the pose we are trying to copy. Change the field of view and angle to match exactly image 2. Head tilt and eye gaze pose should match the person in image 2.",
    "Hyperrealistic-Portrait": "Transform the image into an ultra-realistic photorealistic portrait with strict identity preservation, facing straight to the camera. Enhance pore-level skin textures, realistic moisture effects, and natural wet hair clumping against the skin. Apply cool-toned soft-box lighting with subtle highlights and shadows, maintain realistic green-hazel eye catchlights without synthetic gloss, and preserve soft natural lip texture. Use shallow depth of field with a clean bokeh background, an 85mm macro photographic look, and raw photo grading without retouching to maintain realism and original details.",
    "Ultrarealistic-Portrait": "Transform the image into an ultra-realistic glamour portrait while strictly preserving the subject’s identity. Apply a close-up composition with a slight head tilt and a hand near the face, enhance cinematic directional lighting with dramatic fashion-style highlights, and refine makeup details including glowing skin, glossy lips, luminous highlighter, and defined eyes. Increase skin realism with detailed epidermal textures such as micropores, microhairs, subtle oil sheen, natural highlights, soft wrinkles, and subsurface scattering. Maintain a luxury fashion-magazine look in a 9:16 aspect ratio, preserving realism, facial structure, and original details without over-smoothing or retouching.",
    "Upscale2K": "Upscale this picture to 4K resolution.",
    "BFS-Best-FaceSwap": "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k",
    "BFS-Best-FaceSwap-merge": "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k",
}

LOADED_ADAPTERS = set()

# ============================================================
# Helpers: resolution
# ============================================================

def _round_to_multiple(x: int, m: int) -> int:
    return max(m, (int(x) // m) * m)

def compute_canvas_dimensions_from_area(
    image: Image.Image,
    target_area: int,
    multiple_of: int,
) -> tuple[int, int]:
    w, h = image.size
    aspect = w / h if h else 1.0

    from qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions

    width, height = calculate_dimensions(int(target_area), float(aspect))
    width = _round_to_multiple(int(width), int(multiple_of))
    height = _round_to_multiple(int(height), int(multiple_of))
    return width, height

def get_target_area_for_lora(
    image: Image.Image,
    lora_adapter: str,
    user_target_megapixels: float,
) -> int:
    spec = ADAPTER_SPECS.get(lora_adapter, {})

    if "target_area" in spec:
        try:
            return int(spec["target_area"])
        except Exception:
            pass

    if "target_megapixels" in spec:
        try:
            mp = float(spec["target_megapixels"])
            return int(mp * 1024 * 1024)
        except Exception:
            pass

    if "target_long_edge" in spec:
        try:
            long_edge = int(spec["target_long_edge"])
            w, h = image.size
            if w >= h:
                new_w = long_edge
                new_h = int(round(long_edge * (h / w)))
            else:
                new_h = long_edge
                new_w = int(round(long_edge * (w / h)))
            return int(new_w * new_h)
        except Exception:
            pass

    return int(float(user_target_megapixels) * 1024 * 1024)

# ============================================================
# Helpers: multi-input routing + gallery normalization
# ============================================================

def lora_requires_two_images(lora_adapter: str) -> bool:
    return bool(ADAPTER_SPECS.get(lora_adapter, {}).get("requires_two_images", False))

def image2_label_for_lora(lora_adapter: str) -> str:
    return str(ADAPTER_SPECS.get(lora_adapter, {}).get("image2_label", "Upload Reference (Image 2)"))

def _to_pil_rgb(x) -> Optional[Image.Image]:
    if x is None:
        return None
    if isinstance(x, tuple) and len(x) >= 1:
        x = x[0]
        if x is None:
            return None
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if isinstance(x, np.ndarray):
        return Image.fromarray(x).convert("RGB")
    try:
        return Image.fromarray(np.array(x)).convert("RGB")
    except Exception:
        return None

def build_labeled_images(
    img1: Image.Image,
    img2: Optional[Image.Image],
    extra_imgs: Optional[list[Image.Image]],
) -> dict[str, Image.Image]:
    labeled: dict[str, Image.Image] = {}
    idx = 1
    labeled[f"image_{idx}"] = img1
    idx += 1
    if img2 is not None:
        labeled[f"image_{idx}"] = img2
        idx += 1
    if extra_imgs:
        for im in extra_imgs:
            if im is None:
                continue
            labeled[f"image_{idx}"] = im
            idx += 1
    return labeled

# ============================================================
# Helpers: BFS alpha key fix
# ============================================================

def _inject_missing_alpha_keys(state_dict: dict) -> dict:
    bases = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k.endswith(".lora_down.weight") and v.ndim >= 1:
            base = k[: -len(".lora_down.weight")]
            rank = int(v.shape[0])
            bases[base] = rank

    for base, rank in bases.items():
        alpha_tensor = torch.tensor(float(rank), dtype=torch.float32)
        full_alpha = f"{base}.alpha"
        if full_alpha not in state_dict:
            state_dict[full_alpha] = alpha_tensor
        if base.startswith("diffusion_model."):
            stripped_base = base[len("diffusion_model.") :]
            stripped_alpha = f"{stripped_base}.alpha"
            if stripped_alpha not in state_dict:
                state_dict[stripped_alpha] = alpha_tensor
    return state_dict

def _filter_to_diffusers_lora_keys(state_dict: dict) -> tuple[dict, dict]:
    keep_suffixes = (
        ".lora_up.weight",
        ".lora_down.weight",
        ".lora_mid.weight",
        ".alpha",
        ".lora_alpha",
    )
    dropped_patch = 0
    dropped_other = 0
    kept = 0
    normalized_alpha = 0

    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            dropped_other += 1
            continue
        if k.endswith(".diff") or k.endswith(".diff_b"):
            dropped_patch += 1
            continue
        if not k.endswith(keep_suffixes):
            dropped_other += 1
            continue
        if k.endswith(".lora_alpha"):
            base = k[: -len(".lora_alpha")]
            k2 = f"{base}.alpha"
            out[k2] = v.float() if v.dtype != torch.float32 else v
            normalized_alpha += 1
            kept += 1
            continue
        out[k] = v
        kept += 1

    stats = {
        "kept": kept,
        "dropped_patch": dropped_patch,
        "dropped_other": dropped_other,
        "normalized_alpha": normalized_alpha,
    }
    return out, stats

def _duplicate_stripped_prefix_keys(state_dict: dict, prefix: str = "diffusion_model.") -> dict:
    out = dict(state_dict)
    for k, v in list(state_dict.items()):
        if not k.startswith(prefix):
            continue
        stripped = k[len(prefix) :]
        if stripped not in out:
            out[stripped] = v
    return out

def _load_lora_weights_with_fallback(repo: str, weight_name: str, adapter_name: str, needs_alpha_fix: bool = False):
    try:
        pipe.load_lora_weights(repo, weight_name=weight_name, adapter_name=adapter_name)
        return
    except (KeyError, ValueError) as e:
        if not needs_alpha_fix:
            raise
        print(
            "⚠️ LoRA load failed (will try safe dict fallback). "
            f"Adapter={adapter_name!r} file={weight_name!r} error={type(e).__name__}: {e}"
        )
        local_path = hf_hub_download(repo_id=repo, filename=weight_name)
        sd = safetensors_load_file(local_path)

        sd = _inject_missing_alpha_keys(sd)
        sd, stats = _filter_to_diffusers_lora_keys(sd)
        sd = _duplicate_stripped_prefix_keys(sd)

        print(
            "🧹 LoRA dict cleanup stats: "
            f"kept={stats['kept']} dropped_patch={stats['dropped_patch']} "
            f"dropped_other={stats['dropped_other']} normalized_alpha={stats['normalized_alpha']}"
        )
        pipe.load_lora_weights(sd, adapter_name=adapter_name)
        return

def _ensure_loaded_and_get_active_adapters(selected_lora: str):
    spec = ADAPTER_SPECS.get(selected_lora)
    if not spec:
        raise gr.Error(f"Configuration not found for: {selected_lora}")

    adapter_names = []
    adapter_weights = []

    if spec.get("type") == "package":
        parts = spec.get("parts", [])
        if not parts:
            raise gr.Error(f"Package spec has no parts: {selected_lora}")
        for part in parts:
            repo = part["repo"]
            weights = part["weights"]
            adapter_name = part["adapter_name"]
            strength = float(part.get("strength", 1.0))
            needs_alpha_fix = bool(part.get("needs_alpha_fix", False))

            if adapter_name not in LOADED_ADAPTERS:
                print(f"--- Downloading and Loading Adapter Part: {selected_lora} / {adapter_name} ---")
                try:
                    _load_lora_weights_with_fallback(
                        repo=repo,
                        weight_name=weights,
                        adapter_name=adapter_name,
                        needs_alpha_fix=needs_alpha_fix,
                    )
                    LOADED_ADAPTERS.add(adapter_name)
                except Exception as e:
                    raise gr.Error(f"Failed to load adapter part {selected_lora}/{adapter_name}: {e}")
            else:
                print(f"--- Adapter part already loaded: {selected_lora} / {adapter_name} ---")
            adapter_names.append(adapter_name)
            adapter_weights.append(strength)
    else:
        repo = spec["repo"]
        weights = spec["weights"]
        adapter_name = spec["adapter_name"]
        strength = float(spec.get("strength", 1.0))
        needs_alpha_fix = bool(spec.get("needs_alpha_fix", False))

        if adapter_name not in LOADED_ADAPTERS:
            print(f"--- Downloading and Loading Adapter: {selected_lora} ---")
            try:
                _load_lora_weights_with_fallback(
                    repo=repo,
                    weight_name=weights,
                    adapter_name=adapter_name,
                    needs_alpha_fix=needs_alpha_fix,
                )
                LOADED_ADAPTERS.add(adapter_name)
            except Exception as e:
                raise gr.Error(f"Failed to load adapter {selected_lora}: {e}")
        else:
            print(f"--- Adapter {selected_lora} is already loaded. ---")

        adapter_names = [adapter_name]
        adapter_weights = [strength]

    return adapter_names, adapter_weights

# ============================================================
# UI handlers
# ============================================================

def on_lora_change_ui(selected_lora, current_prompt, current_extras_condition_only):
    if selected_lora != NONE_LORA:
        preset = LORA_PRESET_PROMPTS.get(selected_lora, "")
        if preset and (current_prompt is None or str(current_prompt).strip() == ""):
            prompt_update = gr.update(value=preset)
        else:
            prompt_update = gr.update(value=current_prompt)
    else:
        prompt_update = gr.update(value=current_prompt)

    if lora_requires_two_images(selected_lora):
        img2_update = gr.update(visible=True, label=image2_label_for_lora(selected_lora))
    else:
        img2_update = gr.update(visible=False, value=None, label="Upload Reference (Image 2)")

    if selected_lora in ("BFS-Best-FaceSwap", "BFS-Best-FaceSwap-merge", "AnyPose"):
        extras_update = gr.update(value=True)
    else:
        extras_update = gr.update(value=current_extras_condition_only)

    return prompt_update, img2_update, extras_update

# ============================================================
# UI helpers: output routing + derived conditioning
# ============================================================

def set_output_as_image1(last):
    if last is None:
        raise gr.Error("No output available yet.")
    return gr.update(value=last)

def set_output_as_image2(last):
    if last is None:
        raise gr.Error("No output available yet.")
    return gr.update(value=last)

def set_output_as_extra(last, existing_extra):
    if last is None:
        raise gr.Error("No output available yet.")
    return _append_to_gallery(existing_extra, last)

@spaces.GPU
def add_derived_ref(
    img1,
    existing_extra,
    derived_type,
    derived_use_gpu,
    derived_max_people,  # kept for UI compatibility; not used by dwpose here
    derived_dwpose_to_openpose,
    derived_dwpose_openpose_flag,
):
    if img1 is None:
        raise gr.Error("Please upload Image 1 first.")

    if derived_type == "None":
        return gr.update(value=existing_extra), gr.update(visible=False, value=None)

    base = img1.convert("RGB")

    if derived_type == "Pose (DWPose / rtmlib) [DEBUG]":
        derived = make_dwpose_map_debug(
            base,
            use_gpu=bool(derived_use_gpu),
            kp_thresh=0.20,
            to_openpose=bool(derived_dwpose_to_openpose),
            openpose_skeleton=(None if derived_dwpose_openpose_flag == "Auto" else (derived_dwpose_openpose_flag == "True")),
        )
    elif derived_type == "Depth (Depth Anything V2 Small)":
        derived = make_depth_map(base, use_gpu=bool(derived_use_gpu))
    else:
        raise gr.Error(f"Unknown derived type: {derived_type}")

    new_gallery = _append_to_gallery(existing_extra, derived)
    return gr.update(value=new_gallery), gr.update(visible=True, value=derived)

# ============================================================
# Inference
# ============================================================

@spaces.GPU
def infer(
    input_image_1,
    input_image_2,
    input_images_extra,
    prompt,
    lora_adapter,
    seed,
    randomize_seed,
    guidance_scale,
    steps,
    target_megapixels,
    extras_condition_only,
    pad_to_canvas,
    progress=gr.Progress(track_tqdm=True),
):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if input_image_1 is None:
        raise gr.Error("Please upload Image 1.")

    if lora_adapter == NONE_LORA:
        try:
            pipe.set_adapters([], adapter_weights=[])
        except Exception:
            if LOADED_ADAPTERS:
                pipe.set_adapters(list(LOADED_ADAPTERS), adapter_weights=[0.0] * len(LOADED_ADAPTERS))
    else:
        adapter_names, adapter_weights = _ensure_loaded_and_get_active_adapters(lora_adapter)
        pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)

    if randomize_seed:
        seed = random.randint(0, MAX_SEED)

    generator = torch.Generator(device=device).manual_seed(seed)
    negative_prompt = (
        "worst quality, low quality, bad anatomy, bad hands, text, error, missing fingers, "
        "extra digit, fewer digits, cropped, jpeg artifacts, signature, watermark, username, blurry"
    )

    img1 = input_image_1.convert("RGB")
    img2 = input_image_2.convert("RGB") if input_image_2 is not None else None

    extra_imgs: list[Image.Image] = []
    if input_images_extra:
        for item in input_images_extra:
            pil = _to_pil_rgb(item)
            if pil is not None:
                extra_imgs.append(pil)

    if lora_requires_two_images(lora_adapter) and img2 is None:
        raise gr.Error("This LoRA needs two images. Please upload Image 2 as well.")

    labeled = build_labeled_images(img1, img2, extra_imgs)

    pipe_images = list(labeled.values())
    if len(pipe_images) == 1:
        pipe_images = pipe_images[0]

    target_area = get_target_area_for_lora(img1, lora_adapter, float(target_megapixels))
    width, height = compute_canvas_dimensions_from_area(
        img1,
        target_area=target_area,
        multiple_of=int(pipe.vae_scale_factor * 2),
    )

    vae_image_indices = None
    if extras_condition_only:
        if isinstance(pipe_images, list) and len(pipe_images) > 2:
            vae_image_indices = [0, 1] if len(pipe_images) >= 2 else [0]

    try:
        print(
            "[DEBUG][infer] submitting request | "
            f"lora_adapter={lora_adapter!r} seed={seed} prompt={prompt!r}"
        )

        result = pipe(
            image=pipe_images,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            generator=generator,
            true_cfg_scale=guidance_scale,
            vae_image_indices=vae_image_indices,
            pad_to_canvas=bool(pad_to_canvas),
        ).images[0]
        return result, seed, result
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@spaces.GPU
def infer_example(input_image, prompt, lora_adapter):
    if input_image is None:
        return None, 0, None
    input_pil = input_image.convert("RGB")
    guidance_scale = 1.0
    steps = 4
    result, seed, last = infer(input_pil, None, None, prompt, lora_adapter, 0, True, guidance_scale, steps, 1.0, True, True)
    return result, seed, last

# ============================================================
# UI
# ============================================================

css = """
#col-container {
    margin: 0 auto;
    max-width: 960px;
}
#main-title h1 {font-size: 2.1em !important;}
"""

aio_status_line = (
    f"**AIO transformer version:** `{AIO_VERSION}`  "
    f"({AIO_VERSION_SOURCE}; env `AIO_VERSION`={_AIO_ENV_RAW!r})"
)

with gr.Blocks() as demo:
    with gr.Column(elem_id="col-container"):
        gr.Markdown("# **Qwen-Image-Edit-2511-LoRAs-Fast**", elem_id="main-title")
        gr.Markdown(
            "Perform diverse image edits using specialized "
            "[LoRA](https://huggingface.co/models?other=base_model:adapter:Qwen/Qwen-Image-Edit-2511) adapters for the "
            "[Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) model. Uses a Diffusers compatible extraction of the transformers from Phr00t's Rapid AIO merge. If a different AIO version is desired, copy the space and set the space variable to change version.'"
        )
        gr.Markdown(aio_status_line)

        with gr.Row(equal_height=True):
            with gr.Column():
                input_image_1 = gr.Image(label="Upload Image 1 (Base / Target)", type="pil", height=290)
                input_image_2 = gr.Image(label="Upload Reference (Image 2)", type="pil", height=290, visible=False)

                input_images_extra = gr.Gallery(
                    label="Upload Additional Images (auto-indexed after Image 1/2)",
                    type="pil",
                    height=290,
                    columns=4,
                    rows=2,
                    interactive=True,
                )

                prompt = gr.Text(
                    label="Edit Prompt",
                    show_label=True,
                    placeholder="e.g., transform into photo..",
                )

                run_button = gr.Button("Edit Image", variant="primary")

            with gr.Column():
                output_image = gr.Image(label="Output Image", interactive=False, format="png", height=353)

                last_output = gr.State(value=None)

                with gr.Row():
                    btn_out_to_img1 = gr.Button("⬅️ Output → Image 1", variant="secondary")
                    btn_out_to_img2 = gr.Button("⬅️ Output → Image 2", variant="secondary")
                    btn_out_to_extra = gr.Button("➕ Output → Extra Ref", variant="secondary")

                derived_preview = gr.Image(
                    label="Derived Conditioning Preview",
                    interactive=False,
                    format="png",
                    height=200,
                    visible=False,
                )

                with gr.Row():
                    lora_choices = [NONE_LORA] + list(ADAPTER_SPECS.keys())
                    lora_adapter = gr.Dropdown(
                        label="Choose Editing Style",
                        choices=lora_choices,
                        value=NONE_LORA,
                    )

                with gr.Accordion("Advanced Settings", open=False, visible=True):
                    with gr.Accordion("Derived Conditioning (Pose / Depth)", open=False):
                        derived_type = gr.Dropdown(
                            label="Derived Type (from Image 1)",
                            choices=[
                                "None",
                                "Pose (DWPose / rtmlib) [DEBUG]",
                                "Depth (Depth Anything V2 Small)",
                            ],
                            value="None",
                        )
                        derived_use_gpu = gr.Checkbox(label="Use GPU for derived model", value=False)

                        # kept for UI compatibility (not used by dwpose here)
                        derived_max_people = gr.Slider(
                            label="Max people (unused for dwpose)",
                            minimum=1,
                            maximum=10,
                            step=1,
                            value=4,
                        )

                        derived_dwpose_to_openpose = gr.Checkbox(
                            label="DWPose output: to_openpose=True (likely K=134)",
                            value=True,
                        )
                        derived_dwpose_openpose_flag = gr.Dropdown(
                            label="draw_skeleton openpose_skeleton flag",
                            choices=["Auto", "True", "False"],
                            value="Auto",
                        )

                        add_derived_btn = gr.Button("➕ Add derived ref to Extras (and print debug to logs)")

                    seed = gr.Slider(label="Seed", minimum=0, maximum=MAX_SEED, step=1, value=0)
                    randomize_seed = gr.Checkbox(label="Randomize Seed", value=True)
                    guidance_scale = gr.Slider(label="Guidance Scale", minimum=1.0, maximum=10.0, step=0.1, value=1.0)
                    steps = gr.Slider(label="Inference Steps", minimum=1, maximum=50, step=1, value=4)
                    target_megapixels = gr.Slider(
                        label="Target Megapixels (canvas)",
                        minimum=0.5,
                        maximum=6.0,
                        step=0.1,
                        value=1.0,
                    )
                    extras_condition_only = gr.Checkbox(
                        label="Extra references are conditioning-only (exclude from VAE)",
                        value=True,
                    )
                    pad_to_canvas = gr.Checkbox(
                        label="Pad images to canvas aspect (avoid warping)",
                        value=True,
                    )

        lora_adapter.change(
            fn=on_lora_change_ui,
            inputs=[lora_adapter, prompt, extras_condition_only],
            outputs=[prompt, input_image_2, extras_condition_only],
        )

        gr.Examples(
            examples=[
                ["examples/5.jpg", "Remove shadows and relight the image using soft lighting.", "Light-Restoration"],
                ["examples/4.jpg", "Use a subtle golden-hour filter with smooth light diffusion.", "Relight"],
                ["examples/2.jpeg", "Rotate the camera 45 degrees to the left.", "Multiple-Angles"],
                [
                    "examples/12.jpg",
                    "flatcolor Desaturate the image and lower the contrast to create a flat, ungraded look similar to a camera log profile. Preserve details in the highlights and shadows.",
                    "Flat-Log",
                ],
                ["examples/7.jpg", "Light source from the Right Rear", "Multi-Angle-Lighting"],
                ["examples/10.jpeg", "Upscale the image.", "Upscale-Image"],
                ["examples/7.jpg", "Light source from the Below", "Multi-Angle-Lighting"],
                ["examples/2.jpeg", "Switch the camera to a top-down right corner view.", "Multiple-Angles"],
                [
                    "examples/9.jpg",
                    "The camera moves slightly forward as sunlight breaks through the clouds, casting a soft glow around the character's silhouette in the mist. Realistic cinematic style, atmospheric depth.",
                    "Next-Scene",
                ],
                ["examples/8.jpg", "Make the subjects skin details more prominent and natural.", "Edit-Skin"],
                ["examples/6.jpg", "Switch the camera to a bottom-up view.", "Multiple-Angles"],
                ["examples/6.jpg", "Rotate the camera 180 degrees upside down.", "Multiple-Angles"],
                ["examples/4.jpg", "Rotate the camera 45 degrees to the right.", "Multiple-Angles"],
                ["examples/4.jpg", "Switch the camera to a top-down view.", "Multiple-Angles"],
                ["examples/4.jpg", "Switch the camera to a wide-angle lens.", "Multiple-Angles"],
                ["examples/11.jpg", "Upscale this picture to 4K resolution.", "Upscale2K"],
            ],
            inputs=[input_image_1, prompt, lora_adapter],
            outputs=[output_image, seed, last_output],
            fn=infer_example,
            cache_examples=False,
            label="Examples",
        )

    run_button.click(
        fn=infer,
        inputs=[
            input_image_1,
            input_image_2,
            input_images_extra,
            prompt,
            lora_adapter,
            seed,
            randomize_seed,
            guidance_scale,
            steps,
            target_megapixels,
            extras_condition_only,
            pad_to_canvas,
        ],
        outputs=[output_image, seed, last_output],
    )

    btn_out_to_img1.click(fn=set_output_as_image1, inputs=[last_output], outputs=[input_image_1])
    btn_out_to_img2.click(fn=set_output_as_image2, inputs=[last_output], outputs=[input_image_2])
    btn_out_to_extra.click(fn=set_output_as_extra, inputs=[last_output, input_images_extra], outputs=[input_images_extra])

    add_derived_btn.click(
        fn=add_derived_ref,
        inputs=[
            input_image_1,
            input_images_extra,
            derived_type,
            derived_use_gpu,
            derived_max_people,
            derived_dwpose_to_openpose,
            derived_dwpose_openpose_flag,
        ],
        outputs=[input_images_extra, derived_preview],
    )

if __name__ == "__main__":
    demo.queue(max_size=30).launch(
        css=css,
        theme=orange_red_theme,
        mcp_server=True,
        ssr_mode=False,
        show_error=True,
    )