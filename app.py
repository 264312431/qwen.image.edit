# app.py
import os
import re
import gc
import uuid
import time
import math
import traceback
import random
from typing import Iterable, Optional

import gradio as gr
import numpy as np
import spaces
import torch
from PIL import Image, ImageDraw

from transformers import (
    AutoProcessor,
    RTDetrForObjectDetection,
    VitPoseForPoseEstimation,
    AutoImageProcessor,
    AutoModelForDepthEstimation,
)

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as safetensors_load_file

from gradio.themes import Soft
from gradio.themes.utils import colors, fonts, sizes


# ============================================================
# Process-unique temp dir (helps avoid /tmp collisions)
# ============================================================

def _ensure_unique_gradio_tmp():
    """
    ZeroGPU/Spaces can serve multiple users across recycled containers.
    Gradio may use /tmp/gradio by default. We force a unique directory per process.
    """
    if os.environ.get("GRADIO_TEMP_DIR"):
        print(f"GRADIO_TEMP_DIR = {os.environ['GRADIO_TEMP_DIR']}")
        return
    pid = os.getpid()
    tmp = f"/tmp/gradio_{pid}_{uuid.uuid4().hex[:8]}"
    os.environ["GRADIO_TEMP_DIR"] = tmp
    try:
        os.makedirs(tmp, exist_ok=True)
    except Exception:
        pass
    print(f"GRADIO_TEMP_DIR = {tmp}")

_ensure_unique_gradio_tmp()


# ============================================================
# Patch: Qwen2.5-VL RoPE (avoid cublas batched GEMM; preserve shapes)
# ============================================================

def patch_qwen25vl_rope_no_gemm():
    """
    Patch Qwen2.5-VL rotary embedding to avoid the matmul that can trigger:
      CUBLAS_STATUS_INVALID_VALUE (cublasSgemmStridedBatched)
    on some ZeroGPU/H200 MIG configurations.

    CRITICAL: Preserve exact output shapes used by apply_multimodal_rotary_pos_emb,
    otherwise you get split_with_sizes mismatches.
    """
    if os.environ.get("DISABLE_ROPE_PATCH", "").strip() == "1":
        print("[patch][rope] DISABLE_ROPE_PATCH=1 -> skipping patch.")
        return

    try:
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qvl
    except Exception as e:
        print(f"[patch][rope] could not import qwen2_5_vl modeling: {e}")
        return

    Rotary = None
    for name in ["Qwen2_5_VLRotaryEmbedding", "Qwen2_5RotaryEmbedding", "RotaryEmbedding"]:
        Rotary = getattr(qvl, name, None)
        if Rotary is not None:
            break

    if Rotary is None:
        print("[patch][rope] rotary embedding class not found; no patch applied.")
        return

    orig_forward = Rotary.forward

    def forward_no_gemm(self, x, position_ids):
        # Fallback to original if structure differs
        if not hasattr(self, "inv_freq") or position_ids is None:
            return orig_forward(self, x, position_ids)

        # Determine rotary dim from module config (NOT x.shape[-1])
        if hasattr(self, "dim") and isinstance(self.dim, int):
            rope_dim = int(self.dim)
        else:
            rope_dim = int(self.inv_freq.numel() * 2)

        # Normalize position_ids to (bs, seq)
        if position_ids.ndim > 2:
            pos = position_ids.reshape(position_ids.shape[0], -1)
        else:
            pos = position_ids

        # Compute on the same device as inv_freq/x
        dev = self.inv_freq.device
        pos = pos.to(device=dev)

        # Broadcast multiply instead of matmul:
        # inv: (1,1,dim/2,1), pos: (bs,1,1,seq) -> freqs: (bs,1,dim/2,seq)
        inv = self.inv_freq[None, None, :, None].float()
        posf = pos[:, None, None, :].float()
        freqs = (inv * posf).transpose(2, 3)  # (bs,1,seq,dim/2)

        # Double to full rotary dim
        emb = torch.cat((freqs, freqs), dim=-1)  # (bs,1,seq,dim)

        # Enforce exact expected rotary dim
        if emb.shape[-1] != rope_dim:
            emb = emb[..., :rope_dim]

        cos = emb.cos()
        sin = emb.sin()

        # Respect attention scaling if present
        attn_scale = getattr(self, "attention_scaling", None)
        if attn_scale is not None:
            cos = cos * attn_scale
            sin = sin * attn_scale

        # Match dtype expectations (upstream typically returns same dtype as x)
        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)

        # Optional debug (enable by env)
        if os.environ.get("DEBUG_ROPE", "").strip() == "1":
            ms = getattr(self, "mrope_section", None)
            if ms is not None:
                try:
                    ms_list = list(ms)
                    print(f"[DEBUG][rope] rope_dim={rope_dim} cos_last={cos.shape[-1]} mrope_sum={sum(ms_list)} mrope={ms_list}")
                except Exception:
                    print(f"[DEBUG][rope] rope_dim={rope_dim} cos_last={cos.shape[-1]} (mrope_section unreadable)")
            else:
                print(f"[DEBUG][rope] rope_dim={rope_dim} cos_last={cos.shape[-1]} (no mrope_section attr)")

        return cos, sin

    Rotary.forward = forward_no_gemm
    print("[patch] Patched Qwen2.5-VL RoPE matmul -> broadcast multiply (shape-preserving).")

patch_qwen25vl_rope_no_gemm()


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
# Device / Env debug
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

# Optional: make matmul a bit more stable (doesn't change correctness)
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
except Exception:
    pass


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

# Apply FA3 Optimization
try:
    pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
    print("Flash Attention 3 Processor set successfully.")
except Exception as e:
    print(f"Warning: Could not set FA3 processor: {e}")

MAX_SEED = np.iinfo(np.int32).max


# ============================================================
# Derived conditioning (Transformers): Pose + Depth  (v1-style)
# ============================================================

POSE_MODEL_ID = "usyd-community/vitpose-base-simple"
POSE_DETECTOR_ID = "PekingU/rtdetr_r50vd_coco_o365"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

_POSE_CACHE = {}
_DEPTH_CACHE = {}

COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

def _derived_device(use_gpu: bool) -> torch.device:
    return torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

def _load_pose_models(dev: torch.device):
    key = str(dev)
    if key in _POSE_CACHE:
        return _POSE_CACHE[key]

    det_proc = AutoProcessor.from_pretrained(POSE_DETECTOR_ID)
    det_model = RTDetrForObjectDetection.from_pretrained(POSE_DETECTOR_ID).to(dev)

    pose_proc = AutoProcessor.from_pretrained(POSE_MODEL_ID)
    pose_model = VitPoseForPoseEstimation.from_pretrained(POSE_MODEL_ID).to(dev)

    det_model.eval()
    pose_model.eval()

    _POSE_CACHE[key] = (det_proc, det_model, pose_proc, pose_model)
    return _POSE_CACHE[key]

def _load_depth_models(dev: torch.device):
    key = str(dev)
    if key in _DEPTH_CACHE:
        return _DEPTH_CACHE[key]

    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(dev)
    model.eval()

    _DEPTH_CACHE[key] = (proc, model)
    return _DEPTH_CACHE[key]

def _draw_skeleton_on_blank(
    size: tuple[int, int],
    persons_keypoints: list[np.ndarray],
    persons_scores: list[np.ndarray],
    kp_thresh: float = 0.20,
    point_r: int = 3,
    line_w: int = 3,
) -> Image.Image:
    w, h = size
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    for kps, sc in zip(persons_keypoints, persons_scores):
        for a, b in COCO17_EDGES:
            if a >= len(sc) or b >= len(sc):
                continue
            if sc[a] < kp_thresh or sc[b] < kp_thresh:
                continue
            xa, ya = float(kps[a, 0]), float(kps[a, 1])
            xb, yb = float(kps[b, 0]), float(kps[b, 1])
            draw.line([(xa, ya), (xb, yb)], fill=(255, 255, 255), width=line_w)

        for i in range(min(len(sc), len(kps))):
            if sc[i] < kp_thresh:
                continue
            x, y = float(kps[i, 0]), float(kps[i, 1])
            draw.ellipse([(x - point_r, y - point_r), (x + point_r, y + point_r)], fill=(255, 255, 255))
    return canvas

def make_pose_map(
    img: Image.Image,
    *,
    use_gpu: bool,
    mode: str,
    det_thresh: float = 0.30,
    max_people: int = 4,
) -> Image.Image:
    img = img.convert("RGB")
    dev = _derived_device(use_gpu)
    det_proc, det_model, pose_proc, pose_model = _load_pose_models(dev)

    w, h = img.size

    if mode == "fast":
        boxes = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32)
    else:
        inputs = det_proc(images=img, return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = det_model(**inputs)

        results = det_proc.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([(h, w)], device=dev),
            threshold=det_thresh,
        )[0]

        person_boxes = results["boxes"][results["labels"] == 0].detach().cpu().numpy()

        if person_boxes.size == 0:
            boxes = np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32)
        else:
            person_boxes[:, 2] = person_boxes[:, 2] - person_boxes[:, 0]
            person_boxes[:, 3] = person_boxes[:, 3] - person_boxes[:, 1]
            boxes = person_boxes.astype(np.float32)

    if boxes.shape[0] > max_people:
        boxes = boxes[:max_people]

    pose_inputs = pose_proc(img, boxes=[boxes], return_tensors="pt").to(dev)
    with torch.no_grad():
        pose_outputs = pose_model(**pose_inputs)

    pose_results = pose_proc.post_process_pose_estimation(pose_outputs, boxes=[boxes])[0]

    persons_kps, persons_sc = [], []
    for pr in pose_results:
        persons_kps.append(pr["keypoints"].detach().cpu().numpy())
        persons_sc.append(pr["scores"].detach().cpu().numpy())

    if not persons_kps:
        return Image.new("RGB", img.size, (0, 0, 0))

    return _draw_skeleton_on_blank(img.size, persons_kps, persons_sc)

def make_depth_map(img: Image.Image, *, use_gpu: bool) -> Image.Image:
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
    return Image.fromarray(depth8, mode="L").convert("RGB")


# ============================================================
# Helpers: gallery normalization + debug-friendly PIL conversion
# ============================================================

def _to_pil_rgb(x) -> Optional[Image.Image]:
    """
    Accepts PIL / numpy / (image, caption) tuples / gradio dicts and returns PIL RGB.
    Also safely ignores broken temp paths.
    """
    if x is None:
        return None

    # Gallery often returns (image, caption)
    if isinstance(x, tuple) and len(x) >= 1:
        x = x[0]
        if x is None:
            return None

    # Some gradio versions can return dict with a temp file path
    if isinstance(x, dict):
        # common keys: 'name' or 'path'
        p = x.get("name") or x.get("path")
        if isinstance(p, str):
            if not os.path.exists(p):
                print(f"[WARN] extra image path missing, skipping: {p}")
                return None
            try:
                return Image.open(p).convert("RGB")
            except Exception as e:
                print(f"[WARN] failed to open extra image path {p}: {e}")
                return None

    if isinstance(x, Image.Image):
        return x.convert("RGB")

    if isinstance(x, np.ndarray):
        try:
            return Image.fromarray(x).convert("RGB")
        except Exception:
            return None

    # last resort
    try:
        return Image.fromarray(np.array(x)).convert("RGB")
    except Exception:
        return None

def _append_to_gallery(existing, new_img: Image.Image):
    items = []
    if existing:
        for it in existing:
            pil = _to_pil_rgb(it)
            if pil is not None:
                items.append(pil)
    items.append(new_img)
    return items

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
# LoRA adapters + presets (your v1 config)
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
# Helpers: resolution (area-based sizing)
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
# Helpers: LoRA routing + BFS alpha fixes (your v1 logic)
# ============================================================

def lora_requires_two_images(lora_adapter: str) -> bool:
    return bool(ADAPTER_SPECS.get(lora_adapter, {}).get("requires_two_images", False))

def image2_label_for_lora(lora_adapter: str) -> str:
    return str(ADAPTER_SPECS.get(lora_adapter, {}).get("image2_label", "Upload Reference (Image 2)"))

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
def add_derived_ref(img1, existing_extra, derived_type, derived_use_gpu, derived_max_people):
    if img1 is None:
        raise gr.Error("Please upload Image 1 first.")

    if derived_type == "None":
        return gr.update(value=existing_extra), gr.update(visible=False, value=None)

    base = img1.convert("RGB")

    if derived_type == "Pose (ViTPose, fast)":
        derived = make_pose_map(base, use_gpu=bool(derived_use_gpu), mode="fast")
    elif derived_type == "Pose (ViTPose + RT-DETR detect)":
        derived = make_pose_map(
            base,
            use_gpu=bool(derived_use_gpu),
            mode="detect",
            max_people=int(derived_max_people),
        )
    elif derived_type == "Depth (Depth Anything V2 Small)":
        derived = make_depth_map(base, use_gpu=bool(derived_use_gpu))
    else:
        raise gr.Error(f"Unknown derived type: {derived_type}")

    new_gallery = _append_to_gallery(existing_extra, derived)
    return gr.update(value=new_gallery), gr.update(visible=True, value=derived)


# ============================================================
# Debug helpers (CUDA mem + token count)
# ============================================================

def _cuda_mem(prefix: str):
    if not torch.cuda.is_available():
        return
    try:
        free, total = torch.cuda.mem_get_info()
        print(f"[DEBUG][cuda][{prefix}] mem free={free/1e9:.2f}GB total={total/1e9:.2f}GB")
    except Exception:
        pass

def _approx_token_count(text: str) -> int:
    # Lightweight: we avoid forcing tokenizer calls here; this is only for debug.
    # Rule-of-thumb: ~4 chars per token in English-ish text.
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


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

    print("[DEBUG][infer] input types:", type(input_image_1), type(input_image_2), type(input_images_extra))

    if input_image_1 is None:
        raise gr.Error("Please upload Image 1.")

    # Handle "None"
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

    img1 = input_image_1.convert("RGB") if isinstance(input_image_1, Image.Image) else _to_pil_rgb(input_image_1)
    if img1 is None:
        raise gr.Error("Image 1 could not be read (unexpected input type/path).")

    img2 = None
    if input_image_2 is not None:
        img2 = input_image_2.convert("RGB") if isinstance(input_image_2, Image.Image) else _to_pil_rgb(input_image_2)
        if img2 is None:
            raise gr.Error("Image 2 could not be read (unexpected input type/path).")

    # Normalize extra images (Gallery)
    extra_imgs: list[Image.Image] = []
    if input_images_extra:
        for item in input_images_extra:
            pil = _to_pil_rgb(item)
            if pil is not None:
                extra_imgs.append(pil)

    # Enforce 2-image LoRA behavior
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

    # Debug summary
    n_images = len(pipe_images) if isinstance(pipe_images, list) else 1
    tok_est = _approx_token_count(prompt or "")
    print(
        "[DEBUG][infer] submitting request | "
        f"lora_adapter={lora_adapter!r} seed={seed} prompt_len={len(prompt or '')} "
        f"steps={steps} true_cfg_scale={guidance_scale} target_mp={target_megapixels} "
        f"canvas=({width}x{height}) n_images={n_images} vae_image_indices={vae_image_indices} "
        f"pad_to_canvas={bool(pad_to_canvas)}"
    )
    print(f"[DEBUG][infer] image_1 size: {img1.size} image_2 size: {img2.size if img2 else None}")
    print(f"[DEBUG][infer] prompt token_estimate: {tok_est}")
    _cuda_mem("before")

    try:
        result = pipe(
            image=pipe_images,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=int(steps),
            generator=generator,
            true_cfg_scale=float(guidance_scale),
            vae_image_indices=vae_image_indices,
            pad_to_canvas=bool(pad_to_canvas),
        ).images[0]
        return result, seed, result

    except Exception as e:
        print("---- [ERROR][infer] exception ----")
        print(traceback.format_exc())
        print("---------------------------------")
        raise

    finally:
        _cuda_mem("after")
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
    result, seed, last = infer(
        input_pil, None, None,
        prompt, lora_adapter,
        0, True,
        guidance_scale, steps, 1.0,
        True, True
    )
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
            "[Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) model. Uses a Diffusers compatible extraction of the transformers from Phr00t's Rapid AIO merge."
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
                                "Pose (ViTPose, fast)",
                                "Pose (ViTPose + RT-DETR detect)",
                                "Depth (Depth Anything V2 Small)",
                            ],
                            value="None",
                        )
                        derived_use_gpu = gr.Checkbox(label="Use GPU for derived model", value=False)
                        derived_max_people = gr.Slider(
                            label="Max people (pose detect mode)",
                            minimum=1,
                            maximum=10,
                            step=1,
                            value=4,
                        )
                        add_derived_btn = gr.Button("➕ Add derived ref to Extras (conditioning-only recommended)")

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
        inputs=[input_image_1, input_images_extra, derived_type, derived_use_gpu, derived_max_people],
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