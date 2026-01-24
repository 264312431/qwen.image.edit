import os
import re
import gc
import sys
import time
import random
import threading
import traceback
from typing import Iterable, Optional

import gradio as gr
import numpy as np
import spaces
import torch
from PIL import Image

from huggingface_hub import HfApi, hf_hub_download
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

print("===== Application Startup =====")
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
# Pipeline imports (keep your existing transformer class)
# ============================================================

from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: F401
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

dtype = torch.bfloat16

# ============================================================
# AIO versioning + "boot version" persistence
# ============================================================

AIO_REPO_ID = "Pr0f3ssi0n4ln00b/Phr00t-Qwen-Rapid-AIO"
DEFAULT_AIO_VERSION = "v19"
_AIO_VER_RE = re.compile(r"^(v\d+)$")

# Preferred boot version sources:
#   1) Space Variable: DEFAULT_AIO_VERSION
#   2) Local preference file in HF cache dir (best-effort; not guaranteed across cold rebuilds)
_PREF_PATH = os.path.join(os.path.expanduser("~"), ".cache", "aio_default_version.txt")


def _read_pref_file() -> Optional[str]:
    try:
        if os.path.isfile(_PREF_PATH):
            with open(_PREF_PATH, "r", encoding="utf-8") as f:
                v = f.read().strip()
            return v or None
    except Exception:
        return None
    return None


def _write_pref_file(v: str) -> None:
    os.makedirs(os.path.dirname(_PREF_PATH), exist_ok=True)
    with open(_PREF_PATH, "w", encoding="utf-8") as f:
        f.write(v)


def discover_aio_versions(repo_id: str) -> list[str]:
    """
    Finds versions by scanning repo file paths with the naming convention:
      vNN/transformer/...
    """
    try:
        api = HfApi()
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        versions = set()
        for f in files:
            if "/transformer/" not in f:
                continue
            head = f.split("/transformer/", 1)[0]
            if _AIO_VER_RE.fullmatch(head):
                versions.add(head)

        if not versions:
            return [DEFAULT_AIO_VERSION]

        return sorted(versions, key=lambda s: int(s[1:]))
    except Exception as e:
        print(f"⚠️ AIO version discovery failed: {e}")
        return [DEFAULT_AIO_VERSION]


AVAILABLE_AIO_VERSIONS = discover_aio_versions(AIO_REPO_ID)

# pick boot version (env > file > fallback)
_env_boot = (os.environ.get("DEFAULT_AIO_VERSION") or "").strip()
_file_boot = (_read_pref_file() or "").strip()
BOOT_AIO_VERSION = _env_boot or _file_boot or DEFAULT_AIO_VERSION

if BOOT_AIO_VERSION not in AVAILABLE_AIO_VERSIONS and AVAILABLE_AIO_VERSIONS:
    BOOT_AIO_VERSION = AVAILABLE_AIO_VERSIONS[0]

DEFAULT_AIO_VERSION = BOOT_AIO_VERSION  # use boot version as the UI + pipeline default

# Cache control (prevents double-download when dropdown+run are both triggered)
_CACHED_AIO_VERSIONS: set[str] = set()
_CACHE_LOCKS: dict[str, threading.Lock] = {}
_CACHE_LOCKS_GUARD = threading.Lock()

# GPU switch lock (prevents concurrent swaps)
_AIO_SWITCH_LOCK = threading.Lock()


def _hard_cuda_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _get_cache_lock(version: str) -> threading.Lock:
    with _CACHE_LOCKS_GUARD:
        if version not in _CACHE_LOCKS:
            _CACHE_LOCKS[version] = threading.Lock()
        return _CACHE_LOCKS[version]


def ensure_aio_cached(version: str) -> None:
    """
    CPU-only: download all files under vXX/transformer/ into HF cache.
    Idempotent + locked per version to avoid duplicate concurrent downloads.
    """
    version = version or DEFAULT_AIO_VERSION
    if version in _CACHED_AIO_VERSIONS:
        return

    lock = _get_cache_lock(version)
    with lock:
        if version in _CACHED_AIO_VERSIONS:
            return

        sub = f"{version}/transformer"
        api = HfApi()
        files = api.list_repo_files(repo_id=AIO_REPO_ID, repo_type="model")
        needed = [f for f in files if f.startswith(sub + "/")]
        if not needed:
            raise gr.Error(f"No files found under {sub}/ in {AIO_REPO_ID}")

        for f in needed:
            hf_hub_download(repo_id=AIO_REPO_ID, filename=f, repo_type="model")

        _CACHED_AIO_VERSIONS.add(version)


def ensure_aio_cached_ui(version: str):
    """
    Gradio handler (CPU): cache selected version.
    """
    try:
        version = version or DEFAULT_AIO_VERSION
        if version in _CACHED_AIO_VERSIONS:
            return gr.update(value=f"✅ Cached {version} (ready)")

        print(f"⬇️  Caching AIO version on CPU: {version}")
        ensure_aio_cached(version)
        return gr.update(value=f"✅ Cached {version} (ready)")
    except Exception as e:
        print("❌ Cache step failed:\n", traceback.format_exc())
        raise gr.Error(f"Cache failed for {version}: {e}")


def refresh_aio_versions_ui(current_value: str):
    global AVAILABLE_AIO_VERSIONS
    AVAILABLE_AIO_VERSIONS = discover_aio_versions(AIO_REPO_ID)

    new_value = current_value if current_value in AVAILABLE_AIO_VERSIONS else (AVAILABLE_AIO_VERSIONS[0] if AVAILABLE_AIO_VERSIONS else DEFAULT_AIO_VERSION)
    status = f"Found {len(AVAILABLE_AIO_VERSIONS)} version(s): {', '.join(AVAILABLE_AIO_VERSIONS)}"
    return gr.update(choices=AVAILABLE_AIO_VERSIONS, value=new_value), gr.update(value=status)


def _apply_fa3_if_possible():
    try:
        pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
        print("Flash Attention 3 Processor set successfully.")
    except Exception as e:
        print(f"Warning: Could not set FA3 processor: {e}")


def set_default_and_restart_ui(version: str):
    """
    Best-effort: store desired boot version and force a restart so it loads at startup
    (avoids transformer swapping during inference when possible).
    """
    version = version or DEFAULT_AIO_VERSION
    if version not in AVAILABLE_AIO_VERSIONS:
        raise gr.Error(f"Unknown version: {version}")

    try:
        _write_pref_file(version)
    except Exception as e:
        print(f"⚠️ Could not write preference file: {e}")

    # Trigger restart a moment after returning UI update
    def _restart_soon():
        time.sleep(1.0)
        # Let the supervisor restart the process
        os._exit(0)

    threading.Thread(target=_restart_soon, daemon=True).start()
    return gr.update(value=f"✅ Saved startup version: **{version}**. Restarting Space now…")


# ============================================================
# Build pipeline once (boot version at startup)
# ============================================================

print(f"📦 Boot AIO version: {DEFAULT_AIO_VERSION} (env={_env_boot or '—'}, file={_file_boot or '—'})")
print(f"📦 Loading AIO transformer: {AIO_REPO_ID} / {DEFAULT_AIO_VERSION}/transformer (startup)")

pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2511",
    transformer=QwenImageTransformer2DModel.from_pretrained(
        AIO_REPO_ID,
        subfolder=f"{DEFAULT_AIO_VERSION}/transformer",
        torch_dtype=dtype,
        device_map="cuda",  # keep your existing setup
    ),
    torch_dtype=dtype,
).to(device)

_apply_fa3_if_possible()

# mark default as cached (it’s loaded anyway)
_CACHED_AIO_VERSIONS.add(DEFAULT_AIO_VERSION)

MAX_SEED = np.iinfo(np.int32).max

# ============================================================
# LoRA adapters + presets
# ============================================================

NONE_LORA = "None"

ADAPTER_SPECS = {
    "Photo-to-Anime": {
        "type": "single",
        "repo": "autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime",
        "weights": "Qwen-Image-Edit-2509-Photo-to-Anime_000001000.safetensors",
        "adapter_name": "anime",
        "strength": 1.0,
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
    "Upscale2K": "Upscale this picture to 4K resolution.",
    "BFS-Best-FaceSwap": "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1. high quality, sharp details, 4k",
}

LOADED_ADAPTERS = set()

# ============================================================
# Helpers: resolution
# ============================================================


def _round8(x: int) -> int:
    return max(8, (int(x) // 8) * 8)


def compute_dimensions(image: Image.Image, long_edge: int) -> tuple[int, int]:
    w, h = image.size
    if w >= h:
        new_w = long_edge
        new_h = int(round(long_edge * (h / w)))
    else:
        new_h = long_edge
        new_w = int(round(long_edge * (w / h)))
    return _round8(new_w), _round8(new_h)


def get_target_long_edge_for_lora(lora_adapter: str) -> int:
    spec = ADAPTER_SPECS.get(lora_adapter, {})
    return int(spec.get("target_long_edge", 1024))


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


def _load_lora_weights_with_fallback(repo: str, weight_name: str, adapter_name: str, needs_alpha_fix: bool = False):
    try:
        pipe.load_lora_weights(repo, weight_name=weight_name, adapter_name=adapter_name)
        return
    except KeyError as e:
        if not needs_alpha_fix:
            raise
        print(f"⚠️ LoRA load KeyError: {e}. Applying alpha-key fallback and retrying...")

        local_path = hf_hub_download(repo_id=repo, filename=weight_name)
        sd = safetensors_load_file(local_path)
        sd = _inject_missing_alpha_keys(sd)
        pipe.load_lora_weights(sd, adapter_name=adapter_name)
        return


# ============================================================
# LoRA loader: single/package + strengths
# ============================================================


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
                _load_lora_weights_with_fallback(
                    repo=repo,
                    weight_name=weights,
                    adapter_name=adapter_name,
                    needs_alpha_fix=needs_alpha_fix,
                )
                LOADED_ADAPTERS.add(adapter_name)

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
            _load_lora_weights_with_fallback(
                repo=repo,
                weight_name=weights,
                adapter_name=adapter_name,
                needs_alpha_fix=needs_alpha_fix,
            )
            LOADED_ADAPTERS.add(adapter_name)

        adapter_names = [adapter_name]
        adapter_weights = [strength]

    return adapter_names, adapter_weights


def _unload_all_loras():
    global LOADED_ADAPTERS
    try:
        pipe.set_adapters([], adapter_weights=[])
    except Exception:
        pass
    try:
        pipe.unload_lora_weights()
    except Exception:
        pass
    LOADED_ADAPTERS.clear()


# ============================================================
# AIO switch (GPU, local cache only)
# ============================================================


def _switch_aio_version_local_only(target_version: str, current_loaded: str) -> str:
    """
    Must be called while already inside a GPU task.
    Uses local_files_only=True (assumes ensure_aio_cached ran on CPU first).
    Returns the new loaded version (or unchanged).
    """
    target_version = target_version or DEFAULT_AIO_VERSION
    if target_version == current_loaded:
        return current_loaded

    with _AIO_SWITCH_LOCK:
        if target_version == current_loaded:
            return current_loaded

        print(f"🔁 Switching AIO transformer to: {AIO_REPO_ID} / {target_version}/transformer (local-only)")

        _unload_all_loras()

        old_t = getattr(pipe, "transformer", None)

        # Drop module registry refs so old transformer can be freed
        try:
            if hasattr(pipe, "_modules") and "transformer" in pipe._modules:
                pipe._modules.pop("transformer", None)
        except Exception:
            pass

        try:
            pipe.transformer = None
        except Exception:
            pass

        if old_t is not None:
            try:
                old_t.to("cpu")
            except Exception:
                pass
            del old_t

        _hard_cuda_cleanup()

        new_t = QwenImageTransformer2DModel.from_pretrained(
            AIO_REPO_ID,
            subfolder=f"{target_version}/transformer",
            torch_dtype=dtype,
            local_files_only=True,
        ).to(device)

        try:
            pipe.add_module("transformer", new_t)
        except Exception:
            pipe.transformer = new_t

        _apply_fa3_if_possible()
        _hard_cuda_cleanup()

        return target_version


# ============================================================
# UI handlers
# ============================================================


def on_lora_change_ui(selected_lora, current_prompt):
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

    return prompt_update, img2_update


# ============================================================
# Inference
# ============================================================


@spaces.GPU
def infer(
    aio_version,
    loaded_version_state,
    input_image_1,
    input_image_2,
    input_images_extra,
    prompt,
    lora_adapter,
    seed,
    randomize_seed,
    guidance_scale,
    steps,
    progress=gr.Progress(track_tqdm=True),
):
    try:
        _hard_cuda_cleanup()

        if input_image_1 is None:
            raise gr.Error("Please upload Image 1.")

        # Switch (local cache only)
        new_loaded = _switch_aio_version_local_only(aio_version, loaded_version_state)

        # LoRA handling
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

        target_long_edge = get_target_long_edge_for_lora(lora_adapter)
        width, height = compute_dimensions(img1, target_long_edge)

        result = pipe(
            image=pipe_images,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            generator=generator,
            true_cfg_scale=guidance_scale,
        ).images[0]

        status = f"✅ Loaded: **{new_loaded}** | Selected: **{aio_version}**"
        return result, seed, new_loaded, gr.update(value=status)
    except Exception:
        print("❌ Infer failed:\n", traceback.format_exc())
        raise
    finally:
        _hard_cuda_cleanup()


@spaces.GPU
def infer_example(input_image, prompt, lora_adapter, loaded_version_state):
    if input_image is None:
        return None, 0, loaded_version_state
    input_pil = input_image.convert("RGB")
    guidance_scale = 1.0
    steps = 4
    result, seed, new_loaded, _ = infer(
        loaded_version_state,
        loaded_version_state,
        input_pil,
        None,
        None,
        prompt,
        lora_adapter,
        0,
        True,
        guidance_scale,
        steps,
    )
    return result, seed, new_loaded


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

with gr.Blocks() as demo:
    loaded_version_state = gr.State(DEFAULT_AIO_VERSION)

    with gr.Column(elem_id="col-container"):
        gr.Markdown("# **Qwen-Image-Edit-2511-LoRAs-Fast**", elem_id="main-title")
        gr.Markdown(
            "Perform diverse image edits using specialized "
            "[LoRA](https://huggingface.co/models?other=base_model:adapter:Qwen/Qwen-Image-Edit-2511) adapters for the "
            "[Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) model."
        )

        with gr.Row():
            aio_version = gr.Dropdown(
                label="Phr00t Rapid AIO Version",
                choices=AVAILABLE_AIO_VERSIONS,
                value=DEFAULT_AIO_VERSION,
                interactive=True,
            )
            refresh_versions = gr.Button("Refresh", variant="secondary")
            set_default_restart = gr.Button("Set as startup version & restart", variant="secondary")

        aio_status = gr.Markdown(
            f"✅ Loaded: **{DEFAULT_AIO_VERSION}** | Found {len(AVAILABLE_AIO_VERSIONS)} version(s): {', '.join(AVAILABLE_AIO_VERSIONS)}"
        )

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
                    placeholder="e.g., transform into anime..",
                )

                run_button = gr.Button("Edit Image", variant="primary")

            with gr.Column():
                output_image = gr.Image(label="Output Image", interactive=False, format="png", height=353)

                with gr.Row():
                    lora_choices = [NONE_LORA] + list(ADAPTER_SPECS.keys())
                    lora_adapter = gr.Dropdown(
                        label="Choose Editing Style",
                        choices=lora_choices,
                        value=NONE_LORA,
                    )

                with gr.Accordion("Advanced Settings", open=False, visible=False):
                    seed = gr.Slider(label="Seed", minimum=0, maximum=MAX_SEED, step=1, value=0)
                    randomize_seed = gr.Checkbox(label="Randomize Seed", value=True)
                    guidance_scale = gr.Slider(label="Guidance Scale", minimum=1.0, maximum=10.0, step=0.1, value=1.0)
                    steps = gr.Slider(label="Inference Steps", minimum=1, maximum=50, step=1, value=4)

        lora_adapter.change(
            fn=on_lora_change_ui,
            inputs=[lora_adapter, prompt],
            outputs=[prompt, input_image_2],
        )

        # Dropdown change: CPU cache (idempotent + locked)
        aio_version.change(
            fn=ensure_aio_cached_ui,
            inputs=[aio_version],
            outputs=[aio_status],
        )

        refresh_versions.click(
            fn=refresh_aio_versions_ui,
            inputs=[aio_version],
            outputs=[aio_version, aio_status],
        )

        # Save boot version + restart
        set_default_restart.click(
            fn=set_default_and_restart_ui,
            inputs=[aio_version],
            outputs=[aio_status],
        )

        gr.Examples(
            examples=[
                ["examples/1.jpg", "Transform into anime.", "Photo-to-Anime"],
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
            inputs=[input_image_1, prompt, lora_adapter, loaded_version_state],
            outputs=[output_image, seed, loaded_version_state],
            fn=infer_example,
            cache_examples=False,
            label="Examples",
        )

    # Run:
    #   1) CPU cache selected version (idempotent/locked)
    #   2) GPU infer (switch local-only if needed)
    run_button.click(
        fn=ensure_aio_cached_ui,
        inputs=[aio_version],
        outputs=[aio_status],
    ).then(
        fn=infer,
        inputs=[
            aio_version,
            loaded_version_state,
            input_image_1,
            input_image_2,
            input_images_extra,
            prompt,
            lora_adapter,
            seed,
            randomize_seed,
            guidance_scale,
            steps,
        ],
        outputs=[output_image, seed, loaded_version_state, aio_status],
    )

if __name__ == "__main__":
    demo.queue(max_size=30).launch(
        css=css,
        theme=orange_red_theme,
        mcp_server=True,
        ssr_mode=False,
        show_error=True,
    )