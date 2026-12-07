"""BEN3 (Background Erase Network) nodes for ComfyUI.

Model & weights: https://huggingface.co/PramaLLC/BEN3  (MIT License, Prama LLC)
Paper: https://arxiv.org/abs/2611.38399 (MHFNet)

The official upstream inference code (ben3.py) is vendored under vendored/
(with one marked compatibility patch for transformers 5.x key layout) so this
node pack runs exactly the released model: a DINOv3 ViT-B/16 encoder +
DPT-style decoder producing 3 candidate masks, with a learned score head
selecting the best hypothesis.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

import folder_paths
import comfy.model_management as mm
import comfy.utils

logger = logging.getLogger("ComfyUI-BEN3")

_HERE = os.path.dirname(os.path.realpath(__file__))
_VENDORED_BEN3_PATH = os.path.join(_HERE, "vendored", "ben3.py")
# Unique module name: avoids sys.modules["ben3"] collisions with other node
# packs that also vendor a module called "ben3".
_VENDORED_MODULE_NAME = "comfyui_ben3_vendored_ben3"

MODEL_FOLDER = "background_removal"
HF_REPO_ID = "PramaLLC/BEN3"
HF_CHECKPOINT_FILENAME = "ben3.pth"


def _load_ben3_class():
    """Import the vendored upstream ben3.py and return its BEN3 class.

    Imported lazily (inside the loader node) so that a missing/old
    `transformers` produces an actionable error at run time instead of
    silently breaking node registration at ComfyUI startup.
    """
    if _VENDORED_MODULE_NAME in sys.modules:
        return sys.modules[_VENDORED_MODULE_NAME].BEN3
    try:
        spec = importlib.util.spec_from_file_location(
            _VENDORED_MODULE_NAME, _VENDORED_BEN3_PATH
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[_VENDORED_MODULE_NAME] = module
        spec.loader.exec_module(module)
    except ImportError as e:
        sys.modules.pop(_VENDORED_MODULE_NAME, None)
        raise RuntimeError(
            "ComfyUI-BEN3 could not import the vendored BEN3 model code. "
            "BEN3 requires transformers>=4.56.0 (DINOv3 support), numpy, "
            "Pillow and opencv in the same Python environment as ComfyUI. "
            "Install them with:  pip install -r custom_nodes/ComfyUI-BEN3/requirements.txt  "
            f"(original error: {e})"
        ) from e
    return module.BEN3


def _download_checkpoint() -> str:
    """Fetch ben3.pth from Hugging Face into the background_removal model folder."""
    target_dir = folder_paths.get_folder_paths(MODEL_FOLDER)[0]
    os.makedirs(target_dir, exist_ok=True)
    logger.info(
        "BEN3: downloading %s/%s (~460 MB) into %s ...",
        HF_REPO_ID,
        HF_CHECKPOINT_FILENAME,
        target_dir,
    )
    return hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_CHECKPOINT_FILENAME,
        local_dir=target_dir,
    )


class BEN3ModelWrapper:
    """Holds a loaded upstream BEN3 instance plus ComfyUI-side bookkeeping."""

    def __init__(self, model, keep_model_loaded: bool, target_device):
        self.model = model
        self.keep_model_loaded = bool(keep_model_loaded)
        self.target_device = torch.device(target_device)

    def ensure_device(self):
        """Restore the compute device after a keep_model_loaded=False offload.

        ComfyUI caches loader outputs across prompts, so this same wrapper is
        reused on later runs; without restoring, run 2+ would silently stay on
        CPU (fp32). Upstream BEN3.to() also re-enables fp16 when back on CUDA.
        """
        if self.model.device != self.target_device:
            self.model.to(self.target_device)

    def offload(self):
        """Move weights to CPU and release VRAM unless asked to stay loaded."""
        if not self.keep_model_loaded:
            self.model.to("cpu")
            mm.soft_empty_cache()


class BEN3ModelLoader:
    DESCRIPTION = (
        "Loads BEN3 (Background Erase Network, PramaLLC). Pick ben3.pth from "
        "ComfyUI/models/background_removal/; if it is missing, the first run "
        "downloads it from https://huggingface.co/PramaLLC/BEN3 into that "
        "folder. fp16 applies on CUDA only; CPU always runs fp32."
    )

    @classmethod
    def INPUT_TYPES(cls):
        # ben3.pth stays selectable even before it exists: the first run
        # with it selected triggers the download in load_model.
        files = sorted(
            set(folder_paths.get_filename_list(MODEL_FOLDER)) | {HF_CHECKPOINT_FILENAME}
        )
        return {
            "required": {
                "precision": (["fp16", "fp32"], {"default": "fp16"}),
                "image_size": (
                    "INT",
                    {"default": 1024, "min": 256, "max": 2048, "step": 16},
                ),
                "device": (["auto", "cpu"], {"default": "auto"}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "model_name": (files,),
            }
        }

    RETURN_TYPES = ("BEN3_MODEL",)
    RETURN_NAMES = ("ben3_model",)
    FUNCTION = "load_model"
    CATEGORY = "BEN3"

    def load_model(self, precision, image_size, device, keep_model_loaded, model_name):
        image_size = int(image_size)
        if image_size % 16 != 0:
            raise ValueError(
                f"image_size must be a multiple of 16 (DINOv3 patch size), got {image_size}"
            )
        checkpoint = folder_paths.get_full_path(MODEL_FOLDER, model_name)
        if checkpoint is None:
            if model_name != HF_CHECKPOINT_FILENAME:
                raise FileNotFoundError(
                    f"BEN3 weights '{model_name}' not found in ComfyUI/models/{MODEL_FOLDER}/. "
                    f"Only {HF_CHECKPOINT_FILENAME} downloads automatically; place other files there."
                )
            checkpoint = _download_checkpoint()
        BEN3 = _load_ben3_class()
        torch_device = mm.get_torch_device() if device == "auto" else torch.device("cpu")
        use_fp16 = precision == "fp16"
        try:
            model = BEN3(
                checkpoint,
                image_size=image_size,
                device=str(torch_device),
                use_fp16=use_fp16,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load BEN3 weights from {checkpoint}. If the file is "
                "corrupt or an incomplete download, re-download it. If the error "
                "mentions missing/unexpected state_dict keys, the file is not a "
                "BEN3 checkpoint or transformers (<4.56.0) needs updating in "
                f"ComfyUI's python environment. (original error: {e})"
            ) from e
        if use_fp16 and torch_device.type != "cuda":
            logger.info(
                "BEN3: fp16 requested but device is %s; running fp32 (upstream behavior).",
                torch_device.type,
            )
        return (BEN3ModelWrapper(model, keep_model_loaded, torch_device),)


class BEN3RemoveBackground:
    DESCRIPTION = (
        "Removes the background from an image batch with BEN3. Returns the "
        "original RGB images plus a soft alpha MASK (white = foreground, "
        "original resolution). For video, feed frames from Get Video "
        "Components or VHS Load Video and re-encode with Video Combine."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ben3_model": ("BEN3_MODEL",),
                "image": ("IMAGE",),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("foreground", "mask")
    FUNCTION = "remove_background"
    CATEGORY = "BEN3"

    def remove_background(self, ben3_model, image, batch_size):
        if image.ndim != 4 or image.shape[-1] != 3:
            raise ValueError(
                f"Expected a ComfyUI IMAGE batch [B,H,W,3], got {tuple(image.shape)}"
            )
        batch_size = max(1, int(batch_size))
        total = int(image.shape[0])
        height, width = int(image.shape[1]), int(image.shape[2])
        if total == 0:
            return (image, torch.zeros((0, height, width), dtype=torch.float32))

        ben3_model.ensure_device()
        model = ben3_model.model
        pbar = comfy.utils.ProgressBar(total)
        masks = []
        for start in range(0, total, batch_size):
            chunk = image[start : start + batch_size]
            chunk_np = (
                (chunk.detach().clamp(0, 1) * 255.0)
                .round()
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            chunk_pil = [Image.fromarray(arr, mode="RGB") for arr in chunk_np]
            # Upstream public API: uint8 masks [H,W] at each image's own resolution.
            masks.extend(model.predict_masks(chunk_pil))
            pbar.update_absolute(min(start + batch_size, total), total)

        mask_tensor = (
            torch.from_numpy(np.stack(masks, axis=0)).to(torch.float32).div_(255.0)
        )
        ben3_model.offload()
        return (image, mask_tensor)


NODE_CLASS_MAPPINGS = {
    "BEN3ModelLoader": BEN3ModelLoader,
    "BEN3RemoveBackground": BEN3RemoveBackground,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BEN3ModelLoader": "BEN3 Model Loader",
    "BEN3RemoveBackground": "BEN3 Remove Background",
}
