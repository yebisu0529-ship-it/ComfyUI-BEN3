from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch

if __package__:
    from .ben3_runtime import BEN3Runner
else:
    from ben3_runtime import BEN3Runner

try:
    import folder_paths
except ImportError:
    folder_paths = None

try:
    import comfy.model_management as model_management
except ImportError:
    model_management = None


@dataclass(frozen=True)
class RemoteModelSpec:
    label: str
    repo_id: str
    filename: str


REMOTE_MODEL_SPECS: Dict[str, RemoteModelSpec] = {
    "auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3_fp16.safetensors)": RemoteModelSpec(
        label="auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3_fp16.safetensors)",
        repo_id="StudioYebisu-ship-it/BEN3-safetensors-ComfyUI",
        filename="ben3_fp16.safetensors",
    ),
    "auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3.safetensors)": RemoteModelSpec(
        label="auto: StudioYebisu-ship-it/BEN3-safetensors-ComfyUI (ben3.safetensors)",
        repo_id="StudioYebisu-ship-it/BEN3-safetensors-ComfyUI",
        filename="ben3.safetensors",
    ),
    "auto: PramaLLC/BEN3 (ben3.pth)": RemoteModelSpec(
        label="auto: PramaLLC/BEN3 (ben3.pth)",
        repo_id="PramaLLC/BEN3",
        filename="ben3.pth",
    ),
}


_MODEL_CACHE: Dict[Tuple[str, str, int, int], BEN3Runner] = {}


def _ensure_background_removal_folder() -> None:
    if folder_paths is None:
        return
    if "background_removal" not in folder_paths.folder_names_and_paths:
        target = Path(folder_paths.models_dir) / "background_removal"
        target.mkdir(parents=True, exist_ok=True)
        folder_paths.folder_names_and_paths["background_removal"] = (
            [str(target)],
            folder_paths.supported_pt_extensions,
        )


def _get_background_removal_dir() -> Path:
    if folder_paths is not None:
        _ensure_background_removal_folder()
        paths = folder_paths.get_folder_paths("background_removal")
        if paths:
            target = Path(paths[0])
            target.mkdir(parents=True, exist_ok=True)
            return target
        base = Path(folder_paths.models_dir) / "background_removal"
        base.mkdir(parents=True, exist_ok=True)
        return base
    fallback = Path.cwd() / "models" / "background_removal"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _list_available_models() -> List[str]:
    local_files: List[str] = []
    if folder_paths is not None:
        _ensure_background_removal_folder()
        try:
            local_files = sorted(folder_paths.get_filename_list("background_removal"))
        except Exception:
            local_files = []
    return local_files + list(REMOTE_MODEL_SPECS.keys())


def _resolve_model_path(model_name: str) -> Path:
    if model_name in REMOTE_MODEL_SPECS:
        spec = REMOTE_MODEL_SPECS[model_name]
        dest_dir = _get_background_removal_dir()
        local_target = dest_dir / spec.filename
        if local_target.is_file():
            return local_target

        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.filename,
            local_dir=str(dest_dir),
        )
        return Path(downloaded)

    if folder_paths is not None:
        resolved = folder_paths.get_full_path("background_removal", model_name)
        if resolved is not None and Path(resolved).is_file():
            return Path(resolved)

    direct = _get_background_removal_dir() / model_name
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"Could not find BEN3 model '{model_name}' in background_removal models directory.")


def _get_target_device() -> torch.device:
    if model_management is not None:
        return model_management.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BEN3ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (_list_available_models(),),
                "precision": (["auto", "fp16", "bf16", "fp32"], {"default": "auto"}),
                "image_size": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
            }
        }

    RETURN_TYPES = ("BEN3_MODEL",)
    RETURN_NAMES = ("ben3_model",)
    FUNCTION = "load_model"
    CATEGORY = "BEN3"

    def load_model(self, model_name: str, precision: str = "auto", image_size: int = 1024):
        model_path = _resolve_model_path(model_name)
        mtime_ns = model_path.stat().st_mtime_ns
        cache_key = (str(model_path.resolve()), precision, int(image_size), mtime_ns)

        runner = _MODEL_CACHE.get(cache_key)
        target_device = _get_target_device()
        if runner is None:
            runner = BEN3Runner(
                checkpoint_path=model_path,
                precision=precision,
                image_size=image_size,
                device=target_device,
            )
            _MODEL_CACHE[cache_key] = runner
        else:
            runner.to(target_device)

        return (runner,)


class BEN3RemoveBackground:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ben3_model": ("BEN3_MODEL",),
                "images": ("IMAGE",),
                "batch_size": ("INT", {"default": 4, "min": 1, "max": 64, "step": 1}),
                "background": (["transparent", "black", "white", "green", "custom"], {"default": "transparent"}),
                "custom_color_hex": ("STRING", {"default": "#00FF00"}),
                "invert_mask": ("BOOLEAN", {"default": False}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "remove_background"
    CATEGORY = "BEN3"

    def remove_background(
        self,
        ben3_model: BEN3Runner,
        images: torch.Tensor,
        batch_size: int = 4,
        background: str = "transparent",
        custom_color_hex: str = "#00FF00",
        invert_mask: bool = False,
        keep_model_loaded: bool = True,
    ):
        target_device = _get_target_device()
        ben3_model.to(target_device)

        def check_interrupt(_start: int, _total: int):
            if model_management is not None:
                model_management.throw_exception_if_processing_interrupted()

        try:
            output_images, masks = ben3_model.remove_background(
                images_bhwc=images,
                batch_size=int(batch_size),
                background=background,
                custom_color_hex=custom_color_hex,
                invert_mask=bool(invert_mask),
                on_chunk_start=check_interrupt,
            )
        finally:
            if not keep_model_loaded:
                ben3_model.to(torch.device("cpu"))
                if model_management is not None:
                    model_management.soft_empty_cache()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return (output_images, masks)


NODE_CLASS_MAPPINGS = {
    "BEN3ModelLoader": BEN3ModelLoader,
    "BEN3RemoveBackground": BEN3RemoveBackground,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BEN3ModelLoader": "BEN3 Model Loader",
    "BEN3RemoveBackground": "BEN3 Remove Background",
}
