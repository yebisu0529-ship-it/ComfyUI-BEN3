from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_synthetic_subject(size: int = 640) -> Image.Image:
    """Create a deterministic high-contrast test image when no sample photo is supplied."""
    img = Image.new("RGB", (size, size), (28, 36, 48))
    draw = ImageDraw.Draw(img)
    draw.ellipse((size // 4, size // 5, size * 3 // 4, size * 4 // 5), fill=(235, 190, 145))
    draw.rectangle((size * 3 // 8, size * 3 // 5, size * 5 // 8, size * 9 // 10), fill=(40, 120, 210))
    return img


def verify_checkpoints(
    pth_path: Path,
    safetensors_path: Path,
    fp16_safetensors_path: Optional[Path],
    image: Image.Image,
    comfy_dir: Optional[Path],
    output_dir: Path,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for GPU verification.")

    if comfy_dir is not None and str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))

    # Import package cleanly as ComfyUI custom node when parent directory is on sys.path.
    parent_dir = str(REPO_ROOT.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    pkg = importlib.import_module(REPO_ROOT.name)
    loader_cls = pkg.NODE_CLASS_MAPPINGS["BEN3ModelLoader"]
    remover_cls = pkg.NODE_CLASS_MAPPINGS["BEN3RemoveBackground"]

    from ben3_runtime import BEN3Runner  # noqa: E402

    rgb_np = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    comfy_tensor = torch.from_numpy(rgb_np).unsqueeze(0)

    pth_runner = BEN3Runner(pth_path, precision="fp32", image_size=1024, device=torch.device("cuda"))
    t0 = time.perf_counter()
    _, mask_pth = pth_runner.remove_background(comfy_tensor, batch_size=1, background="transparent")
    torch.cuda.synchronize()
    pth_ms = (time.perf_counter() - t0) * 1000.0

    sft_runner = BEN3Runner(safetensors_path, precision="fp32", image_size=1024, device=torch.device("cuda"))
    t0 = time.perf_counter()
    fg_sft, mask_sft = sft_runner.remove_background(comfy_tensor, batch_size=1, background="transparent")
    torch.cuda.synchronize()
    sft_ms = (time.perf_counter() - t0) * 1000.0

    fp32_diff = (mask_pth - mask_sft).abs()
    print(
        f"[FP32 parity] pth={pth_ms:.1f}ms, safetensors={sft_ms:.1f}ms, "
        f"max_abs_diff={fp32_diff.max().item():.6e}, mean_abs_diff={fp32_diff.mean().item():.6e}"
    )
    if fp32_diff.max().item() > 1e-5:
        raise AssertionError(f"FP32 safetensors parity drifted beyond 1e-5: {fp32_diff.max().item()}")

    if fp16_safetensors_path is not None and fp16_safetensors_path.is_file():
        fp16_runner = BEN3Runner(fp16_safetensors_path, precision="fp16", image_size=1024, device=torch.device("cuda"))
        t0 = time.perf_counter()
        _, mask_fp16 = fp16_runner.remove_background(comfy_tensor, batch_size=1, background="transparent")
        torch.cuda.synchronize()
        fp16_ms = (time.perf_counter() - t0) * 1000.0

        fp16_diff = (mask_pth - mask_fp16).abs()
        inter = ((mask_pth > 0.5) & (mask_fp16 > 0.5)).sum().item()
        union = ((mask_pth > 0.5) | (mask_fp16 > 0.5)).sum().item()
        iou = inter / union if union > 0 else 1.0
        print(
            f"[FP16 parity] fp16={fp16_ms:.1f}ms, max_abs_diff={fp16_diff.max().item():.6e}, "
            f"mean_abs_diff={fp16_diff.mean().item():.6e}, binary_iou={iou:.6f}"
        )
        if iou < 0.99:
            raise AssertionError(f"FP16 mask IoU dropped below 0.99: {iou:.6f}")

    # Exercise ComfyUI node classes directly through folder_paths when ComfyUI is available.
    loader = loader_cls()
    remover = remover_cls()
    if comfy_dir is not None:
        import folder_paths

        bg_dir = Path(folder_paths.models_dir) / "background_removal"
        bg_dir.mkdir(parents=True, exist_ok=True)
        link_path = bg_dir / safetensors_path.name
        if not link_path.exists():
            link_path.symlink_to(safetensors_path.resolve())
        (loaded_model,) = loader.load_model(model_name=safetensors_path.name, precision="auto", image_size=1024)
    else:
        loaded_model = sft_runner
    out_rgba, out_mask = remover.remove_background(
        ben3_model=loaded_model,
        images=comfy_tensor,
        batch_size=1,
        background="transparent",
        custom_color_hex="#00FF00",
        invert_mask=False,
        keep_model_loaded=True,
    )
    if out_rgba.shape[-1] != 4 or out_mask.ndim != 3:
        raise AssertionError(f"Unexpected ComfyUI node output shapes: {out_rgba.shape}, {out_mask.shape}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rgba_u8 = (fg_sft[0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
    mask_u8 = (out_mask[0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(rgba_u8, mode="RGBA").save(output_dir / "preview_foreground.png")
    Image.fromarray(mask_u8, mode="L").save(output_dir / "preview_mask.png")
    print(f"[ComfyUI Node OK] Saved previews to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify BEN3 .pth vs .safetensors parity on CUDA GPU.")
    parser.add_argument("--pth", type=Path, required=True)
    parser.add_argument("--safetensors", type=Path, required=True)
    parser.add_argument("--fp16-safetensors", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--comfy-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("verify_outputs"))
    args = parser.parse_args()

    image = Image.open(args.image) if args.image is not None else build_synthetic_subject()
    verify_checkpoints(
        pth_path=args.pth,
        safetensors_path=args.safetensors,
        fp16_safetensors_path=args.fp16_safetensors,
        image=image,
        comfy_dir=args.comfy_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
