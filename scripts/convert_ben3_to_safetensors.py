from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ben3_runtime import DPTSegmentation, ENCODER_NAME, normalize_state_dict_keys  # noqa: E402


DEFAULT_CONFIG = {
    "model_type": "ben3",
    "architecture": "DINOv3 ViT-B/16 + DPT segmentation head",
    "checkpoint": "ben3.safetensors",
    "checkpoint_fp16": "ben3_fp16.safetensors",
    "image_size": 1024,
    "num_outputs": 3,
    "backbone": ENCODER_NAME,
    "source_repo": "PramaLLC/BEN3",
}


def to_canonical_ben3_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Store canonical upstream encoder.layer.* keys for cross-version compatibility."""
    return {
        (k.replace("encoder.model.layer.", "encoder.layer.", 1) if k.startswith("encoder.model.layer.") else k): v
        for k, v in state_dict.items()
    }


def convert_checkpoint(
    input_path: Path,
    output_dir: Path,
    write_fp16: bool = True,
) -> Dict[str, Path]:
    """Validate a BEN3 .pth state dict and export .safetensors artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_state = torch.load(str(input_path), map_location="cpu", weights_only=True)
    if not isinstance(raw_state, dict):
        raise TypeError(f"Expected dict state_dict in {input_path}, got {type(raw_state).__name__}")

    # Verify strict architectural match across transformers 4.56.x and 5.x before saving.
    model = DPTSegmentation()
    aligned_state = normalize_state_dict_keys(raw_state, model.state_dict().keys())
    model.load_state_dict(aligned_state, strict=True)
    clean_state = to_canonical_ben3_keys(
        {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    )

    metadata = {
        "format": "pt",
        "model_type": "ben3",
        "source_repo": "PramaLLC/BEN3",
        "backbone": ENCODER_NAME,
        "license": "MIT AND DINOv3-License",
    }

    fp32_path = output_dir / "ben3.safetensors"
    save_file(clean_state, str(fp32_path), metadata={**metadata, "precision": "fp32"})
    outputs = {"fp32": fp32_path}

    if write_fp16:
        fp16_state = {
            k: (v.half() if v.is_floating_point() else v)
            for k, v in clean_state.items()
        }
        fp16_path = output_dir / "ben3_fp16.safetensors"
        save_file(fp16_state, str(fp16_path), metadata={**metadata, "precision": "fp16"})
        outputs["fp16"] = fp16_path

    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8")
    outputs["config"] = config_path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BEN3 .pth weights to .safetensors.")
    parser.add_argument("--input", type=Path, default=None, help="Path to local ben3.pth.")
    parser.add_argument("--source-repo", default="PramaLLC/BEN3", help="Hugging Face repo to download ben3.pth from.")
    parser.add_argument("--output-dir", type=Path, default=Path("dist_hf"), help="Output directory for converted files.")
    parser.add_argument("--no-fp16", action="store_true", help="Skip generating ben3_fp16.safetensors.")
    args = parser.parse_args()

    input_path = args.input
    if input_path is None:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id=args.source_repo, filename="ben3.pth")
        input_path = Path(downloaded)

    outputs = convert_checkpoint(
        input_path=input_path,
        output_dir=args.output_dir,
        write_fp16=not args.no_fp16,
    )
    for name, path in outputs.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"{name}: {path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
