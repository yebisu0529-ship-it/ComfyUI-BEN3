from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = Path(r"M:\ComfyUI")

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))
if COMFY_ROOT.is_dir() and str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from ben3_runtime import BEN3Runner, DPTSegmentation, normalize_state_dict_keys, parse_background_color  # noqa: E402
from scripts.convert_ben3_to_safetensors import convert_checkpoint  # noqa: E402


@pytest.fixture(scope="module")
def synthetic_checkpoints(tmp_path_factory):
    work = tmp_path_factory.mktemp("ben3_ckpt")
    torch.manual_seed(0)
    model = DPTSegmentation().eval()
    pth_path = work / "ben3_synth.pth"
    torch.save(model.state_dict(), pth_path)

    out_dir = work / "converted"
    outputs = convert_checkpoint(pth_path, out_dir, write_fp16=True)
    return {"pth": pth_path, **outputs}


def test_safetensors_conversion_preserves_keys_and_fp32_values(synthetic_checkpoints):
    pth_state = torch.load(synthetic_checkpoints["pth"], map_location="cpu", weights_only=True)
    sft_state = load_file(str(synthetic_checkpoints["fp32"]), device="cpu")
    fp16_state = load_file(str(synthetic_checkpoints["fp16"]), device="cpu")

    canonical_pth_keys = {
        k.replace("encoder.model.layer.", "encoder.layer.", 1) if k.startswith("encoder.model.layer.") else k
        for k in pth_state.keys()
    }
    assert canonical_pth_keys == set(sft_state.keys()) == set(fp16_state.keys())
    for sft_key, sft_tensor in sft_state.items():
        pth_key = sft_key if sft_key in pth_state else sft_key.replace("encoder.layer.", "encoder.model.layer.", 1)
        assert torch.equal(pth_state[pth_key], sft_tensor), f"Mismatch in {sft_key}"
        if sft_tensor.is_floating_point():
            assert fp16_state[sft_key].dtype == torch.float16


def test_normalize_state_dict_keys_roundtrip():
    plain = {"encoder.layer.0.norm1.weight": torch.ones(2), "seg_head.x": torch.zeros(2)}
    v5_target = {"encoder.model.layer.0.norm1.weight", "seg_head.x"}
    v4_target = {"encoder.layer.0.norm1.weight", "seg_head.x"}

    to_v5 = normalize_state_dict_keys(plain, v5_target)
    assert set(to_v5.keys()) == v5_target
    back_to_v4 = normalize_state_dict_keys(to_v5, v4_target)
    assert set(back_to_v4.keys()) == v4_target


def test_parse_background_color():
    assert parse_background_color("transparent", "#000000") is None
    assert parse_background_color("white", "#000000") == (1.0, 1.0, 1.0)
    assert parse_background_color("custom", "#ff8000") == pytest.approx((1.0, 128 / 255.0, 0.0))
    with pytest.raises(ValueError):
        parse_background_color("custom", "bad")


def test_comfyui_nodes_on_gpu_and_cpu(synthetic_checkpoints, tmp_path, monkeypatch):
    pkg = importlib.import_module("ComfyUI-BEN3")
    assert "BEN3ModelLoader" in pkg.NODE_CLASS_MAPPINGS
    assert "BEN3RemoveBackground" in pkg.NODE_CLASS_MAPPINGS

    loader_cls = pkg.NODE_CLASS_MAPPINGS["BEN3ModelLoader"]
    remover_cls = pkg.NODE_CLASS_MAPPINGS["BEN3RemoveBackground"]

    models_dir = tmp_path / "bg_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_sft = models_dir / "ben3_fp16.safetensors"
    target_sft.write_bytes(synthetic_checkpoints["fp16"].read_bytes())

    nodes_mod = sys.modules[f"{pkg.__name__}.nodes"]
    monkeypatch.setattr(nodes_mod, "_get_background_removal_dir", lambda: models_dir)
    if nodes_mod.folder_paths is not None:
        monkeypatch.setattr(
            nodes_mod.folder_paths,
            "get_full_path",
            lambda folder, name: str(models_dir / name) if folder == "background_removal" and (models_dir / name).is_file() else None,
        )

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "fp16" if device_type == "cuda" else "fp32"

    runtime_mod = sys.modules[f"{pkg.__name__}.ben3_runtime"]
    loader = loader_cls()
    (runner,) = loader.load_model(model_name="ben3_fp16.safetensors", precision=precision, image_size=256)
    assert isinstance(runner, runtime_mod.BEN3Runner)

    # Verify both 3-channel RGB and 4-channel RGBA ComfyUI batches across chunk boundaries.
    batch_rgb = torch.rand(3, 192, 240, 3, dtype=torch.float32)
    remover = remover_cls()
    out_rgba, out_mask = remover.remove_background(
        ben3_model=runner,
        images=batch_rgb,
        batch_size=2,
        background="transparent",
        custom_color_hex="#00FF00",
        invert_mask=False,
        keep_model_loaded=True,
    )
    assert out_rgba.shape == (3, 192, 240, 4)
    assert out_mask.shape == (3, 192, 240)
    assert out_rgba.dtype == torch.float32
    assert out_mask.dtype == torch.float32
    assert 0.0 <= out_mask.min().item() <= out_mask.max().item() <= 1.0
    non_zero_alpha = out_mask > 0.0
    assert torch.allclose(out_rgba[..., :3][non_zero_alpha], batch_rgb[non_zero_alpha], atol=1e-6)

    out_solid, out_inv_mask = remover.remove_background(
        ben3_model=runner,
        images=batch_rgb,
        batch_size=2,
        background="custom",
        custom_color_hex="#112233",
        invert_mask=True,
        keep_model_loaded=True,
    )
    assert out_solid.shape == (3, 192, 240, 3)
    assert torch.allclose(out_inv_mask, 1.0 - out_mask, atol=1e-5)

    out_from_rgba, _ = remover.remove_background(
        ben3_model=runner,
        images=out_rgba,
        batch_size=2,
        background="white",
        custom_color_hex="#00FF00",
        invert_mask=False,
        keep_model_loaded=False,
    )
    assert out_from_rgba.shape == (3, 192, 240, 3)
    assert runner.device.type == "cpu"
