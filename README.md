# ComfyUI-BEN3

ComfyUI custom nodes for **BEN3: Background Erase Network** supporting `.safetensors` and `.pth` checkpoints.

> **Online Demo:** Test the exact same upstream BEN3 weights directly in your browser on PramaLLC's official ZeroGPU Space: [PramaLLC/BEN3 Space](https://huggingface.co/spaces/PramaLLC/BEN3).

## Sample outputs

![BEN3 Cutout Samples](assets/ben3_samples.png)

Generated on a CUDA GPU with `ben3_fp16.safetensors`, showing the original CC0 input image, straight RGBA cutout composited over a checkerboard, and alpha mask.

Sample inputs (CC0 via Wikimedia Commons): `Furry gray cat (Unsplash).jpg`, `Portrait (Unsplash).jpg`, and `Red vintage car (Unsplash).jpg`.

### Anime character cutout example

![BEN3 Anime Cutout Sample](assets/krea2_anime_samples.png)

Generated with Krea 2 Turbo and `ben3.safetensors` (`FP32`), including direct transparent PNG output ([assets/krea2_anime_cutout_rgba.png](assets/krea2_anime_cutout_rgba.png)).

## Features

- Loads converted `.safetensors` weights (`ben3.safetensors` and `ben3_fp16.safetensors`) and upstream `ben3.pth` checkpoints.
- Discovers models in `ComfyUI/models/background_removal/` or downloads weights automatically from Hugging Face.
- Normalizes DINOv3 encoder layer keys across `transformers` 4.56.x and 5.x.
- Supports `auto`, `fp16`, `bf16`, and `fp32` precision with chunked batch processing for image batches and video frame sequences.
- Outputs straight 4-channel RGBA foregrounds or composited 3-channel RGB solid backgrounds alongside the `MASK` tensor.

## Nodes

### BEN3 Model Loader

- `model_name`: Local checkpoint under `ComfyUI/models/background_removal/` or an `auto:` Hugging Face preset (`StudioYebisu-ship-it/BEN3-safetensors-ComfyUI` or `PramaLLC/BEN3`).
- `precision`: `auto` (uses `fp16` on CUDA), `fp16`, `bf16` (falls back to `fp16` if unsupported on the GPU), or `fp32`. CPU inference always runs in `fp32`.
- `image_size`: Inference input resolution from `256` to `2048` in steps of `16` (default `1024`).

### BEN3 Remove Background

- `ben3_model`: Loaded model from **BEN3 Model Loader**.
- `images`: Input `IMAGE` tensor (`[B, H, W, 3]` or `[B, H, W, 4]`; any input alpha channel is ignored).
- `batch_size`: Number of frames processed per forward pass from `1` to `64` (default `4`).
- `background`: `transparent` (returns 4-channel straight RGBA), `black`, `white`, `green`, or `custom` (returns 3-channel RGB).
- `custom_color_hex`: Six-digit hex RGB color such as `#00FF00` when `background` is `custom`.
- `invert_mask`: Inverts both the output `MASK` and alpha compositing.
- `keep_model_loaded`: Moves the model to CPU and clears the CUDA cache after execution when set to `False`.

## Installation

Recommended: **ComfyUI >= 0.21.0** (earlier versions are handled by registering `models/background_removal/` automatically at node import time).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/yebisu0529-ship-it/ComfyUI-BEN3.git
cd ComfyUI-BEN3
pip install -r requirements.txt
```

Restart ComfyUI after installing. `transformers>=4.56.0` is required because BEN3 uses `DINOv3ViTConfig` and `DINOv3ViTModel`.

## Model weights

Place `ben3.safetensors` or `ben3_fp16.safetensors` from [StudioYebisu-ship-it/BEN3-safetensors-ComfyUI](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI) inside `ComfyUI/models/background_removal/`, or select an `auto:` entry in **BEN3 Model Loader** to download weights automatically.

Note: ComfyUI's built-in **Load Background Removal Model** node (BiRefNet) shares the `ComfyUI/models/background_removal/` folder. Each loader lists files from the same directory, so select BEN3 checkpoints only in **BEN3 Model Loader**.

## Credits and acknowledgements

- **BEN3 & MHFNet:** Developed by Maxwell Meyer and Jack Spruyt at **BackgroundErase / Prama LLC** ([PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3), [GitHub](https://github.com/PramaLLC/BEN3), [backgrounderase.com](https://backgrounderase.com/), [arXiv:2611.38399](https://arxiv.org/abs/2611.38399)).
- **S3OD:** Multi-hypothesis segmentation architecture builds on [S3OD](https://arxiv.org/abs/2510.21605) by Orest Kupyn, Hirokatsu Kataoka, and Christian Rupprecht ([KupynOrest/s3od](https://github.com/KupynOrest/s3od), MIT License).
- **DPT:** Multi-scale decoder fusion blocks originate from Intel ISL's [DPT](https://github.com/isl-org/DPT) (MIT License).
- **DINOv3:** Visual encoder architecture and pretrained backbone weights originate from Meta AI's [DINOv3](https://github.com/facebookresearch/dinov3) (`facebook/dinov3-vitb16-pretrain-lvd1689m`).

## Citation

```bibtex
@misc{meyer2026mhfnetmultihypothesisfusionnetwork,
    title={MHFNet: Multi-Hypothesis Fusion Network for Dichotomous Image Segmentation},
    author={Maxwell Meyer and Jack Spruyt},
    year={2026},
    eprint={2611.38399},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2611.38399}
}
```

## License

- The node integration, S3OD/DPT decoder modules, and open BEN3 generator implementation (per the upstream `PramaLLC/BEN3` README) are released under the **MIT License** (see [LICENSE](LICENSE)), subject to applicable third-party licensing terms.
- BEN3 weights include encoder parameters derived from Meta's `facebook/dinov3-vitb16-pretrain-lvd1689m` and are governed by the **DINOv3 License** (see [DINOV3_LICENSE.md](DINOV3_LICENSE.md)). Per DINOv3 License §1.b.ii, published research using these materials must acknowledge DINOv3.
- The proprietary MHFNet fusion network from the commercial BEN3 service is not included in `PramaLLC/BEN3` or this repository.
