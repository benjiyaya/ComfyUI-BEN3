# ComfyUI-BEN3

ComfyUI custom nodes for **[BEN3 — Background Erase Network](https://huggingface.co/PramaLLC/BEN3)** by [Prama LLC / BackgroundErase](https://backgrounderase.com/): high-quality image & video background removal.

BEN3 pairs a **DINOv3 ViT-B/16** encoder with a DPT-style decoder that generates **3 candidate masks**; a learned score head picks the best hypothesis. This node pack **vendors the official upstream inference code** ([`vendored/ben3.py`](vendored/ben3.py) from the HF repo), so you run exactly the released model — no re-implementation drift. The only deviation is one clearly marked compatibility patch: transformers 5.x renamed the DINOv3 encoder layer keys (`encoder.layer.*` → `encoder.model.layer.*`), and the patch remaps checkpoint keys to whichever layout the installed transformers uses (no-op on 4.x).

- Model / weights: <https://huggingface.co/PramaLLC/BEN3> (MIT, ~460 MB `ben3.pth`, no gate, no token needed)
- Paper (MHFNet): <https://arxiv.org/abs/2611.38399>
- Upstream code: <https://github.com/PramaLLC/BEN3>

> **Note:** the open release is the multi-hypothesis *generator*. Prama's commercial *fusion* network (extra boundary refinement) is not part of the public weights and is not used here.

## Demo

![BEN3 workflow in ComfyUI: a neon-lit guitarist cut out from the background](assets/demo1.png)

*A neon-lit guitarist: the original photo goes in on the left, the cutout comes out on the right.*

![BEN3 workflow in ComfyUI: a fight scene with both fighters isolated](assets/demo2.png)

*A fight scene through the same workflow, with the mask and cutout previewed in the graph.*

![BEN3 cutout of a fight scene, both fighters isolated on a plain background](assets/demo3.png)

*The fight-scene cutout at full size: both fighters kept, the background gone.*

First run on a fresh install, before `ben3.pth` is in `models/background_removal/`: the loader downloads it on its own.

![ComfyUI console showing BEN3 downloading ben3.pth into models/background_removal](assets/auto%20download.png)

## Nodes

| Node | Inputs | Outputs | Purpose |
|---|---|---|---|
| **BEN3 Model Loader** | `precision` (fp16/fp32), `image_size` (256–2048, step 16, default 1024), `device` (auto/cpu), `keep_model_loaded` (bool), `model_name` (file in `models/background_removal/`) | `BEN3_MODEL` | Loads the selected file; downloads `ben3.pth` into that folder on the first run if it is missing |
| **BEN3 Remove Background** | `ben3_model`, `image` (IMAGE batch), `batch_size` (1–16) | `foreground` (IMAGE), `mask` (MASK) | Soft alpha matte per image, white = foreground, at original resolution |

Both live in the **`BEN3`** category (right-click → Add Node → BEN3, or double-click the canvas and search "BEN3").

`foreground` is the **original RGB** (ComfyUI IMAGE tensors carry no alpha channel); the cutout information lives in `mask`. Composite it over any background with core nodes (see below).

## Install

### ComfyUI Manager
Search for **ComfyUI-BEN3** and install (or "Install via Git URL" with `https://github.com/benjiyaya/ComfyUI-BEN3`). Manager installs `requirements.txt` automatically.

### Manual
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/benjiyaya/ComfyUI-BEN3.git ComfyUI-BEN3
cd ComfyUI-BEN3
pip install -r requirements.txt            # use the SAME python that runs ComfyUI
```
Windows portable: `..\..\python_embeded\python.exe -m pip install -r requirements.txt`
Then **restart ComfyUI**.

Dependencies: `transformers>=4.56.0` (DINOv3 support — 4.x and 5.x both tested), `huggingface_hub`, `opencv-python`. `torch`, `numpy`, `Pillow` ship with ComfyUI. `cv2` is provided by either `opencv-python` or `opencv-python-headless`; pip matches distribution names, so if you already run headless and want to avoid pulling GUI/libGL dependencies, delete the `opencv-python` line from `requirements.txt` before installing.

### Weights
The loader reads `ben3.pth` (~460 MB, no gate, no token needed) from ComfyUI's background-removal model folder:

```
ComfyUI/models/background_removal/ben3.pth
```

The loader's `model_name` dropdown lists every file in that folder (and any `extra_model_paths.yaml` location registered for `background_removal`). `ben3.pth` is always listed: the first run with it selected downloads it into that folder if it is missing, the same as

```bash
hf download PramaLLC/BEN3 ben3.pth --local-dir ComfyUI/models/background_removal
```

To pre-download by hand, run that command yourself. HF blocked or slow (e.g. mainland China): start ComfyUI with `HF_ENDPOINT=https://hf-mirror.com` — `huggingface_hub` honors it.

## Usage

### Image background removal
Load `examples/ben3_image_workflow.json` (drag into ComfyUI). It wires:

```
LoadImage ──────────────► BEN3 Remove Background ── foreground ─► ImageCompositeMasked ─► SaveImage
BEN3 Model Loader ──────►        (batch_size 1)    └─ mask ──────►        ▲
EmptyImage (white 768×768) ───────────────────────────────────────────────┘
                                        mask ─► MaskToImage ─► PreviewImage
```

The composite-over-white branch produces a visible cutout; `mask` alone is what you feed into inpainting, conditioning, or video compositing. Useful core follow-ups: `InvertMask`, `GrowMask`, `FeatherMask`, `MaskToImage`, `ImageCompositeMasked`.

> The example's `EmptyImage` is **768×768 to match ComfyUI's bundled `example.png`**. For your own images, set `EmptyImage` to your image's dimensions (or enable `resize_source` on `ImageCompositeMasked`) — otherwise larger images get cropped to the canvas.

### Video background removal
BEN3 runs per-frame, so any frame batch works — no special video node needed:

- **Core:** `Load Video` → `Get Video Components` (frames IMAGE) → **BEN3 Remove Background** → composite frames over a color/another video with `ImageCompositeMasked` → `Create Video` (or save frames).
- **VHS:** `Load Video (Upload)` → **BEN3 Remove Background** (`batch_size` 4–8 on a GPU) → `Video Combine`. For transparent WebM output, encode the RGBA frames with an ffmpeg-based workflow (VHS `Video Combine` format `video/webm` with alpha-capable codec settings, or pipe frames to `ffmpeg -c:v libvpx-vp9 -pix_fmt yuva420p`).

### Widget notes
- **precision** — `fp16` halves VRAM on CUDA; on CPU (or `device: cpu`) upstream always runs fp32 regardless.
- **image_size** — inference resolution (must be a multiple of 16). 1024 is the model's default/training resolution. Higher = slower & more VRAM, occasionally better fine detail; lower = faster. Upstream resizes each image to a **square** internally and resizes the mask back to the original aspect — extreme panoramas may lose accuracy.
- **batch_size** — images processed per forward pass. VRAM scales roughly linearly; 1 is safe everywhere, 4–8 is comfortable on ≥12 GB GPUs at 1024 fp16.
- **keep_model_loaded** — `false` moves weights to CPU and frees VRAM after each run; the next run automatically moves them back to the compute device (a few seconds, no disk reload).

> Upstream fidelity note: `ben3.py` calls `torch.set_float32_matmul_precision("highest")` when first loaded. This is upstream behavior and disables TF32 for the whole ComfyUI process (it can slightly slow unrelated fp32 matmuls); it is kept as-is so results match the released model exactly.

## Tests

`tests/` contains a standalone smoke test (no ComfyUI needed — uses minimal stubs) and an integration test against a live server.

```bash
# environment with torch + transformers>=4.56 + cv2 + numpy + Pillow, then:
python tests/smoke_test.py --checkpoint /path/to/ben3.pth --image some_photo.jpg
# optional: --device auto --precision fp16   (CUDA)

# with ComfyUI running and this pack installed:
python tests/integration_test.py --base-url http://127.0.0.1:8188
```

The smoke test checks the node contract, loader validation, real inference on a synthetic target (quantitative mask assertions), batch/chunking equivalence, the offload path, and saves a photo cutout + mask to `tests/output/`. The integration test validates the bundled workflow against `/object_info`, executes it via `/prompt`, and downloads the results.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `could not import the vendored BEN3 model code ... transformers>=4.56.0` | `pip install -U transformers` in ComfyUI's python |
| Download fails / hangs / 403 from HF on first run | set `HF_ENDPOINT=https://hf-mirror.com`, or run the `hf download` command above manually |
| `BEN3 weights '<name>' not found in ComfyUI/models/background_removal/` | only `ben3.pth` downloads automatically; place any other file in that folder yourself |
| `Failed to load BEN3 weights ...` | the file is corrupt, an incomplete download, or not a BEN3 checkpoint; re-download `ben3.pth` |
| CUDA OOM | lower `batch_size`, set `precision: fp16`, or `keep_model_loaded: false` |
| Nodes missing after install | check ComfyUI startup log for `ComfyUI-BEN3` import errors; confirm requirements installed into the right python |

## Credits & License

- **BEN3 model, weights & inference code:** [Prama LLC](https://github.com/PramaLLC/BEN3) — MIT (see [vendored/LICENSE](vendored/LICENSE)). Builds on [S3OD](https://arxiv.org/abs/2510.21605) (Kupyn, Kataoka, Rupprecht) and Meta's [DINOv3](https://github.com/facebookresearch/dinov3) encoder architecture (encoder state is included in `ben3.pth`; no separate Meta download).
- **ComfyUI integration code:** MIT (see [LICENSE](LICENSE)).

Please cite the upstream paper if you use BEN3 in research:

```bibtex
@misc{meyer2026mhfnetmultihypothesisfusionnetwork,
    title={MHFNet: Multi-Hypothesis Fusion Network for Dichotomous Image Segmentation},
    author={Maxwell Meyer and Jack Spruyt},
    year={2026},
    eprint={2611.38399},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}
```
