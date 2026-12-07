#!/usr/bin/env python3
"""Standalone smoke test for ComfyUI-BEN3 — no ComfyUI install needed.

Exercises the real node classes against minimal ComfyUI stubs (tests/stubs/)
and the real BEN3 weights:

  1. Node registration contract (mappings, INPUT_TYPES, RETURN_TYPES).
  2. Loader input validation (image_size must be a multiple of 16).
  3. Real inference on a synthetic image with quantitative mask checks.
  4. Batched inference + chunking equivalence (batch_size 1 vs 2).
  5. keep_model_loaded=False offload path.
  6. Optional real photo (--image) -> saves RGBA cutout + mask PNGs.

Usage:
    python tests/smoke_test.py --checkpoint /path/to/ben3.pth \
        [--image photo.jpg] [--device cpu|auto] [--precision fp32|fp16]

Requires: torch, transformers>=4.56.0, opencv (cv2), numpy, Pillow.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def log(msg):
    print(f"[smoke] {msg}", flush=True)


def make_synthetic(height=384, width=512):
    """White filled ellipse on black — an unambiguous salient object."""
    import torch

    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = height / 2.0, width / 2.0
    ry, rx = height * 0.28, width * 0.28
    inside = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[inside] = 255
    return torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to ben3.pth")
    ap.add_argument("--image", default=None, help="optional real photo (visual output)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "auto"])
    ap.add_argument("--precision", default="fp32", choices=["fp16", "fp32"])
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    args = ap.parse_args()

    ckpt = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ckpt):
        log(f"FAIL: checkpoint not found: {ckpt}")
        return 1
    os.makedirs(args.out, exist_ok=True)

    # Point the folder_paths stub at a private models dir holding the weights.
    models_dir = os.path.join(HERE, ".models")
    os.makedirs(os.path.join(models_dir, "background_removal"), exist_ok=True)
    link = os.path.join(models_dir, "background_removal", "ben3.pth")
    if os.path.lexists(link):
        os.unlink(link)  # may be dangling or point at a different checkpoint
    try:
        os.symlink(ckpt, link)
    except OSError:
        import shutil
        shutil.copyfile(ckpt, link)  # e.g. Windows without symlink privilege
    os.environ["BEN3_TEST_MODELS_DIR"] = models_dir

    sys.path.insert(0, os.path.join(HERE, "stubs"))
    sys.path.insert(0, os.path.dirname(ROOT))
    pkg = importlib.import_module(os.path.basename(ROOT))

    import torch
    from PIL import Image

    failures = []

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        log(f"{status}: {name}" + (f" ({detail})" if detail else ""))
        if not cond:
            failures.append(name)

    # 1. registration contract -------------------------------------------------
    mappings = pkg.NODE_CLASS_MAPPINGS
    check("node classes registered",
          set(mappings) == {"BEN3ModelLoader", "BEN3RemoveBackground"},
          str(sorted(mappings)))
    for name, cls in mappings.items():
        it = cls.INPUT_TYPES()
        check(f"{name}.INPUT_TYPES", "required" in it and len(it["required"]) > 0)
        check(f"{name}.RETURN_TYPES", isinstance(cls.RETURN_TYPES, tuple) and len(cls.RETURN_TYPES) > 0)
        check(f"{name}.FUNCTION exists", callable(getattr(cls, cls.FUNCTION, None)))
    check("display names", set(pkg.NODE_DISPLAY_NAME_MAPPINGS) == set(mappings))

    loader = mappings["BEN3ModelLoader"]()
    remover = mappings["BEN3RemoveBackground"]()

    # 2. loader validation -----------------------------------------------------
    try:
        loader.load_model("fp32", 1000, "cpu", True, "ben3.pth")
        check("image_size=1000 rejected", False, "no error raised")
    except ValueError:
        check("image_size=1000 rejected", True)

    # 3. load + synthetic inference --------------------------------------------
    t0 = time.time()
    (wrapper,) = loader.load_model(args.precision, 1024, args.device, True, "ben3.pth")
    log(f"model loaded in {time.time() - t0:.1f}s (device={wrapper.model.device}, fp16={wrapper.model.use_fp16})")

    synth = make_synthetic()
    t0 = time.time()
    fg, mask = remover.remove_background(wrapper, synth, 1)
    log(f"synthetic inference in {time.time() - t0:.1f}s")
    check("foreground passthrough", fg is synth)
    check("mask shape", tuple(mask.shape) == (1, 384, 512), str(tuple(mask.shape)))
    check("mask dtype float32", mask.dtype == torch.float32)
    check("mask range [0,1]", bool(mask.min() >= 0 and mask.max() <= 1),
          f"[{mask.min():.3f}, {mask.max():.3f}]")
    interior = mask[0, 152:232, 216:296].mean().item()
    corner = max(mask[0, :20, :20].mean().item(), mask[0, -20:, -20:].mean().item())
    check("ellipse interior is foreground", interior > 0.5, f"mean={interior:.3f}")
    check("background corners near zero", corner < 0.5, f"mean={corner:.3f}")
    Image.fromarray((mask[0].numpy() * 255).astype(np.uint8)).save(os.path.join(args.out, "synthetic_mask.png"))

    # 4. batch + chunking equivalence ------------------------------------------
    if args.image:
        photo = Image.open(args.image).convert("RGB")
        arr = np.asarray(photo, dtype=np.uint8)
        flip = arr[:, ::-1, :].copy()
        batch = torch.from_numpy(np.stack([arr, flip])).float().div_(255.0)
        label = "photo"
    else:
        batch = torch.cat([synth, synth.flip(-1)], dim=0)
        label = "synthetic"
    t0 = time.time()
    fg2, mask2 = remover.remove_background(wrapper, batch, 2)
    log(f"{label} batch(2) inference in {time.time() - t0:.1f}s")
    check("batch mask shape", tuple(mask2.shape) == tuple(batch.shape[:3]), str(tuple(mask2.shape)))
    _, mask2_chunked = remover.remove_background(wrapper, batch, 1)
    diff = (mask2 - mask2_chunked).abs().max().item()
    check("batch_size 1 vs 2 equivalent", diff <= 1.0 / 255.0 + 1e-6, f"max diff={diff:.5f}")

    if args.image:
        photo = Image.open(args.image).convert("RGB")
        m = (mask2[0].numpy() * 255).astype(np.uint8)
        rgba = photo.copy()
        rgba.putalpha(Image.fromarray(m, mode="L"))
        rgba.save(os.path.join(args.out, "photo_foreground.png"))
        Image.fromarray(m).save(os.path.join(args.out, "photo_mask.png"))
        log(f"saved photo_foreground.png / photo_mask.png to {args.out}")

    # 5. offload path -----------------------------------------------------------
    (wrapper_off,) = loader.load_model(args.precision, 1024, args.device, False, "ben3.pth")
    remover.remove_background(wrapper_off, synth, 1)
    check("offload moves model to cpu", wrapper_off.model.device.type == "cpu")

    # With keep_model_loaded=False the model is offloaded again AFTER each run,
    # so the device restore must be observed DURING inference (spy on forward).
    seen = {}
    orig_forward = wrapper_off.model.forward

    def spy_forward(batch):
        seen["device"] = torch.device(wrapper_off.model.device)
        seen["fp16"] = bool(wrapper_off.model.use_fp16)
        return orig_forward(batch)

    wrapper_off.model.forward = spy_forward
    remover.remove_background(wrapper_off, synth, 1)
    check("second run executes on compute device",
          seen.get("device") == wrapper_off.target_device,
          f"{seen.get('device')} vs {wrapper_off.target_device}")
    expect_fp16 = args.precision == "fp16" and wrapper_off.target_device.type == "cuda"
    check("precision restored for second run", seen.get("fp16") == expect_fp16,
          f"fp16={seen.get('fp16')} expected={expect_fp16}")
    check("offloaded again after second run", wrapper_off.model.device.type == "cpu")

    log(f"torch {torch.__version__}, cuda_available={torch.cuda.is_available()}")
    if failures:
        log(f"SMOKE TEST FAILED: {failures}")
        return 1
    log("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
