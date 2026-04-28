"""
generate_jetson.py  —  NanoVLM inference on Jetson AGX Orin (L4T R35.x)
========================================================================
Drop-in replacement for the upstream generate.py with Jetson-specific
additions:

  • Automatic dtype selection: float16 (default) or bfloat16 (requires
    Ampere+; AGX Orin Ampere arch SM87 supports it).
  • GPU memory guard: prints available VRAM before and after loading.
  • Optional TF32 toggle for faster matmuls on Orin's tensor cores.
  • Graceful CPU fallback when CUDA is unavailable.
  • CLI flags to choose model checkpoint and dtype.

Usage:
    python3 generate_jetson.py \
        --checkpoint "lusxvr/nanoVLM-222M" \
        --image path/to/image.jpg \
        --prompt "Describe what you see." \
        --dtype float16

Requires the nanoVLM repo to be on PYTHONPATH or run from its root dir.
"""

import argparse
import sys
import os
import time

import torch
from PIL import Image

# ---- allow running from outside the repo root ----
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.vision_language_model import VisionLanguageModel  # noqa: E402
from transformers import AutoTokenizer                        # noqa: E402


# =========================================================
# helpers
# =========================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(dev)
        print(f"[GPU] {props.name}  |  "
              f"SM{props.major}{props.minor}  |  "
              f"total VRAM: {props.total_memory / 1e9:.1f} GB")
    else:
        print("[GPU] CUDA not available — falling back to CPU")
        dev = torch.device("cpu")
    return dev


def pick_dtype(requested: str, device: torch.device) -> torch.dtype:
    """
    AGX Orin (SM87) supports bfloat16; float16 is always safe.
    Fall back to float32 on CPU.
    """
    if device.type == "cpu":
        print("[dtype] CPU mode → float32")
        return torch.float32

    sm = torch.cuda.get_device_capability(device)
    if requested == "bfloat16":
        if sm[0] >= 8:  # Ampere or later
            print("[dtype] bfloat16 ✓ (Ampere SM supported)")
            return torch.bfloat16
        else:
            print("[dtype] bfloat16 requested but SM < 8 — using float16")
            return torch.float16
    else:
        print("[dtype] float16")
        return torch.float16


def vram_free(device: torch.device) -> float:
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        return free / 1e9
    return float("nan")


def enable_tf32():
    """
    TF32 gives ~2× matmul throughput on Ampere with minimal accuracy loss.
    Enabled by default in PyTorch ≥ 1.12 for cuBLAS; we make it explicit.
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("[TF32] enabled")


# =========================================================
# main
# =========================================================

def parse_args():
    p = argparse.ArgumentParser(description="NanoVLM inference on Jetson")
    p.add_argument("--checkpoint", default="lusxvr/nanoVLM-222M",
                   help="HuggingFace Hub model ID or local path")
    p.add_argument("--image", default=None,
                   help="Path to input image (uses a blank image if omitted)")
    p.add_argument("--prompt", default="Describe the image.",
                   help="Text prompt")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--no-tf32", action="store_true",
                   help="Disable TF32 (useful for strict numerical reproducibility)")
    return p.parse_args()


def main():
    args = parse_args()

    device = get_device()
    dtype  = pick_dtype(args.dtype, device)

    if device.type == "cuda" and not args.no_tf32:
        enable_tf32()

    # ---- memory snapshot before load ----
    free_before = vram_free(device)
    if device.type == "cuda":
        print(f"[VRAM] free before load: {free_before:.2f} GB")

    # ---- load model ----
    print(f"\n[model] loading '{args.checkpoint}' ...")
    t0 = time.time()
    model = VisionLanguageModel.from_pretrained(args.checkpoint)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    print(f"[model] loaded in {time.time() - t0:.1f}s")

    free_after = vram_free(device)
    if device.type == "cuda":
        used = free_before - free_after
        print(f"[VRAM] free after load:  {free_after:.2f} GB  "
              f"(model used ≈ {used:.2f} GB)")

    # ---- tokenizer ----
    # nanoVLM-222M uses SmolLM2-135M's tokenizer
    tok_id = model.config.lm_config.model_type_or_path \
             if hasattr(model.config, "lm_config") else "HuggingFaceTB/SmolLM2-135M"
    tokenizer = AutoTokenizer.from_pretrained(tok_id)

    # ---- image ----
    if args.image:
        image = Image.open(args.image).convert("RGB")
        print(f"[image] loaded: {args.image} ({image.size[0]}×{image.size[1]})")
    else:
        print("[image] no --image provided, using 224×224 blank image")
        image = Image.new("RGB", (224, 224), color=(128, 128, 128))

    # ---- generate ----
    print(f"\n[prompt] {args.prompt}\n")
    t1 = time.time()

    with torch.inference_mode():
        # The nanoVLM generate() API (v0.1):
        #   model.generate(images, prompts, tokenizer, max_new_tokens)
        output_ids = model.generate(
            images=[image],
            prompts=[args.prompt],
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
        )

    elapsed = time.time() - t1
    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print("=" * 60)
    print(response)
    print("=" * 60)
    print(f"\n[perf] generated in {elapsed:.2f}s  |  "
          f"~{args.max_new_tokens / elapsed:.1f} tok/s (upper bound)")


if __name__ == "__main__":
    main()
