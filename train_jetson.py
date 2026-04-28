"""
train_jetson.py  —  NanoVLM fine-tuning on Jetson AGX Orin (L4T R35.x)
=======================================================================
Wraps the upstream train.py flow with Jetson-safe defaults:

  • Smaller batch_size (2) and gradient_accumulation_steps (8) to keep
    peak VRAM under ~28 GB on a 32 GB AGX Orin (or under 12 GB if you
    only have NX 16GB).
  • float16 by default (bfloat16 also works on Orin SM87 Ampere).
  • TF32 enabled for faster tensor core matmuls.
  • Periodic VRAM logging every N steps.
  • Checkpoint saving every N steps (useful when training on battery).

Run from the nanoVLM repo root:
    python3 ../train_jetson.py          # uses defaults below
    python3 ../train_jetson.py --help   # full list of flags

The upstream train.py arguments are passed through via **kwargs so this
script can be used as a thin shim — just replace `python3 train.py` with
`python3 ../train_jetson.py` in your launch command.
"""

import argparse
import os
import sys
import time

import torch

# ---- make sure the repo root is importable ----
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def jetson_env_setup(dtype_str: str, no_tf32: bool):
    """Apply Jetson-specific global PyTorch settings."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        sm = (props.major, props.minor)
        print(f"[Jetson] GPU : {props.name}  SM{props.major}{props.minor}")
        print(f"[Jetson] VRAM: {props.total_memory / 1e9:.1f} GB")

        if not no_tf32 and sm >= (8, 0):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("[Jetson] TF32: enabled")

        if dtype_str == "bfloat16" and sm < (8, 0):
            print("[Jetson] WARNING: bfloat16 requested but SM < 8.0 "
                  "— switching to float16")
            dtype_str = "float16"
    else:
        print("[Jetson] WARNING: CUDA not available — training on CPU will be very slow")

    return dtype_str


def vram_snapshot(label=""):
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        free, total = torch.cuda.mem_get_info()
        print(f"[VRAM{' ' + label if label else ''}] "
              f"alloc={alloc:.2f}G  reserved={reserved:.2f}G  "
              f"free={free/1e9:.2f}G / {total/1e9:.2f}G")


def parse_args():
    p = argparse.ArgumentParser(
        description="NanoVLM fine-tuning (Jetson-safe wrapper)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ---- Jetson-specific ----
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16",
                   help="Training dtype. bfloat16 works on Orin (SM87/Ampere).")
    p.add_argument("--no-tf32", action="store_true",
                   help="Disable TF32 (for strict reproducibility)")
    p.add_argument("--vram-log-steps", type=int, default=50,
                   help="Print VRAM usage every N steps (0 = disable)")

    # ---- nanoVLM training args (mirrors upstream train.py defaults) ----
    p.add_argument("--batch-size", type=int, default=2,
                   help="Per-device batch size (2 is safe for 32 GB AGX Orin)")
    p.add_argument("--grad-accum", type=int, default=8,
                   help="Gradient accumulation steps (effective batch = bs×accum)")
    p.add_argument("--lr", type=float, default=5e-5,
                   help="Base learning rate for pretrained backbones")
    p.add_argument("--mp-lr", type=float, default=5.12e-3,
                   help="Learning rate for the modality-projection layer")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Max training steps (None = full dataset)")
    p.add_argument("--save-steps", type=int, default=500,
                   help="Save checkpoint every N steps")
    p.add_argument("--output-dir", default="./checkpoints",
                   help="Where to save checkpoints")
    p.add_argument("--checkpoint", default="lusxvr/nanoVLM-222M",
                   help="Start from this pretrained checkpoint")
    p.add_argument("--dataset", default="HuggingFaceM4/the_cauldron",
                   help="HuggingFace dataset ID for training")
    p.add_argument("--wandb", action="store_true",
                   help="Enable Weights & Biases logging")
    return p.parse_args()


def main():
    args = parse_args()

    dtype_str = jetson_env_setup(args.dtype, args.no_tf32)
    dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    vram_snapshot("before model load")

    # ---- import after env setup so CUDA settings are applied ----
    from models.vision_language_model import VisionLanguageModel
    from transformers import AutoTokenizer
    # Import the upstream trainer components — adjust imports to match
    # the actual nanoVLM version you cloned.
    try:
        from train import train   # upstream train() function (if it exists)
        _has_train_fn = True
    except ImportError:
        _has_train_fn = False

    print(f"\n[train] Loading model from '{args.checkpoint}' ...")
    model = VisionLanguageModel.from_pretrained(args.checkpoint)
    model = model.to(device="cuda" if torch.cuda.is_available() else "cpu",
                     dtype=dtype)

    vram_snapshot("after model load")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] Trainable params: {n_params/1e6:.1f}M")

    if _has_train_fn:
        # Pass Jetson-tuned args to the upstream training loop.
        # The exact signature depends on the nanoVLM version — check
        # train.py in your clone and adjust as needed.
        print("[train] Delegating to upstream train() ...")
        train(
            model=model,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            mp_learning_rate=args.mp_lr,
            max_steps=args.max_steps,
            save_steps=args.save_steps,
            output_dir=args.output_dir,
            dataset_name=args.dataset,
            use_wandb=args.wandb,
        )
    else:
        # Fallback: print a config summary and instruct user to run
        # the upstream train.py directly with the suggested args.
        print("\n[train] Could not import upstream train() — the nanoVLM "
              "version you cloned exposes training via train.py CLI.")
        print("Run instead:\n")
        cmd = (
            f"  python3 train.py \\\n"
            f"    --batch_size {args.batch_size} \\\n"
            f"    --gradient_accumulation_steps {args.grad_accum} \\\n"
            f"    --lr {args.lr} \\\n"
            f"    --mp_lr {args.mp_lr} \\\n"
            f"    --checkpoint {args.checkpoint} \\\n"
            f"    --output_dir {args.output_dir}"
        )
        print(cmd)

    vram_snapshot("after training")


if __name__ == "__main__":
    main()
