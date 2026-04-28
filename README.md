# NanoVLM on Jetson AGX Orin — L4T R35.x Setup

A production-ready deployment of [huggingface/nanoVLM](https://github.com/huggingface/nanoVLM)
on the **Jetson AGX Orin** running **L4T R35.x (JetPack 5.1.x)**.

---

## Version Matrix

| Component | Version | Notes |
|-----------|---------|-------|
| **L4T / JetPack** | R35.x / 5.1.x | R35.1 = JP5.0.2, R35.2 = JP5.1, R35.4 = JP5.1.2, R35.5 = JP5.1.3 |
| **Ubuntu** | 20.04 (Focal) | aarch64 |
| **CUDA** | 11.4 | Baked into L4T R35; do NOT install CUDA from PyPI |
| **cuDNN** | 8.6 | |
| **Python** | 3.8 | System default on L4T R35 |
| **PyTorch** | 2.0.0+nv23.05 | From NVIDIA NGC wheel — NOT from pip |
| **torchvision** | 0.15.1 | Paired with PyTorch 2.0 |
| **transformers** | 4.40.2 | Last Py3.8-compatible release |
| **datasets** | 2.19.2 | Last 2.x before Py3.9 enforcement |
| **nanoVLM** | v0.1 (222M) | Simpler pipeline; use `main` for 450M |

### JetPack → NGC container tag mapping

| JetPack | L4T | NGC base image tag |
|---------|-----|--------------------|
| 5.0.2 | R35.1.0 | `r35.1.0-pth1.11-py3` |
| 5.1.0 | R35.2.1 | `r35.2.1-pth2.0-py3` ← **default in this repo** |
| 5.1.1 | R35.3.1 | `r35.3.1-pth2.1-py3` |
| 5.1.2 | R35.4.1 | `r35.4.1-pth2.1-py3` |
| 5.1.3 | R35.5.0 | `r35.4.1-pth2.1-py3` (same image) |

Change the `FROM` line in `Dockerfile` to match your exact flash.

---

## Repository Layout

```
nanovlm-jetson/
├── Dockerfile            # Container build (L4T R35 base)
├── docker-compose.yml    # Compose for running/training
├── requirements.txt      # Python deps (no torch — it's in the base image)
├── setup_venv.sh         # Bare-metal VEnv alternative to Docker
├── generate_jetson.py    # Inference with VRAM logging & dtype control
├── train_jetson.py       # Training with Jetson-safe memory defaults
└── README.md             # This file
```

---

## Option A — Docker / Compose (recommended)

### Prerequisites (host, one-time)

```bash
# Verify NVIDIA Container Runtime is active
docker run --rm --runtime nvidia nvcr.io/nvidia/l4t-base:r35.2.1 \
    nvidia-smi

# If that fails, install the runtime:
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

### Build & run inference

```bash
# 1. Build the image
docker compose build

# 2. Run inference
docker compose run --rm nanovlm \
    python3 generate_jetson.py \
    --checkpoint lusxvr/nanoVLM-222M \
    --image /path/to/image.jpg \
    --prompt "What is in this image?"

# 3. Interactive shell
docker compose run --rm nanovlm bash
```

### Run training

```bash
docker compose run --rm nanovlm \
    python3 train_jetson.py \
    --batch-size 2 \
    --grad-accum 8 \
    --dtype bfloat16 \
    --wandb
```

---

## Option B — Bare-metal VEnv

```bash
# 1. Run the setup script ONCE
chmod +x setup_venv.sh && ./setup_venv.sh

# 2. Activate
source ~/nanovlm_env/bin/activate

# 3. Copy helper scripts into the repo
cp generate_jetson.py ~/nanoVLM/
cp train_jetson.py    ~/nanoVLM/

# 4. Run
cd ~/nanoVLM
python3 generate_jetson.py --image sample.jpg --prompt "Describe this."
```

> **Why `--system-site-packages`?**  
> The NVIDIA-built PyTorch wheel (`torch-2.0.0+nv23.05`) is installed
> system-wide by JetPack. Using `--system-site-packages` exposes it inside
> the venv without copying or reinstalling it. Installing torch from PyPI
> into the venv would give you an x86 wheel that silently fails on aarch64.

---

## Memory Guide (AGX Orin)

| Config | VRAM (model) | Peak training VRAM | Fits in |
|--------|-------------|-------------------|---------|
| 222M fp16, bs=1 | ~0.5 GB | ~4 GB | 8 GB NX |
| 222M fp16, bs=2, accum=8 | ~0.5 GB | ~8 GB | 16 GB NX |
| 222M bf16, bs=4, accum=8 | ~0.5 GB | ~14 GB | 32 GB Orin |
| 450M bf16, bs=4, accum=8 | ~1.0 GB | ~22 GB | 32 GB Orin |

---

## Jetson-Specific Notes

### bfloat16 is safe on AGX Orin
The AGX Orin's Ampere iGPU (SM87) fully supports bfloat16. It avoids the
numerical instability of float16 (no overflow at large magnitudes) and is
the preferred dtype for training. Use `--dtype bfloat16`.

### TF32 for faster matmuls
Enabled by default in `generate_jetson.py` and `train_jetson.py`. TF32
uses the tensor cores for float32 matrix multiplications with ~10-bit
mantissa precision — typically a 1.5–2× speedup with negligible accuracy
loss. Disable with `--no-tf32`.

### HuggingFace cache
Model weights are cached at `/data/hf_cache` (inside the container) which
maps to the Docker volume `hf_cache`. Pre-download a model with:

```bash
docker compose run --rm nanovlm python3 - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("lusxvr/nanoVLM-222M")
EOF
```

### Dataset on NVMe
Uncomment the `/mnt/ssd/datasets` volume mount in `docker-compose.yml` to
stream datasets from an external NVMe drive — strongly recommended for
training to avoid saturating eMMC.

---

## Upgrading to nanoVLM 450M (main branch)

1. Change the `git clone` in `Dockerfile` (remove `--branch v0.1`).
2. The `generate_jetson.py` `model.generate()` call signature may differ
   — check `generate.py` in the updated repo and align arguments.
3. Use `--checkpoint "lusxvr/nanoVLM-450M"` or the new Hub ID.
4. Increase `--batch-size` to 1 and `--grad-accum` to 16 if VRAM is tight.
