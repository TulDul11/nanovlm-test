#!/usr/bin/env bash
# ============================================================
#  setup_venv.sh — bare-metal VEnv for NanoVLM on Jetson R35
#
#  Run ONCE on the Jetson host (not inside a container).
#  Assumes JetPack 5.1.x is flashed (L4T R35.x, CUDA 11.4,
#  Python 3.8 system-wide).
#
#  After setup, activate with:
#    source ~/nanovlm_env/bin/activate
# ============================================================
set -euo pipefail

VENV_DIR="${HOME}/nanovlm_env"
REPO_DIR="${HOME}/nanoVLM"

# ---- 1. Check we are on the right Python ----
PY_VER=$(python3 --version 2>&1)
echo ">>> System Python: ${PY_VER}"
if [[ "${PY_VER}" != *"3.8"* ]]; then
    echo "WARNING: Expected Python 3.8 on L4T R35.x — got ${PY_VER}"
    echo "         If you are on L4T R36+ / JetPack 6, use a different branch."
fi

# ---- 2. Install venv support ----
sudo apt-get install -y python3-venv python3-dev libopenblas-dev

# ---- 3. Create virtual environment ----
python3 -m venv --system-site-packages "${VENV_DIR}"
# --system-site-packages is CRITICAL: it exposes the NVIDIA-provided
# torch/torchvision wheels already installed system-wide via JetPack.

source "${VENV_DIR}/bin/activate"

# ---- 4. Upgrade pip tooling ----
pip install --upgrade pip==23.3.2 setuptools==68.2.2 wheel==0.41.3

# ---- 5. Verify torch sees CUDA before going further ----
python3 - <<'EOF'
import torch
print(f"PyTorch : {torch.__version__}")
print(f"CUDA ok : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device  : {torch.cuda.get_device_name(0)}")
EOF

# ---- 6. Install nanoVLM Python deps (no torch!) ----
pip install --no-cache-dir \
    "transformers==4.40.2" \
    "huggingface-hub==0.23.4" \
    "datasets==2.19.2" \
    "tokenizers==0.19.1" \
    "Pillow==10.3.0" \
    "numpy==1.24.4" \
    "wandb==0.16.6" \
    "tqdm==4.66.4" \
    "requests==2.31.0" \
    "filelock==3.14.0" \
    "packaging==24.0" \
    "regex==2024.4.28" \
    "safetensors==0.4.3"

# ---- 7. Clone nanoVLM (v0.1 = 222M, simpler pipeline) ----
if [ ! -d "${REPO_DIR}" ]; then
    git clone --depth 1 --branch v0.1 \
        https://github.com/huggingface/nanoVLM.git "${REPO_DIR}"
else
    echo ">>> ${REPO_DIR} already exists, skipping clone."
fi

# ---- 8. Done ----
echo ""
echo "=============================================="
echo " VEnv ready!  Activate with:"
echo "   source ${VENV_DIR}/bin/activate"
echo " Then run:"
echo "   cd ${REPO_DIR} && python3 generate.py"
echo "=============================================="
