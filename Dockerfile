# ============================================================
#  NanoVLM — Jetson AGX Orin  |  L4T R35.x  (JetPack 5.1.x)
#  Base: nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3
#
#  Stack pinned to this base image:
#    Ubuntu 20.04 (Focal)  ·  aarch64
#    CUDA  11.4   ·  cuDNN 8.6
#    PyTorch 2.0.0+nv23.05  ·  torchvision 0.15.1
#    Python 3.8
#
#  Switch the FROM tag to :r35.4.1-pth2.1-py3 if you are on
#  JetPack 5.1.2 / 5.1.3 (L4T 35.4.x / 35.5.x) — everything
#  else below stays identical.
# ============================================================
FROM nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3

# ---------- system packages ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        wget \
        curl \
        ca-certificates \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

# ---------- upgrade pip (keep Python 3.8) ----------
RUN python3 -m pip install --upgrade pip==23.3.2 setuptools==68.2.2 wheel==0.41.3

# ---------- Python dependencies ----------
# NOTE: torch / torchvision are already in the base image and must NOT be
# reinstalled from PyPI — PyPI wheels have no aarch64+CUDA support for
# these versions.  Every other package below is pure-Python or builds fine.
COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# ---------- clone nanoVLM (pin to v0.1 for the simpler 222M pipeline) ----------
# Remove the --branch flag to get the latest (450M) pipeline instead.
WORKDIR /workspace
RUN git clone --depth 1 --branch v0.1 https://github.com/huggingface/nanoVLM.git

WORKDIR /workspace/nanoVLM

# ---------- HuggingFace cache on an external volume ----------
ENV HF_HOME=/data/hf_cache
ENV TRANSFORMERS_CACHE=/data/hf_cache
ENV HF_DATASETS_CACHE=/data/hf_cache/datasets

# ---------- make logs unbuffered ----------
ENV PYTHONUNBUFFERED=1

# ---------- default entrypoint ----------
CMD ["python3", "generate.py"]
