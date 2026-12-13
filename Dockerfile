# Qwen-Image-2512 RunPod Serverless worker.
# Small CUDA base: the PyTorch cu128 wheels bundle their own CUDA runtime/cuDNN,
# so a "runtime"/"devel" image would only duplicate several GB of libraries.
FROM nvidia/cuda:12.8.1-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Weights are downloaded here at worker start (container disk, not the image).
    HF_HOME=/models/hf \
    MODEL_CACHE_DIR=/models/hf \
    HF_HUB_DISABLE_TELEMETRY=1

# Python 3.11 from the deadsnakes PPA (Ubuntu 22.04 ships 3.10).
RUN apt-get update \
    && apt-get install -y --no-install-recommends software-properties-common ca-certificates \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3.11 python3.11-venv \
    && python3.11 -m venv /opt/venv \
    && apt-get purge -y software-properties-common \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:${PATH}"

# PyTorch with CUDA 12.8 (supports Ampere, Ada, Hopper and Blackwell GPUs).
RUN pip install --upgrade pip \
    && pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

WORKDIR /app
COPY config.py validation.py inference.py storage.py handler.py /app/

# No model weights and no secrets are baked into the image.
CMD ["python", "-u", "/app/handler.py"]
