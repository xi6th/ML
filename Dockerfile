# syntax=docker/dockerfile:1.7

# Serves checkpoints/distill_lora_best (Qwen2.5-1.5B-Instruct + LoRA) via
# api.py. CPU-only build -- this project runs on a CPU-only machine (no
# nvidia-smi, no CUDA), so there's no reason to pull a CUDA base image.
FROM python:3.13-slim

WORKDIR /app

# --index-url pins the CPU-only torch wheel on x86_64; the default PyPI wheel
# there pulls in CUDA libraries that are dead weight (and much larger) on a
# CPU-only host. That index has no aarch64 builds, but PyPI's default torch
# wheel on aarch64 is CPU-only anyway (no CUDA variant exists for that arch),
# so aarch64 hosts (e.g. Oracle Cloud's Ampere A1 Always Free VMs) just use
# the plain PyPI wheel. Keep this large, stable layer separate from optional
# file-processing packages so adding a small API feature does not reinstall
# PyTorch. The cache mount also preserves downloaded wheels if this layer
# legitimately needs to be rebuilt later.
COPY requirements-api-core.txt .
RUN --mount=type=cache,id=machinelearning-pip,target=/root/.cache/pip \
    ARCH="$(uname -m)" \
    && if [ "$ARCH" = "x86_64" ]; then \
         pip install --index-url https://download.pytorch.org/whl/cpu torch; \
       else \
         pip install torch; \
       fi \
    && pip install -r requirements-api-core.txt

# These packages are comparatively small and change as upload formats are
# added. Updating this file invalidates only this inexpensive layer.
COPY requirements-api-features.txt .
RUN --mount=type=cache,id=machinelearning-pip,target=/root/.cache/pip \
    pip install -r requirements-api-features.txt

# The LoRA adapter is small (~82MB) so it's baked into the image for a
# self-contained "just works" container. The base model
# (Qwen/Qwen2.5-1.5B-Instruct, ~3GB) downloads from Hugging Face on first
# run and is cached under HF_HOME -- mount that as a volume (see
# docker-compose.yml) so it isn't re-downloaded on every container restart.
# wiki_index.db (6.6GB) is intentionally NOT baked in for the same reason --
# mount it read-only; api.py degrades gracefully to ungrounded answers if
# it's absent.
COPY checkpoints/distill_lora_best ./checkpoints/distill_lora_best

# Application code is deliberately last. Normal code edits now replace only
# this tiny final layer and leave dependencies and the adapter fully cached.
COPY agent ./agent
COPY tool_calling.py .
COPY chat_completions.py .
COPY api.py .

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
