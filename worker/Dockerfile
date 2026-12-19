# SCDO autoresearch sandbox image (template).
# Build from a pinned karpathy/autoresearch checkout as context so uv.lock is honoured:
#   git clone https://github.com/karpathy/autoresearch && cd autoresearch && git checkout <PINNED_SHA>
#   docker build -f /path/to/worker/Dockerfile -t scdo-autoresearch-worker:v1 .
#
# Upstream pyproject: requires-python >=3.10, torch==2.9.1 from the pytorch-cu128 index,
# plus kernels, rustbpe, tiktoken, pyarrow, ... The container runs with --network=none, so
# EVERYTHING fetched at runtime (uv env, FlashAttention-3 kernels from HF kernels hub) must be
# baked in or pre-populated in the cache at build time.

FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HOME=/opt/hf-cache \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends git patch ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.14.0

WORKDIR /opt/autoresearch-deps
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# Pre-fetch the FlashAttention-3 kernels that train.py loads through `kernels.get_kernel`.
# Non-Hopper GPUs (e.g. RTX 3060, sm_86) use "kernels-community/flash-attn3"; Hopper uses
# "varunneal/flash-attention-3". Baking both avoids network access at run time.
RUN python -c "from kernels import get_kernel; get_kernel('kernels-community/flash-attn3')"
RUN python -c "from kernels import get_kernel; get_kernel('varunneal/flash-attention-3')"

# The job's repo copy (with candidate diff applied) is bind-mounted read-only at /workspace;
# the dataset/tokenizer cache is bind-mounted read-only at /root/.cache/autoresearch.
WORKDIR /workspace
ENTRYPOINT []
CMD ["python", "/opt/scdo/run_fixed_step.py"]
