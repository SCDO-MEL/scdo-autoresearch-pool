# Nosana worker image for autoresearch and openevolve tracks.
# SCDO_LIVE=1 is baked in so a posted job can run the track adapter.
# Job definitions never set SCDO_LIVE or SCDO_SIMULATE.
# WORKER_ALLOW_HOST_EVALUATOR and WORKER_ALLOW_UNSANDBOXED are baked in
# because this image is the sandbox. Host workers still require the same
# flags as an explicit operator opt-in.
#
#   docker build -f worker/nosana/Dockerfile -t scdo/autoresearch-worker:v1 .
#   docker build -f worker/nosana/Dockerfile -t scdo/openevolve-worker:v1 .
#
# Pin NOSANA_IMAGE to a digest in production, for example:
#   export NOSANA_IMAGE=docker.io/scdo/autoresearch-worker@sha256:<digest>
#
# Classic autoresearch still needs a pinned karpathy/autoresearch checkout at
# AUTORESEARCH_REPO (default /opt/autoresearch). Copy that checkout into the
# build context as ./autoresearch when baking a live GPU image.
#
# Evaluator layout: worker/ is copied to /opt/scdo, so tracks.isolation
# resolves repo-relative preset paths from /opt. Copy every bundled evaluator
# to /opt/tests/fixtures and /opt/campaigns (and the /opt/scdo mirrors).

FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    SCDO_LIVE=1 \
    AUTORESEARCH_REPO=/opt/autoresearch \
    PYTHONPATH=/opt/scdo \
    WORKER_ALLOW_HOST_EVALUATOR=1 \
    WORKER_ALLOW_UNSANDBOXED=1

RUN apt-get update && apt-get install -y --no-install-recommends git patch ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/scdo
COPY worker/ /opt/scdo/
COPY tests/fixtures/openevolve_eval.py /opt/tests/fixtures/openevolve_eval.py
COPY tests/fixtures/kernelbench_eval.py /opt/tests/fixtures/kernelbench_eval.py
COPY campaigns/gpu_bench/evaluator.py /opt/campaigns/gpu_bench/evaluator.py
COPY tests/fixtures/openevolve_eval.py /opt/scdo/tests/fixtures/openevolve_eval.py
COPY tests/fixtures/kernelbench_eval.py /opt/scdo/tests/fixtures/kernelbench_eval.py
COPY campaigns/gpu_bench/evaluator.py /opt/scdo/campaigns/gpu_bench/evaluator.py
COPY tests/fixtures/openevolve_eval.py /opt/scdo/evaluators/openevolve_eval.py
COPY tests/fixtures/kernelbench_eval.py /opt/scdo/evaluators/kernelbench_eval.py
COPY campaigns/gpu_bench/evaluator.py /opt/scdo/evaluators/gpu_bench_eval.py

WORKDIR /workspace
ENTRYPOINT []
CMD ["python", "/opt/scdo/nosana_entry.py"]
