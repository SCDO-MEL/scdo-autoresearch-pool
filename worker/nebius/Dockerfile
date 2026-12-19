# Public Nebius Serverless AI image for SCDO workers.
# Contains only this MIT repository and pinned public base layers.
# GPU MODE reference-kernels and the NVIDIA SOL-ExecBench dataset are NOT
# copied into this image. Operators fetch those problem files at runtime
# from the pinned upstream commits documented in campaigns/kernelbench/README.md.
#
#   docker build -f worker/nebius/Dockerfile -t scdo/nebius-worker:v1 .
#
# Live jobs still refuse to emit a metric unless the track runtime is mounted
# and SCDO_SIMULATE is unset. Dry-run never builds or pushes this image.

FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1

WORKDIR /opt/scdo
COPY worker/ /opt/scdo/
COPY campaigns/kernelbench/*.py /opt/scdo/campaigns/kernelbench/

WORKDIR /workspace
ENTRYPOINT []
CMD ["python", "/opt/scdo/nebius_entry.py"]
