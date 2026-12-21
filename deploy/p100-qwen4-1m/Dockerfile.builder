ARG BASE_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

# Build toolchain for the sm_60 engine + CPU vision. Same Ubuntu 22.04 => the
# venv created here (python3.10) also runs in the runtime image.
RUN apt-get update && apt-get install -y --no-install-recommends \
      git rsync python3 python3-venv python3-pip \
      build-essential cmake ninja-build \
      ca-certificates curl libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/strata
CMD ["/bin/bash"]
