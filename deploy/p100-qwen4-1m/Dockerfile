ARG BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    PYTHONUNBUFFERED=1

# Ubuntu 22.04 => python3.10, matching the venv built in the builder image.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv \
      ca-certificates curl \
      libgomp1 libgl1 libglib2.0-0 \
      libjpeg-turbo8 libpng16-16 libwebp7 zlib1g \
    && rm -rf /var/lib/apt/lists/*

# STRATA_DIR (engine + .venv + build-vision) and DATA_DIR (models/pack/config)
# are bind-mounted at their host absolute paths at run time.
WORKDIR /opt/strata
CMD ["/bin/bash"]
