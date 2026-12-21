#!/usr/bin/env bash
# Build Strata for Qwen4 on Tesla P100 (sm_60), Q4_LITE geometry.
# Needs Docker, NVIDIA container runtime, and a builder image with CMake >= 4.x
# (tested with CMake 4.5.1; Ubuntu 22.04 apt CMake 3.22 is too old).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILDER_IMAGE="${BUILDER_IMAGE:-qwen4-p100:builder}"
BUILD_DIR="${BUILD_DIR:-build-q4lite-sm60-clean}"
CMAKE_BIN="${CMAKE_BIN:-$REPO_ROOT/.venv/bin/cmake}"
NINJA_BIN="${NINJA_BIN:-$REPO_ROOT/.venv/bin/ninja}"
JOBS="${JOBS:-12}"
[ -x "$CMAKE_BIN" ] || CMAKE_BIN=cmake
[ -x "$NINJA_BIN" ] || NINJA_BIN=ninja

if [ ! -f "$REPO_ROOT/$BUILD_DIR/CMakeCache.txt" ]; then
  docker run --rm -v "$REPO_ROOT:$REPO_ROOT" -w "$REPO_ROOT" "$BUILDER_IMAGE" bash -lc "
    $CMAKE_BIN -S engine -B $BUILD_DIR -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
      -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_BUILD_TESTS=ON \
      -DSTRATA_AMD_COMMUNITY_TUNING=ON \
      -DSTRATA_OWN_CPU_QUANT=ON \
      -DSTRATA_Q6K_EXPERTS=ON \
      -DSTRATA_BUILD_INKLING=ON \
      -DSTRATA_BUILD_INKLING2=ON \\
      -DCMAKE_MAKE_PROGRAM="$NINJA_BIN"
  "
fi
docker run --rm -v "$REPO_ROOT:$REPO_ROOT" -w "$REPO_ROOT" "$BUILDER_IMAGE" bash -lc "$NINJA_BIN -C $BUILD_DIR strata -j $JOBS"
echo "Built: $REPO_ROOT/$BUILD_DIR/strata"
