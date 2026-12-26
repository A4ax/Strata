#!/bin/sh
set -eu

DATA_DIR="${QWEN4_DATA_DIR:-${DATA_DIR:-$HOME/strata-data/qwen4-35b-q4kxl}}"

preload_file() {
    [ -f "$1" ] || return 0
    python3 - "$1" <<'PY'
import os
import sys

path = sys.argv[1]
fd = os.open(path, os.O_RDONLY)
try:
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
    except OSError:
        pass
    while os.read(fd, 8 << 20):
        pass
finally:
    os.close(fd)
PY
}

# Sequential preload of the PLE/Engram table: the dominant cold-start I/O.
preload_file "$DATA_DIR/models/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
# Small model files the engine would otherwise read cold from the same disk.
preload_file "$DATA_DIR/models/mmproj-F16.gguf"
preload_file "$DATA_DIR/packs/ud-q4kxl/dense.bin"
preload_file "$DATA_DIR/mtp-1207/rt-iq4nl/dense.bin"
preload_file "$DATA_DIR/mtp-1207/rt-iq4nl/experts.bin"
