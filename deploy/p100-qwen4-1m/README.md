# Qwen4-35B-A3B on one Tesla P100 — install from this repo

Full report, numbers, caveats and attribution: [`../../P100-QWEN4-1M.md`](../../P100-QWEN4-1M.md).
This folder has the files that make the run reproducible on your own machine.

Target: **one** Tesla P100-PCIE-16GB (16 GB, sm_60), ~62 GiB RAM, CUDA 12.4 Docker
images, ~85 GB free disk. The config keeps **1,048,576-token context** and the
benchmarked result is **1,669–1,682 tok/s prefill** on a cold ~30k prompt. Decode with
the native updated MTP drafter is **~104–134 tok/s** on short prose/code prompts and
**92 / 85 tok/s at 28k / 65k context** (vs DFlash2 86 / 78; live agent turns 138–145,
spikes 220–350).

Nothing here contains model weights, your API key, or private paths.

## 1. Clone and set directories

```bash
git clone -b qwen4-p100-terra https://github.com/A4ax/Strata.git
cd Strata
export STRATA_DIR="$PWD"
export DATA_DIR="$HOME/strata-data/qwen4-35b-q4kxl"
mkdir -p "$DATA_DIR/models/engram" "$DATA_DIR/packs" "$DATA_DIR/dflash2/hf" "$DATA_DIR/mtp-1207"
```

`STRATA_DIR` and `DATA_DIR` must be absolute paths, and Docker will mount them at the
same path inside the container (the compose file does `${STRATA_DIR}:${STRATA_DIR}`).

## 2. Build the builder + runtime images

```bash
docker build -f deploy/p100-qwen4-1m/Dockerfile.builder -t qwen4-p100:builder deploy/p100-qwen4-1m
docker build -f deploy/p100-qwen4-1m/Dockerfile -t qwen4-p100:12.4 deploy/p100-qwen4-1m
```

## 3. Create `.venv` and download + pack the model

The runtime and builder images are Ubuntu 22.04 / Python 3.10. Do the Python work inside
the builder image so `.venv` matches the runtime:

```bash
docker run --rm -v "$STRATA_DIR:$STRATA_DIR" -v "$DATA_DIR:$DATA_DIR" \
  -w "$STRATA_DIR" qwen4-p100:builder bash -lc '
  set -e
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r terminal/requirements.txt cmake ninja pyyaml huggingface_hub

  .venv/bin/python - <<"PY"
from huggingface_hub import hf_hub_download
import os
data = os.environ["DATA_DIR"]
for f in [
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
    "mmproj-F16.gguf",
    "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
]:
    hf_hub_download(repo_id="unsloth/Qwen4-35B-A3B-GGUF", filename=f, local_dir=data + "/models")
for f in ["config.json", "model.safetensors"]:
    hf_hub_download(repo_id="RadixArk/Qwen4-35B-A3B-Dflash2", filename=f, local_dir=data + "/dflash2/hf")
PY

  .venv/bin/python terminal/tools/qwen4_split_gguf.py \
    --gguf "$DATA_DIR/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
    --out  "$DATA_DIR/models/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf"

  .venv/bin/python terminal/tools/iq_pack.py \
    --gguf "$DATA_DIR/models/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf" \
    --out  "$DATA_DIR/packs/ud-q4kxl" --compat-bf16

  .venv/bin/python terminal/tools/qwen4_mtp_rt.py \
    --gguf "$DATA_DIR/models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
    --out  "$DATA_DIR/mtp-1207/rt-iq4nl" --experts iq4_nl

  .venv/bin/python terminal/tools/dflash2_pack.py \
    "$DATA_DIR/dflash2/hf/model.safetensors" "$DATA_DIR/dflash2/hf/config.json" \
    "$DATA_DIR/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" --q4_0 --q4_0-selector
'
cp deploy/p100-qwen4-1m/expert-profile-qwen4-40x256.trace.bin \
   "$DATA_DIR/packs/expert-profile-qwen4-40x256.trace.bin"
```

Downloads: ~24 GB trunk shard + 21.76 GB Engram + ~0.8 GB mmproj + ~2.0 GB MTP
sidecar. The original UD-Q4_K_XL second shard is not needed. The DFlash2 pack is
optional (kept for the previous baseline / fallback config); the default config uses
the native MTP drafter in `$DATA_DIR/mtp-1207/rt-iq4nl` (497 MiB, `dense.bin` +
`experts.bin`). Do not commit any of these files.

## 4. Build the engine (binaries)

```bash
bash do_build.sh
```

That builds `build-q4lite-sm60-clean/strata` with CMake + Ninja for CUDA arch 60 and
`q4_lite` geometry inside `qwen4-p100:builder`. Vision is a CPU binary:

```bash
docker run --rm -v "$STRATA_DIR:$STRATA_DIR" -w "$STRATA_DIR" qwen4-p100:builder \
  bash -lc '
  set -e
  .venv/bin/cmake -S terminal/tools/vision -B build-vision -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
  .venv/bin/ninja -C build-vision strata-vision
'
```

## 5. Generate key + config

```bash
export STRATA_API_KEY="sk-$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
printf '%s\n' "$STRATA_API_KEY" > "$DATA_DIR/api-key.txt"
chmod 600 "$DATA_DIR/api-key.txt"

python3 deploy/p100-qwen4-1m/render_config.py \
  --strata-dir "$STRATA_DIR" --data-dir "$DATA_DIR" --api-key "$STRATA_API_KEY" \
  --out "$DATA_DIR/qwen4-35b-q4kxl.docker.json"
```

`render_config.py` replaces `{{STRATA_DIR}}`, `{{DATA_DIR}}` and `{{API_KEY}}` in the
template; no path is hard-coded to anyone's machine. The 67 environment switches are
inside the template.

## 6. Start with Docker Compose

```bash
P100_UUID="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' 'tolower($1) ~ /p100/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2; exit}')"
test -n "$P100_UUID"

cat > deploy/p100-qwen4-1m/.env <<EOF
IMAGE=qwen4-p100:12.4
P100_UUID=$P100_UUID
STRATA_DIR=$STRATA_DIR
DATA_DIR=$DATA_DIR
PORT=8081
STRATA_API_KEY=$STRATA_API_KEY
EOF
chmod 600 deploy/p100-qwen4-1m/.env

cd deploy/p100-qwen4-1m
docker compose --env-file .env up -d
docker compose logs -f qwen4-p100      # wait for "ready" / /v1/models health
```

First start loads the model + fills the expert cache (a few minutes). Expect:
- health: `http://127.0.0.1:8081/v1/models` with `Authorization: Bearer $STRATA_API_KEY`
- context: `--max-context 1048576` (1M)
- model label: `Misia` (just a name in the config; any client works)
- **Note on the chat template:** the live terra tokenizer has a private identity
  template installed in its data pack (`packs/ud-q4kxl/tokenizer/chat_template.jinja`).
  It is **not** in this repo. A pack built in step 3 gets the stock Qwen4 chat template,
  so output style/persona may differ; speed is the same.

### Optional: faster cold start (host tuning only)

A cold start spends most of its time reading the PLE/Engram table and expert files
from disk. The optional tuning script preloads those files sequentially before Docker
starts, sets CPU governors to `performance`, and raises readahead on the root disk.
It does **not** modify the engine, model files, quantization, expert profile or config.

```bash
sudo DATA_DIR="$DATA_DIR" ./scripts/setup-startup-tuning.sh
sudo reboot
```

On the reference SATA-SSD P100 host this cut cold boot-to-ready by roughly 30 seconds
(PLE lock time dropped from ~165 s to ~0 s, with the preload itself taking ~140 s before
Docker starts). The remaining limit is disk throughput; an NVMe drive is the real
upgrade. A warm container restart reuses the PLE page cache automatically. To undo the
host tuning, run the rollback commands printed by the script.

The Compose healthcheck uses `start_period: 420s`, `interval: 10s`, `retries: 12` so a
normal 5-7 minute cold load is not marked unhealthy; it does not affect engine
readiness or model output.

## Files

| File | Purpose |
| --- | --- |
| `qwen4-35b-q4kxl.docker.json.template` | exact engine config with placeholders (67 env vars, 1M ctx, int8 KV, CPU prefill share auto with MAX=8192/NT=192/STREAM_MIN=8192, THP for the expert arena (STRATA_NO_ARENA_THP unset), **native MTP drafter default**: `drafting=mtp`, `--mtp mtp-1207/rt-iq4nl --mtp-hnorm stream --mtp-q4 all --spec-min-p 0.70`) |
| `render_config.py` | fills the placeholders for your paths/key (checks `--mtp` or optional `--draft-model`) |
| `docker-compose.yml` | P100-pinned Compose service |
| `Dockerfile` / `Dockerfile.builder` | CUDA 12.4 runtime / builder images |
| `.env.example` | variables the Compose file expects |
| `expert-profile-qwen4-40x256.trace.bin` | 40x256 expert trace profile (82 KB) |
| `../../do_build.sh` | sm_60 q4_lite engine build |
