# Qwen4-35B-A3B on one Tesla P100 (sm_60) at 1M context

Measured on one machine, 2026-12-19..21, with the **P100 sm_60 patchset on top of
Strata v0.2.25** (engine 0.1.73). This is a community report and local patchset; it is
not upstream Strata.

## Result (one P100-PCIE-16GB, no tensor cores, no dp4a)

| Test | Prompt tokens | Result |
| --- | ---: | ---: |
| Cold prefill, 30k class (synthetic / fresh prompt) | 29,988 | **1,669-1,682 tok/s** (17.79-17.96 s) |
| Cold prefill | 59,568 | 1,663.5 tok/s (35.81 s) |
| Cold prefill | 16,318 | 1,431.5 tok/s (11.40 s) |
| Cold prefill | 27,070 | 1,522.1 tok/s (17.78 s) |
| Cold prefill | 98,764 | 1,495.7 tok/s (66.03 s) |
| Cold prefill | 437,393 | 1,200.6 tok/s (349.78 s) |
| Cold prefill | 661,072 | 1,042.9 tok/s (633.90 s) |
| **1M-context request (served successfully)** | **1,019,270** (1,000,797 reused + 18,473 read) | read 18,473 in 18.64 s = **990.8 tok/s**, then 19,076 generated at 150.7 tok/s |
| Paseo agent, first message (30,215-token prompt) | 30,215 (19,227 reused + 10,988 read) | read 7.7 s = **1,426.9 tok/s** on new tokens (3,924 tok/s effective over whole prompt); 149 out @ 82.4 tok/s |
| Paseo agent, next turn (51,666 prompt) | 51,666 (31,460 reused + 20,206 read) | read 12.99 s = **1,555.4 tok/s**; 755 out @ 120.9 tok/s |

**Decode:** ~90-105 tok/s prose, ~120-138 tok/s code (`code400` measured 137.8 tok/s,
`prose320` 100.6 tok/s), with 220-300 tok/s spikes on high draft-acceptance text
(DFlash2, spec 8, draft-conf 0.45). Decode is stochastic because acceptance changes
with the text.

**Context:** `--max-context 1048576` is kept intact (never reduced). KV is int8 with
`--kv-resident 20480`; Qwen4 is hybrid (10 full-attention + 30 recurrent layers), so
1M KV is small. A 1,019,270-token request ran correctly as above; 661k cold prefill
runs at ~1.04k tok/s because QSA block scoring grows with context length.

## Hardware / software

- GPU: 1x Tesla P100-PCIE-16GB (GP100, sm_60): 56 SMs, 1328.5 MHz SM, 715 MHz HBM,
  16 GB HBM2, 250 W cap; no tensor cores and no DP4A. Measured `__hfma2` peak 16.0
  TFLOP/s, raw read 585 GB/s.
- CPU/RAM: Intel Xeon E5-2673 v4 (20C/40T), ~62 GiB RAM (holds the ~20 GiB experts
  and the 21.76 GB Engram table); AVX2 host kernels.
- Host: Ubuntu 26.04.1, kernel 7.0.0-48, NVIDIA driver 580.196.07, Docker 29.10.2.
- Engine CUDA image: `nvidia/cuda:12.4.1` (runtime/builder, Ubuntu 22.04, Python 3.10).
- Build: CMake 4.5.1, Ninja, CUDA arch 60, Release.

## Model / data files (not in this repo)

| File | Size | Notes |
| --- | ---: | --- |
| `models/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf` | 24.125 GB | Unsloth Qwen4-35B-A3B UD-Q4_K_XL, trunk40 conversion; also used as `--native-dense-gguf` |
| `models/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | 21.76 GB | Engram / PLE table, read from RAM (`--ple-io ram`) |
| `dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack` | 223 MB | RadixArk DFlash2 drafter pack |
| `packs/expert-profile-qwen4-40x256.trace.bin` | 81,944 B | Expert trace profile; copy is in `deploy/p100-qwen4-1m/` |
| `terminal/data/draft_vocab_en.bin` | 162,100 B | Tracked in this repo |
| `packs/ud-q4kxl` / tokenizer | - | Q4_LITE pack + tokenizer produced by `terminal/tools/qwen4_split_gguf.py`; see `docs/QWEN4_35B.md` |

Do not commit GPU weights, the Engram table or the DFlash2 pack (GitHub 100 MB limit).
Fetch them from their upstream projects and verify sizes. The original model is
Qwen4-35B-A3B (Apache-2.0). This config loads the Engram table from system RAM so the
16 GB card is left for experts + KV.

## Build

```bash
# from the repository root, on a host with Docker + NVIDIA runtime
bash do_build.sh
# binary: build-q4lite-sm60-clean/strata
```

CMake options used (Release, Q4_LITE geometry, sm_60 only):

```
-G Ninja
-DCMAKE_BUILD_TYPE=Release
-DSTRATA_ENABLE_CUDA=ON
-DSTRATA_NATIVE_EXPERTS=ON
-DSTRATA_EXPERIMENTAL_SM60=ON
-DCMAKE_CUDA_ARCHITECTURES=60
-DSTRATA_GEOMETRY=q4_lite
-DSTRATA_BUILD_TESTS=ON
-DSTRATA_AMD_COMMUNITY_TUNING=ON
-DSTRATA_OWN_CPU_QUANT=ON
-DSTRATA_Q6K_EXPERTS=ON
-DSTRATA_BUILD_INKLING=ON
-DSTRATA_BUILD_INKLING2=ON
```

The builder image is `deploy/p100-qwen4-1m/Dockerfile.builder` (`qwen4-p100:builder`)
and the runtime image is `deploy/p100-qwen4-1m/Dockerfile` (`qwen4-p100:12.4`). The
builder image needs a recent CMake (4.5.1 was used; Ubuntu 22.04's 3.22 is too old) -
install newer CMake in the builder or set `CMAKE_BIN` to e.g. the pip-installed
`cmake`. Deployed binary reference: md5 `1ea886c8c76f571556ca01101a624235` (128 MB).

## Run

Step-by-step commands for a fresh machine are in
[`deploy/p100-qwen4-1m/README.md`](deploy/p100-qwen4-1m/README.md). In short:

1. Clone the branch, then export absolute `STRATA_DIR` (the repo) and `DATA_DIR`
   (where model files live).
2. Build the two images from `deploy/p100-qwen4-1m/Dockerfile.builder` and
   `Dockerfile`; create `.venv` and download + convert + pack the model files inside
   the builder image; copy `deploy/p100-qwen4-1m/expert-profile-qwen4-40x256.trace.bin`
   into `$DATA_DIR/packs/`.
3. Run `bash do_build.sh` and build `strata-vision` (commands in the deploy README).
4. Generate a new API key and render the config; no paths are hard-coded:
   `python3 deploy/p100-qwen4-1m/render_config.py --strata-dir "$STRATA_DIR"
   --data-dir "$DATA_DIR" --api-key "$STRATA_API_KEY"
   --out "$DATA_DIR/qwen4-35b-q4kxl.docker.json"`.
5. Write `.env` (`P100_UUID`, `STRATA_DIR`, `DATA_DIR`, `PORT`, `STRATA_API_KEY`) from
   `.env.example` and run `docker compose --env-file .env up -d`.
6. Wait for health (`/v1/models`) - model load + expert cache fill takes a few minutes.

`qwen4-35b-q4kxl.docker.json.template` is the exact engine config with
`{{STRATA_DIR}}`, `{{DATA_DIR}}` and `{{API_KEY}}` placeholders. The live terra
tokenizer has a private identity chat template (`chat_template.jinja`) in its data
pack; it is **not** in this repo, so a fresh pack uses the stock Qwen4 template
(output persona may differ; speed is the same).

Key config flags: `--prefill auto:32768 --max-context 1048576 --kv int8 --kv-resident
20480 --ple-io ram --vram-reserve-mib 320 --pcie-frac 0 --spec 8 --draft-conf 0.45
--lookup-chain 2 --conversation-cache-mib 4096 --conversation-cache-slots 4
--conversation-cache-min-tokens 1024 --vision --prompt-cache-every 2048 --prompt-cache 8
--aux-cpus auto`.

The 67 environment switches are part of the result; the exact set is in
`deploy/p100-qwen4-1m/qwen4-35b-q4kxl.docker.json.template` (and in the rendered
config):

```json
{
  "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
  "STRATA_NO_ARENA_THP": "1",
  "STRATA_EXCHANGE_ROTATE": "1",
  "STRATA_DENSE_F32": "1",
  "STRATA_KQ_DENSE_SM60": "1",
  "STRATA_KQ_EXPERT_SM60": "1",
  "STRATA_KQ256": "1",
  "STRATA_DF2_HFMA2": "1",
  "STRATA_DF2_HEAD_Q4": "1",
  "STRATA_DF2_LOOKUP_SKIP": "8",
  "STRATA_GR_Q8_SM60": "13",
  "STRATA_HGEMM_SM60": "3",
  "STRATA_PATTN_SM60": "0",
  "STRATA_SELECT_SIMT": "3",
  "STRATA_SELECT_LONG": "1",
  "STRATA_SCORES_DX_HFMA2": "1",
  "STRATA_ARGMAX_ROWS_SM70": "1",
  "STRATA_VERIFY_DEVICE_HITS": "1",
  "STRATA_SH_STREAM": "1",
  "STRATA_SPEC_COST": "1",
  "STRATA_TSUM": "1",
  "STRATA_LFUSE": "1",
  "STRATA_DEQUANT_SIDE": "1",
  "STRATA_PLE_COMPACT": "1",
  "STRATA_PLE_COPY_STREAM": "1",
  "STRATA_SMALL_UNR": "3",
  "STRATA_GR_NORM_FAST": "1",
  "STRATA_QSA_ROWS": "1",
  "STRATA_ATTN_DAILY": "1",
  "STRATA_TOPK_SAMPLE": "1",
  "STRATA_HC_UPMIX": "1",
  "STRATA_CPU_IQ_ALL_EXACT1": "1",
  "STRATA_ROPE_TABLE_SKIP": "1",
  "STRATA_KV_STREAM_FAST": "1",
  "STRATA_RESIDENT_PLAN_FAST": "1",
  "STRATA_PF_FUSE_COMBINE_WRITE": "1",
  "STRATA_PF_FUSE_INJECT": "1",
  "STRATA_PF_SG_DOT": "1",
  "STRATA_GDN_CONVL2": "1",
  "STRATA_ATTN_SM60_HFMA2": "1",
  "STRATA_Q8_INPLACE": "1",
  "STRATA_Q8_INPLACE_MIN_OUT": "128",
  "STRATA_SELECT_LONG_AT": "0",
  "STRATA_L3_PF": "0",
  "STRATA_L3_PF_TOP": "8",
  "STRATA_L2_PF": "1",
  "STRATA_L2_PF_MIB": "3",
  "STRATA_PREFILL_CPU_SHARE_MAX": "6144",
  "STRATA_PREFILL_CPU_SHARE_NT": "256",
  "STRATA_GDN_REC_WARP": "3",
  "STRATA_PF_FEWROWS": "0",
  "STRATA_KQ_SM60_NCM": "4",
  "STRATA_TOPK_ACTIVE_ANY": "1",
  "STRATA_KV_PREFETCH": "1",
  "STRATA_CKPT_ASYNC": "1",
  "STRATA_CKPT_GATHER": "1",
  "STRATA_GPU_ZERO_HITS": "1",
  "STRATA_EXPERT_I8": "0",
  "STRATA_KQ_EXPERT_SM60_F16": "1",
  "STRATA_CPU_WARM": "4",
  "STRATA_P100_GROUP4": "1",
  "STRATA_PREFILL_ROUTED_STREAM": "1",
  "STRATA_PREFILL_STREAM_MIN": "6144",
  "STRATA_PREFILL_CPU_SHARE": "0",
  "STRATA_PF_HC_REGION": "1",
  "STRATA_EMB_REUSE_ACCOUNT": "1",
  "STRATA_REFILL_DEFER": "1"
}
```

## What is custom in this branch

- Base: `Niko1221/Strata` tag `v0.2.25`, commit `781d7d5`, branch `qwen4-p100`.
- Community P100 patchset: `zzzprojectpage/P100-Strata-Special-Kernels`
  (sm_60 HFMA2/XMAD kernels, int8 attention, Q8 in-place, Q4_LITE fixes, etc.).
- Local terra changes on top: HFMA2 expert/HC paths, `f16_half` / fused
  `f16_swiglu_half` prefill, `kq_expert_sm60`, `kq_dense_sm60`,
  `qsa_attn_sm60`, QSA select/top-k, Q8 HC GR mode 13, GDN rec warp 3, coalesced
  Q4_K dequant, CPU AVX2 Q5_K kernel (`q5k_dot`), async expert refill
  (`STRATA_REFILL_DEFER`), `STRATA_PF_HC_REGION`, `STRATA_EMB_REUSE_ACCOUNT`,
  `STRATA_GPU_ZERO_HITS`, rope table skip / KV stream fast, clean build-dir fix.
- Rejected/experimental code is still in the tree behind disabled switches (for
  example `STRATA_P100_HC_UPMIX=0`, `STRATA_P100_MOE_HFMA2` prototype, unused HC
  modes 14/15). Do not enable them; mode 15 produced non-finite logits.
- The HFMA2 FP16 expert/HC paths change logits slightly versus the old path; output
  was coherent in testing, but the result is not bit-exact to the non-FP16 path.

## Caveats

- One machine, one P100, one prompt distribution: prefill varies with prompt text,
  routing and KV/context length; decode varies strongly with draft acceptance.
- The 30k 1.67-1.68k figure is a best-case fresh synthetic 24-30k prompt. Agent
  messages with cold system-prompt changes and shorter first prompts can be
  ~1.4-1.5k (see first-message row), and long contexts 1M-class drop to ~1.0k
  because QSA block scoring scales with context.
- RAM matters: the ~20 GiB experts + 21.76 GB Engram table + KV/files must fit.
  Insufficient RAM or a different GPU/arch will change speeds (sm_60 switches are
  no-ops on other GPUs).
- Stock Strata v0.2.25 on the same P100 is slower; this speed depends on this
  patchset + the exact env/config + the trace profile.

## Credits / license

Strata is MIT (c) 2026 Niko1221 and the Strata contributors. Thanks to
`zzzprojectpage/P100-Strata-Special-Kernels` for the P100 sm_60 kernel patchset.
Reported benchmark data and local changes are provided as-is under the same license.
