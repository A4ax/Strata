# Qwen4-35B-A3B on one Tesla P100 (sm_60) at 1M context

Measured on one machine, 2026-12-19..23, with the **P100 sm_60 patchset on top of
Strata v0.2.25** (engine 0.1.73). This is a community report and local patchset; it is
not upstream Strata.

## Result (one P100-PCIE-16GB, no tensor cores, no dp4a)

### Fresh-prompt prefill (2026-12-22, CPU prefill share enabled)

| Prompt tokens | Time | Speed |
| ---: | ---: | ---: |
| 1,642 | 1.583 s | **1,037 tok/s** |
| 1,684 | 1.612 s | **1,044 tok/s** |
| 3,676 | 2.746 s | **1,339 tok/s** |
| 5,421 | 3.696 s | **1,467 tok/s** |
| 6,204 | 4.079 s | **1,521 tok/s** |
| 6,639 | 4.379 s | **1,516 tok/s** (earlier run) |
| 7,414 | 5.006 s | **1,481 tok/s** (another run 7,434 → 1,529) |
| 10,531 | 6.699 s | **1,572 tok/s** |
| 25,727 | 14.653 s | **1,756 tok/s** |
| 25,843 | 14.670 s | **1,762 tok/s** |

Compared with the 2026-12-21 configuration: 1.6k **~797 → ~1,037–1,044 tok/s**,
3.7k **~1,179 → ~1,339 tok/s**, 6.6k **~1,395 → ~1,516–1,521 tok/s**, and 25k+
**~1,756–1,769 tok/s**. Transparent huge pages and the CPU prefill share both help
the short/medium range; THP especially helps decode CPU expert misses.

### Decode pass (2026-12-23, final binary md5 `4d94676db741c26d406193813cf8e791`)

Full fresh-context benchmark (same harness, 256 tokens, temp 0, reasoning off, all needles exact):

| Nominal | Actual tokens | Prefill | Decode | Draft accepted |
|---:|---:|---:|---:|---:|
| 1k | 1,211 | 1,530 ms / 791.4 tok/s | 2,235 ms / **114.6 tok/s** | 155/223 |
| 32k | 34,068 | 20,731 ms / 1,643.3 tok/s | 2,442 ms / **104.8 tok/s** | 151/199 |
| 64k | 64,819 | 37,447 ms / 1,730.9 tok/s | 2,842 ms / **90.1 tok/s** | 139/216 |
| 128k | 133,823 | 91,807 ms / 1,457.7 tok/s | 3,241 ms / **79.0 tok/s** | 130/196 |

Versus the cb14 baseline (`110.5 / 93.0 / 81.9 / 85.0 tok/s`): 1k +3.7%,
32k **+12.7%**, 64k **+10.0%**, 128k -7.1% (that run's 128k prefill was also ~6% low;
single-run variance is a few percent). Expert-cache hit rates: 96.2 / 94.6 / 91.8 / 94.6%.

Live Paseo agent turns at ~62k context (mostly prompt-cache reused):
- 61,504-token prompt (61,065 reused + 439 read in 991 ms = **443.1 tok/s**) → 1,070 generated in 7,378 ms = **145.0 tok/s**, drafts 837/1,065 (78.6%), cache hit 91.6%.
- 62,907-token prompt (62,573 reused + 334 read in 856 ms = **390.0 tok/s**) → 534 generated in 3,867 ms = **138.1 tok/s**, drafts 407/497 (81.9%), cache hit 90.0%.

What changed in the pass: disabled the conversation-cache SSD spill that caused
11 s cold stalls (`--conversation-spill-mib 0`), restored learned workload profile
load/save, removed the earlier `6b397a21` fix1/2 regression, and added bit-exact
HC/head fixes (HC down precomputes `gw_sh[T][HC]` in shared with launch bounds 3;
HC up uses COLS8, 256 blocks, for mode 13; `kq_dense_sm60` single-tile grid cap is
`sm_count()*3` = 168 for Q6_K head/dense). An online DFlash2 window chooser is in
the tree behind opt-in `STRATA_DF2_POLICY=1` (default off: it was unstable on
low-acceptance 29k prompts). `STRATA_CPU_WARM=0` was tested neutral and is
left off in the portable deploy template; `--aux-cpus auto` is used instead of
hard-coded CPU IDs.

### Decode follow-up: native MTP vs DFlash2 (2026-12-23, same 1M/`int8` config)

The deploy template now defaults to **Qwen4's native updated (2026-12-07) MTP
drafter** instead of DFlash2. Runtime pack: `terminal/tools/qwen4_mtp_rt.py` converts
the Unsloth `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar to
`mtp-1207/rt-iq4nl` (`dense.bin` + `experts.bin`, 497 MiB; IQ4_NL routed experts).
Config delta: `"drafting": "mtp"` and `--mtp mtp-1207/rt-iq4nl --mtp-hnorm stream
--mtp-q4 all --spec-min-p 0.70`; DFlash2 `--draft*` flags are removed (the DFlash2
pack and `dflash2` block remain optional for the previous baseline).

Same binary (`4d94676d…`), same prompts, temp 0, reasoning off. Short-context decode
(3 runs each, prose/code/TCP/chat):

| Prompt | DFlash2 avg tok/s | MTP avg tok/s | MTP gain |
| --- | ---: | ---: | ---: |
| CPU instruction pipeline (prose) | 108.9 (104.4/109.2/113.0) | **125.5** (130.2/117.7/128.7) | **+15.2%** |
| Lock-free C++ ring buffer | 115.8 (120.3/114.5/112.6) | **131.1** (134.2/128.1/130.9) | **+13.2%** |
| TCP congestion control (prose) | 100.8 (102.2/96.6/103.5) | **113.8** (113.1/112.8/115.5) | **+12.9%** |
| Meeting-reschedule email (chat) | 112.4 (103.6/120.3/113.2) | **119.3** (114.1/121.0/122.9) | **+6.1%** |

Fresh long-context check (max_tokens 128, needles exact both):

| Prompt tokens | DFlash2 prefill | MTP prefill | DFlash2 decode | MTP decode | Decode gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 28,200 | 16,143 ms / 1,746.9 tok/s | 16,286 ms / 1,731.6 tok/s | 1,494 ms / 85.7 tok/s | **1,388 ms / 92.2 tok/s** | **+7.6%** |
| 65,327 | 37,667 ms / 1,734.4 tok/s | 37,931 ms / 1,722.2 tok/s | 1,638 ms / 78.2 tok/s | **1,508 ms / 84.9 tok/s** | **+8.6%** |

Trade-offs: MTP prefill is ~0.7–0.9% slower on these prompts; MTP pack is 497 MiB
vs 213 MiB DFlash2 and leaves `5294` startup expert-cache slots vs `5378` (~84
fewer; prompt borrow `4511` vs `4505`), which slightly changes CPU-vs-GPU expert
execution and can change greedy text even though needles hit. Acceptance rose from
69/102→80/122 (28k) and 68/109→78/123 (65k). Raw files and the full table:
[`docs/bench-results/2026-12-23-terra-p100-qwen4-mtp/`](docs/bench-results/2026-12-23-terra-p100-qwen4-mtp/README.md).

### Long-context reference (2026-12-21; long path unchanged)

| Test | Prompt tokens | Result |
| --- | ---: | ---: |
| Cold prefill, 30k class | 29,988 | **1,669–1,682 tok/s** (17.79–17.96 s) |
| Cold prefill | 59,568 | 1,663.5 tok/s (35.81 s) |
| Cold prefill, needle hit | 62,581 | **1,685.5 tok/s** (37.13 s) |
| Cold prefill | 98,764 | 1,495.7 tok/s (66.03 s) |
| Cold prefill | 437,393 | 1,200.6 tok/s (349.78 s) |
| Cold prefill | 661,072 | 1,042.9 tok/s (633.90 s) |
| **Cold prefill, Item 1 wide top-k (2026-12-23)** | **643,451** | **1,277.1 tok/s (503.83 s)**; needle exact `COBALT-HARBOR-5529`; **+22.5%** vs previous long baseline |
| **1M-context request (served successfully)** | **1,019,270** (1,000,797 reused + 18,473 read) | read 18,473 in 18.64 s = **990.8 tok/s**, then 19,076 generated at 150.7 tok/s |
| Paseo agent, first message | 30,215 (19,227 reused + 10,988 read) | read 7.7 s = **1,426.9 tok/s** on new tokens; 149 out @ 82.4 tok/s |
| Paseo agent, next turn | 51,666 (31,460 reused + 20,206 read) | read 12.99 s = **1,555.4 tok/s**; 755 out @ 120.9 tok/s |

**Decode:** the 2026-12-23 DFlash2 harness showed **114.6 / 104.8 / 90.1 / 79.0 tok/s**
at 1k / 32k / 64k / 128k on fresh prose, and live 62k-context Paseo agent turns hit
**138–145 tok/s** with ~80% draft acceptance. The native MTP follow-up lifts short
prose/code decode to **~119–131 tok/s** and raises the fresh 28k/65k decode from
85.7/78.2 to **92.2/84.9 tok/s** (+7.6%/+8.6%) with all needles exact; high-reasoning
prompts reach ~151–177+ tok/s and live UI bursts reach **230–350 tok/s**. Decode is
stochastic because acceptance changes with the text and GPU temperature.

**Context:** `--max-context 1048576` is kept intact (never reduced). KV is int8 with
`--kv-resident 20480`; Qwen4 is hybrid (10 full-attention + 30 recurrent layers), so
1M KV is small. A 1,019,270-token request ran correctly as above; 661k cold prefill
runs at ~1.04k tok/s because QSA block scoring grows with context length.

## Why short prompts are below 1,600 tok/s

At 400+ tokens almost all of the 256 experts per layer are routed to. Only about half
the experts fit in the 16 GB card; roughly **9.6 GB of non-resident experts cross
PCIe on every prompt**, a **~0.8 s floor** before dequant/GEMM. The CPU prefill share
runs part of that pass on the idle 20-core Xeon and lifted short/medium prefill by
10–30%, but cannot remove the transfer floor. Stable **1,600–1,750 tok/s** begins
around 12k tokens; 6–9k is ~1,516–1,531 tok/s.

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
| `mtp-1207/rt-iq4nl` (`dense.bin` + `experts.bin`) | 497 MiB | **default MTP drafter**, converted from Unsloth `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` by `terminal/tools/qwen4_mtp_rt.py --experts iq4_nl` |
| `dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack` | 223 MB | optional previous DFlash2 drafter pack / baseline |
| `packs/expert-profile-qwen4-40x256.trace.bin` | 81,944 B | Expert trace profile; copy is in `deploy/p100-qwen4-1m/` |
| `terminal/data/draft_vocab_en.bin` | 162,100 B | Tracked in this repo |
| `packs/ud-q4kxl` / tokenizer | - | Q4_LITE pack + tokenizer produced by `terminal/tools/qwen4_split_gguf.py`; see `docs/QWEN4_35B.md` |

Do not commit GPU weights, the Engram table, the MTP runtime pack or the DFlash2 pack (GitHub 100 MB limit).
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
`cmake`. Deployed binary reference: md5 `4d94676db741c26d406193813cf8e791` (128 MB,
2026-12-23 final; earlier item-1 build was `ba822ac3d8a57bd0d9148cf508890a3d`).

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

Key config flags: `--prefill 33792 --max-context 1048576 --kv int8 --kv-resident
20480 --ple-io ram --vram-reserve-mib 960 --pcie-frac 0 --mtp mtp-1207/rt-iq4nl
--mtp-hnorm stream --mtp-q4 all --spec-min-p 0.70 --spec 8 --draft-conf 0.45
--lookup-chain 2 --conversation-cache-mib 4096 --conversation-cache-slots 4
--conversation-cache-min-tokens 1024 --vision --prompt-cache-every 2048 --prompt-cache 8
--aux-cpus auto` (default `drafting: mtp`; DFlash2 args/pack remain optional).

The 67 environment switches are part of the result; the exact set is in
`deploy/p100-qwen4-1m/qwen4-35b-q4kxl.docker.json.template` (and in the rendered
config). CPU prefill share is pinned at `STRATA_PREFILL_CPU_SHARE=0.700` with
`CPU_SHARE_MAX=8192`, `CPU_SHARE_NT=192`, and `STREAM_MIN=8192`; a fixed share
avoids the timing-dependent auto share:

```json
{
  "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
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
  "STRATA_SELECT_LONG_AT": "65536",
  "STRATA_SELECT_HFMA2_NB": "64",
  "STRATA_SCORES_DX_HFMA2": "0",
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
  "STRATA_L3_PF": "0",
  "STRATA_L3_PF_TOP": "8",
  "STRATA_L2_PF": "1",
  "STRATA_L2_PF_MIB": "3",
  "STRATA_PREFILL_CPU_SHARE_MAX": "8192",
  "STRATA_PREFILL_CPU_SHARE_NT": "192",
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
  "STRATA_P100_GROUP4": "1",
  "STRATA_P100_DM16": "1",
  "STRATA_PREFILL_ROUTED_STREAM": "1",
  "STRATA_PREFILL_STREAM_MIN": "8192",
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
- 2026-12-22 fixes in this branch:
  - CPU prefill share enabled for short/medium staged chunks; `half_moe_ok` now
    allows the share when CPU share is on (`prefill.cpp`).
  - QSA top-k PER-bucketed dispatch (`<4>/<8>/<12>/<20>/<28>/<33>`) and conditional
    NB=64 scorer `__launch_bounds__`; select 521→229 ms at 25k.
  - QSA attention `__launch_bounds__(128,5)`, half-warp shuffle masks fixed (UB),
    row-blocked gather, QSA merge fast division.
  - Corrected HC sm_60 `f16img` patch (cublas operand `xp`, fallback `xf16`),
    verified quality; `defer_shared` overlap; p100g scratch safety; DM16 FP16 expert
    output (`STRATA_P100_DM16=1`); PLE BF16 HFMA2 allowlist broadened; SwiGLU and
    kernels fast division.
  - Transparent huge pages for the pinned 19.92 GiB expert arena (`STRATA_NO_ARENA_THP`
    unset; 20.9 GiB AnonHugePages): decode CPU-expert host time roughly halved in
    profile (2.24 → 1.22 ms/window on the same test) and decode wall improved.
  - QSA HFMA2 prompt scorer now preconverts pooled keys and queries to half2 once per
    call (select 1022 → 972 ms at 59k); top-k PER ladder extended with
    `<16>/<24>/<32>` buckets; F6 shift UB fixed. The long-context decode HFMA2 `dx`
    scorer is lossy (FP16 operands/accumulation), so the shipped config keeps the
    bit-identical f32 scorer (`STRATA_SCORES_DX_HFMA2=0`); HFMA2 is opt-in GP100 only.
  - DFlash2 width-aware block capture (`B = ndraft + 1`, optional
    `STRATA_DF2_BLOCK_ROWS`; default 8) and gated adaptive confidence policy
    (`STRATA_DF2_ADAPT`, off by default after prose/code regression).
  - P100 batch small-expert grouping DGROUP 8 → 4 (slight medium-prefill gain,
    neutral at 25k); `PinnedUpload` pageable fallback now uses a blocking copy.
  - Fused resident hit-plan + doorbell publish kernel (plan+bell 1.33 → 1.23 ms/window); QSA h2 scorer only for reach > 8,192 blocks.
  - QSA prompt wide top-k kernel for >~135k tokens: REG62→32, STACK0, shared 33,040→16,784 B, parallel digit scan, **2 CTAs/SM / 2,048 threads/SM**; **17–22% faster exact top-k**; 643,451-token cold prefill **1,277 tok/s** (+22.5% vs old 1,043), needle exact; 25k final **1,763 tok/s**.
  - 2026-12-23 decode/cache pass: disabled conversation-cache SSD spill (`--conversation-spill-mib 0`, removes ~11 s cold stalls); learned workload profile loaded and saved at `packs/expert-profile-qwen4-workload.trace.bin`; HC Q8 down precomputes `gw_sh[T][HC]` in shared (bit-exact, launch bounds 3); HC Q8 up uses COLS8/256 blocks for mode 13; `kq_dense_sm60` single-tile grid cap is `sm_count()*3 = 168` for Q6_K head/dense; online DFlash2 window chooser behind opt-in `STRATA_DF2_POLICY=1` (off by default). Final benchmark decode **114.6 / 104.8 / 90.1 / 79.0 tok/s** at 1k/32k/64k/128k (vs cb14 110.5 / 93.0 / 81.9 / 85.0); live 62k agent turns **138–145 tok/s**; expert-cache hits 91.8–96.2%.
  - 2026-12-23 MTP follow-up: native updated (Dec-7) MTP drafter deployed in the template (`drafting: mtp`, `--mtp mtp-1207/rt-iq4nl --mtp-hnorm stream --mtp-q4 all --spec-min-p 0.70`); short-context prose/code/TCP/chat decode **+6–15%** vs DFlash2 (e.g. prose 108.9→125.5, code 115.8→131.1, TCP 100.8→113.8 tok/s), fresh 28k/65k decode 85.7/78.2→**92.2/84.9 tok/s** (+7.6%/+8.6%) with needles exact; prefill ~0.7–0.9% slower; 84 fewer expert slots (5294 vs 5378). Raw data in `docs/bench-results/2026-12-23-terra-p100-qwen4-mtp/`.
  - 2026-12-23 QSA pair-shared prompt experiment (not included): exact sm60 kernel merging two queries' sorted selections, 256 threads, 2 CTAs/SM, `attn_batch=112`; prefill regressed ~21–23% on 28k/65k prompts (1376/1338 vs 1747/1734 tok/s) due lower occupancy/block count; source/binary reverted. Higher-ROI route was the native MTP swap.
  - Rejected: QSA scorer QT=16 (slower), QSA attention 6-CTA/RedG3 reduction (slower), `STRATA_DF2_POLICY=1` default (unstable low-acceptance 29k), `STRATA_CPU_WARM=0` (neutral).
  - `STRATA_ADAPT_OVERLAP=1`, KQ NCM=1/2, GR_Q8_PERSIST=1, GR_Q8_SM60=12,
    Q6_PACKED=1, B6_F16=head, custom sm60 fused HC upmix, draft-conf 0.55 and L3
    prefetch=1 were tested and reverted/no clear win (or regression); NCM=1 caused an
    illegal memory access.
- Rejected/experimental code is still in the tree behind disabled switches (for
  example `STRATA_P100_HC_UPMIX=0`, `STRATA_P100_MOE_HFMA2` prototype, unused HC
  modes 14/15). Do not enable them; mode 15 produced non-finite logits. The fused
  MoE v2 kernel is slower than the active cuBLAS path and stays gated off.
- The HFMA2 FP16 expert/HC paths change logits slightly versus the old path; output
  was coherent in testing (needles at 1.6k/3.9k/25k/62k and math/logic/code checks
  passed), but the result is not bit-exact to the non-FP16 path.

## Caveats

- One machine, one P100, one prompt distribution: prefill varies with prompt text,
  routing and KV/context length; decode varies strongly with draft acceptance.
- Tiny prompts are PCIe/all-expert bound on 16 GB (see above): 1.6k ≈ 1,030–1,044 tok/s,
  3.7k ≈ 1,339 tok/s, 6.5k ≈ 1,467–1,521 tok/s, 9k ≈ 1,481–1,529 tok/s, 10.5k ≈
  1,572 tok/s, 25k+ ≈ 1,756–1,769 tok/s. Long contexts 1M-class drop to ~1.0k tok/s
  because QSA block scoring scales quadratically with context.
- RAM matters: the ~20 GiB experts + 21.76 GB Engram table + KV/files must fit.
  Insufficient RAM or a different GPU/arch will change speeds (sm_60 switches are
  no-ops on other GPUs).
- Stock Strata v0.2.25 on the same P100 is slower; this speed depends on this
  patchset + the exact env/config + the trace profile.
- **Deterministic decode mode:** `--adapt-swaps 0` (freeze expert residency; also
  remove `--expert-profile-save`) and a fixed `STRATA_PREFILL_CPU_SHARE=0.700`
  make greedy requests repeatable under the same cache/config. Leaving adaptive
  residency or the auto CPU share active makes outputs vary between runs because
  CPU/GPU expert arithmetic differs in the last bits and timing changes the work
  split. Fixed 0.700 restores short-prompt prefill to ~810–832 tok/s at 1k (vs
  ~825 with the auto share, ~615 with CPU share disabled) and ~1,950 tok/s long
  prefill. Exact-repeat prompts bypass cached prefixes and run fresh prefill;
  fresh requests also reset the MTP ring state so stale draft cells cannot alter
  verify batch widths. Changing expert-cache size or kernel paths still changes
  last-bit arithmetic and therefore some greedy tokens.
- **2026-12-27 fixes/config:** config drift aligned to the template (GDN_CONVL2=2,
  REFILL_DEFER=0, LFUSE_PARTIAL=1, P100_DQ_SIDE=0, routed stream depth32,
  TOPK_WIDE_MIN=12288, prefill33792, reserve960); long-select graphs are
  pre-captured during window warm-up (16 graph variants, no threshold capture
  stalls; request-start VRAM stays above 512 MiB). The MTP mode-2 ring now keeps a
  ring-sized pinned host K/V copy (~39 MB instead of ~1.1 GiB at 1M) with
  ring-sized snapshots; MTP draft steps reuse the previous indexer selection
  (`STRATA_MTP_INDEXER_REUSE=1`, saving ~7 indexer kernels per step after step 0).
  Fresh 2026-12-27 benchmark (256 tokens, temp 0, needles exact): prefill/decode
  1k **832.3 / 127.2**, 10.5k **1683.9 / 126.6**, 25k **1917.7 / 132.7**,
  32k **1961.9 / 128.0**, 64k **1953.0 / 120.1** tok/s.

## Credits / license

Strata is MIT (c) 2026 Niko1221 and the Strata contributors. Thanks to
`zzzprojectpage/P100-Strata-Special-Kernels` for the P100 sm_60 kernel patchset.
Reported benchmark data and local changes are provided as-is under the same license.
