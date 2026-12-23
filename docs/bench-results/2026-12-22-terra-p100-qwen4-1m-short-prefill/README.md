# Terra P100 — Qwen4-35B-A3B, 2026-12-22 update (THP + CPU share + QSA half scorer)

Single Tesla P100-PCIE-16GB, sm_60, 16 GB, 1M context intact (`--max-context 1048576`).
Deployed binary reference md5: `ba822ac3d8a57bd0d9148cf508890a3d`.

Supersedes [`../2026-12-21-terra-p100-qwen4-1m/results.json`](../2026-12-21-terra-p100-qwen4-1m/results.json).

## Long-context prefill (Item 1, 2026-12-23)

- **643,451-token fresh prompt: 503.831 s = 1,277.1 tok/s**, needle recall exact
  (`COBALT-HARBOR-5529`). Previous 661k baseline: 633.90 s / 1,042.9 tok/s —
  **+22.5% long-prefill throughput**.
- **Wide prompt top-k kernel** (`block_topk_wide_kernel`, used >~135k tokens):
  REG62→32, STACK0, shared 33,040→16,784 B (16 shared histogram rows + parallel
  digit scan) → **2 CTAs/SM, 2,048 threads/SM (100% occupancy)**.
  - 160k context, 128 queries: **0.658 → 0.516 ms (22% faster)**, IDs identical 128/128
  - 661k context, 64 queries: **1.468 → 1.221 ms (17% faster)**, IDs identical 64/64
- Register top-k retained for 25k–60k contexts where it remains faster.
- 25k fresh prefill final check: **14,669 ms = 1,763 tok/s**.
- Quality: `2+2 → Four`, logic `Yes`, 25k needle exact `SILVER-HARBOR-1234`,
  643k needle exact `COBALT-HARBOR-5529`.
- Tested and reverted: QSA scorer QT=16 (slower at 25k/30k); QSA attention
  6-CTA/RedG3 reduction (slower at 25k: 1,359 vs 1,343 ms).

## Fresh-prompt prefill

| Prompt tokens | Time | Speed |
| ---: | ---: | ---: |
| 1,642 | 1.583 s | **1,037 tok/s** |
| 3,676 | 2.746 s | **1,339 tok/s** |
| 5,421 | 3.696 s | **1,467 tok/s** |
| 6,204 | 4.079 s | **1,521 tok/s** |
| 7,414 | 5.006 s | **1,481 tok/s** (another run 7,434 → 1,529) |
| 10,531 | 6.699 s | **1,572 tok/s** |
| 25,727 | 14.653 s | **1,756 tok/s** |
| 25,843 | 14.670 s | **1,762 tok/s** |

Long-context reference: 25k needle **1,769 tok/s**; 62,581-token needle **1,686 tok/s**;
1,019,270-token served request read at **991 tok/s** (2026-12-21).

## Decode

Benchmark harness: prose/code **109–122 tok/s**, high-reasoning **151–177 tok/s**;
live UI bursts **230–350 tok/s** on high draft-acceptance thinking/tool output.

## Changes in this update

- **THP for the 19.92 GiB pinned expert arena** (`STRATA_NO_ARENA_THP` unset): 20.9 GiB
  AnonHugePages; decode CPU-miss host time roughly halved in profile (e.g. CPU expert
  time 2.24 → 1.22 ms/window on the same test prompt) and decode wall improved.
- **CPU prefill share** enabled for staged chunks (auto; MAX=8192, NT=192,
  STREAM_MIN=8192); `half_moe_ok` gate fixed. Short/medium prefill +10–30%.
- **QSA HFMA2 scorer half2 preconversion** (pooled keys + queries converted once per
  call, bit-identical scores; select 1022 → 972 ms at 59k).
- **QSA top-k PER buckets** extended (`<16>/<24>/<32>`); F6 UB shift fixed.
- **DFlash2 width-aware block** (`B = ndraft + 1`, optional `STRATA_DF2_BLOCK_ROWS`)
  and gated adaptive window policy (`STRATA_DF2_ADAPT`, off by default).
- **DGROUP 8 → 4** for P100 small-expert grouped batch (slight medium-prefill gain,
  neutral at 25k).
- **PinnedUpload** pageable fallback now uses a blocking copy (correctness/robustness).
- **Fused resident hit-plan + doorbell publish** (plan+bell 1.33 → 1.23 ms/window profile).
- Prior kept: corrected HC f16img P1, PLE allowlist (N=8192/K=2048), DM16, SwiGLU/QSA
  fast division, defer_shared, p100g scratch safety, top-k PER ladder, NB64 scorer.

## Quality checks

Math `Four`, logic `Yes`, bat/ball `$0.05`, capital `Tokyo`, `is_prime` correct.
Needles: 25,833-token prompt → exact `AMBER-COMET-9917`; 25,825-token → exact
`IRON-MEADOW-6621`; 25,525-token → exact `BLUE-FALCON-7492`; 62,581 → exact
`SILVER-ORBIT-8831`.

## Rejected / reverted

Q6_PACKED (+398 MiB, no clear gain), GR_Q8_PERSIST (decode regression), GR_Q8_SM60=12
(no gain vs 13), B6_F16=head (no gain), custom sm60 fused HC upmix (slower than
cuBLAS+mix), NCM=1 (illegal access), NCM=2, ADAPT_OVERLAP, draft-conf 0.55+L3_PF=1,
and the aggressive adaptive DFlash2 policy (prose/code regression; now off by default).
