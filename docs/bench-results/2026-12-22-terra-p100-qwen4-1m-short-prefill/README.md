# Terra P100 — Qwen4-35B-A3B, 2026-12-22 update (CPU-share short/medium prefill)

Single Tesla P100-PCIE-16GB, sm_60, 16 GB, 1M context intact (`--max-context 1048576`).
Deployed binary reference md5: `eacfae02eadca1de64712ba959bbbe26`.

This supersedes the prefill/decode tables in
[`../2026-12-21-terra-p100-qwen4-1m/results.json`](../2026-12-21-terra-p100-qwen4-1m/results.json).
Config changes are in `deploy/p100-qwen4-1m/qwen4-35b-q4kxl.docker.json.template`.

## Fresh-prompt prefill

| Prompt tokens | Time | Speed |
| ---: | ---: | ---: |
| 833 | 1.109 s | **751 tok/s** |
| 1,660 | 1.616 s | **1,028 tok/s** |
| 1,955 | 1.717 s | **1,138 tok/s** |
| 4,220 | 3.096 s | **1,363 tok/s** |
| 6,639 | 4.379 s | **1,516 tok/s** |
| 8,832 | 5.770 s | **1,531 tok/s** |
| 12,848 | 7.893 s | **1,628 tok/s** |
| 25,743 | 14.805 s | **1,739 tok/s** |

Long-context reference: 25,499-token needle **1,759 tok/s**, 62,581-token needle
**1,686 tok/s**; the 1,019,270-token served request reads new tokens at **991 tok/s**
and generated at **151 tok/s** (2026-12-21, long path unchanged).

## Why short prompts are below 1,600 tok/s

At 400+ tokens nearly every one of the 256 experts per layer is routed to. Only about
half of the experts fit in the 16 GB card; roughly **9.6 GB of non-resident experts**
must cross PCIe on every prompt, a **~0.8 s floor** before dequant/GEMM. The CPU
prefill share takes part of that pass on the idle Xeon and lifted short/medium
prefill by 10–30% (e.g. 1.6k: ~797 -> ~1,030 tok/s; 3.7k: ~1,179 -> ~1,330 tok/s),
but cannot remove the transfer floor. Stable 1,600–1,750 tok/s starts around 12k
tokens.

## Decode

Benchmark harness: prose/code **106–121 tok/s**, high-reasoning **161–171 tok/s**.
Live UI bursts during high draft-acceptance thinking/tool output are **230–350 tok/s**
(spec 8, draft-conf 0.45). Decode varies with acceptance and GPU temperature.

## Quality checks after changes

Math `Four`, logic `Yes`, bat/ball `$0.05`, capital `Tokyo`, `is_prime` correct,
JSON correct inside a Markdown fence with extra commentary. Needles: 1,648-token
prompt contains `BLUE-FALCON-7492`; 3,919 exact `SILVER-ORBIT-8831`; 25,525 exact
`BLUE-FALCON-7492`; 62,581 exact `SILVER-ORBIT-8831`.

## Rejected experiments

- `STRATA_KQ_SM60_NCM=1`: illegal memory access in verify layer 1; `NCM=2`: no clear win.
- `STRATA_ADAPT_OVERLAP=1` (with lag 1/nowait 0, device plan/hits off): no clear decode gain.
- `--draft-conf 0.55` plus `STRATA_L3_PF=1`: decode regression.
- Fused MoE v2 remains gated off (slower than active cuBLAS path).
