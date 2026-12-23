# P100 Qwen4 final full context benchmark (2026-12-23)

Binary: `4d94676db741c26d406193813cf8e791` (`strata.final`: `cb14` base + HC/head grid fixes). Harness: `terminal/tools/p100_full_bench.py`.
Fresh corpus prompts (0 reused), 256 generated tokens, temperature 0, reasoning off. All identifiers exact.

Final run (`results.json`):

| Nominal | Actual tokens | Prefill | Decode | Draft accepted | Needle |
|---:|---:|---:|---:|---:|:---:|
| 1k | 1,211 | 1,530 ms / 791.4 tok/s | 2,235 ms / 114.6 tok/s | 155/223 | exact |
| 32k | 34,068 | 20,731 ms / 1,643.3 tok/s | 2,442 ms / 104.8 tok/s | 151/199 | exact |
| 64k | 64,819 | 37,447 ms / 1,730.9 tok/s | 2,842 ms / 90.1 tok/s | 139/216 | exact |
| 128k | 133,823 | 91,807 ms / 1,457.7 tok/s | 3,241 ms / 79.0 tok/s | 130/196 | exact |

Comparison vs `cb14` baseline (`baseline_cb14.json`: decode 110.5 / 93.0 / 81.9 / 85.0 tok/s):
1k +3.7%, 32k +12.7%, 64k +10.0%, 128k -7.1% (that run's 128k prefill was also ~6% low, so treat as run-to-run variance). Expert-cache hit rates in the final run: 96.2 / 94.6 / 91.8 / 94.6%.

Live Paseo agent turns at ~62k context (serve log, prompt cache reused):
- 61,504-token prompt = 61,065 reused + 439 read in 991 ms = **443.1 tok/s** prefill; 1,070 generated in 7,378 ms = **145.0 tok/s** decode; drafts 837/1,065 (78.6%); expert cache 91.6%.
- 62,907-token prompt = 62,573 reused + 334 read in 856 ms = **390.0 tok/s** prefill; 534 generated in 3,867 ms = **138.1 tok/s** decode; drafts 407/497 (81.9%); expert cache 90.0%.

History files: `baseline_1a998.json`, `baseline_cbbaae.json`, `baseline_cb14.json`, `candidate_fix12_staticprofile.json`.

> **Drafter follow-up (2026-12-23):** the deploy template now defaults to Qwen4's native updated MTP drafter instead of DFlash2. Same binary, same 1M/int8 config: short prose/code decode 104–134 tok/s, fresh 28k/65k decode 92.2/84.9 tok/s vs DFlash2 85.7/78.2 (+7.6%/+8.6%), all needles exact. See [`../2026-12-23-terra-p100-qwen4-mtp/`](../2026-12-23-terra-p100-qwen4-mtp/README.md).
