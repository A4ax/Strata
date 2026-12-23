# Terra P100 — Qwen4 MTP vs DFlash2 drafter (2026-12-23 follow-up)

Binary: `4d94676db741c26d406193813cf8e791` (`strata.final`, unchanged target engine).
Model/config: UD-Q4_K_XL trunk40, `--kv int8`, 1M context, `--prefill auto:32768`,
same 67 env switches as `2026-12-23-p100-full`; only the drafter changed.

## What changed

- **Previous/default drafter:** DFlash2 (`qwen4-35b-a3b-dflash2.q4_0-selq4.pack`,
  `--draft dflash2 --draft-conf 0.45 --spec 8`).
- **New default:** Qwen4's native updated (2026-12-07) MTP layer, packed to IQ4_NL
  (`terminal/tools/qwen4_mtp_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp-1207/rt-iq4nl --experts iq4_nl`):
  `drafting: mtp`, `--mtp mtp-1207/rt-iq4nl --mtp-hnorm stream --mtp-q4 all
  --spec-min-p 0.70 --spec 8 --draft-conf 0.45` (no DFlash2 flags).
- Deploy template `deploy/p100-qwen4-1m/qwen4-35b-q4kxl.docker.json.template` now
  ships this MTP configuration. DFlash2 remains available by restoring the previous
  template/args and the optional pack.

## Short-context decode (prose/code/TCP/chat, temp 0, reasoning off)

Three repetitions per prompt, same prompts for both drafters (`decode_df2.json`,
`decode_mtp.json`). `tok/s` = target generated tokens / decode time in the serve log.

| Prompt | DFlash2 avg tok/s (runs) | MTP avg tok/s (runs) | MTP vs DFlash2 |
| --- | ---: | ---: | ---: |
| Prose: CPU instruction pipeline | 108.9 (104.4 / 109.2 / 113.0) | **125.5** (130.2 / 117.7 / 128.7) | **+15.2%** |
| Code: lock-free C++ ring buffer | 115.8 (120.3 / 114.5 / 112.6) | **131.1** (134.2 / 128.1 / 130.9) | **+13.2%** |
| Prose: TCP congestion control | 100.8 (102.2 / 96.6 / 103.5) | **113.8** (113.1 / 112.8 / 115.5) | **+12.9%** |
| Chat: reschedule meeting email | 112.4 (103.6 / 120.3 / 113.2) | **119.3** (114.1 / 121.0 / 122.9) | **+6.1%** |

## Longer-context check (fresh prompts, max_tokens 128, temp 0, reasoning off)

Same prompt construction/harness as `2026-12-23-p100-full` (`long_context_df2.json`,
`long_context_mtp.json`). All needles exact for both drafters.

| Actual prompt tokens | DFlash2 prefill | MTP prefill | DFlash2 decode | MTP decode | Decode gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 28,200 | 16,143 ms / 1,746.9 tok/s | 16,286 ms / 1,731.6 tok/s | 1,494 ms / 85.7 tok/s | **1,388 ms / 92.2 tok/s** | **+7.6%** |
| 65,327 | 37,667 ms / 1,734.4 tok/s | 37,931 ms / 1,722.2 tok/s | 1,638 ms / 78.2 tok/s | **1,508 ms / 84.9 tok/s** | **+8.6%** |

Trade-offs:
- MTP prefill is ~0.7–0.9% slower on these prompts (16286 vs 16143 ms; 37931 vs
  37667 ms).
- MTP runtime pack is 497 MiB (`mtp-1207/rt-iq4nl`, 65 MiB dense + 432 MiB experts)
  vs DFlash2's 213 MiB pack; startup expert cache slots are `5294` vs `5378`
  (~84 fewer), prompt-path borrow `4511` vs `4505` slots. This slightly changes
  which experts execute on CPU vs GPU, so greedy output can differ even though
  needles hit; no quality regression was observed.
- Acceptance on the 28k/65k prompts: MTP 80/122 and 78/123 proposals vs DFlash2
  69/102 and 68/109, respectively.

Raw files: `decode_df2.json`, `decode_mtp.json`, `long_context_df2.json`,
`long_context_mtp.json`, and the combined machine-readable summary `results.json`.

Note: the current production config keeps the learned workload expert profile loaded
and saved at `packs/expert-profile-qwen4-workload.trace.bin`; for cleaner
cross-run comparisons use the shipped static trace for `--expert-profile` and a
separate `--expert-profile-save` file.
