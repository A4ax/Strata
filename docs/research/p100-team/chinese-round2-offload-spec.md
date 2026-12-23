# CN-2 — Chinese-language + primary-source research: 16 GB GPU + host-RAM MoE offload, PCIe, CPU quantized kernels, speculative decoding

**Date:** 2026-12-23  
**Scope:** Practical engineering tricks for running large MoE models with a 16 GB GPU and large host RAM: expert offloading (`--n-cpu-moe`, `-ot`/`--override-tensor`, `--cpu-moe`), CPU+GPU hybrid MoE, pinned memory and prefetch, expert-cache replacement (LRU/SLRU/ClassLRU/LFU), frequency-aware placement, PCIe bandwidth optimization, AVX2/AVX-512 quantized GEMV/GEMM expert kernels, DFlash2/MTP/EAGLE speculative-decoding tuning, adaptive draft length/confidence, async CPU+GPU overlap, and low-latency MoE decode.  
**Status:** Research only. No repo, Terra, model, config, or service was modified. Only this document was written. All performance numbers are external reports unless marked otherwise.

## Evidence labels

- **V — Verified primary.** Checked in this session against llama.cpp docs, PR discussion text, or upstream code that reproduces the claim.
- **M — Measured external report.** Commands + numbers on named hardware, not reproduced by us.
- **C — Chinese community/secondary report.** Zhihu/Juejin/Bilibili/CSDN/blog/InfoQ post with commands or numbers, not independently reproduced.
- **U — Unverified or low-trust.** Snippet-only, AI-summarized, captcha-blocked, or no method; lead only.
- **N — Negative / contradicting result.**

## Coverage and method

Discovery used live web search, platform search APIs (CSDN, Juejin), and direct fetch/index. Important claims were then cross-checked against `docs/moe-cache.md`, `docs/speculative.md`, and the PRs/discussions that introduced each feature.

| Platform | What was obtained | Reliability / gap |
|---|---|---|
| 知乎 Zhihu | Search-result extracts, titles, snippets; one fetched blog reproducing PR numbers | Direct Zhihu fetch returned 403. Zhihu-only numbers treated as **C** unless independently matched. |
| 掘金 Juejin | 4 articles indexed and searched; search API | Best first-hand Chinese measurement posts (exact commands/tables). |
| CSDN | Search API titles/snippets | Direct article fetch returned HTTP 521; many 2026 CSDN hits look AI-generated. Treated **C/U**, leads only. |
| 博客园 cnblogs | Title only | Search requires human verification (`请完成人机验证`); no full-text hits. Coverage gap. |
| Bilibili | Video pages in search results | Descriptions/snippets only, video not watched. **C/U**. |
| InfoQ / InfoQ 写作社区 | Article pages/snippets | FreeToken, Huawei/Kuaishou/BAIDU MoE pieces. |
| 机器之心 | No usable indexed article found | Coverage gap. |
| 阿里云 / 腾讯云 / 华为云 | AWS China blog fetched; Huawei/Kuaishou/Baidu pieces on InfoQ/Juejin; no direct Aliyun/Tencent developer article fetched | Partial coverage. |
| 微信公众号 | One SMoE link via NJU official page; WeChat itself returned captcha | Cited via NJU lab page with original link noted. |
| Gitee / GitCode | Public Gitee search API returned empty for all queries | Coverage gap; GitHub PRs used as primary. |

Reliability note: 2026 Chinese search results contain many AI-generated recap posts. Below, every actionable target has upstream verification, a first-hand command/table, or an explicit **U** flag.

---

## 0. Executive summary

1. **Per-expert VRAM caching with frequency-aware replacement is the strongest offload lever.** llama.cpp PR #29887 (GPU expert cache) reported 1.62× (RTX 4090) and 2.20× (RTX 5090) decode over layer-based placement while using less VRAM. PR #30637 replaced LRU with 50/50 SLRU; PR #31233 replaced SLRU with **ClassLRU** (classes ranked by decaying usage history), reporting **+6–7% decode vs SLRU and 8% fewer uploads** on a warm cache. (V)
2. **Cache sizing can lose if done blindly.** Start near ~10% of total expert bytes; on slow PCIe 4, below ~75% hit rate may not help, and one box measured 256/512/1024 MiB caches at 20.2/26.2/39.7 tok/s vs 59.4 tok/s with `--cpu-moe` (no cache). An author model put break-even vs CPU-only at ~85% hit on PCIe 4 x8. (V/M)
3. **Pinning matters because it changes both bandwidth and which code path runs.** Pinned host experts (`-lm none`, `-lm mlock`, `-lm dio`) enable CUDA in-graph lookup for batches up to 8 tokens; mmap'd experts cannot use it, and disk-backed mmap faults serialize. A generic Chinese CUDA write-up measured pinned H2D 4,183 → 12,981 MB/s (~3×). (V/C)
4. **Overlap CPU expert compute with PCIe using a measured bandwidth split.** FreeToken-style logic: use hybrid only if `cpu_bw > 2 × pcie_bw`; fetch `pcie_bw / cpu_bw` of misses over PCIe so CPU and DMA finish together. llama.cpp exposes `--moe-cache-cpu-share F`, needs ≥2 free CPUs, and computes CPU misses in parallel with GPU hits via a dual-build graph. (V/C)
5. **Prefill copy throughput is separate from decode.** Eight threads filling a 16 MiB pinned buffer in two halves while DMA drains the other gave **2.3–3.2× prefill from NVMe**, **1.9× decode when refilling a cache**, and only +9–10% for a RAM-resident mmap model. (V)
6. **CPU expert kernels want row-interleaved repack + VNNI, but gains are mostly prefill.** Upstream PRs: +36–49% `pp512` (Q4_K), +90% `pp` (Q2_0 4-column), 2.9× `pp` / 2.3× `tg` with runtime Q4_0 repack on Graviton. Decode (`tg`) barely moved. A kernel-only 1.35–1.47× AVX-512 VNNI Q4_K win measured **0.951× end-to-end** at a tuned 8-thread baseline. (V)
7. **Speculative decoding is conditional.** On a fully-VRAM 27B Q6, MTP depth 3 gave 22.97 → 42.45 tok/s decode (1.85×) but cut prefill to 0.51× and added 2.49 GiB VRAM. On an 8 GB offloaded MoE, **depth 1 (62.3 tok/s) beat depth 2 (60.6) and depth 3 (54.0)**; `p-min` lost in every setting. DFlash2 width 4 beat width 7 by 29% at 32k. (V/M)
8. **Adaptive truncation can go either way.** `--spec-draft-p-min` cut 84→80/74/67 tok/s on a 16 GB 27B setup, but `n-max 16 + p-min 0.8` improved global TPS +20% on Gemma-4-31B (184 sessions) with a confidence head. A/B per workload. (V/M)
9. **Long-context decode dies when KV/recurrent state leaves the GPU.** A Chinese first-hand 22 GB RTX 2080 Ti / Qwen4-35B-A3B / 200K log went **8.0 → 72.6 tok/s** just moving a q4 KV cache from host to VRAM; final config ~80 short / ~89 streaming. A 16 GB blog saw host GDN/KV state drop 84→26 tok/s even at 2K. (C)
10. **No universal `-ncmoe`.** On a 6 GB laptop, `-ncmoe 40` was fastest for 35B-A3B (5.16→21.49 tok/s), but LFM2.5-24B-A2B peaked at 30. Sweep at real context; use per-tensor `-ot` for hot layers/matrices. (M)

---

## 1. Top 10 actionable findings

| # | Finding | Mechanism | Reported gain | Action for our engine |
|---:|---|---|---|---|
| 1 | **ClassLRU / SLRU expert cache, not pure LRU** | Per-layer VRAM cache of host experts; ClassLRU ranks frequency classes using decaying history | Cache vs layer split: **1.62× / 2.20×** decode (4090/5090), 77/89% hit; ClassLRU vs SLRU **+6–7%**, −8% uploads | Frequency-decayed admission/eviction, per-layer banks, trace/hit-rate logging |
| 2 | **Size cache by hit-rate break-even, not max fit** | Each miss costs PCIe + stall; tiny cache thrashes | Start ~10% expert bytes; ≥75% hit before help on PCIe4; ~85% break-even vs CPU-only; 256–1024 MiB lost to CPU-only (20.2–39.7 vs 59.4 tok/s) | Slot-budget calculator + hit-rate guard; default cache off if predicted hit <75% |
| 3 | **Pin host experts and avoid mmap fault path** | Pinned experts support in-graph CUDA lookup (≤8 tokens); mmap experts cannot | Pinned H2D ~13 vs ~4.2 GB/s in one CUDA post; removes per-layer host round trips | Pinned expert arena / registered memory; verify `CPU` vs `CUDA_Host` buffer type |
| 4 | **Coarse `-ncmoe`, refine `-ot`, sweep at target context** | Attention/dense/shared/KV on GPU; routed experts on host; `-ot` targets exact layers/tensors | 6 GB 3060: 5.16→21.49 tok/s at `-ncmoe 40`; 8 GB 2070: 21.97/20.13/16.76/13.78 at 32/36/40/48; 16 GB feasible with IQ3 + KV quant | Placement search over N + per-tensor overrides; measure prefill and decode separately |
| 5 | **Bandwidth split + parallel CPU misses** | Graph runs GPU hits and CPU misses concurrently; share of misses chosen by measured bandwidth | Hybrid if `cpu_bw > 2×pcie_bw`; fetch fraction `pcie_bw/cpu_bw`; tested `--moe-cache-cpu-share 0.95` on a fast-RAM 8 GB box; author: fixed 0.95 ≈ auto | Dual-path FFN, no wait on GPU hits, async result copy; reserve ≥2 CPUs |
| 6 | **Double-buffered pinned staging; copy ≤1 missing expert/layer/step in decode** | 8 threads fill one half/slot of 16 MiB pinned ring while DMA drains another | **2.3–3.2× prefill** from NVMe; **1.9× decode** when refilling cache; 64 MiB was 13–24% slower from RAM | 16–32 MiB ring with per-slot events; chunk large enough to hide copy; cap decode copies |
| 7 | **Row-interleaved repack + AVX-512 VNNI/AVX-VNNI integer dot** | 8×8 or 4-column block interleave; weights reused across rows; `vpdpbusd` | `pp512` **+36–49%** (Q4_K), Q2_0 4-col **+90% pp / +28% tg**, runtime Q4_0 repack **2.9× pp / 2.3× tg** on Graviton; isolated kernel win can be **0.951× e2e** | Separate GEMM/GEMV layouts and runtime ISA dispatch; validate end-to-end |
| 8 | **Speculative depth 2–3; keep verify batch ≤8; gate on cache hit** | Draft/verify multiplies batch; MTP/DFlash2/EAGLE3 differ in cost/VRAM; cache changes at small batches | MTP 27B-Q6 **1.85× decode** (prefill 0.51×, +2.49 GiB); 16 GB 27B 47.6→84 tok/s; 8 GB offloaded MoE depth1 62.3 > depth2 60.6 > depth3 54.0 | Sweep n-max per model; draft verify ≤8 for in-graph path; draft context has no MoE cache |
| 9 | **`p-min` adaptive truncation and ngram-mod are workload tools** | `p-min` stops drafting when confidence/selector prob <P; ngram-mod drafts from prompt lookup, no draft model | p-min 84→80/74/67 on 16 GB 27B; worse on 8 GB MoE; `n-max16+p-min0.8` **+20%** on Gemma4; ngram-mod long drafts recommended for MoE | Implement confidence truncation behind online A/B; support long-window prompt lookup (zero VRAM) |
| 10 | **Keep KV/state on GPU; tune batch/ubatch separately** | KV/state traffic dwarfs expert misses at long ctx and is latency-critical | 22 GB 2080 Ti 200K: host KV 8.0 vs GPU q8 54.5 vs GPU q4 72.6 tok/s; host GDN state 84→26 tok/s | Enforce KV-on-GPU for long ctx; expose q4/q8 tradeoff; large ubatch only for prefill; keep headroom |

---

## 2. Detailed findings

### 2.1 Expert cache and replacement: LRU → SLRU → ClassLRU

**Primary (V):**
- PR #29887, "Port of the qvac-fabric MoE cache": `MUL_MAT_ID` on host experts runs on GPU with an **LRU cache of experts**; only misses upload; **small batches only (≤32 tokens)**; large batches use the regular offload path; layers with different expert layouts get separate banks. Author: "10% of the total expert size is good" in experiments; a commenter argued "more is better" if free VRAM is known. https://github.com/ggml-org/llama.cpp/pull/29887
- Docs `docs/moe-cache.md`: `--moe-cache-mib N`, `--moe-cache-cpu-share F`, `--moe-cache-fit`; cache hits run on device. https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- PR #30637 replaced LRU with **50/50 SLRU**, merged 2026-10-19. Reviewer: below ~75% hit on slow PCIe4 is not helpful; PCIe5 tolerates less. Issue #31421 reported hit rate 0.6% at one-token slots. https://github.com/ggml-org/llama.cpp/pull/30637
- PR #31233 replaced SLRU with **ClassLRU**: "prioritizes frequently used experts in classes, ranked using decaying usage history." Author with warm cache: **+6% decode QFN, +7% GLM vs SLRU, 8% fewer uploads**. https://github.com/ggml-org/llama.cpp/pull/31233

**Chinese reporting (C):**
- Juejin, "llama.cpp 1.0 拆解：MoE 专家缓存、FP8 KV 和稳定 API": reproduces PR #29887 table, explains LRU cache, links #30637 SLRU, #31233 ClassLRU, #30966 CPU share/tuner, #31888 no-wait. https://juejin.cn/post/7707596792498421769
- Bilibili, "llama.cpp MoE 缓存实测：最高 2.2 倍加速": 4096 MiB local cache gave 2.08× decode; start around 10% of expert size; cache only works for ≤32-token batches; warns of OOM on 16 GB. https://www.bilibili.com/video/BV1jAJi61Eig

**PR #29887 numbers (V, EPYC 7742 16-core, PCIe 4.0 x16, SPEED-Bench, no MTP):**

| GPU | Config | Experts in VRAM (layers + cache) | Decode t/s | Speedup | Hit rate |
|---|---|---:|---:|---:|---:|
| RTX 4090 | master `--fit` | 16.5 + 0 GB | 25.0 | 1.00× | — |
| RTX 4090 | `--fit --moe-cache-mib 6544` | 10.4 + 6.4 GB | 39.4 | 1.57× | 72% |
| RTX 4090 | `-cmoe --moe-cache-mib 11000` | 0 + 10.7 GB | 40.7 | 1.62× | 77% |
| RTX 5090 | master `--fit` | 24.5 + 0 GB | 30.8 | 1.00× | — |
| RTX 5090 | `--fit --moe-cache-mib 6544` | 17.9 + 6.4 GB | 54.5 | 1.77× | 77% |
| RTX 5090 | `-cmoe --moe-cache-mib 19000` | 0 + 18.6 GB | 67.8 | 2.20× | 89% |

**Implementation notes**
- Use per-layer banks. Entry: expert id, layer, slot, decaying frequency, last-use, admission class. ClassLRU = frequency classes with decay; do not use pure LRU (thrashes under layer-local reuse) or pure LFU (slow to adapt).
- Only route small decode/verify batches through the cache; never let prefill borrow slots implicitly. If prompt chunks borrow cache slots, log and restore.
- Log per-layer hits/misses/evictions, upload bytes/token, per-token stall, and a replay trace. Add a `--moe-cache-fit`-like auto picker and a hit-rate floor guard.
- Model-eligibility constraints for a cached/host-expert path are easy to miss. Third-party patch notes (not upstream docs) list fused gate/up tensors, non-zero SwiGLU clamp, per-expert scale tensors, non-host experts, and at v1.1.0 Hadamard-rotated experts / eps-form expert normalization as refusal cases for their cache. Treat this list as **C/U** and verify our engine's model tensors explicitly; exclude unsupported tensors/log once rather than failing silently.

### 2.2 Cache sizing: hit-rate cliff; small cache can lose

- Qiita (RTX 5070 Ti, Windows, llama.cpp 1.0, `--cpu-moe` baseline 59.4 tok/s): cache 256/512/1024/2048/3072/4096 MiB = **20.2 / 26.2 / 39.7 / 78.5 / 170.7 / 279.6 tok/s**. Small caches lost to no cache. `--load-mode none` changed behavior and commit size. https://qiita.com/auto_ai_techlab/items/0cf0c9ee5ee0524d3026
- Docs: "upload all misses until the cache is full"; CPU share starts only once all slots of a group hold an expert. (V)
- PR #30966 `scripts/moe-cache-tune.py`: wraps `llama-server`, two cache sizes × three CPU shares, fits upload/CPU speeds, replays routing, prints recommended `--moe-cache-mib`/`--moe-cache-cpu-share` (lowest share within 5% of fastest). (V)
- PR #29887 author: LRU cache break-even vs CPU-only on PCIe 4 x8 modelled at **85% hit**, corresponding to **74% of routed experts cached**; another user measured 20.9 GB/s avg / up to 35 GB/s traffic and 85% break-even; practical PCIe 4.0 x8 ~12.3 GB/s one-way. (V)
- PR #30637 comment: <75% hit not helpful on slow PCIe4. (V)

**Design formula (suggestion, not source):**
```
expected_upload_bytes/token = miss_rate * bytes_read/token
pcie_t = expected_upload_bytes/token / pcie_bw_effective
cpu_t  = cpu_share_miss_bytes / cpu_bw_effective
decode_lower_bound = max(pcie_t, cpu_t, gpu_compute_t) + overhead
```
Use measured GEMV and gather bandwidth, not theoretical memcpy (see 2.4).

**Notes:** expose budget + predicted-hit floor; allocate contiguous pre-split cache; pre-fault/pin if backend requires; tune at target context; rerun after KV size changes.

### 2.3 Pinned memory, mlock/no-mmap, and the in-graph path

**Docs behavior (V):**
- Host experts pinned with `-lm none`, `-lm mlock`, `-lm dio` unless `--no-host`.
- CUDA + pinned experts: batches **≤8 tokens** look up cache and copy misses **within the graph**, no per-layer host round trip.
- `--moe-cache-cpu-share`: device picks misses left to CPU and passes them from within graph; CPU computes while device computes others. Requires cached layers on one device and `-t`/`-tb` leaving **≥2 CPUs free**. If other programs occupy all CPUs, it is **much slower** than host lookup.
- mmap'd experts (even pinned in place) do **not** use the in-graph path; `LLAMA_MOE_CACHE_IN_GRAPH=0` disables.
- Default `-lm auto` mmap's; Windows+CUDA pins cached experts in place up to half RAM minus 4 GiB (split by GPUs). `-lm mmap`, `--no-host`, `GGML_CUDA_REGISTER_HOST=0` keeps pageable.
- Model not fitting RAM: mmap reads are page faults, done one at a time, far below disk speed; more threads wait on file page-cache lock.
- Pinned experts upload at full link speed, "so the CPU share often does not help then." CPU share helps most with fast RAM / slow PCIe / unpinned experts.

**Chinese CUDA evidence (C, generic):**
- Zhihu nsys measurements: unpinned stream copy 4,183 MB/s; with `cudaMemcpyAsync` + pinned memory 12,981 MB/s (~3×); 1 GB copy 1.00 s → 0.331 s. https://zhuanlan.zhihu.com/p/666309772
- Zhihu "GPU内存拷贝": pageable memory double-copy via pinned staging; DMA direct access. https://zhuanlan.zhihu.com/p/12915935281
- Zhihu SGLang PD separation: POSIX shared memory + `cudaHostRegister` as pinned + ring buffer for pipeline. https://zhuanlan.zhihu.com/p/2031850371669300005

**Nuance:** PR #33408 case D (full model pinned RAM) vs RAM-resident mmap showed only 0–0.4% prefill change and no decode change. Pinning's value is determinism (no page-cache eviction/faults), enabling in-graph C path, and avoiding serialized faults when model > RAM.

**Notes:** separate residency policy from placement; register pinned arena once; use in-graph lookup only for ≤8-token batches; leave 2 CPUs free for overlap; avoid logical-core oversubscription.

### 2.4 Async overlap: CPU share, bandwidth split, DRAM contention

- PR #30966: graph builds expert FFN **twice**: device path from cache slots (CPU misses read zero slots) and CPU path from host experts (GPU-computed experts use id −1); results added before down bias. Returns not waiting on device: slot lookup callback reads CPU inputs with selected experts, result copied back asynchronously. https://github.com/ggml-org/llama.cpp/pull/30966
- PR #31888: "ensure CPU part does not wait for the cached experts." https://github.com/ggml-org/llama.cpp/pull/31888
- PR #31286 (closed, unmerged): auto `--moe-cache-cpu-share` controller; author tldr: **"making auto a fixed 0.95 works just as well as this convoluted construction."** Mentions two tag-only ClassLRU copies (share 0 and 0.95), timing 1-token ubatch, forgetting least squares, periodic probe/hysteresis >5%. https://github.com/ggml-org/llama.cpp/pull/31286
- Wanger/SJTU blog on FreeToken hybrid MoE: measure real CPU GEMV bandwidth and real PCIe gather bandwidth; **hybrid iff `cpu_bw > 2 × pcie_bw`**; perfect overlap fetch fraction = **`pcie_bw / cpu_bw`** (code also has concurrent `pcie_ov / (pcie_ov + cpu_ov)`). Ratio depends strongly on expert dtype; profile per dtype. Notes the formula assumes CPU GEMV saturates DRAM; if not, it over-penalizes CPU. https://wanger-sjtu.github.io/2026-08-23-freetoken-hybrid-moe-bandwidth-ratio
- InfoQ on FreeToken: q* dynamic co-scheduling distributes token compute between CPU cores/GPU tensor cores based on real-time interconnect throughput; FTW format + whole-layer double buffering; elastic memory manager rebalances KV vs expert slots; semantic anchor checkpoints. Reports ~39 tok/s on 8 GB RTX 4060 laptop Qwen3.6-35B (paper); warns numbers are author-run and community data early. https://www.infoq.cn/article/tij5T0vJ1Yk0s7Uov7SE
- Bilibili FreeToken summary claims llama.cpp static offload 62% miss vs 16% dynamic LRU — vendor/creator-adjacent, **U**. https://www.bilibili.com/video/BV1aj8s6YEn8
- DRAM contention cross-check (English primary): copy-only pinned H2D 12.4 GB/s; with 2–16 CPU reader threads, copies fell to 4.1–7.3 GB/s while readers got 26.6–30 GB/s; sum ≈ box DRAM (~36–42 GB/s). More streams cannot create bandwidth. https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/dram-contention-ceiling-host-expert-streaming.md

**Notes:** implement CPU share as parallel path (separate input map; no wait on GPU hits; async result); pin dedicated worker + copy threads to disjoint cores; start `cpu-share` ~0.9–0.95 for fast pinned RAM, near 0 for fast PCIe or mmap; log when disabled due to CPU saturation; watch DRAM contention.

### 2.5 PCIe: parallel pinned staging ring, chunking, copy discipline

- PR #33408: 8 threads write into pinned buffer split into two halves; CPU fills one while GPU DMAs the other. **16 MiB** stays in L3; **64 MiB was 13–24% slower** when source is RAM. Results: (A) Qwen3.8-Flash-Next UD-IQ4_XS (92 GB NVMe), `-ub 4096`: prefill 147–149 → 401–472 (2.7–3.2×), decode same; (B) + `--cpu-moe --moe-cache-mib 8000 -ub 4096`: prefill 139–157 → 360–403 (2.3–2.9×), decode 12.1–13.1 → 24.0–24.6 (1.9×); (C) Qwen3.6-35B-A3B Q4_K_M (20 GB, RAM mmap): prefill +9–10%, decode same; (D) `-lm none`: +0–0.4% prefill, decode noise. https://github.com/ggml-org/llama.cpp/discussions/33408
- Docs: 8 threads read experts into a ring of slots; each slot uploaded as soon as its read finishes; applies to cache misses and prompt experts, only unpinned/mmap'd (pinned upload directly from RAM). (V)
- FreeToken prefill docs: raise chunk size to give compute more work to hide copy; cache >2 layers needed for device-side hits; requires overlap. https://github.com/FlashML-org/FreeToken/blob/main/docs/performance/prefill.md
- Copy discipline: FreeToken PR #1080 author "settled on copying one missing expert per layer. Copying more lowered the miss rate but made decode slower." A10G: LRFU + prefetch + FP8 compression decode 30.31 → 35.20 (+16.1%), prefill 41.11 → 50.18. https://github.com/FlashML-org/FreeToken/pull/1080
- Chinese analysis: Hanayo.cn on Strata describes two staging slots with pinned weights, `cudaMemcpyAsync`, copy stream `copied` event, compute waits, `used` event before overwrite; chunk 8192→256 reduced expert RAM 18.79→15.28 GiB and borrowed GPU slots 2812→199, turning watchdog aborts into completed runs. https://hanayo.cn/2026/10/13/strata-expert-paths
- Zhihu moe-l2 (design pattern): L1 GPU, L2 host lazy mmap pinned on first use, L3 SSD; no verified numbers in snippet. https://zhuanlan.zhihu.com/p/2077518771443578589

**Notes:** ring of 2–4 pinned slots sized to largest expert blob (or two-half 16–32 MiB buffer); per-slot CUDA events; small dedicated copy thread pool; large prefill chunk but sweep activation/workspace cost; decode ≤1 copied miss/layer/step; for NVMe avoid serialized mmap faults, use concurrent direct reads into pinned buffers.

### 2.6 CPU AVX2 / AVX-512 quantized GEMV/GEMM

**Primary results (V):**

| Change | Hardware / model | Result |
|---|---|---|
| PR #14990: other bufts when overriding to CPU, `--no-repack` | Qwen3-30B-A3B Q4_0, CPU override | pp32–1024 **1.36–1.56×** vs master |
| PR #9921: runtime repack Q4_0, `-rtrp/--runtime-repack` | Graviton 3, 4 threads, phi-2 3B Q4_0 | pp512 38.03→110.84 (**2.9×**); tg128 16.95→39.42 (**2.3×**) |
| PR #15275: Q6_K block interleaving AVX2/AVX512 | 6 threads, 7B Q6_K | pp512 40.22→59.81 (**+48.7%**); tg128 10.55→10.29 (−2.46%) |
| PR #29397: AVX-512 VNNI+VBMI (`vpdpbusd`) in Q4_K 8×8 repack GEMM | Zen5 / Ryzen AI MAX+ 395, 16 threads, Qwen3-4B Q4_K_M | pp512 380.5→568.1; pp2048 336.1→486.4; tg64 **41.2→41.2** |
| PR #33343: AVX-VNNI in Q4_K 8×8 repack GEMM | i7-13700, 6 threads, Qwen3.5-4B Q4_K_M | pp512 101.4→132.0 (**+36%**); tg64 unchanged 10.4 |
| PR #32569: Q2_0 4-column repack + VBMI expander | Bonsai 4B Q2_0, `-t 4` | tg128 9.90→12.71 (**+28%**); pp128 16.78→31.91 (**+90%**) |
| PR #33386: avoid LUT/signed-abs in repacked Q4_0 GEMV/GEMM | code-level | unsigned-nibble × signed activation dot; not a drop-in for K-quants |
| `q4k-avx512-vnni` repo | isolated vs whole model | kernel **1.35–1.47×**, bitwise equal; whole model **0.951×** at tuned 8-thread baseline, **1.157×** at 1-core budget |

URLs: https://github.com/ggml-org/llama.cpp/pull/14990 · /pull/9921 · /pull/15275 · /pull/29397 · /pull/33343 · /pull/32569 · /pull/33386 · https://github.com/0xkaushik-ai/q4k-avx512-vnni · repack code https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/repack.cpp

**Chinese sources (mostly C/U):**
- CSDN "把浮点数赶出内层循环！现代 C++ 整型域点积与 CPU 微架构压榨实战": hoist scales, integer dot with VNNI/AMX/NEON. Mechanism matches PRs; no reproducible logs. **C/U**. https://blog.csdn.net/weixin_45715405/article/details/165888925
- CSDN "llama.cpp 编译实战：CentOS 7.9 上启用 AVX512-VNNI，让 CPU 推理提速 35%": claims Xeon Gold 6248 Q4_0 7B TG +35%; no raw logs. **U**. https://blog.csdn.net/gitblog_00673/article/details/156165374
- CSDN ik_llama.cpp PR #534 summary: non-interleaved quant types row-interleaved Q8 repack ≈2× PP-512. **C/U** (not verified here). https://blog.csdn.net/gitblog_00162/article/details/153313200
- CSDN "在 ik_llama.cpp 上运行 Qwen3 MoE" claims large PP advantages, max 11.2×; **U**. https://blog.csdn.net/gitblog_00968/article/details/163207934
- CSDN CPU/NUMA articles (physical cores, affinity, NUMA binding): **C/U**. https://blog.csdn.net/weixin_29045001/article/details/168797876 · https://blog.csdn.net/qq_31142761/article/details/167164790

**Interpretation:** prefill GEMM reuses weights across rows and benefits from row-interleaved + VNNI; decode GEMV at batch=1 reads each weight once and is bandwidth-bound, so repack mostly does not move `tg`. For MoE expert calls, minimize per-expert overhead, keep contiguous expert rows, use fastest ISA path, separate GEMM/GEMV layouts, runtime dispatch AVX512-VNNI/VBMI → AVX-VNNI → AVX2 → scalar. Add CI guard rejecting kernel gains that regress end-to-end decode.

### 2.7 Speculative decoding: MTP, DFlash2, EAGLE-3, n-gram

**Verified llama.cpp flags/docs (V)** — https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
- Types: `draft-simple`, `draft-eagle3`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr`, `draft-mtp`, `ngram-cache`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`.
- **EAGLE-3**: small draft reads target hidden states; one-layer transformer; optional reduced vocab + `d2t`; higher acceptance than standalone same-size draft. `--spec-type draft-eagle3 -md <file>`.
- **DFlash2**: block diffusion emits whole block per forward, injects target hidden states; adds local convolution + candidate selector; `--spec-type draft-dflash2`; conversion `convert_hf_to_gguf.py <dflash2-draft-dir> --target-model-dir <target-dir> --outtype bf16 --outfile DFlash2.gguf`; example `--spec-draft-n-max 7 -fa on --jinja`; `--spec-draft-p-min P` truncates at first step whose selector probability <P.
- **MTP**: `--spec-type draft-mtp`; `--spec-draft-n-max` default 3, `n-min` default 0; `p-min` default 0 (requires confidence head if >0); `-ngld`, `-devd`, `--spec-draft-n-ubatch`.
- Wrong draft head/type → speculative decoding **does not initialize**. Without `--spec-type`, type detected from draft metadata.
- Draft/MTP context has **no MoE cache**; larger compute buffers take memory from main context cache; `--spec-draft-n-ubatch` caps VRAM.
- **ngram-mod**: `--spec-ngram-mod-n-match 24`, `-n-min 48`, `-n-max 64`; small n not recommended; **MoEs require long drafts**; dense can reduce; `--spec-default` enables ngram-mod.
- DFlash2/block drafts mean verify batch relates to block size; keep within small-batch cache path (≤8 for in-graph pinned CUDA).

**MTP measured results:**

| Setup | Config | Result |
|---|---|---|
| Qwen3.6-27B-Q6_K, DGX Spark (PR #22673, V) | `--spec-type draft-mtp --spec-draft-n-max 3` | Total **83.8 s**, acceptance **72.18%** (952/1319); n-max 2: **90.44 s**, **82.58%** (877/1062) |
| Qwen3.6-27B-MTP-Q6_K (PR #22673, V) | MTP on vs off, n-max 3 | Decode **22.97→42.45 tok/s (1.85×)**; prefill **1315.46→665.14 (0.51×)**; **+2.49 GiB loaded VRAM** |
| 16 GB RTX 4070 Ti SUPER, Qwen3.8-27B IQ3_XXS (blog.lishuyu, C) | MTP draft 3 | **47.6→84 tok/s** (+76%); acceptance 59%; 4-way aggregate 121→145; IQ4_XS + MTP doesn't fit; same file on M4 Pro Metal 12.9→7.6 |
| AWS China g5.xlarge (A10G), Qwen3.6-27B Dense (C) | MTP on, `n-max 2` | **+83%**, 48 tok/s; on CPU (c8g.4xlarge) MTP **OFF** faster (35B-A3B MoE 39 tok/s); `n-max >2` acceptance <70% |
| 8 GB RTX 4060, Qwen4-35B-A3B IQ2_XS, `-cmoe --moe-cache-mib 3072 --moe-cache-cpu-share 0.95` (discussion #25198, V) | MTP n-max 1/2/3 | **62.30 / 60.63 / 54.03 tok/s**; p-min 0.3/0.5/0.7/0.8 on n-max 3: 46.16/46.37/47.46/47.52 — all worse |
| Gemma4-31B-MTP full VRAM (discussion #25198, V) | n-max 16, p-min 0.8 vs n-max 4, p-min 0 | Global TPS **99.29→119.53 (+20.4%)** over 184 sessions; acceptance 0.678→0.557; avg draft len 3.71→5.20 |

Chinese MTP sources:
- Zhihu "llama.cpp 使用 MTP / Qwen3.6": official flags; reproduces PR #22673 DGX Spark numbers; recommends n-max 2 start, 3 if VRAM allows, 4+ not for beginners. https://zhuanlan.zhihu.com/p/2040374238842967425
- blog.lishuyu.app (first-hand 16 GB): n-max 2/3/4/5/6/8 = 81.4 (68%) / **83.7** (59%) / 82.9 (49%) / 78.2 (43%) / 73.0 (37%) / 61.5 (29%) tok/s; `p-min` 0.5/0.75/0.9 → 80/74/67; `-ub 8` hurts 4-way 145→90; memory offload dead end. https://blog.lishuyu.app/posts/2026-09-03-qwen38-27b-mtp-16gb-llamacpp
- AWS China MTP blog: GPU +83% (A10G, 27B); CPU MTP off (39 tok/s MoE, ¥756 reserved/month, ~26% cost for ~82% perf); Q4_K_M; prompt cache on in prod. https://aws.amazon.com/cn/blogs/china/mtp-inference-best-practices-using-llama-cpp
- CSDN MTP recaps: **U**. https://blog.csdn.net/weixin_29050513/article/details/166088747 · https://blog.csdn.net/gitblog_00520/article/details/172061541

**DFlash2 measured results:**
- PR #27342 comment (gfx1151 Vulkan, Qwen3.8-27B UD-Q4_K_XL, llama-benchy), decode t/s at depth 0/8k/32k: base 11.81/11.44/10.54; DFlash v1 n=5 21.09/12.87/10.75; **DFlash2 n=4 26.39/21.58/21.11**; DFlash2 n=7 25.18/21.46/16.32. At 32k width 4 beats width 7 by 29%; both tie shallow. (V) https://github.com/ggml-org/llama.cpp/pull/27342
- 24 GB Mac mini Metal (Chinese blog): README `n-max 7` OOM; n-max 3 still −50% decode (6.0→3.0) despite 83.8% acceptance; recommends no spec on llama.cpp Metal for this model, use MLX DFlash2 (1.8–1.9×). **C/U** https://tools.cooconsbit.com/zh/articles/llamacpp-draft-dflash-vs-mlx-mac-mini-24gb
- Taiwan Toutiao build log (Chinese): Q4_K_M draft ~5.39 accepted tokens per verify; draft sizes claimed Q4_K_M 1.1 GB / Q8 2.0 GB / BF16 3.8 GB. **C** for numbers; https://www.toutiao.com/article/7678269231514829353
- Inco AI blog (author): >20% more output per verification pass for ~1% added cycle latency; 16–25% gains; 2.7–3.4× throughput at bs=1 (SGLang, Qwen3.8-27B); outputs unchanged. https://inco.ai/blog/dflash2
- Juejin "Qwen3.8-27B 本地推理实测：从 14 tok/s 到 159 tok/s 的投机解码调优" (title/brief only; body client-rendered): **U** until reproduced. https://juejin.cn/post/7694474763449516074

**Implementation notes**
- Enable speculation only after cache hit and KV placement are healthy. Offloaded MoE with low hit: wider windows amplify CPU work; depth 1 may be optimal.
- Sweep n-max 2/3 first. Keep verify batch within the in-graph small-batch path (≤8 tokens); DFlash2 example width 7 fits, bigger does not.
- DFlash2 at long context prefers shorter width (4 vs 7). Do not treat example n-max 7 as universal.
- Account draft VRAM (MTP head can add ~2.5 GiB; 16 GB card may only fit lower quant). Draft context does not use MoE cache; use `--spec-draft-n-ubatch`/`-ngld` to cap.
- Confidence truncation: can help when n-max is large with a confidence head; hurts when n-max small/rejection cheap. Online A/B; don't hard-code.
- ngram-mod: zero model VRAM; long drafts for MoE; attractive for repetitive agent/code prompts; no verified gain numbers yet.
- EAGLE-3: no first-hand Chinese benchmark found this round; treat as another draft model and tune depth/VRAM similarly.

### 2.8 Placement and 16 GB first-hand recipes

**Flags (V):** `-cmoe/--cpu-moe` all expert weights on CPU; `-ncmoe/--n-cpu-moe N` experts of **first N layers** on CPU; `-ot/--override-tensor "regex=buffer"` arbitrary regex per tensor/layer; buffer `CPU` = CPU buffer, `CUDA_Host` = pinned host buffer still computed by CUDA backend. `--fit on`, `--fit-target`, `--moe-cache-fit`.

| Hardware | Model / quant | Context | Config | Reported result | Source |
|---|---|---:|---|---|---|
| RTX 3060 Laptop 6 GB + 64 GB DDR5 | Qwen3.6-35B-A3B UD-Q4_K_XL | — | `-ngl 99`, `-ncmoe` 0/10/20/30/40 | tg128 **5.16/6.66/9.32/16.27/21.49**; pp512 79.46/81.33/75.38/94.79/302.83; VRAM 5940→2860 MiB at 40; at fixed 40: `-ngl 10` 8.50, `-ngl 0` 8.85, `-ngl 99` 22.92 | https://gentlecactus.top/archives/164 |
| Same 6 GB laptop | LFM2.5-24B-A2B Q4_0 | — | `-ncmoe 40/30/20` | tg128 22.49/**29.47**/29.49; pp512 139.88/180.70/85.95; optimum 30 | same |
| RTX 2070 8 GB | Qwen3.6-35B-A3B | — | `--n-cpu-moe` 32/36/40/48 | tg **21.97/20.13/16.76/13.78**; dense 9B cliff 34→32→28→26 layers: 48.2→34.58→15.11→12.07 | https://juejin.cn/post/7716454454534963254 |
| RTX 2080 Ti 22 GB | Qwen4-35B-A3B Q4_K_M | 200K | final: `-ncmoe 6`, `-ot per_layer_token_embd.weight=CPU`, KV q4_0 on GPU, MTP depth 2, `--load-mode none` | Host KV+q8 **8.0**; 8K host q8 25.9; 200K GPU q8 **54.5**; GPU q4 **72.6**; final ~80 short / ~89 stream, 17K prefill ~815; ~14 GB Engram table on CPU | https://juejin.cn/post/7715284568967462962 |
| RTX 4080 SUPER 16 GB, 128 GB RAM | Qwen3.6-35B-A3B IQ3_S (~12.73 GiB) | 204.8K | `-ngl 99 -c 204800 -b 1024 -ub 512 -fa on -ctk turbo3 -ctv turbo3 --cache-ram 32768 --mlock` (turboquant branch) | VRAM 14,860 MiB / 16,376; KV 781 MiB; prompt latency 28.6 s → 87 ms with prompt cache; not a decode benchmark | https://juejin.cn/post/7631793556794261567 |
| RTX 4080 SUPER 16 GB | Qwen4-35B-A3B | 16K | `-ngl 99 -c 16384 -b 4096 -ub 1024 -fa -ctk q8_0 -ctv q8_0 -t 8 -tb 8 --mlock --no-mmap`; `--n-cpu-moe 12` vs whole-layer CPU | whole-layer 11 vs ncmoe 12 **19 tok/s**; b 2048/512 → 4096/1024: prefill 210→640, decode 31→33; KV q8 VRAM 21.4→14.8 GB (+~6 tok/s); final **78–82 decode**, ~640 prefill, 14.8 GB | https://juejin.cn/post/7716699532067323954 |
| RTX 4070 Ti SUPER 16 GB | Qwen3.8-27B IQ3_XXS | — | MTP n-max 3 | **47.6→84 tok/s**; IQ4_XS+MTP doesn't fit; host KV/offload dead end | https://blog.lishuyu.app/posts/2026-09-03-qwen38-27b-mtp-16gb-llamacpp |
| Dual RTX 4080 SUPER 32 GB | Qwen3.5-122B-A10B UD-Q5_K_XL | 32.8K | `-ot 'blk\.(0|...|17)\.ffn_(down|gate_up|gate|up)_exps\.weight=CPU'`, `--tensor-split 1.75,1`, `-b 4096 -ub 1024`, `-t 24`, `--fit on` | ~40 tok/s reported; per-tensor -ot used to balance VRAM; single-GPU advice: simpler `--cpu-moe` | https://zhuanlan.zhihu.com/p/2069900758032684458 |
| RTX 5060 Ti 16 GB (Bilibili comment) | Qwen3.5-35B-A3B Q4 | — | experts partly RAM | claims 35+ tok/s; **U** | https://www.bilibili.com/video/BV1jEAaz3ErE/ |
| 16 GB RTX 4080 SUPER (Bilibili) | Qwen3.6-35B-A3B | 32K | `-ngl 42 -c 32768 --no-mmap` | claims 120 tok/s; **U** | https://www.bilibili.com/video/BV13B92BHEfQ/ |

**Cautions from Chinese sources:**
- Moving dense layers/KV to host on a 16 GB 27B model was a dead end: `--no-kv-offload` at 262K gave 26.1/14.8/10.9/6.3 tok/s at 2K/25K/51K/103K; `-ngl 48` gave 1.9 tok/s. (C)
- `-ot blk.13.ffn_gate.weight=CPU` landed in `CUDA_Host` and still used cuBLAS; check buffer type in verbose logs. (C)
- The senn-tech 16 GB table (e.g., UD-IQ4_XS → `-ncmoe 16`) explicitly says authors did not run it. **U**; starting grid only. https://senn-tech.com/en/blog/qwen4-35b-12-16-gb-vram-llama-cpp
- Zhihu 16 GB 35B command (`--spec-type ngram-mod -dio --mlock --no-mmap -b 1024 -ub 512 -c 43008 -cb -t 12 -ngl 99 -ncmoe 16`) claims up to ~200 tok/s; too high to accept without reproduction. **U**. https://zhuanlan.zhihu.com/p/2040709598194160423

### 2.9 Frequency-aware caching/prefetch beyond LRU

| System | Mechanism | Result | Status |
|---|---|---|---|
| ClassLRU (PR #31233) | Frequency classes ranked by decaying history, replaces SLRU | +6–7% decode, −8% uploads vs SLRU (warm) | Merged (V) |
| `--pin-hot-experts` (PR #26414) | Track `ffn_moe_topk` runtime frequency; pin top-N in RAM with mlock; replace cold with hotter; dense tensors pinned first; `--pin-hot-experts-budget-mib`, `--pin-hot-experts-stats-interval`, `--load-mode mmap+pin` | GLM-5.2 UD-Q2_K_XL, 160 pinned: prompt **24.4→37.5 tok/s**, gen **2.0→3.0 tok/s** | **Unmerged** at check; PR "wants to merge". (V) https://github.com/ggml-org/llama.cpp/pull/26414 |
| SMoE (ISCA 2026, NJU) | Replace low-score active experts with cached idle similar-score experts; prefetch high-score; CPU assists balance | TPOT −24% avg batch=1, −35% batch=3, up to −48% on A6000; hit rate >60%; replacement threshold <0.35 negligible accuracy loss; one DeepSeekMoE expert transfer ~0.75 ms >7× GPU compute | Paper (approx change); https://cs.nju.edu.cn/lm/post/2026-04-17-isca-2026-smoe-edge-inference/index.html (WeChat original captcha-blocked: https://mp.weixin.qq.com/s/OwzZ_S3YD_yvzz8IjNYmxA) |
| FineMoE (Zhihu) | Expert map store/searcher from historical activation maps + cache; prefetch per prompt | no numeric result in snippet | Research/C https://zhuanlan.zhihu.com/p/2038725437078106990 |
| FreeToken dynamic cache | Bandwidth-adaptive cache; LRU slots; prefetch | Bilibili claim 62%→16% miss (**U**); PR #1080 LRFU+prefetch+compression decode +16% | V for PR #1080 https://github.com/FlashML-org/FreeToken/pull/1080 |
| `moecache` | Pin hottest F by frequency + remaining slots as co-activation prefetch buffer | Hit rate **79.6→85.3%**, PCIe stall **1.30→0.94 ms (−28%)**; static LFU pinning alone **67.2%** (worse than LRU) | Simulator/experiment https://github.com/joelvarun/moecache |
| `vllm-expert-cache` | Per-layer device cache, LRU or LFU with decay | LFU vs LRU miss rate: 16 slots 41.2 vs 49.8%, 32 slots 25.8 vs 32.4%, 64 slots 14.0 vs 15.8% (17–20% fewer fetches); 4 interleaved tasks −17 to −25.8% | vLLM plugin https://github.com/davetha/vllm-expert-cache |
| ProMoE / Diff-MoE / Least-Stale | Proactive prefetch; priority-differential caches; spatial/temporal-aware eviction | ProMoE 2.20× prefill / 2.07× decode; Diff-MoE 2.74× over DeepSpeed; Least-Stale 88% hit at 5% VRAM, TTFT −10.7–34.7% | Papers (not llama.cpp): https://arxiv.org/html/2410.22134 · https://dl.acm.org/doi/full/10.1145/3712285.3759903 · https://arxiv.org/html/2602.03921 |
| CSDN colibri recaps | LRU+LFU, async `MADV_WILLNEED`, mmap three-tier | no verified numbers | **C/U** https://blog.csdn.net/weixin_29179311/article/details/170270463 |

**Interpretation:** pure LRU is weak because routing has both global frequency structure and short-term recency. Tiered policies (ClassLRU / SLRU+freq / LRFU) win. Frequency-only static pinning can be worse than LRU (moecache 67.2 vs 79.6%). Pin-hot-experts (RAM) addresses page-cache eviction, not VRAM caching. Score-based replacement (SMoE) changes outputs; keep behind a low threshold and quality gate.

### 2.10 Low-latency decode: KV/state on GPU, batch/ubatch, threads

- Long-context KV: 22 GB 2080 Ti 200K host KV 8.0 → GPU q8 54.5 → GPU q4 72.6 tok/s; q8 vs q4 tradeoff vs expert slots; final ~80/89. (C)
- Host recurrent state: 16 GB 4070 Ti SUPER `--no-kv-offload` gave 26.1/14.8/10.9/6.3 tok/s at 2K/25K/51K/103K vs 84 baseline. (C)
- Batch/ubatch is prefill knob: `-b 4096 -ub 1024` prefill 210→640, decode 31→33, ~1.2 GB extra VRAM; ubatch 256/512/1024 → prefill 12.7/351/493 t/s. (C)
- KV quant: q8 saved 21.4→14.8 GB and ~6 tok/s in one 16 GB setup; but at 200K on 22 GB, q4 beat q8 because KV displaced expert slots. (C)
- Cache small-batch path: ≤32 tokens (PR #29887) and in-graph ≤8 tokens (docs). Keep verify window within chosen path. (V)
- Thread/NUMA: physical cores not logical; CPU affinity; NUMA binding; CPU share needs ≥2 free CPUs. (V docs + C CSDN)
- MTP/spec can increase decode latency on offloaded MoE: 8 GB: depth 1 62.3 > depth 2 60.6 > depth 3 54.0; p-min worse. (V)

**Notes:** enforce KV-on-GPU default; if streamed, use resident window + prefetch, never per-token host reads for hybrid recurrent state; keep batch decisions for prefill, verify window for decode; reserve ≥512 MiB headroom; provide a "decode latency mode" (KV GPU, small verify, cache hit floor, CPU share on, `-fa on`, no host state).

---

## 3. Contradictions and negative results

1. **"Offload always loses."** On 6 GB, `-ncmoe 40` beat partial GPU placement 4× (5.16→21.49 tok/s) and halved VRAM; on 8 GB, ncmoe 32 beat 36/40/48. But LFM2.5-24B peaked at 30 and dense models collapse with any offload. Sweep, don't assume.
2. **"Small cache beats no cache."** False: 256/512/1024 MiB cache = 20.2/26.2/39.7 vs 59.4 tok/s CPU-only on one box. Need ≥75% hit on slow PCIe4; ~85% break-even on PCIe4 x8.
3. **"Spec decode always helps."** False on offloaded MoE with low hit (depth 1 best), on Metal MTP (12.9→7.6) and DFlash2 n-max3 (−50%), and it costs prefill (0.51×) and VRAM (+2.49 GiB) on full-VRAM 27B.
4. **"Higher KV precision always better."** q8 KV slower than q4 at 200K on 22 GB because it displaced expert slots (54.5 vs 72.6); q4/q8 balance is joint with cache/context.
5. **"Fast kernel = fast model."** Isolated 1.35–1.47× AVX-512 VNNI Q4_K kernel gave 0.951× end-to-end at tuned 8 threads (1.157× only at 1 core).
6. **"`CUDA_Host` means CPU compute."** No: `-ot ...=CPU` may land in CUDA_Host and still run cuBLAS.
7. **"More copy streams fix PCIe."** Copies fell 12.4→4.1–7.3 GB/s when CPU readers competed for DRAM; rebalance split/reduce bytes instead.
8. **"Let CPU part wait for device."** PR #31888 and #30966 exist specifically so CPU part does not wait and results copy asynchronously; sequential fallback loses overlap.
9. **"Q4_0 and Q4_K VNNI tricks are interchangeable."** Q4_0 linear-nibble/offset unsigned dot differs from K-quant layouts; separate kernels/benchmarks.
10. **AI-generated CSDN content.** Many 2026 posts are plausible summaries without logs; label **U**.

---

## 4. Verification matrix

| Claim | Chinese source(s) | Primary verification | Verdict |
|---|---|---|---|
| Expert cache 1.62×/2.20× vs layer split | Juejin 7707596792498421769; Bilibili BV1jAJi61Eig | PR #29887 table (same numbers) | V |
| ClassLRU +6–7%, −8% uploads vs SLRU | Juejin links PR #31233 | PR #31233 | V |
| SLRU 50/50 replaced LRU | Juejin 1.0 article | PR #30637 | V |
| <75% hit unhelpful on PCIe4; ~85% break-even | Juejin/Bilibili sizing | PR #30637 comment; PR #29887 comment | V (author/model) |
| Small cache slower than `--cpu-moe` | — (Japanese Qiita) | one-box measurement | M |
| `--moe-cache-cpu-share` overlapped; 2 free CPUs; pinned experts | Juejin 1.0 | docs, PR #30966, #31888 | V |
| `cpu_bw > 2×pcie`; fetch fraction pcie/cpu | Wanger SJTU blog | references FreeToken code; not executed here | C |
| Pinned H2D 4.2→13.0 GB/s (generic) | Zhihu 666309772 | generic CUDA behavior | C |
| Parallel copy 16 MiB two halves 2.3–3.2× prefill | — | PR #33408 discussion | V |
| Copy >1 missing expert/layer slows decode | — | FreeToken PR #1080 | V (author) |
| AVX512 VNNI Q4_K +49% pp512; AVX-VNNI +36%; Q2_0 +90% pp | CSDN recaps (U) | PR #29397, #33343, #32569 | V primary; CSDN U |
| Kernel 1.35–1.47× → whole model 0.951× | — | q4k-avx512-vnni README | V (author harness) |
| MTP n=3 83.8 s / 72.2%; n=2 90.44 s / 82.6% | Zhihu 2040374238842967425 | PR #22673 outputs | V |
| 16 GB 27B MTP 47.6→84 tok/s; IQ4_XS+MTP no fit | blog.lishuyu | first-hand blog only | C |
| MTP 27B-Q6 1.85× decode, 0.51× prefill, +2.49 GiB | — | PR #22673 table | V |
| Offloaded MoE: depth1 62.3 > depth2 60.6 > depth3 54.0 | — | discussion #25198 | V |
| Gemma4 n-max16+p-min0.8 +20% global TPS | — | discussion #25198 (184 sessions) | V |
| DFlash2 n=4 26.39/21.58/21.11 vs n=7 25.18/21.46/16.32 | Taiwan Toutiao (5.39 tokens/verify) | PR #27342 comment | V measurements |
| 22 GB 2080 Ti 200K: host KV 8.0, GPU q8 54.5, GPU q4 72.6 | Juejin 7715284568967462962 | first-hand blog | C |
| 22 GB q8 n9 ~82 vs q4 n6 ~84; q4 5–15% better long ctx | same | same | C |
| 16 GB host KV 84→26 at 2K; -ngl 48 1.9 tok/s | blog.lishuyu | first-hand | C |
| 16 GB 35B 78–82 decode | Juejin 7716699532067323954 | first-hand | C |
| 06 GB 35B ncmoe 0→40 = 5.16→21.49 | gentlecactus | first-hand | M |
| 08 GB 2070 ncmoe 32/36/40/48 = 21.97/20.13/16.76/13.78 | Juejin 7716454454534963254 | first-hand | C |
| `--pin-hot-experts` 160: 2.0→3.0 gen, 24.4→37.5 prompt | — | PR #26414 (unmerged) | V (proposal) |
| SMoE −24%/−35%/−48% TPOT; threshold <0.35 | NJU page / WeChat | paper summary (approx method) | C |
| `moecache` hit 79.6→85.3%, stall −28%; static LFU 67.2% | — | repo README | V-adjacent (sim) |
| LFU vs LRU fetches −17–26% | — | repo README | V-adjacent |
| Pinned 4.2→13.0 GB/s; 1 GB 1.00→0.331 s | Zhihu 666309772 | generic | C |
| 8 GB FreeToken 39.3 tok/s; q*/FTW/overlap | InfoQ tij5T0vJ1Yk0s7Uov7SE | author-reported paper via InfoQ | C/V-adjacent |
| 6 GB 35B ncmoe 40 21.49; LFM2.5 optimum 30 | gentlecactus | first-hand | M |
| 16 GB IQ3 + turbo3 200K uses 14,860 MiB | Juejin 7631793556794261567 | first-hand log | C |

---

## 5. Suggested implementation plan for our engine

**Phase 0 — Instrumentation (1–2 days)**
- Export per-layer cache hits/misses/evictions, upload bytes/token, PCIe gather time, CPU GEMV time, GPU compute time, KV bytes, VRAM headroom, and hit rate for decode and verify windows.
- Optional replay trace (expert ids per layer per step) so cache policies can be simulated offline without re-running the model.
- Verify buffer identities in logs (`CPU` vs `CUDA_Host`); distinguish actual CPU compute from CUDA host-pinned compute.

**Phase 1 — Low-risk wins (3–7 days)**
- Cache sizing/placement search: `-ncmoe` sweep + per-tensor `-ot` overrides; KV on GPU; q8/q4 KV tradeoff; `-fa on`; reserve ≥512 MiB.
- Pinned host arena; in-graph lookup for ≤8-token batches; disable CPU share when <2 free CPUs.
- Allow `--moe-cache-mib`-style cache only when predicted hit ≥75% (PCIe4) or calibrated threshold; default off on 16 GB until measured.
- Add online metrics and an A/B harness (real context, multiple prompt types: code/math/prose/agent).

**Phase 2 — Overlap and cache policy (1–2 weeks)**
- Implement ClassLRU-like frequency chunks with decay; per-layer banks; admission/fill rule "upload all misses until full."
- Dual-path FFN for CPU misses: separate input map, no wait on GPU hits, async copy-back, add before down projection; `cpu_share` parameter calibrated by bandwidth ratio (`cpu_bw/2/pcie_bw` and `pcie/cpu`).
- Pinned ring staging (16–32 MiB, 2–4 slots), per-slot events, dedicated copy threads; cap decode copies to one missing expert/layer/step; sweep prefill chunk size.
- CPU expert kernels: row-interleaved layout + runtime ISA dispatch (AVX512-VNNI/VBMI, AVX-VNNI, AVX2); separate GEMM (prefill) and GEMV (decode) paths; end-to-end regression gate.

**Phase 3 — Speculative and advanced placement (2–4 weeks, after cache hit is healthy)**
- Spec decode adapter with pluggable MTP/DFlash2/EAGLE3/ngram-mod; depth sweep 2–3 default; verify batch ≤8 for in-graph path; gate on hit rate/VRAM headroom; account draft VRAM and no-MoE-cache draft context.
- Confidence truncation (`p-min`) behind policy; online A/B; ngram-mod zero-VRAM path for repetitive prompts.
- Optional experiments: hot-expert RAM pinning (`pin-hot-experts`), score-aware replacement (quality-gated), co-activation prefetch (one expert/layer/step).

---

## 6. Source index

**Primary llama.cpp docs / PRs**
- docs/moe-cache: https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- docs/speculative: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
- PR #29887 GPU expert cache: https://github.com/ggml-org/llama.cpp/pull/29887
- PR #30637 50/50 SLRU: https://github.com/ggml-org/llama.cpp/pull/30637
- PR #31233 ClassLRU: https://github.com/ggml-org/llama.cpp/pull/31233
- PR #30966 CPU share + tune script: https://github.com/ggml-org/llama.cpp/pull/30966
- PR #31888 CPU part no wait: https://github.com/ggml-org/llama.cpp/pull/31888
- PR #31286 auto CPU share (closed): https://github.com/ggml-org/llama.cpp/pull/31286
- PR #26414 pin hot experts (unmerged): https://github.com/ggml-org/llama.cpp/pull/26414
- Discussion #33408 parallel copy: https://github.com/ggml-org/llama.cpp/discussions/33408
- Discussion #25198 p-min/depth: https://github.com/ggml-org/llama.cpp/discussions/25198
- PR #22673 MTP: https://github.com/ggml-org/llama.cpp/pull/22673
- PR #27342 DFlash2: https://github.com/ggml-org/llama.cpp/pull/27342
- PR #14990 CPU override repack/--no-repack: https://github.com/ggml-org/llama.cpp/pull/14990
- PR #9921 runtime repack: https://github.com/ggml-org/llama.cpp/pull/9921
- PR #15275 Q6_K interleave: https://github.com/ggml-org/llama.cpp/pull/15275
- PR #29397 AVX512 VNNI Q4_K: https://github.com/ggml-org/llama.cpp/pull/29397
- PR #33343 AVX-VNNI Q4_K: https://github.com/ggml-org/llama.cpp/pull/33343
- PR #32569 Q2_0 4-col repack: https://github.com/ggml-org/llama.cpp/pull/32569
- PR #33386 Q4_0 LUT/signed-abs removal: https://github.com/ggml-org/llama.cpp/pull/33386
- repack source: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/repack.cpp
- q4k-avx512-vnni harness: https://github.com/0xkaushik-ai/q4k-avx512-vnni
- FreeToken PR #1080: https://github.com/FlashML-org/FreeToken/pull/1080
- FreeToken prefill doc: https://github.com/FlashML-org/FreeToken/blob/main/docs/performance/prefill.md
- DFlash2 author blog: https://inco.ai/blog/dflash2

**Chinese-language sources actually surfaced/used**
- Juejin llama.cpp 1.0 cache: https://juejin.cn/post/7707596792498421769
- Juejin 22 GB 2080 Ti 200K: https://juejin.cn/post/7715284568967462962
- Juejin 8 GB 2070 ncmoe sweep: https://juejin.cn/post/7716454454534963254
- Juejin 16 GB 80 tok/s: https://juejin.cn/post/7716699532067323954
- Juejin 16 GB IQ3_S 200K: https://juejin.cn/post/7631793556794261567
- Juejin DFlash2 159 tok/s (snippet only): https://juejin.cn/post/7694474763449516074
- Juejin Strata vs llama.cpp 200K: https://juejin.cn/post/7715588442151288847
- Zhihu llama.cpp MoE offload notes: https://zhuanlan.zhihu.com/p/2039481743959400774
- Zhihu dual 32 GB Qwen3.5-122B: https://zhuanlan.zhihu.com/p/2069900758032684458
- Zhihu 16 GB 35B 200+ tok/s (U): https://zhuanlan.zhihu.com/p/2040709598194160423
- Zhihu llama.cpp MTP/Qwen3.6: https://zhuanlan.zhihu.com/p/2040374238842967425
- Zhihu 16 GB llama.cpp Windows tuning: https://zhuanlan.zhihu.com/p/2064859089608368207
- Zhihu CUDA stream pinned measurement: https://zhuanlan.zhihu.com/p/666309772
- Zhihu GPU memory copy pinned: https://zhuanlan.zhihu.com/p/12915935281
- Zhihu SGLang PD pinned: https://zhuanlan.zhihu.com/p/2031850371669300005
- Zhihu moe-l2: https://zhuanlan.zhihu.com/p/2077518771443578589
- Zhihu FineMoE: https://zhuanlan.zhihu.com/p/2038725437078106990
- Blog.lishuyu 16 GB 27B MTP: https://blog.lishuyu.app/posts/2026-09-03-qwen38-27b-mtp-16gb-llamacpp
- gentlecactus (KUN) MoE offload sweep: https://gentlecactus.top/archives/164
- Wanger/SJTU FreeToken bandwidth ratio: https://wanger-sjtu.github.io/2026-08-23-freetoken-hybrid-moe-bandwidth-ratio
- Hanayo Strata expert paths: https://hanayo.cn/2026/10/13/strata-expert-paths
- InfoQ FreeToken: https://www.infoq.cn/article/tij5T0vJ1Yk0s7Uov7SE
- InfoQ 腾讯一念 LLM: https://www.infoq.cn/article/L9ZC91xqcXm9qfLpxSRN
- InfoQ MoE 显存估算: https://xie.infoq.cn/article/52575e29c1d7f1842311985a2
- InfoQ 百度 ESS Latent Cache offload: https://xie.infoq.cn/article/e6050dc64c401091e963ec8f0
- AWS China MTP blog: https://aws.amazon.com/cn/blogs/china/mtp-inference-best-practices-using-llama-cpp
- Bilibili MoE cache benchmark: https://www.bilibili.com/video/BV1jAJi61Eig
- Bilibili FreeToken 8 GB: https://www.bilibili.com/video/BV1y4ty66EZM
- Bilibili FreeToken vs llama.cpp 8 GB: https://www.bilibili.com/video/BV1zmtN6XE8u
- Bilibili 16 GB 120 tok/s (U): https://www.bilibili.com/video/BV13B92BHEfQ/
- Bilibili 6 GB GTX 1060: http://www.bilibili.com/video/BV1kqLo6ME9B
- NJU SMoE (ISCA 2026): https://cs.nju.edu.cn/lm/post/2026-04-17-isca-2026-smoe-edge-inference/index.html
- WeChat SMoE original (captcha-blocked): https://mp.weixin.qq.com/s/OwzZ_S3YD_yvzz8IjNYmxA
- Taiwan Toutiao DFlash2 build: https://www.toutiao.com/article/7678269231514829353
- Mac DFlash2 vs MLX (C/U): https://tools.cooconsbit.com/zh/articles/llamacpp-draft-dflash-vs-mlx-mac-mini-24gb
- CSDN AVX512-VNNI 35% (U): https://blog.csdn.net/gitblog_00673/article/details/156165374
- CSDN integer-domain dot (C/U): https://blog.csdn.net/weixin_45715405/article/details/165888925
- CSDN ik_llama PR 534 (C/U): https://blog.csdn.net/gitblog_00162/article/details/153313200
- CSDN ik_llama Qwen3 MoE bench (U): https://blog.csdn.net/gitblog_00968/article/details/163207934
- CSDN MoE offload/prefetch (U): https://blog.csdn.net/weixin_34246529/article/details/165250627
- CSDN colibri LRU/LFU (U): https://blog.csdn.net/weixin_29179311/article/details/170270463
- CSDN CPU/NUMA tuning (C/U): https://blog.csdn.net/weixin_29045001/article/details/168797876
- CSDN CPU AMX/NUMA (C/U): https://blog.csdn.net/qq_31142761/article/details/167164790
- CSDN MTP recaps (U): https://blog.csdn.net/weixin_29050513/article/details/166088747 ; https://blog.csdn.net/gitblog_00520/article/details/172061541
- CSDN llama.cpp speculation guide (U): https://blog.csdn.net/gitblog_01178/article/details/160304992

**Other English primary/cross-check**
- moecache: https://github.com/joelvarun/moecache
- vllm-expert-cache: https://github.com/davetha/vllm-expert-cache
- DRAM contention measurement: https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/dram-contention-ceiling-host-expert-streaming.md
- ProMoE: https://arxiv.org/html/2410.22134
- Diff-MoE: https://dl.acm.org/doi/full/10.1145/3712285.3759903
- SpecMD/Least-Stale: https://arxiv.org/html/2602.03921
- Qiita small-cache measurement: https://qiita.com/auto_ai_techlab/items/0cf0c9ee5ee0524d3026
- senn-tech 16 GB grid (U): https://senn-tech.com/en/blog/qwen4-35b-12-16-gb-vram-llama-cpp
- llmhardware MoE offload guide: https://llmhardware.io/guides/moe-hybrid-gpu-cpu-offloading-guide

---

## 7. Coverage gaps and next checks

- 博客园 and 机器之心 full-text coverage was blocked/empty in this round; if those platforms matter, rerun via a browser session/manual search.
- Direct Zhihu fetch returned 403; numbers from snippets need confirmation or reproduction on our hardware. The blog.lishuyu and PR #22673 overlap provides one cross-check for MTP depth numbers.
- CSDN content in 2026 is heavily AI-summarized; treat its technical claims (AVX512 +35%, ik_llama 11.2×, colibri) as leads until reproduced or traced to the upstream PR.
- No Chinese first-hand benchmark for EAGLE-3 tuning was located. Check its draft VRAM/acceptance locally against MTP and DFlash2.
- All cache and spec numbers are model/hardware-specific (Qwen3.6/3.8/4, GLM, Gemma). Re-measure on the production Qwen4-35B-A3B quant and target context before changing defaults.
- The `--pin-hot-experts` PR was unmerged at inspection time; the SMoE approach changes model output; `p-min` results conflict across workloads. Keep all three behind flags/quality gates.
