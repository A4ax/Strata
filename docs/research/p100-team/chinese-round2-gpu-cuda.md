# Chinese-language round 2 — P100 / GP100 / sm_60 inference optimization for Qwen4-35B-A3B

**Date:** 2026-12-23  
**Target:** Tesla P100-PCIE-16GB (GP100, sm_60, 56 SMs, 16 GB HBM2), Qwen4-35B-A3B engine (already has HFMA2 expert/HC paths, QSA top-k PER buckets, CPU prefill share, DM16, fenced fastdiv, DFlash2 spec8).  
**Scope:** research only. No repo, engine, config, model, or Terra state was modified. All numbers below are external unless explicitly labeled as an engine-code observation.  
**Goal:** find *new* mechanisms, code and measurements not already covered by `chinese-research-A.md` / `chinese-research-B.md`, and expose Chinese-language coverage/blockers.

## Evidence labels

- **A** — controlled P100 A/B with code or exact repro steps.
- **B** — P100 measurement on one box/few runs, or a specific kernel-shape microbenchmark.
- **C** — measured on another GPU/architecture; transferable mechanism, not a P100 number.
- **D** — Chinese-language report/analysis with no reproducible code/measurement.
- **S** — static SASS / code analysis, not an end-to-end timing.
- **?** — unverified or conflicting evidence; must be re-measured.

---

## 0. Search coverage and what this round found

### Sources actually reachable and searched

| Channel | Method | Outcome |
|---|---|---|
| CSDN | `so.csdn.net/api/v3/search` blog queries; article bodies via `r.jina.ai` where available | Many config/SEO/Mirror posts; few deep P100 kernel posts. Useful: Chinese media reposts of P100 projects; `P104`/`P100` anecdotal results. Direct CSDN article fetch returns `521`; several bodies are only reachable via search snippets / `r.jina.ai`. |
| 知乎 | Article/API direct fetch | Blocked by login/captcha (`403` / “安全验证”). Could not verify Zhihu articles in this round; any Zhihu URL below is from a search-result listing, not body-verified. |
| 掘金 | `api.juejin.cn/search_api/v1/search` and `juejin.cn/post/<id>` SSR | Search works; P100-specific kernel material is sparse (mostly Qwen4/Strata/V100 deployment). No new P100 kernel code found. |
| 博客园 | `zzk.cnblogs.com` search | Human-verification gate; 0 results returned to the bot. Older cnblogs references already in `chinese-research-A/B`. |
| 阿里云开发者社区 / 腾讯云开发者社区 / 华为云社区 / InfoQ 中文 / 极术社区 | Direct search pages + site-scoped Chinese search | Search pages are JS-only, region/rate blocked, or return no P100 kernel material. None produced a new verified P100 kernel source this round. |
| Bilibili articles/videos | Bilibili search API initially worked, then challenged; Toutiao/360 result pages exposed Bilibili IDs | Bilibili has Chinese-subtitled P100 benchmark videos (e.g. “78美元双P100跑67 token/s”, `BV1B5WU6hEsX`, from a result listing — title not independently verified because the view API challenged). No Bilibili article with kernel code found. |
| Gitee / GitCode | Gitee API `search/repositories`; GitCode search HTML | Gitee API returned no P100 results; GitCode is client-rendered with zero P100 repo hits in SSR. Chinese-language P100 work found mostly on GitHub Chinese READMEs. |
| GitHub Chinese-language repos / forks | GitHub search API + raw README/commit/diff | **Best results:** `o2606063-cyber/ornith-engine-p100` (Chinese, custom P100 35B MoE engine), `klklklibg/p100-patches` (Chinese, sm_60 fp16 carveout + GP100 MMVQ mirror), `Bevis-nb/sm60-llama-patch-p100` (Chinese build guide), `junkgpulab/llama.cpp-p100` (P100 Q4_K/Q5_K/Q6_K v2 kernels and commits), `sacroferno/llama-cpp-nodp4a-opt`, `iko/ik_llama.cpp` Pascal/Volta doc. |
| Chinese search (Toutiao / 360 / Baidu mobile) | Search HTML/title/abstract extraction | Found Chinese coverage of the `ik_llama.cpp` P100 work: “吃灰老卡再战三年！大神魔改P100显卡：跑35B大模型提速88%” (快科技/Toutiao, 2026-07-24), claiming +88% prefill and +30% decode on a 35B MoE. |
| 微信公众号 | Sogou Weixin search | Empty/blocked response. WeChat articles are only visible through mirrors (CSDN/Toutiao) this round. |

### Chinese-language primary sources used for real findings

1. `o2606063-cyber/ornith-engine-p100` — Chinese, two P100s, 35B MoE, custom CUDA engine; measured prefill/decode, int8 KV, Q4_K GEMM accumulation, loader, and 27 bugs/false measurements.  
   https://github.com/o2606063-cyber/ornith-engine-p100  
   https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/RESULTS.md  
   https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/ARCHITECTURE.md  
   https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/BUGS.md  
2. `klklklibg/p100-patches` — Chinese, sm_60 fp16 carveout and GP100 MMVQ mirror/port; gives measured negative/neutral performance for the carveout.  
   https://github.com/klklklibg/p100-patches
3. 快科技 / Toutiao Chinese report on the `ik_llama.cpp` P100/Volta work — +88% prefill, +30% decode on 35B MoE (media report; not a primary benchmark).  
   https://www.toutiao.com/article/7666092956713091594/
4. CSDN Chinese search/repost ecosystem — mostly config guides and AI-generated summaries; used only as pointers, never as the sole evidence for a mechanism.

### Primary code/tests used to verify the findings

- `junkgpulab/llama.cpp-p100` P100 branch (`p100`), especially `docs/P100.md`, `ggml/src/ggml-cuda/mmv-p100-v2-q5k.cu`, `mmv-p100-v2-q4k.cu`, `mmv-p100-v2-q6k.cu`, and the commit history containing exact step-by-step kernel timings.  
  https://github.com/junkgpulab/llama.cpp-p100  
  https://github.com/junkgpulab/llama.cpp-p100/blob/p100/docs/P100.md
- `apollo-mg` gist + `ggml-org/llama.cpp` issue #25593 (sm_60 FP32-math-in-FP16 quality bug; fix merged in two forks).  
  https://gist.github.com/apollo-mg/9218d50a209d70a85f033bf182657818  
  https://github.com/ggml-org/llama.cpp/issues/25593
- `sacroferno/llama-cpp-nodp4a-opt` (no-dp4a matvec GEMM, shared activation staging + padding, H2D pinned staging, GQA decode attention; GTX 970 measurements, P100 untested).  
  https://github.com/sacroferno/llama-cpp-nodp4a-opt
- TSM2X / TSM2R paper (tall-and-skinny GEMM on Tesla P100).  
  https://arxiv.org/abs/2002.03258  
  https://arxiv.org/html/2002.03258v5
- `gavinbrow/p100-llm-benchmarks` — 545 P100 measurements, thermal/quant/KV/spec findings.  
  https://github.com/gavinbrow/p100-llm-benchmarks  
  https://gavinbrow.github.io/p100-llm-benchmarks/
- `ikawrakow/ik_llama.cpp` Pascal/Volta engine notes.  
  https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/pascal-volta.md

---

## 1. Top 10 actionable findings (new or not already in the done-list)

### 1. sm_60 “fast FP16” is a quality bug, not a speed win: run quality-sensitive attention/reductions in FP32

**Evidence:** A/? (strong accuracy measurements; speed direction disputed between two P100 reports)  
**Sources:** https://gist.github.com/apollo-mg/9218d50a209d70a85f033bf182657818 · https://github.com/ggml-org/llama.cpp/issues/25593 · https://github.com/klklklibg/p100-patches

**Mechanism.** llama.cpp’s three `FAST_FP16_AVAILABLE` gates (`__CUDA_ARCH__ != 610`, `ggml_cuda_highest_compiled_arch(cc) != 610`, `fast_fp16_hardware_available()` excluding only sm_61) put **sm_60** on the “fast FP16” path. That flag controls: (a) FA tile/vec math in half2, (b) cuBLAS compute type (FP16 GEMM for quantized prefill), (c) `mmvf` f16-weight mat-vec arithmetic. GP100 has full-rate FP16, so the hardware gate is true; but P100 attention/decode is memory/bandwidth-bound, so FP16 arithmetic buys little while silently truncating FP32 intermediate math.

**Measured (Qwen3.6-27B Q6_K, wikitext-2, 2048 ctx, 32 chunks, KLD vs FP32-arithmetic truth):**

| Metric | Stock sm_60 | FP32 carveout |
|---|---:|---:|
| median KLD vs truth | 0.002298 | **0.000001** (~2300× tighter) |
| top-token agreement | 96.53% | **99.89%** |
| next-token changes | ~1 in 29 | — |
| speed | baseline | prefill inside noise; decode **+1.4% faster** on 27B/4B/36B in the gist |

The Chinese mirror `klklklibg/p100-patches` is more cautious: it measured **79.71 → 78.65 t/s (−1.3%)** on a 35B MoE and **−6.6%** on Inkling2, so it left the patch out of its daily build. Treat speed as near-neutral and model-dependent; the accuracy improvement is the robust part. Note the reproducibility trap: the truth base must be generated by an **FP32-arithmetic patched build**; comparing two stock-FP16 runs hides the bug as common-mode error.

**Applicability to our engine.** Our HFMA2 expert/HC paths are intentionally FP16 arithmetic and are not the target of this finding. Audit the *other* half2 arithmetic: QSA attention score/value paths, `qsa_select.cu` `__hfma2` top-k scoring (`qsa_select.cu:783`, `1903-1906`), any half2 attention/merge, dense cuBLAS compute type, and HC images that are still BF16/FP16 (`xn16`/`bf16_converts_x`). Use FP32 for score/softmax/attention accumulation and FP32 cuBLAS compute type where the kernel is not math-roof-bound. Expected gain: large output-quality improvement at ~0% speed cost; verify per-path because a 1–6% regression is possible on one model. Do not apply globally to HFMA2 weight paths without A/B.

---

### 2. Q5_K/Q4_K GEMV unpack: magic-1024 LOP3 pair-decode, permuted activations, odd-group /16, `byte_perm` scale extraction

**Evidence:** B/? (P100-targeted repo; commit messages give step timings, hardware not stated inside the commit text)  
**Sources:**  
- https://github.com/junkgpulab/llama.cpp-p100/blob/p100/ggml/src/ggml-cuda/mmv-p100-v2-q5k.cu  
- https://github.com/junkgpulab/llama.cpp-p100/commit/38e004057578 (“no shuffles, per-lane 8B qs/qh + broadcast header loads”, 2004 µs)  
- https://github.com/junkgpulab/llama.cpp-p100/commit/fc2e2a4ebc28 (“pair decode (b0,b2)/(b1,b3), permuted smem activations, 2 lop3 per half2”, 1669 µs)  
- https://github.com/junkgpulab/llama.cpp-p100/commit/55a32df77576 (“mask-in-place nibbles, funnelshift qh, odd-group acts /16”, 1480 µs)  
- https://github.com/junkgpulab/llama.cpp-p100/commit/99551ba44ce7 (“byte_perm scale extraction”, 1216 µs)  
- https://github.com/junkgpulab/llama.cpp-p100/commit/34b95b0f2ff3 (“2 lanes per sub-block (16 weights/lane), block-pair warp, 16B loads all lanes”, 1294 µs)  
- https://github.com/junkgpulab/llama.cpp-p100/commit/888d700b906c (“persistent blocks + prefetch + 16-byte LDS”)  
- https://github.com/junkgpulab/llama.cpp-p100/commit/a84c756c6d9c (Q4_K: Q5_K kernel minus qh, R=8; 4096×14336 **133 µs vs 157 µs**)  
- https://github.com/junkgpulab/llama.cpp-p100/blob/p100/ggml/src/ggml-cuda/mmv-p100-v2-q4k.cu

**Mechanism.** Instead of unpacking a weight to FP32, build an exact integer value in the low mantissa bits of a normal FP16 `1024` (`0x6400`). For two weights packed in two halfwords:

```cuda
// q5k_pair: put q into low bits of half(1024) in both halves, then subtract 1024
asm("lop3.b32 %0, %1, %2, 0x64006400, 0xea;" : "=r"(y) : "r"(qrot), "r"(qh_mask));
asm("lop3.b32 %0, %1, %2, %3, 0xea;"       : "=r"(magic) : "r"(t), "r"(nib_mask), "r"(y));
return __hsub2(bitcast_half2(magic), __float2half2_rn(1024.0f));
```

- **Pair decode:** weights are read as byte pairs `(b0,b2)` and `(b1,b3)`; activations are stored in shared memory with bits 0 and 1 of the 4-element chunk position swapped so one `half2` op covers the paired weights.
- **Q5 high bit:** `qh` is rotated with `__funnelshift_r`/shifts and masked in place; a single shared bias works for even and odd groups because **odd groups pre-scale activations by 1/16** (`value * prescale * ((g & 1) ? 0.0625f : 1.0f)`), keeping both groups in the same `1024+v` representation.
- **No warp shuffles:** each lane loads its own 8-byte `qs/qh` slice; header 16 B load is broadcast; rows are clamped instead of masked.
- **Scale/min:** 6-bit Q4_K/Q5_K scales/mins come from the header via `__byte_perm(th[r].y, 0, 0x4440 + (group & 3))` rather than variable shifts.
- **Accumulation:** two `half2` accumulators (`pa`, `pb`) per lane, then one FP32 `(d*sc)*dot - (dmin*mn)*sxh` per sub-block.

**Reported timings (commit log; treat as P100-targeted microbenchmarks, hardware unstated in the message):** Q5_K GEMV progression 2004 → 1669 → 1480 → 1294 → 1216 → 1109 µs across the commit series; Q5_K `R=8` default 1109 µs; Q4_K 133 µs vs 157 µs baseline at 4096×14336. Header comment in `mmv-p100-v2-q4k.cu` still says “actual register count/gate require measurement on the P100” — re-measure on our card.

**Applicability to our engine.** Our current Q5_K/Q4_K q8_1 VMMQ inner loops (`engine/src/kernels/cuda/iq_kernels.cu:354-438`, `S27<13>` around `1413`) still emulate byte dot on sm_60 through `ggml_cuda_dp4a` and mask nibbles each iteration. Where those paths remain hot (fallback / Q5_K / Q4_K tensors not on HFMA2), the magic-1024 pair-decode removes integer dp4a emulation and halves unpack instructions; on the existing HFMA2 subnormal path, the same **pair decode + permuted activation + odd-group /16 + `byte_perm` scale** ideas transfer. Advantage of magic-1024 over subnormal: uses normal half numbers, so it is safe with `--use_fast_math`/FTZ; no subnormal-flush risk. Expected gain: Q5_K kernel ~1.5× in the reported series, Q4_K ~10–18%; overall engine gain depends on the share of Q5_K/Q4_K in the active quant mix (prior reports: Q5_K/Q6_K hot; Q5_K dequant was a 50.3M-CTA/prompt problem). Must be quality-gated; operation order changes unless paired with exact reduction order.

---

### 3. Q4_K/Q5_K kernel geometry, persistent blocks, aligned 16-byte LDS, padded activation staging, next-block prefetch

**Evidence:** B/?  
**Sources:** same `junkgpulab` commits above; `sacroferno` README (`mmv-nodp4a.cuh` shared-memory staging, `XSB = QK + 16`, +4 floats per 64 to avoid bank conflicts while preserving reduction order): https://github.com/sacroferno/llama-cpp-nodp4a-opt

**Mechanism and exact measures.**

- **Geometry:** 128-thread block; one warp handles a **pair of 256-weight blocks** of one row (16 lanes per block); **2 lanes per 32-weight sub-block**, each lane owns 16 weights; 16-byte loads issued by all lanes; `R` rows per warp (`R=8` default for Q5_K/Q4_K, `R=4` default for Q6_K; `R=2/4/8` selectable). Commit 34b95b0 reports 1480 → 1294 µs when moving to 2 lanes/sub-block and block-pair warp.
- **Persistent row groups:** a CTA loops over row groups with `row_group += gridDim.x`; activation vector is converted from FP32 to half (with per-32 power-of-two prescale) **once per persistent block**, then reused across all row groups; grid is capped by cached SM count/occupancy instead of launching one CTA per tiny row group. This is the same “no 50M one-warp CTAs” idea applied to GEMV, not a layer megakernel.
- **Prefetch:** a second register tile loads all `R` rows of the next K-block (`nh/nl/nq`) before decoding the current block; commit d7e592 says dropping register prefetch regressed (1124 µs vs 1109).
- **Shared memory:** four scalar `half2` shared loads caused 4-way bank conflicts; replacing them with **aligned 16-byte LDS** removed the conflicts (`mmv-p100-v2-q5k.cu` header). `sacroferno` stages the activation vector with stride `QK + 16` (+4 floats/64) so the stride stays 16-byte aligned; **do not blindly add +1 element**, which breaks `uint4`/16-byte loads and is the negative result already in prior reports.
- **Occupancy/register pressure:** `__launch_bounds__(128, 6)` for `R=4` to avoid spills; commit 79c0f9e reports `R2 6 / R4 3` bounds at 1233 µs and `R4 launch_bounds(128,6)` no-spill at 1524 µs (the tuning is non-monotonic; measure `R` and block occupancy together). Pascal tuning guide adds: local memory is cached in L1; if more spills appear when compiling for sm_60, try **increasing** `maxrregcount`, not assuming lower regs is always better.

**Applicability to our engine.** This is the generic decode-GEMV fix for our one-warp/one-block kernels: persistent CTA over row groups with activation conversion amortized, block-pair warp geometry, aligned 16-byte shared loads, next-block register prefetch, and occupancy target. It works for Q4_K/Q5_K/Q8/other GEMV paths and is mostly bit-exact if reduction order is preserved. Expected gain: combined with finding 2, the reported Q5_K kernel is ~1.5×; standalone geometry/persistence/LDS steps are ~5–20% of GEMV kernel time. Must A/B on our exact K/N/shape (our Qwen4 has N=2048, n_ff=512, 256 experts; many small-expert GEMVs where activation conversion/staging is a larger fraction than in 8B dense).

---

### 4. Low-M GEMM: use an outer-product tall-and-skinny kernel instead of cuBLAS for n=2…16

**Evidence:** A for FP32/FP64 on P100; C for FP16/HFMA2 transfer  
**Source:** TSM2X paper, “High-Performance Tall-and-Skinny Matrix-Matrix Multiplication on GPUs”, https://arxiv.org/abs/2002.03258 · https://arxiv.org/html/2002.03258v5

**Mechanism (TSM2R).** Treat weights as a large regular matrix `A` (M_out × K) and the activation/verify matrix as tall-skinny `B` (K × n, n = tokens, 2–16). Each thread owns one output row and keeps **n register accumulators** `C[1:n]`; it walks K once, loading `A[row, k]` and reading `B[k, 1:n]` from a **shared-memory tile**; B is loaded coalesced into shared once per block; A is loaded coalesced and reused across n; explicit loop unrolling and controlled register allocation. P100-tuned parameters from the paper’s model: `t1 = 128` threads/tile of B, `t2 = 4` outputs/thread (`C` tile), `t3 = 4` rows of A per iteration. This is the transpose of a normal inner-product GEMM: one A row × n B columns with n registers, not an M×N tile.

**Measured (paper, P100 16 GB, n = 2, 4, 8, 16):** **1.1×–3.0× speedup (2.15× average) vs cuBLAS** for single and double precision, with **17–47.6% (34.7% avg) memory-bandwidth utilization improvement**. The paper only evaluates FP32/FP64; no half-precision result.

**Applicability to our engine.** Our decode/verify/dFlash2 widths are exactly n ≈ 1–9 (DFlash2 spec8 → up to 9 columns), and our MoE small-expert groups also run with a handful of rows. Our `p100_batch` grouped path uses `cublasHgemmStridedBatched` without split-K; dense QKV/out/head/HC paths are also low-M GEMV/GEMM. A half2/HFMA2 port of TSM2R (n register accumulators, shared activation tile, 128-thread/4-row unroll) could replace or complement cuBLAS for these shapes. Expected gain: potentially **large on the low-M GEMM fraction** (2.15× average in FP32; if our current low-M cuBLAS is similarly suboptimal, decode fixed dense ~13.5 ms could drop meaningfully), but FP16 port and our M/N/K tails are unverified. Start with n=4, n=8, n=9 synthetic shapes (2048×2048, 512×2048, 8192×2048) vs current kernel; watch 48 KB shared-memory cap and occupancy. This is distinct from split-K: split-K increases CTA count at fixed n; TSM2R avoids reloading A and amortizes B across n.

---

### 5. Q6_K 2-byte-aligned blocks: funnel-shift realign / neighbor shuffle + FP16 magic decode

**Evidence:** B/?  
**Sources:**  
- https://github.com/junkgpulab/llama.cpp-p100/commit/6b948bfd3893 (“4B-word realigned loads, FP16 magic decode, R=4”; 83/55/190 µs vs 110/61/212)  
- https://github.com/junkgpulab/llama.cpp-p100/commit/d5d9981aa3d3 (“neighbor shuffle replaces realign loads”; 71/46/162 µs vs 111/61/212)  
- https://github.com/junkgpulab/llama.cpp-p100/blob/p100/ggml/src/ggml-cuda/mmv-p100-v2-q6k.cu

**Mechanism.** A Q6_K block is **210 bytes**, i.e. 2 mod 4 for odd blocks. Every weight read must be a 4-byte word at a 2-byte-aligned address. Naive handling does two `__ldg` per word + funnel shift; the commit instead (a) loads 4-byte words aligned down and uses **`__funnelshift_r`** for odd blocks, or (b) has neighboring lanes **shuffle** the next word so each lane does one load; the kernel takes a warp block pair (16 lanes per block), a lane owns 4 adjacent columns `l..l+3` of one 128-weight half (`ql[l]`, `ql[l+32]`, `qh[l]` words → 16 weights), and decodes with **FP16 magic 1024+q−1056 = q−32** (q6 range), scale applied in FP32 once per 4 weights.

**Measured:** Q6_K microbenchmark 111/61/212 µs (baseline) → 71/46/162 µs (neighbor shuffle, ~1.5×) or 83/55/190 µs (4B realign + magic decode, ~1.3×). Hardware unstated in commit; repo targets P100.

**Applicability to our engine.** Q6_K is costly on P100 (prior per-type GEMV: Q6_K 253 µs/2.29× Q4_1); if Qwen4 keeps Q6_K in hot output-head/MTP/expert tensors, this removes the forced 2-byte alignment penalty. If Q6_K is rare, skip kernel work and prefer lossless repack / quant-mix avoidance. Our `iq_kernels.cu` Q6_K path (`VDR_Q6_K = 1`, `vec_dot_q6_K_q8_1_impl_mmvq`) should be checked for 2-byte loads; any `uint16_t`/byte reads in hot Q6_K code are candidates. Expected gain: Q6_K kernel 1.3–1.6×; overall depends on Q6_K byte share.

---

### 6. int8 KV: keep int8, never materialize FP16; I2F is instruction-neutral on P100; audit V-scale placement

**Evidence:** S/B (SASS analysis and measured cache sizes; V-scale penalty from kernel-level analysis, not a full end-to-end A/B)  
**Source:** Chinese P100 engine `o2606063-cyber/ornith-engine-p100`, `docs/RESULTS.md` §4, `docs/ARCHITECTURE.md`:  
https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/RESULTS.md

**Mechanism and numbers.**

- P100 has `I2F.F32.S8`; on the K scan, converting int8 to float is **one-for-one with `HADD2.F32`**: 132 vs 132 instructions, **0 extra instructions**. Row scale amortizes to ~1 FMUL per 512 elements.
- The value scan is only free if the per-row V scale is folded into the softmax weight. If it remains inside the PV inner loop, that kernel grows **+64%** (about **+15%** for the full attention scan).
- Their int8 KV + scale footprint: 32K 160.6 MiB, 128K 642.5 MiB, **512K 2.51 GiB** vs 5.00 GiB f16.

**Applicability to our engine.** Our QSA uses int8 KV (`engine/src/kernels/cuda/qsa_decode_attn.cu`, `load8_q8`, `v_scale`); do **not** switch to FP16 KV to “simplify” dequant. Audit where `v_scale` is applied:
- If the scale is row-uniform per cell/head, fold it into the softmax probability (`sp[h][c] *= v_scale[c]`) before PV and remove the inner-loop multiply → up to ~15% attention-scan saving.
- If scales are per-64/32-dim groups (our `qsa_decode_attn.cu` line 60/314 uses `d0/KV_Q8_GROUP`), folding into a scalar softmax weight is mathematically impossible; instead keep I2F, amortize scales over the group, and verify V-scale multiply is not recomputed per element. Our current kernel multiplies V per group in the inner loop; compare with a variant that applies `sc` once per group before or after PV where algebra allows. This finding is therefore **conditional**: verify scale granularity before expecting the +15% win.

Also confirms the prior direction: int8 KV is bandwidth-optimal on P100 and needs no FP16 staging; measure the attention stage with scale hoisting as a separate A/B.

---

### 7. Host/PCIe: batch split inputs into one pinned staging transfer; measure wait/plan/upload separately

**Evidence:** C/? (mechanism + transfer overhead on GTX 970/WSL2; P100/Linux delta not measured)  
**Sources:**  
- `sacroferno` patch 05 “sched-h2d-staging”: https://github.com/sacroferno/llama-cpp-nodp4a-opt  
- `junkgpulab` host-pin commit `99dd41bdf29b`: registers host expert ranges in place once, adds per-call wait/plan/upload timing: https://github.com/junkgpulab/llama.cpp-p100/commit/99dd41bdf29b  
- Engine already has `cudaHostRegister(...ReadOnly|Portable)` at `engine/src/hy4flash_gguf/forward.cu:283`, pinned staging in `mgpu/transport_rt.cpp`, chunked async copies in `core/pinned.cu:1640`.

**Mechanism.** `ggml_backend_sched` submits many small host input tensors per split as separate `cudaMemcpyAsync`. Patch 05 copies all host inputs of a split into **one per-backend pinned staging buffer** (ordered by backend event), then submits one DMA instead of many; the WDDM variant uses a compute-stream copy kernel (`k_copy_words`) instead of `cudaMemcpyAsync` because WDDM adds 25–90 µs sync overhead per transfer (this WDDM part does *not* apply to native Linux). The `junkgpulab` patch registers each exact host-expert range once with `cudaHostRegister` (via `ggml_backend_register_host_buffer`) so no extra pinned copy is needed, and records `wait_us`, `plan_us`, `upload_us` per call.

**Applicability to our engine.** Our engine already has in-place registration for `hy4flash` mmap experts and pinned transports, but the CPU prefill share / host-expert cache path may still issue several small transfers per layer/window. Instrument **wait (event/stream), plan (host placement/route), upload (DMA issue)** separately on P100/Linux; our decode budget already shows 2.02 ms CPU-miss wait/copy/combine/gap and 1.34 ms per-layer plan+doorbell. Only if tracing shows many sub-10 KB copies, batch split inputs into one pinned buffer and one transfer. Expected gain: modest on native Linux/P100 (probably low single digits; bigger under WDDM/WSL2 or when many small host splits), and the instrumentation itself can expose if “miss cost” is actually `plan` or `wait`. Do not write the slot map from a second/prefetch stream (prior FreeToken #677 corruption race).

---

### 8. Q4_K/Q5_K GEMM accumulation: half-group folding every 256-weight block (quality ↔ 2.76% cost)

**Evidence:** B (P100, custom engine; measured L2 error vs FP64)  
**Source:** `ornith-engine-p100` `docs/RESULTS.md` §6 and `docs/BUGS.md` E3/E4: https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/RESULTS.md

**Mechanism and numbers.** For Q4_K GEMM (not GEMV), a single FP32 accumulator chain has `L2_rel vs fp64 = 2.918e-6`; per-256-block independent accumulators `1.426e-6`; per-block 4 sub-chains `7.511e-7`; full pairwise tree `4.82e-7`; adopted **half-group folding** `3.458e-7` at **+2.76% cost** (reference: llama.cpp MMQ `7.60e-7`, MMVQ `8.31e-7`). Error scales ~`n^0.28`; deepening beyond 256-block depth gave no further benefit. They emphasize the algebraic gap is larger than the tree depth: materializing per-weight `d*sc*q − dmin*m` is ~6× less accurate than factoring min via dual accumulators (`sumf_d`, `sumf_m`).

**Applicability to our engine.** Our HFMA2 expert/HC paths already use bounded FP16 partials folded to FP32 (similar in spirit); this finding matters for any **Q4_K/Q5_K dequant GEMM** path that still uses one FP32 accumulator (e.g. grouped fallback or new kernels), especially long prefill where output error accumulates. If a quality gate is tight, switch -0.5% ppl class issue into 2.2× lower error for ~3% kernel cost; if quality already passes, do not pay the 3%. Also a caution: compare GEMM to GEMV by error algebra, not bit-identical pattern (3.6% bit-match was used to wrongly reject a +36% optimization).

---

### 9. P100 sustained operation: a single card throttles to 906 MHz and loses ~25% in 25 minutes; power is not the limit

**Evidence:** B (545-run P100 benchmark suite; README summary; raw logs not re-audited here)  
**Source:** `gavinbrow/p100-llm-benchmarks`, “Pascal at the Limit”: https://github.com/gavinbrow/p100-llm-benchmarks · https://gavinbrow.github.io/p100-llm-benchmarks/

**Mechanism and numbers.** Under 25 minutes of load, **one** P100-PCIE card throttles to **906 MHz** and loses **25%**; splitting the same model across both cards loses only **5.5%**. Power never reached the limit: at most **123 W per card of a 250 W allowance**. The passive P100 heatsink in a desktop case is the bottleneck; the benchmark suite also measured long-context fill and sustained decode, where this matters most.

**Applicability to our engine.** If our single P100 is passively cooled, sustained decode/prefill benchmarks (and production throughput) may be 20–25% below short-run numbers after ~20 min. Verify with `nvidia-smi dmon` clocks/temperature during a long run; add shroud/fan or a second active cooler, keep case airflow, consider locking clocks only after cooling is sufficient. Prior reports already recommended cooling to ≤58 °C; this is the quantified downside and is a **free, immediate +20–25% sustained** if our rig is currently throttling. Check before attributing kernel gains/losses to code.

---

### 10. Loader/startup: coalesce contiguous copies (21× loading) and skip CPU-oracle in test harness

**Evidence:** B (custom engine, memcmp-verified)  
**Source:** `ornith-engine-p100` `docs/BUGS.md` A1 and B7: https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/BUGS.md

**Mechanism and numbers.** Loading a 21.7 GB GGUF took **242.3 s** because the loader issued **32,432,584 blocking `cudaMemcpy`** calls (~700 B each, ~7 µs fixed cost each). Coalescing contiguous windows into one copy per window (**31,620 windows / 18.92 GiB**, `memcmp` zero diff) cut it to **11.4 s = 21×**. Also, a CPU reference oracle in the test path cost **149.79 s**; `--gpu-only` reduced a full test process 167 s → 17.5 s (8.6×), with no inference change.

**Applicability to our engine.** Our `core/pinned.cu` already chunks async H2D copies, so the exact 700 B copy bug likely does not apply; still audit `core/native_dense.cpp` (per-tensor `cudaMemcpy` at lines ~706/760/862) and any GGUF loader that copies per row/tensor with a synchronous call. If startup/restart matters (model swap, agent cold start), batch contiguous tensor ranges into large pinned/async transfers and verify with `memcmp`. Expected gain: up to ~20× startup on the ornith shape, **zero token-rate effect**; also adopt their test discipline: use last-step wall (not `total/n`, which swallowed a 90–98 ms fixed cost and produced 24→14 ms/token drift) and single-variable emission ablation, because host-timed fields misattributed 10.7 ms “head” vs real 1.80 ms (3.3×) and 1.39 ms “emb_gather” vs real 0.15 ms.

---

## 2. Extra verified observations (not top 10 but useful)

### 2.1 `ik_llama.cpp` Pascal/Volta stack and the Chinese +88% headline

Chinese media (快科技 via Toutiao, 2026-07-24) reports a developer’s `ik_llama.cpp`-based P100 work: **prefill +88%, decode +30% on a 35B MoE**, supporting P100/P40/V100 and mixed architectures in one machine. This is consistent with the kernel families already summarized in `chinese-research-A/B`; treat the headline as a media summary, not an independent measurement.

The primary `ik_llama.cpp` Pascal/Volta doc adds these concrete routing facts (P100, commit `3dbc2c9f8` + later):
- On sm_60, `MMQ` is never taken (`MIN_CC_DP4A=610`); for n>8 quantized weights go **dequantize to f32 + cuBLAS SGEMM**; FP16 cuBLAS is only cc≥700. This is the opposite of our fp16 GEMM path and explains some community “P100 is slow” reports.
- On sm_60, **FA decode uses `vec_f32`, not the fp16 vec kernel (#2144)**; FA tile for prompt uses `tile_f16` for head 64/128, `tile_f32` for 256; `-cuda fa-fabsum=1` enables bounded FP16 accumulation (prior recommendation).
- CUDA graphs are disabled below Ampere in that backend (`cc < CC_AMPERE`), not a P100 hardware limitation; prior report measured mixed graph results.
- `MMVQ` for up to **16 columns on sm_60 (#2668)** is listed as in-progress — relevant if our DFlash2/spec verify exceeds current multi-column kernel coverage (our engine uses custom HFMA2 paths, so check coverage rather than assume).
- q8_0/iq4_nl/q4_0/f16 KV support differs at decode/prompt; q5_0/q5_1/bf16/f32 KV move some FA nodes to CPU. Our QSA int8 KV is unaffected.

### 2.2 Quant format / unpack cost (P100, 545 runs)

`gavinbrow` measured dense models using only **16–65% of 732 GB/s**, in order of how costly the unpack is. Prefer **Q4_0, Q8_0, MXFP4 or F16**; K- and I-quants of similar size run slower; a Q3_K file **18% smaller than Q4_0 runs 15% slower**; **F16 weights read 1.8× faster than BF16**. Avoid Q3_K; BF16 reads hurt (aligns with pending HC BF16→FP16 `xn16` work in prior B). This corroborates prior per-type ALU-cost findings; do not assume smaller file = faster on P100.

### 2.3 Thermal and split-card data

Same study: `-sm tensor` (layer split? tensor split across 2 cards) gives dense models **+21–44%** from 8B up; empty cache vs full context; single card throttles/loses 25%, two cards lose 5.5%. Also: MTP draft length **2** wins; longer drafts lose; separate draft model slows MoE; q8_0 KV costs **21–42%** at 72k vs f16 (consistent with qr0n’s +17–24% at 49–75k, but our custom int8 QSA is different). `-ub 2048` cuts long cold fills ~25%. `--slot-save-path` reloads 128k in 1–9 s instead of 5–27 min (prompt-cache operational idea).

### 2.4 Ornith P100 engine: numbers worth knowing

- 35B MoE (40 layers, 10 full-attn + 30 delta-net, Q4_K, 2×P100-PCIe-16G): prefill **83.7 → 116.62 tok/s (+39%)** with batch MoE + layer-major; `PROJ=1` batch dense projection **163.60 tok/s** (but quality gate fails on +1.29% tail ppl due to router top-k tie flip: 3168/163,840 positions changed expert id; router gridding “no solution”); decode **12.6 ms/token ≈ 79 tok/s** baseline; 32K 65.1 tok/s, 128K 37.4, 512K ~0.9 (f16 KV). 
- **GQA 8:1 full-attn PV** initially launched only 8 blocks for 56 SMs → 4.4% bandwidth; splitting over ctx gave 32K decode **13.2 → 56.1 tok/s (4.2×)** (our QSA decode already chunks context; check any other GQA attention path).
- **P2P disabled** on their Gen3 x4 link: enabling P2P degraded **10.7×**; cross-card reduction 80×/token (mapped host) 35 µs each. If our engine ever uses 2 P100 on a PCH x4 link, test/disable P2P instead of assuming it helps.
- **Batch delta-net chunked**: numerically as good as autoregressive (1.9e-15 fp64 chunk vs AR), but **17% slower** on their engine due to occupancy (triangular solve grid 16 blocks on 56 SMs = 29% occupancy) — confirming prior GDN finding that instruction/occupancy, not math, dominates.
- Their “BLKFOLD” prefill switch couldn’t ship because of quality gate, not speed: cumulative ppl hid **tail +1.62/+1.94% at 16–24K**; per-block quality evaluation is required.

### 2.5 Pinned host experts / H2D staging in llama.cpp forks

`junkgpulab` adds `GGML_CUDA_REGISTER_HOST=1` to register host MoE expert ranges in place, per-device MoE cache budget `LLAMA_MOE_CACHE_MIB_DEV`, and `LLAMA_MOE_CACHE_STATS=N` wait/plan/upload timings. No measured delta is in the commit; mechanism is verified by code diff. `sacroferno` benchmarks are on GTX 970/WSL2 (53.5→105.6 t/s after no-dp4a matvec + graph + H2D batching + shared staging), **not P100**; treat as mechanism C, not P100 numbers.

### 2.6 Chinese-language content quality warning

Many CSDN/知乎/Toutiao P100 posts are config guides, reposts, or AI-generated summaries (e.g. claims of PXA/PXQN “pipeline cache quantization” without code). We used them only to locate projects or corroborate headlines. The verified technical findings above come from GitHub repos/commits, the arXiv paper, and the primary llama.cpp issue/gist; Chinese repos we used (`ornith-engine-p100`, `klklklibg/p100-patches`) carry real code or measurements and were checked against raw files/commits.

---

## 3. Concrete applicability / next A/B order for our engine

1. **First measure whether our P100 throttles** (finding 9) and fix cooling; otherwise 20–25% drift contaminates every later A/B. Record clocks/temp in the benchmark harness.
2. **Audit quality on sm_60 FP16 arithmetic** (finding 1): generate an FP32-truth KLD base; test FP32 attention/score/reduction paths and cuBLAS compute type. Do not touch HFMA2 expert/HC weight math without per-path A/B. This can improve output quality with no throughput loss.
3. **Q5_K/Q4_K kernel A/B** (findings 2/3): implement magic-1024 pair-decode + odd-group /16 + permuted activation SMEM + `byte_perm` scale + 16B aligned LDS + persistent row groups on the *hot* Q5_K/Q4_K path (start with a copy, not replacement), verify bit-exact or KLD/perplexity, then measure prefill/decode. Target our generic Q5_K (`engine/src/kernels/cuda/iq_kernels.cu` VMMQ/S27) and prefill dequant CTAs.
4. **Low-M GEMM** (finding 4): build an FP16/HFMA2 TSM2R prototype for n=2,4,8,9 shapes and compare against current `cublasHgemmStridedBatched`/GEMV before integrating; target dense QKV/out/head/HC and small expert groups.
5. **Q6_K** (finding 5): count Q6_K bytes in active model; if hot, apply neighbor-shuffle/realign + magic decode; otherwise prefer lossless repack/quant-mix.
6. **int8 KV** (finding 6): confirm scale granularity in `qsa_decode_attn.cu`; if row-uniform per cell, hoist V scale to softmax; if per-group, measure inner-loop scale cost and do not materialize FP16 KV. Keep I2F path.
7. **Host/PCIe** (finding 7): instrument wait/plan/upload; batch only if small-copy count is real; reuse existing `cudaHostRegister` and pinned staging; keep single slot-map writer.
8. **Quality/perf gates** (finding 8): if prefill Q4_K GEMM uses single accumulators, evaluate half-group folding at +2.76% cost; otherwise skip. Always check tail-block ppl, not only cumulative, and natural text prompts (ornith’s synthetic token-ladder false failure).
9. **Startup** (finding 10): audit synchronous per-tensor copies in `native_dense.cpp`/loader; coalesce contiguous ranges; use last-step wall + emission ablation in benchmarks (avoids 20–30% misattribution).

## 4. Claims that remain unverified / conflicting

- The **speed direction of the sm_60 fp16 carveout** conflicts: apollo gist says zero prefill cost/+1.4% decode; Chinese mirror says −1.3% on 35B MoE and −6.6% on Inkling2. Accuracy improvement is consistent (KLD/top-token). Must A/B on our model.
- `junkgpulab` Q4_K/Q5_K/Q6_K commit timings are in commit messages from a P100-targeted repo but the exact hardware/clock/cooling state is not stated in the messages; treat as B/? until re-measured on our P100.
- TSM2R is FP32/FP64 only; the FP16/HFMA2 version is our extrapolation (C), not a measured P100 result.
- Ornith int8-V-scale +64%/+15% is SASS/kernel-level, not an end-to-end A/B; and our QSA per-group V scales may not be foldable.
- `sacroferno` numbers are GTX 970/WSL2, not P100; WDDM kernel-copy patch should be skipped on native Linux.
- Bilibili IDs/titles surfaced through search result pages were not body-verified (Bilibili API/view was challenged).
- Zhihu/WeChat/InfoQ/阿里云/腾讯云/华为云/极术 searches were blocked or returned no P100-kernel-specific material; absence of evidence here is not evidence that no such posts exist.

## 5. Reference URLs

Primary code / measurements:
- https://gist.github.com/apollo-mg/9218d50a209d70a85f033bf182657818
- https://github.com/ggml-org/llama.cpp/issues/25593
- https://github.com/klklklibg/p100-patches
- https://github.com/o2606063-cyber/ornith-engine-p100
- https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/RESULTS.md
- https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/BUGS.md
- https://github.com/o2606063-cyber/ornith-engine-p100/blob/master/docs/ARCHITECTURE.md
- https://github.com/junkgpulab/llama.cpp-p100
- https://github.com/junkgpulab/llama.cpp-p100/blob/p100/docs/P100.md
- https://github.com/junkgpulab/llama.cpp-p100/blob/p100/ggml/src/ggml-cuda/mmv-p100-v2-q5k.cu
- https://github.com/junkgpulab/llama.cpp-p100/blob/p100/ggml/src/ggml-cuda/mmv-p100-v2-q4k.cu
- https://github.com/junkgpulab/llama.cpp-p100/blob/p100/ggml/src/ggml-cuda/mmv-p100-v2-q6k.cu
- https://github.com/sacroferno/llama-cpp-nodp4a-opt
- https://arxiv.org/abs/2002.03258
- https://arxiv.org/html/2002.03258v5
- https://github.com/gavinbrow/p100-llm-benchmarks
- https://gavinbrow.github.io/p100-llm-benchmarks/
- https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/pascal-volta.md
- https://github.com/Bevis-nb/sm60-llama-patch-p100

Chinese-language media / site entries:
- https://www.toutiao.com/article/7666092956713091594/ (快科技: P100 35B +88% prefill/+30% decode, ik_llama-based; media report)
- https://www.bilibili.com/video/BV1B5WU6hEsX/ (search-result title: “78美元双P100跑67 token/s”; not body-verified)
- CSDN search/mirror ecosystem: `so.csdn.net/api/v3/search` (e.g. P100/P104/llama.cpp queries; mostly config/mirror/SEO; body access often 521)
- Juejin search API: `api.juejin.cn/search_api/v1/search` (Qwen4/Strata/V100 content; no new P100 kernel technical material)

Search/access blockers this round: Zhihu (login/captcha), 博客园 找找看 (human verification), InfoQ (451), Bilibili view API (challenge), Sogou Weixin (empty), 阿里云/腾讯云/华为云/极术 (JS-only/404/no P100 kernel material).
