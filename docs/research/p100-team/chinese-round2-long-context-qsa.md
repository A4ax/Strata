# Chinese-language round 2 — long-context attention, QSA / sparse selection, KV offload and P100 (sm_60) kernel research

**Date:** 2026-12-23  
**Scope:** research only; no repo or Terra edits. Target model is the Qwen4 hybrid (`qwen4exp` / `Q4_LITE`): 40 layers, **10 full/QSA layers + 30 GDN recurrent layers**, 16 Q / 2 KV heads × 256 dims, 4 indexer heads / 1 shared key head × 128 dims, micro-block `r=4`, budget 2048 tokens = 512 blocks (tail always included, ≤2051 selected cells).  
**Question:** find concrete algorithms/code/numbers from Chinese-language sources plus primary papers/repos that can move long-context prefill from ~1.0k tok/s at 661k toward **>1.6k at 600k–1M**, and improve long-context decode.  
**Evidence labels:**
- **A** — measured on our P100 in a controlled A/B (internal docs, prior runs).
- **B** — measured on a P100 by another team/fork, or a single P100 run (community).
- **C** — measured on another GPU/architecture; mechanism may transfer, the number does not.

**Bottom line.** The superlinear term is the QSA block scorer: it evaluates every visible pooled block for every query, so prompt work scales as `O(T²/r)` even though core attention is bounded to ≤2051 cells. External QSA/Qwen4 work now has production-shaped fixes for exactly this:
1. compute indexer scores as **batched GEMM** rather than SIMT/scalar scan (SM75 analog: 32.08 ms → 2.75–2.95 ms per 35K-column layer);
2. **fuse exact top-k into the scorer**, streaming scores and never materializing the full score matrix;
3. **per-token gather + GQA-group sharing**, *not* query-tile union (measured union blows up: 2.2% → 49.1% of pools at tile 64);
4. keep only a **pooled block-indexer cache**, quantized, not a raw+pooled 256-dim key per token;
5. for capacity/decode, use host-RAM KV + small GPU LRU and **lossless prefetch** that overlaps host recall with the O(L²) indexer scan.

A realistic expectation is **2–4× on QSA scoring**, **+25–60% at 661k** from the selection package, and a path to ~1.6k at 600k only if combined with 10–20% linear-stage (MoE/GDN/HC) improvement. A 2× scorer alone is ~1.25–1.35k at 661k, not 1.6k. At 1M new-token reads the indexer is an even larger share, so 2–4× scorer + fused top-k is the right lever, but CPU/GPU overlap with offloaded experts must be measured.

---

## 1. What the primary sources and Chinese analyses actually establish

### 1.1 QSA mechanics and the real cost model

Primary: Qwen3.8-Flash-Next technical report, arXiv:2608.30320v1 (2026-08-31), [`arxiv.org/abs/2608.30320`](https://arxiv.org/abs/2608.30320), PDF [`raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf`](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf). Qwen blog: [`qwen.ai/blog?id=qwen3.8-flash-next`](https://qwen.ai/blog?id=qwen3.8-flash-next).

- Indexer: MQA, 4 query heads, 1 shared key head, head dim 128; RMSNorm, partial RoPE on 64/128 dims; keys are mean-pooled over `r=4` **before** the block-start RoPE. Score for query `i`, complete block `b`: `sum_h ReLU(q_i^h · k_b)` (causal: only blocks fully visible). Top-k blocks: `K_B = 2048/4 = 512`, expand to tokens, plus the incomplete tail. Core attention is exact softmax over those ≤2051 cells.
- Cost: `O(T²/r)` indexer work, not linear. Compression ratio `r=4` cuts indexer cost by ~4×, but still leaves a quadratic term. The report's Fig. 6 at 1M context (chunked prefill, last 16K chunk, batch 1) reports GQA dense attention ~195 ms, QSA attention ~30 ms; **the ratio-4 indexer alone is ~15 ms of that 30 ms**. At 64K, indexer is only ~1.6 ms of ~10.3 ms. So at long context **half of the QSA attention module is the indexer**; on P100 (no tensor cores) the indexer share is higher.
- The 7.6× prefill / 4.9× decode is **kernel/module-level**, not end-to-end. It is measured on the last 16K chunk; whole-prefill speedup is lower because early chunks have shorter history. RULER improves (90.08→93.00 at 512K–1M) but MRCR 128K/256K slightly regresses (97.14→95.98, 94.20→93.00). MTP layers are also QSA and reuse selected indices across speculative steps.
- Chinese-language corroboration/analysis:
  - [`news.blueqat.app/zh/post/3574`](https://news.blueqat.app/zh/post/3574) — QSA paper deep read; block-level scoring, internal compression, 1M kernel-level caveat, 4 indexer heads, MTP index reuse.
  - [`blog.csdn.net/v_JULY_v/article/details/155578958`](https://blog.csdn.net/v_JULY_v/article/details/155578958) — DSA vs NSA vs block selection; background on token-level vs block-level.
  - [`llm-infra-atlas.github.io/attention/mechanisms/05_sparse_dsa_frontier/`](https://llm-infra-atlas.github.io/attention/mechanisms/05_sparse_dsa_frontier/) — DSA/QSA/CSA/HCA and CP implications.
  - [`cbphcr.github.io/notes/qwen3.8-flash-next/attention/`](https://cbphcr.github.io/notes/qwen3.8-flash-next/attention/) — explicit caveat that indexer prefill is still `O(n²/r)`; block selection does not shrink stored KV history.
  - [`asterzephyr.xyz/blog/qwen38-next-技术报告深读/`](https://www.asterzephyr.xyz/blog/qwen38-next-%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A%E6%B7%B1%E8%AF%BB/) — quantifies 1M indexer ~15 ms vs QSA total ~25 ms; notes 2,048 is retrieval budget, not KV history size.

### 1.2 Qwen4 / llama.cpp / vLLM cache geometry (Chinese source)

[`zyaochen.github.io/zero-to-llama/23-qwen4-35b-a3b/`](https://zyaochen.github.io/zero-to-llama/23-qwen4-35b-a3b/) gives an unusually concrete source-level layout for Qwen4-35B-A3B:

- 10 QSA layers × 1 MQA index head × **256 dims (128 raw | 128 pooled)** per token cell, data type follows `-ctk`.
- Default F16 raw|pooled indexer cache: **25.00 KiB/tok** total QSA stack, i.e. **5.00 GiB at 1M** for the indexer alone.
- q8_0: indexer **2,720 B/tok = 2.656 GiB at 1M**; q4_0: **1,440 B/tok = 1.406 GiB at 1M**.
- In contrast, vLLM/SGLang's FP8 QSA indexer cache is **~0.31 GiB at 1M** — because they store only the pooled block-key representation (128 dims per 4-token block), not raw+pooled for every token.
- The scoring path reads only the **pooled half**, one 128-dim vector per complete 4-token block: at 1M, `262,144 blocks × 128 dims × 10 layers ≈ 335M elements ≈ 340 MB` in q8. At P100's 585 GB/s read ceiling that is a **~0.58 ms/step** floor just to stream indexer keys; q4 halves it to ~0.29 ms. At 150 tok/s (6.6 ms/token) this is material; at 100 tok/s it is still 3–9% before compute.

### 1.3 Verified external production fixes for Qwen4 QSA

These are the strongest "someone already ran it on Qwen4/QSA" sources found in this round:

- **SM75 (2×RTX 2080 Ti) vLLM QSA:** [`github.com/weicj/vLLM-2080Ti-Definitive/issues/279`](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279), gist [`gist.github.com/cghgoe/56307427b1315fad8ac052eb80877b92`](https://gist.github.com/cghgoe/56307427b1315fad8ac052eb80877b92), PR [`#282`](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/282).
  - Replace Triton FP32-FMA indexer prefill with **cuBLAS FP16 GEMM**: single-layer 35K-column scoring **32.08 ms → 2.75–2.95 ms** (~11×). End-to-end prefill: 4K **+30–36%**, 32K **+67–74%**, 100K **+52%** (2165.7 → 3287.2 tok/s); decode +2.7–5.1%; TTFT −23 to −40%.
  - Native CUDA WMMA sparse attention: 35K chunk 27.73 → 9.16 ms (**3.03×**); head_dim 256, BLOCK_N=32; max_abs_diff ≤3.05e-05; byte-identical output.
  - Independent validation on v0.3.5 (same issue thread): prefill stays nearly flat 4K→100K: **4358 → 4313.7 → 4143.3 tok/s (−4.9%)**, while baseline drops 2760 → 2166 (−21.5%). Deployment caveat: in v0.3.5 the switch defaulted off for some profiles; verify flags are actually enabled.
- **ROCm/Vulkan llama.cpp QSA sparse prefill and chunking:** [`github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/LONG_CONTEXT_QWEN4.md`](https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/LONG_CONTEXT_QWEN4.md).
  - Per-query selection is only 2.2% of pools at ~92K, but tile union explodes: tile 16 = 15.4%, 32 = 28.7%, 64 = 49.1%; 64-cell blocks touched 85%/95%/99%. **Per-token gather** is required.
  - Sparse FA prefill 1024 tokens: at KV 32K, **19,175 → 5,027 µs**; at KV 64K, **40,519 → 5,097 µs** (dense ROCm → sparse D151). End-to-end L5 189K prompt **1345 → 3711 tok/s** (2.76×); decode ~68–71 tok/s. Vulkan sparse prefill 6.4–6.6 ms.
  - **Chunked QSA prefill** (`LLAMA_QSA_CHUNK`, default 1024 tokens): bounds `[n_kv, n_tokens]` mask and `[n_pool, n_tokens]` scores; at 98K with ubatch 4096 it lowered prefill by **~18%** vs an unchunked graph that fit.
  - Indexer cache **K-only** (drop unused V) + q8_0: **960 MiB → 255 MiB at 98K; 2.6 GiB → 0.7 GiB at 256K**.
- **Host-RAM QSA KV + GPU LRU (2×RTX 2080 Ti):** [`github.com/ggml-org/llama.cpp/discussions/34013`](https://github.com/ggml-org/llama.cpp/discussions/34013).
  - Full 10-layer QSA KV in 4 KiB-aligned host RAM, 8192-slot GPU LRU (~65 MiB), `cudaHostRegisterMapped`, zero-split CUDA Graph; 512K q8/q4 host KV = 4.16 GiB.
  - 512K Qwen4-35B IQ3_XXS: stock CUDA 47.58 tok/s coding, 386.6 PP / 47.06 TG at 11K, 23 CPU MoE spills → RAM-KV+GPU-LRU **69.92 tok/s (+47%)**, **986.3 PP (2.55×)**, 67.46 TG (+43%), 704.1 PP / 57.66 TG at 77K, 377.5 PP / 54.00 TG at 214,105 tokens (3/3 needles pass). 1M: **634.0 PP / 55.57 TG** vs stock Vulkan 58.7 PP / 16.30 TG.
  - **Short-context trade-off:** at 64K where stock GPU KV fits with 0 MoE spills, stock prefill is faster (1,692 vs 1,008 tok/s at 11K, −40%) because prefill still packs unique rows on CPU before uploading to GPU.
  - 7/7 backend unit tests bit-exact vs CPU; greedy parity with stock; one ~1 ULP difference from accumulated rows in top-k score order on near-tie logits; pinned host pages cannot swap.

### 1.4 Attention / top-k / KV / GDN sources

- **NVIDIA Chinese blog "共同设计稀疏注意力…"** [`developer.nvidia.cn/blog/co-designing-sparse-attention-for-efficient-long-context-inference/`](https://developer.nvidia.cn/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) — indexer+Top-k is **47% of a DeepSeek-V3.2 prefill layer at 128K**; top-k cost scales with **number of keys scored**, not `k`; 64× larger `k` increases top-k prefill time <2×; decode top-k +1.5× per key doubling; Guess-Verify-Refine top-k 2.1–2.4× faster than radix decode; fusing top-k into indexer avoids writing/reading full logits; block selection with large blocks and shared GQA group is preferred over token-level scatter.
- **Radix / streaming top-k:**
  - [`tilelang-tutorial.huandu.me/37-deepselect-topk/`](https://tilelang-tutorial.huandu.me/37-deepselect-topk/) — DeepSelect one-pass scan-filter-compact; threshold + candidate buffer `k+B2+B`; random/strided block order; `O(k log(N/k))` extra work; radix select twice (high/low 8-bit).
  - [`segmentfault.com/a/1190000047706651`](https://segmentfault.com/a/1190000047706651) — FlagOS/TLE top-k selector; radix passes; batch=1 131K: 0.030 ms vs FlashInfer 0.045, TRT-LLM 1024T 0.049; 262K: 0.038 vs 0.048.
  - FlashInfer PRs: [`#2215`](https://github.com/flashinfer-ai/flashinfer/pull/2215), [`#5889`](https://github.com/flashinfer-ai/flashinfer/pull/5889), CAKE fused scoring+exact top-k [`#5972`](https://github.com/flashinfer-ai/flashinfer/pull/5972) (SM100/103/107).
  - CAKE numbers (Blackwell, tensor cores; **algorithmic ceiling, not P100**): T=16,231, Tkv=268,757, K=2048, exact scoring + deterministic top-k, 3.5–5.8 ms; 20× over trainer pipeline; 8–24× over best existing full-exact composition; workspace 37–53 MiB; no `[T,Tkv]` materialization.
- **KV int8 and hybrid precision:**
  - LMDeploy Chinese docs [`lmdeploy.readthedocs.io/zh-cn/latest/quantization/kv_quant.html`](https://lmdeploy.readthedocs.io/zh-cn/latest/quantization/kv_quant.html) — INT8 KV nearly lossless; 2× KV blocks; RPS +27% int8, +39% int4 on llama2-7b.
  - MSModelSlim per-channel INT8 [`msmodelslim.readthedocs.io/zh-cn/latest/zh/knowledge_base/quantization_mode/kv_cache_quantization/term_kv_cache_perchannel/`](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/knowledge_base/quantization_mode/kv_cache_quantization/term_kv_cache_perchannel/) — per-channel scale, symmetric/asymmetric; FA support requirements.
  - 霍墨墨 blog [`hd9568.github.io/blog/inference-kv-cache-quantization/`](https://hd9568.github.io/blog/inference-kv-cache-quantization/) — byte arithmetic, scale granularity, fused dequant must not materialize FP16 KV; per-token-head scale overhead ~3.125% for D128.
  - HyQuant (SJTU/Tencent, EMNLP 2026) [`aclanthology.org/2026.emnlp-main.1705.pdf`](https://aclanthology.org/2026.emnlp-main.1705.pdf) — hybrid low-bit bulk + full-precision vertical-line tokens and local window; fused dequant+attention; **1.32–3.58× decode-kernel speedup, 1.04–1.17× end-to-end**.
  - P100-specific warning: qr0n fork measured **f16 KV +24.1% long-context decode vs q8_0 KV** (16.85→20.92 tok/s at 74,919 tokens) because llama.cpp's q8 K dot uses emulated `dp4a` while f16 uses HFMA2. Our QSA kernel is a custom HFMA2 path, so this is a design warning, not a verdict: store int8, but dequant to half2/HFMA2 in registers; never use emulated int8 dot.
- **Pascal attention / HFMA2 / cuBLAS:**
  - [`github.com/qr0n/flash-attention-p100`](https://github.com/qr0n/flash-attention-p100) — from-scratch FA2 forward/backward for P100; 3.1–3.9× vs torch SDPA training step; measured 15.79 TF/s packed half2, 607 GB/s read; 48 KB shared-memory cap; head dim 64/128 only; `__hfma2` is +13% in dV/dK contraction but catastrophic in backward outer products.
  - [`github.com/ikawrakow/ik_llama.cpp/discussions/2143`](https://github.com/ikawrakow/ik_llama.cpp/discussions/2143), PR [`#2510`](https://github.com/ikawrakow/ik_llama.cpp/pull/2510) — FABsum bounded fp16 accumulation on P100: flush `P·V` every 16 keys and `K·Q` every 8 half2; softmax stats FP32. At 32k: same-top 98.73% vs stock 95.89%; max KLD 2.8 vs 19.6; speed 663 vs 678 tok/s (−2.2% vs stock), 582 fp32 tile (FABsum +14%). Applies only to tile_f16 D=64/128, not head_dim 256; mechanism must be implemented in our D=256 QSA kernel and gated.
  - S3 retile: stages K/V as half2 in shared memory, smem 36,992→28,800 B, second block per SM; exact fp32-class accuracy, +4.9% at 32k.
  - [`github.com/qr0n/p100-llama-cpp`](https://github.com/qr0n/p100-llama-cpp), [`github.com/shinbunbun/llama-cpp-p100-patches`](https://github.com/shinbunbun/llama-cpp-p100-patches) — cuBLAS-GEMM flash attention **+23.6% pp2048 at 32K depth**; GQA-6 tile; f16 KV +24% decode; chunked F16 KV scratch 80K 360→104 MiB, 262K 1,152→192 MiB; QSA sparse gather + pad compute buffer 12,910→1,976 MiB at 262K/ubatch 6144, prefill −7.0%.
  - [`cnblogs.com/boydfd/p/18606571`](https://www.cnblogs.com/boydfd/p/18606571) — Chinese Pascal vLLM optimization: `cublasHgemm` fell to slow `maxwell_hgemm` (~197 GFLOP/s vs 9.3 TF SGEMM); `cublasGemmEx(..., CUBLAS_COMPUTE_32F, ...)` cut profile 134 s→3 s. Lesson: A/B cuBLAS API/compute type on P100; don't assume `cublasHgemm` picks the best Pascal kernel.
  - [`leetcuda.readthedocs.io/en/latest/cute-zhihu/reed-isa-06-bitwise-logic.html`](https://leetcuda.readthedocs.io/en/latest/cute-zhihu/reed-isa-06-bitwise-logic.html), [`cnblogs.com/wujianming-110117/p/15037868.html`](https://www.cnblogs.com/wujianming-110117/p/15037868.html) — SASS bit/logic instruction behavior and per-arch throughput; HFMA2/FFMA issue-rate relation, PRMT/LOP3 are distinct paths; internal P100 behavior: PRMT/shift half-rate vs LOP3/HFMA2 full-rate on sm_60, so count them double in hot loops.
- **Speculative long-context:**
  - FreeLong primary paper: "Far, Not Just Long: What Limits Long-Context Speculative Decoding", arXiv:2612.03576, [`arxiv.org/abs/2612.03576`](https://arxiv.org/abs/2612.03576). 12 drafters (EAGLE-3, DFlash, DSpark); distance to needed text matters more than total length in 30/36 pairs; FreeLong builds 2K working set (512 recent + target-selected sentences + hot copies), renumbers positions, drafter reads 2K, target verifies full input; acceptance **1.8–2.6×** on RULER, **1.2–2.6×** AgentLongBench; decode **1.6–5.5×** vs target alone, **2.0–6.6×** AgentLongBench; **1.2–2.3×** faster than original drafter.
  - Chinese explainer: [`kongchang.com/articles/chang-shang-xia-wen-tou-ji-jie-ma-ping-jing-ju-chi-er-fei-chang-du`](https://kongchang.com/articles/chang-shang-xia-wen-tou-ji-jie-ma-ping-jing-ju-chi-er-fei-chang-du); [`inkeast.github.io/MessageDaily/posts/2026-12-04-freelong-proximity-law-paper-reading/`](https://inkeast.github.io/MessageDaily/posts/2026-12-04-freelong-proximity-law-paper-reading/).
  - Kimi-K3 DSpark acceptance cliff: [`huggingface.co/Inferact/Kimi-K3-DSpark/discussions/2`](https://huggingface.co/Inferact/Kimi-K3-DSpark/discussions/2) — 39.42% at 7K, 36.90% at 27K, 30.31% at 107K, **2.27% at 196K**, 0.86% at 229K; Block5 checkpoint (3 full-attention MLA layers, block size 5) restores 29–49% through 384K. Decode +99.7% at 128K, but old checkpoint −26.8% at 256K.
  - Chinese DFlash2/DSpark comparison: [`blog.yinxuanwu.com/article/speculative-decoding-block-diffusion`](https://blog.yinxuanwu.com/article/speculative-decoding-block-diffusion) — DFlash2 K=8 acceptance length 4.40 vs DSpark 3.75 at C1; K=8 sweet spot; acceptance curve flattens; optimal K shrinks under concurrency. [`juejin.cn/post/7667933354080960550`](https://juejin.cn/post/7667933354080960550) — speculative acceptance with random data can collapse to ~1 token/step; use real workloads.
- **GDN / linear attention:**
  - Qwen official FlashQLA blog [`qwen.ai/blog?id=flashqla`](https://qwen.ai/blog?id=flashqla), GitHub [`QwenLM/FlashQLA`](https://github.com/QwenLM/FlashQLA), Chinese 知乎 [`zhuanlan.zhihu.com/p/2032898276207350901`](https://zhuanlan.zhihu.com/p/2032898276207350901), AICon Chinese write-up [`coderliang.com/posts/9733b61c-0067-4211-bbb8-21b8eaf538fd`](https://coderliang.com/posts/9733b61c-0067-4211-bbb8-21b8eaf538fd).
  - Chunkwise WY/UT, chunk=64; within-chunk parallel matmuls, inter-chunk state serial; 2–3× forward / 2× backward vs FLA on Hopper; gate-decay warmup: 60–80% of linear heads have alpha not ≡1, 6–8 chunks warmup enough; auto intra-card CP when `batch*heads` small.
  - Chinese explainer [`syt-nju.github.io/files/visual-reading/qwen35-gated-deltanet/`](https://syt-nju.github.io/files/visual-reading/qwen35-gated-deltanet/), [`zyaochen.github.io/zero-to-gpu/30-linear-attention/`](https://zyaochen.github.io/zero-to-gpu/30-linear-attention/), [`training-alignment.github.io/training-alignment-handbook/zh/3-kernels/linear-attention/`](https://training-alignment.github.io/training-alignment-handbook/zh/3-kernels/linear-attention/).
  - Lattice chunked GDN prefill PR: [`github.com/ohdearquant/lattice/pull/235`](https://github.com/ohdearquant/lattice/pull/235) — C=32 chunked WY scan, 1.55–1.65× prefill across 145–1009 tokens, argmax parity.

---

## 2. Top 10 actionable findings

Ranked by expected impact on the long-context prefill curve and decode, with P100-specific implementation notes. Gains overlap; do not sum percentages.

| # | Finding | Primary URL(s) | Mechanism | Expected gain on P100 (estimate) | Evidence |
|---:|---|---|---|---|---|
| 1 | **GEMM-ify QSA indexer prefill scoring** | [SM75 issue #279](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279), [QSA report](https://arxiv.org/abs/2608.30320), [NVIDIA CN](https://developer.nvidia.cn/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) | Indexer is batch matmul `Q[queries] × K[blocks]`; current P100 SIMT tile runs 1.6–2.6 TF/s vs ~16 TF/s HFMA2; SM75 cuBLAS FP16 cut 35K-column layer 32.08→2.75–2.95 ms | **2–4× scorer** (SM75's 11× includes tensor cores; P100 ceiling is HFMA2); at 661k selection share ~34%→ save ~50–65% of selection time. Combined with #2–#4, **+25–60% at 661k**; at 1M read 2–4× if not CPU-floor limited | C/B + internal A |
| 2 | **Chunk QSA prefill + fuse exact streaming top-k** | [rdna D151/D159](https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/LONG_CONTEXT_QWEN4.md), [DeepSelect](https://tilelang-tutorial.huandu.me/37-deepselect-topk/), [CAKE PR #5972](https://github.com/flashinfer-ai/flashinfer/pull/5972), [NVIDIA CN](https://developer.nvidia.cn/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) | Chunk selection/attention to bound `[n_kv,n_q]` mask and `[n_block,n_q]` scores; stream score tiles into threshold+radix top-k with candidate buffer `k+B2+B`, never write full logits; chunk 1024 vs unchunked lowered prefill 18% at 98K | **+5–18% at 98K–661k** by avoiding mask/score materialization and memory traffic; top-k itself 1.5–2.5× if currently a large share; frees hundreds of MiB | C/B |
| 3 | **Per-token gather + GQA-group sharing; do NOT tile-union** | [rdna](https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/LONG_CONTEXT_QWEN4.md), [CompactAttention](https://arxiv.org/abs/2605.16839), internal 02/10 | Each query selects 2.2% of pools at 92K; union over 16/32/64-query tiles grows 15.4/28.7/49.1%; per-token gather one CTA per (token, KV head), all 8 query heads of that KV head share list; compact to uint32 indices; co-derive 4-token blocks | **1.3–2× attention**; P100 PATTN was 43.3→30.8 ms/layer bit-exact (~29% faster at 26K); external sparse vs dense 3.8–8× kernel, end-to-end 2.76× at 189K. **+3–5% overall at 30K and similar fraction at long context** | B/C + internal A |
| 4 | **Compact/quantize QSA indexer cache: pooled-only, q8/q4** | [zyaochen ch23](https://zyaochen.github.io/zero-to-llama/23-qwen4-35b-a3b/), [rdna](https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/LONG_CONTEXT_QWEN4.md), [Tsukabe](https://github.com/ggml-org/llama.cpp/discussions/34013) | Scoring reads only 128-dim pooled key per 4-token block, but llama.cpp stores 256 dims (raw|pooled) per token cell; pooled-only is ~1/8 the bytes; q8/q4 halves/quarters scan; drop unused V tensor | Free **~1.3–2.3 GiB at 1M** in VRAM/host; at 1M decode indexer scan floor drops 0.58→0.29 ms (q4); **+5–15% decode at 1M**; prefill fewer bytes/coalescing; enables more expert slots | B/C + internal A |
| 5 | **Host-RAM KV + GPU LRU / zero-split graph** | [Tsukabe #34013](https://github.com/ggml-org/llama.cpp/discussions/34013), [SGLang/Tair 掘金](https://juejin.cn/post/7598081541563727912), [vLLM Ascend CN](https://docs.vllm.ai/projects/ascend/zh-cn/v0.27.1rc/developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.html) | Full KV in 4 KiB-aligned host RAM; GPU keeps 8192-slot LRU (~65 MiB), zero CPU graph splits; only selected cells miss; SGLang DSA 128K 8GB→200MB, batch 5×, throughput 2–3×; top-k overlap 80–90% enables incremental diff | Current engine already has 10.31 GiB int8 host KV/20,480 resident cells; additional LRU/indexer compaction/zero-split could give **+10–30% decode at 256K–1M** where misses/splits matter; prefill GPU gather is open follow-up. Not for <128K where GPU KV fits | B/C + internal A |
| 6 | **ECHO-style lossless prefetch + radix/EMA threshold** | [ECHO OSDI'26 CN](https://marsggbo.github.io/blog/2026/20260729-echo/), [ECHO repo](https://github.com/sjtu-zhao-lab/ECHO), [SGLang/Tair](https://juejin.cn/post/7598081541563727912) | Indexer scan has O(L) time while recall is ≤k; prefetch selected cells while indexer computes, using per-layer EMA threshold of k-th score (α=0.5), top-p-like filter + radix histogram; guaranteed recall after indexer fills true top-k; graph-friendly metadata | Hides host recall behind indexer; ECHO 8×H20: 2.15–4.12× throughput, offload overhead 0.28% decode, prefetch 1.29–1.51× at hit 0.5/0.9. On P100 PCIe is 4–5× slower; expected **+5–15% decode at 1M** when LRU misses are material; **0** on low-miss/short context | C |
| 7 | **P100 attention kernel: FABsum, S3 retile, cuBLAS-GEMM, GQA folding** | [qr0n FA-P100](https://github.com/qr0n/flash-attention-p100), [FABsum #2143/#2510](https://github.com/ikawrakow/ik_llama.cpp/discussions/2143), [qr0n P100 fork](https://github.com/qr0n/p100-llama-cpp), [cnblogs Pascal vLLM](https://www.cnblogs.com/boydfd/p/18606571) | Bound FP16 accumulation every 8/16 terms with FP32 fold; stage K/V as half2 to cut smem and get 2 CTAs/SM; cuBLAS HGEMM for dense tails; fold all query heads per KV head (GQA 8:1) | **+10–25% attention**; FABsum +24% vs fp32 at 32k with KLD 19.6→2.8; cuBLAS-GEMM attention +23.6% at 32K; GQA-6 +26% at head 256; S3 retile +4.9%; **+2–5% overall** at 30K and similar at long context | B/A |
| 8 | **KV int8 with fused HFMA2 dequant + hybrid high-precision sinks/window** | [LMDeploy CN](https://lmdeploy.readthedocs.io/zh-cn/latest/quantization/kv_quant.html), [HyQuant](https://aclanthology.org/2026.emnlp-main.1705.pdf), [霍墨墨](https://hd9568.github.io/blog/inference-kv-cache-quantization/), [qr0n warning](https://github.com/qr0n/p100-llama-cpp) | Keep int8 storage, dequantize to half2 inside the attention tile, never materialize FP16 KV; keep recent 512 tokens + sinks/vertical lines FP32/FP16; indexer cache q8/q4 | Main KV already int8; incremental: 2× capacity already, indexer q4 adds 4×; **1.04–1.17× e2e / 1.32–3.58× decode kernel** external; on P100 fused dequant/HFMA2 avoids emulated int8 dot. Expected **+5–15% long decode**, not 2× TPOT | B/C + internal A |
| 9 | **Long-context speculative: FreeLong 2K working set + QSA/MTP index reuse + acceptance gate** | [FreeLong arXiv](https://arxiv.org/abs/2612.03576), [Chinese explainer](https://kongchang.com/articles/chang-shang-xia-wen-tou-ji-jie-ma-ping-jing-ju-chi-er-fei-chang-du), [Kimi DSpark cliff](https://huggingface.co/Inferact/Kimi-K3-DSpark/discussions/2), [DFlash2/DSpark CN](https://blog.yinxuanwu.com/article/speculative-decoding-block-diffusion) | Drafters fail when needed text is farther than effective range (often 2K–4K), not merely because input is long; target selects 2K working set, renumbers positions so it is near; target verifies full context; reuse QSA selected blocks across MTP steps; adaptive K; disable spec if acceptance <40% | FreeLong: acceptance **1.8–2.6×**, decode **1.6–5.5× vs target alone**, **1.2–2.3× vs original drafter** on 32K–128K. On Qwen4 MTP, effect unknown because QSA MTP already reuses indices; expected **+10–40% decode** if acceptance cliff exists at 64K–661K, **0–10%** if already high | C + internal B |
| 10 | **GDN chunkwise WY/parallel prefill + gate-decay warmup** | [FlashQLA](https://qwen.ai/blog?id=flashqla), [GitHub](https://github.com/QwenLM/FlashQLA), [知乎](https://zhuanlan.zhihu.com/p/2032898276207350901), [coderliang](https://coderliang.com/posts/9733b61c-0067-4211-bbb8-21b8eaf538fd), [lattice #235](https://github.com/ohdearquant/lattice/pull/235) | Chunk=64 WY/UT: triangular solve, W/U, chunk state; sequential depth L/C; gate decay gives sliding window; 6–8 chunk warmup for parallel sub-sequences; HFMA2 matrix chunks instead of serial FP32 rank-1 | Internal GDN recurrence 989 ms at 25K (6.6%) at 2.46 TF/s; chunked HFMA2 could ~2× recurrence, **+2–5% prefill at 30K/661K**; linear not superlinear; helps linear floor. External 2–3× is H200 tensor-core; P100 transfer smaller | C/B + internal A |

---

### Finding 1 — GEMM-ify QSA block scoring (highest long-context leverage)

**What the external work did.** The SM75 vLLM patch treats the prefill indexer as a GEMM: `Q` for a query tile × compressed block `K` matrix, with a fused/causal epilogue. It replaced Triton's scalar FP32-FMA path (SM75 could not emit MMA) with cuBLAS FP16 GEMM. Single-layer 35K-column scoring dropped from 32.08 ms to 2.75–2.95 ms. The attention patch used native WMMA m8n32k16 (BLOCK_N=32 at head dim 256), 27.73→9.16 ms, output aligned to Triton within 3.05e-5. End-to-end at 100K prefill rose 2165.7→3287.2 tok/s (+51.8%), and an independent v0.3.5 run showed prefill staying flat 4358→4143 tok/s from 4K to 100K while the baseline fell 2760→2166.

**P100 translation.** Do not expect 11×. The P100 has no tensor cores; cuBLAS HGEMM uses HFMA2 at ~12–16 TF/s (internal dense GEMMs measure 13.3–16.3 TF/s), while the current QSA scorer runs at ~1.6–2.6 TF/s (internal 04/10). That is **5–8× theoretical headroom** if the scorer is truly compute/instruction-bound; a realistic target is **2–4×** after accounting for gather, masking, top-k, and tile overhead. The SM75 result is still decisive evidence that the scoring shape is a GEMM, not a scalar scan.

**Implementation notes (sm_60):**
- Keep a query batch (`m.sel_batch` currently 256) and tile blocks in 128 columns. Preconvert pooled indexer keys to `half2` once per layer/chunk (currently every CTA reloads FP32 and converts; at 661K this is large redundant traffic). Use a persistent `half2` key buffer with contiguous block-major layout.
- Use cuBLAS `cublasGemmEx` with FP16 inputs and FP32 accumulate (or `cublasHgemm` only after A/B; the cnblogs Pascal vLLM case shows `cublasHgemm` can pick a slow Maxwell path). **CUDA 12.4.1** is the known-good P100 toolkit for this cluster; a previous P100 report saw NaN from cuBLAS 12.8 FP16 HGEMM at long context, so gate cuBLAS version or fall back to FP32 GEMM/custom HFMA2.
- Alternatively, custom HFMA2 GEMM tile: current `block_scores_simt2_hfma2` is `<32,128>` REG 227, 1 CTA/SM, 16896 B smem, 64 half2 acc/thread, 16 HFMA2 per LDS.128; `<32,64>` or `<16,64>` reduce regs to 138/92; `<16,64>` fits 2 CTAs/SM naturally (REG 92, STACK 0, 8704 B smem) but halves query reuse; `<32,64>` with `__launch_bounds__(256,2)` can reach REG 128, STACK 0, 2 CTAs/SM. Internal compiler study estimates 10–25% on scorer from 2-CTA occupancy alone; treat `<32,64>`/`<16,64>` as A/B arms.
- The 32×128 tile currently writes score arrays then runs top-k; for long context, fuse score tiles into the top-k stream (Finding 2) so the GEMM epilogue does not write a 165K-column FP32 row per query (at 661K × 256 queries, score matrix is ~169M floats = 676 MB per chunk).
- Causality: for a query tile of 256, all blocks fully before the last query are visible to all queries except the last partial block; process by query chunks so triangular masking is simple. Avoid scoring blocks after the last query of the chunk; use a per-query active bound or mask per query.
- Accuracy: pooled keys are already normalized and rotated; converting to FP16 changes dot bits. Gate with selection agreement vs FP32 (block-ID overlap per query, not just logits), needle recall at 32K/128K/256K/661K/1M, and forced-token KL. If FP16 keys change top-k too much, use FP16 only for GEMM but FP32 rescore for the top ~1024 candidates (see Finding 2).

**Expected effect on the 661k/1M curve:** at 661K, derived selection work is ~559 TFLOP; at 2.6 TF/s that is ~215 s of a 634 s prefill (~34%). At 3× scorer (7.8 TF/s) selection falls to ~72 s → total ~491 s → ~1,346 tok/s; at 4× → 54 s → ~473 s → ~1,397 tok/s (before linear-stage improvements). At 1M new-token reads, selection is an even larger fraction; the same multiplier applies directly to the indexer portion, but the CPU/GPU expert-transfer floor must be measured.

---

### Finding 2 — Chunk selection/attention and fuse exact streaming top-k

**Why.** The scorer naturally produces scores in `[queries × blocks]` tiles. If you materialize the whole score row/matrix and then run a separate top-k pass, you pay HBM write + read and lose the chance to skip low scores. The NVIDIA Chinese blog quantifies: indexer+top-k was 47% of DeepSeek-V3.2 prefill layer at 128K; top-k cost grows ~1.7× prefill / ~1.5× decode per doubling of keys scored; increasing `k` 64× only raises top-k time <2×. It recommends **fusing top-k into the indexer** and reusing last-step results in decode (Guess-Verify-Refine: 2.1–2.4× faster than radix in decode). External QSA implementations already chunk prefill to bound masks/scores: `LLAMA_QSA_CHUNK=1024` lowered prefill 18% at 98K vs unchunked graph. CAKE (Blackwell) demonstrates that fused scoring + exact deterministic top-k can avoid materializing `[T,Tkv]` entirely and run ~20× faster than a chunked-score→topk→gather→rescore→sort pipeline; the mechanism is architecture-independent, only the constants are Blackwell.

**Algorithm for P100 (prefill):**
1. Choose query chunk `Qc` (e.g. 256 or 512; current production uses 256, external uses 1024). For each block tile of `Bc` (128 or 256) pooled keys, compute score tile with GEMM (Finding 1).
2. Maintain per-query running threshold `T_q` and a candidate buffer of `k + B2 + B` entries (`k=512` blocks, `B/B2=1024` gives 2048 entries = 8 KiB ids + 8 KiB fp32 scores at 512 = 16 KiB). In shared memory this fits 48 KB, alongside histogram (256×2 ints = 2 KB) and a score tile.
3. For each score tile: append candidates with `score > T_q`; when buffer length ≥ `k + B2`, compact with radix select to `k`, update `T_q` to the k-th largest. At the end, final radix select. This is DeepSelect's scan-filter-compact; total reads once, extra work `O(k log(N/k))`, no full sort. For QSA block scores, `k=512`.
4. **Exact tie semantics:** keep the same tie rule as the existing kernel (check 04 doc: ascending index for ties) and reproduce it in radix passes; external CAKE uses score-desc, id-desc; do not blindly copy. Use a deterministic compare key `(score_bits, ~index)` packed into 64 bits or handle ties in final census.
5. **Adversarial/monotonic input:** DeepSelect requires randomized/strided block order to avoid threshold staying low; with causal query tiles and contiguous block order, an input whose scores increase with block index could make the buffer overgrow. Process block tiles in a bit-reversed/strided order within the visible range, or seed `T_q` from a small sample of blocks (e.g. last 1024) before the main scan. Since all visible blocks are independent for scoring, order is free; mask only the incomplete tail.
6. For prefill, one CTA per query row for top-k (256 queries → 256 CTAs; 56 SMs = ~4.6 waves) is fine; for decode one row, use multi-CTA per row (radix histogram in shared per CTA, global merge) or the existing multi-CTA threshold path. P100 lacks cluster/DSMEM, so multi-CTA needs atomics/global histogram or a two-kernel reduce; do not copy TLE cluster code directly.

**Expected:** For a 661K prompt, top-k compares ~165K scores per query per layer; if implemented in the same kernel as the GEMM epilogue, score reads and writes disappear and top-k ALU can overlap with score tile loads. Expect 1.5–2.5× on the top-k sub-stage and 5–15% on total select when top-k is a large share; the bigger win is eliminating the 256 MiB-class `sel_scores` buffer and avoiding OOM/spill at 1M. Validate bit-identical selected IDs vs reference on random and adversarial scores (ties, monotonic, all-equal, negatives).

---

### Finding 3 — Per-token selected-cell gather + GQA sharing; do not union query tiles

**Measured truth from the ROCm QSA work.** At ~92K positions (23,040 visible pools), each query picks 2.2% of pools (512/23,040). Union over query tiles:
- tile 16: 15.4% of pools; 85% of 64-cell blocks touched
- tile 32: 28.7%; 95%
- tile 64: 49.1%; 99%

Mask-skipping or attending over the union saves almost nothing because the union quickly approaches dense. This is a direct counter to a naive "query tiling shares KV" optimization for QSA: per-query selections differ enough that unioning across queries destroys sparsity. CompactAttention's Q-block union (arXiv:2605.16839) is appropriate for general chunked-prefill block-sparse patterns whose masks correlate; it is not free for QSA's trained per-query selection (and its measured 2.79× is for general masks, not QSA).

**What to share instead.** All query heads of the same KV head share the query token's selection (QSA selection is per token, shared across heads). Our local geometry is 16 Q / 2 KV heads, i.e. **8 query heads per KV head**. One workgroup per `(token, KV_head)` should:
- compact the 512 selected block IDs to a sorted/ascending list of ≤2051 cell IDs (uint32 cell IDs; 512×4 B = 2 KB per query; block ID in 1M/4=262144 needs 18 bits);
- load the 4-cell blocks for all 8 query heads once; process K/V in tiles (e.g. 32 or 64 cells) with online softmax; split-K for decode;
- coalesce adjacent selected blocks into runs when possible; reduces address/descriptor overhead;
- keep per-query softmax order or use a parity gate if reordering changes summation. Internal QSA attn is issue/memory bound at 6.3 TF/s; external sparse prefill 5.1 ms vs dense 40.5 ms at 64K (8×) includes dense reading 8× more bytes; our sparse path starts from the right sparsity, so gain is from better gather/reuse, not from skipping more cells.

**Implementation notes (sm_60):**
- 48 KB shared-memory cap; for head_dim 256 and 8 query heads, a tile of 64 cells × K/V int8 plus scales may exceed smem; use 32-cell tiles and stage K/V as half2 after dequant; keep query heads in registers; assign one warp per 2 heads or split head dim across warps; 2 CTAs/SM if regs ≤128.
- Do not materialize an FP16 KV copy for the whole cache; read int8 blocks, dequantize in registers to half2, use HFMA2 dot and FP32/FABsum accumulation. Finding 7 and 8 compose here.
- P100 PATTN evidence: internal 10 says the bit-exact `qsa_pattn.cu` author measured 43.3→30.8 ms per QSA layer at 26K (~29% faster) with `STRATA_PATTN_SM60=1`; currently disabled in production. This is the lowest-risk first step (enable after `qsa_pattn_parity`). Then replace query-by-query decode-chunk loop with the `(token, KV_head)` gather kernel.
- Decode: one token, 2 KV heads; split-K over selected 2051 cells (e.g. 8 splits), combine partials in FP32; keep partials in L2 (4 MB) as existing `qsa_attn_sm60.cuh` does; reuse selected block list across MTP draft/verify steps.

**Expected:** Attention is 1,372 ms / 9.1% at 25.7K (internal). PATTN alone gives ~29% of that (~2.6% overall at 30K); per-token gather plus GQA sharing could reach 1.3–2× attention, **+3–5% overall at 30K and similar fraction at 661K/1M**. At 1M, selected KV read is ~21 MB/query if all 2051 cells × 10 layers × 2 heads × (K+V) × 256 B; at 585 GB/s that is 36 µs, so the kernel should be issue/dequant bound, not HBM bound, if resident. If cells are in host RAM, see Finding 5/6.

---

### Finding 4 — Compact and quantize the indexer cache (pooled-only, q8/q4, K-only)

**Source facts.** `zyaochen` ch23: llama.cpp stores raw|pooled 256 dims for every token cell (128 raw + 128 pooled per layer, 10 layers). At 1M:
- F16 raw|pooled: 5.00 GiB
- q8_0 raw|pooled: 2.656 GiB
- q4_0 raw|pooled: 1.406 GiB
- vLLM/SGLang FP8 indexer: ~0.31 GiB (pooled block keys only)
- Scoring reads only pooled 128 dims per complete 4-token block: 340 MB q8 across 10 layers at 1M.

The ROCm doc measured K-only + q8 indexer cache: 960→255 MiB at 98K, 2.6→0.7 GiB at 256K. The 2×2080 Ti RAM-KV work measured asymmetric indexer quantization: 1,360→720 MiB at 512K, 2,720→1,440 MiB at 1M (−47.1%) by decoupling indexer type from main KV type.

**Why it matters on P100.** The indexer scan is a major long-context decode term after KV offload: 340 MB/step at 1M is 0.58 ms at 585 GB/s, before compute. With 150 tok/s (6.6 ms/step), it is ~9% of wall time just for HBM read. Indexer compute at 1M: 262,144 blocks ×4 heads×128×2 FLOP =268M FLOP per layer; ×10 layers =2.68 GFLOP per decode token. At 2.6 TF/s =1.03 ms; at 16 TF/s=0.17 ms. So indexer compute + memory is ~1.6 ms/token at current scorer rate, i.e. ~24% of 6.6 ms at 150 tok/s. Compacting to q4 halves memory; GEMM/cache-friendly layout + faster scorer cuts compute; combined could save ~1–1.3 ms/token → **+15–25% decode at 1M** (if other stages unchanged). This is a top decode lever, and it frees VRAM for experts/KV.

**Implementation notes:**
- Allocate pooled block cache as `[layers][n_blocks][128]`, contiguous per block, interleaved or layer-major; not 256-dim per token. Raw key ring only for current incomplete block(s) and any prefix-edit recompute path; when a block completes, compute pooled key and discard raw unless a checkpoint/snapshot requires it. If prefix editing/rollback must support arbitrary earlier blocks, store raw in a separate q4/q8 side cache or recompute from main K if available; make this policy explicit.
- Quantize pooled cache q8_0 first (per-block or per-64-group scale). q4_0 next; q4 may change block selection; gate by block-ID overlap vs FP32 reference (e.g. require ≥99% top-512 overlap and 100% needle recall at 256K–1M). If q4 degrades, keep q8 pooled (still 8× smaller than raw|pooled F16? pooled q8 is 1/8 of raw|pooled q8 in dims; check exact scale overhead).
- Drop unused V tensor for indexer (K-only) as rdna did; this alone halves indexer memory if current code allocates V.
- Fuse dequant+q4/q8 dot into the HFMA2 scorer: load packed bytes, expand to half2 via LOP3/LUT (full-rate on GP100), multiply with half2 q, FP32 fold every 32 dims or FABsum. Avoid `dp4a` (not available) and avoid `PRMT`/shift-heavy unpack in hot loop (half-rate on sm_60).
- On decode, read only pooled keys; keep indexer key cache resident in VRAM; if VRAM pressure forces indexer to host, the decode step will be PCIe-bound (340 MB at 12.5 GB/s = 27 ms), so never offload indexer keys; offload main KV only.

---

### Finding 5 — Host-RAM KV + GPU LRU (and what our engine already has)

**External design.** Tsukabe's branch keeps all 10-layer QSA KV in 4 KiB-aligned host RAM and an 8192-slot GPU LRU (~65 MiB). CUDA imports host buffers with `cudaHostRegisterMapped`; decode is a fixed sequence of `SET_ROWS` → QSA_KV_CACHE planner (prefix-sum + second-chance clock eviction) → miss copy (128-bit vector) → mask → `flash_attn_ext_rows` over ≤2051 rows. Fixed grid/no host sync allows 100% CUDA Graph replay. Hit rates 83–96% at 214K–512K; 512K Qwen4 35B coding decode +47%, prefill 2.55×, with 0 CPU MoE spills vs 23; 1M 634 PP / 55.57 TG. Short-context prefill is 40% slower because it still packs unique rows on CPU before upload.

**Current P100 state.** Our engine already has `--kv int8 --kv-resident 20480`, ~10.31 GiB int8 KV in pinned host RAM, `STRATA_KV_PREFETCH`, `STRATA_KV_STREAM_FAST`, and a resident/LRU mechanism. Actionable deltas:
1. **GPU-side LRU over selected cells** with second-chance clock and per-layer/per-request hit-rate instrumentation. External hit rate 83–96%; internal logs mention 77.4% of block reads hit VRAM at 1M. If ours is lower, tune resident set or eviction.
2. **Indexer cache compaction** (Finding 4) so indexer stays fully in VRAM even at 1M; main KV can be host-backed.
3. **Zero-split CUDA graph** for decode: verify QSA KV-cache/LRU/copy/mask steps are inside the graph with fixed shapes and no host syncs. External fixed grid + no host sync gave 100% graph reuse and 0.28% decode offload overhead in ECHO; Tsukabe achieved zero QSA CPU graph splits.
4. **GPU prefill gather from mapped host** — external author lists this as an open follow-up; current prefill packs unique rows on CPU before upload, causing the 40% short-context slowdown and likely hurting long prefill. A GPU gather kernel reading selected cells directly from mapped host memory could remove CPU pack, but P100 PCIe Gen3 x16 H2D ~12.5 GB/s means prefill can only stream a limited working set per chunk. Use query chunking (Finding 2), only gather selected cells per query chunk; if union across chunk is large, per-token gather from host may be too random—measure.
5. **Pinned host memory caution:** `cudaHostRegisterMapped` pins pages non-swappably. P100 host has ~62 GiB (internal); at 1M full KV 10.3 GiB + Engram 21.76 GB + experts 20 GiB is tight. Keep only needed KV layers on host or compress main KV to q4 (10.3→5.1 GiB), but quality/dequant cost; gate. 4 KiB alignment required; WSL2 may fail registration (external report).

**Expected:** If decode at 256K–1M already streams host KV with prefetch, incremental gain is likely **+5–15%** from better LRU/compaction and fewer graph splits, not the external +47% (which compares to a stock build spilling 23 MoE experts due to VRAM already full). If resident set is too small or hit rate low, upside **+10–30% decode** and potentially **+20–100% prefill in VRAM-starved cases**. Instrument misses/copies/splits before claiming.

---

### Finding 6 — ECHO-style lossless prefetch and radix/EMA threshold

**Mechanism.** ECHO (OSDI'26, SJTU + Huawei; Chinese analysis at marsggbo) observes: the indexer computes `O(L²)` scores (decode scans all L keys) while recall transfers at most `k` (≤2048) KV entries; indexer and PCIe recall use different resources and can overlap. Exact top-k has a global dependency: you do not know which k entries to fetch until all scores are computed. ECHO breaks this with:
- per-layer **EMA prediction of the k-th largest score**: `s_hat[t+1] = α s_hat[t] + (1-α) s_t`, α=0.5; threshold is layer-specific because layers have very different score magnitudes.
- while the indexer streams scores, prefetch any token whose score exceeds the predicted threshold (a top-p-like filter), capped by a global prefetch budget. This may over-fetch or under-fetch, but prefetch only decides *when* to copy, not *what* is selected; after the indexer finishes, a guaranteed recall fetches any true top-k miss. Final selection is exact/lossless.
- Inter-query prefetch for prefill: process query chunks sequentially; while block i scores, prefetch block i-1's selected cells. It uses an approximate top-k via an 8-bit 256-bin radix histogram, shifting all scores by the EMA-predicted threshold so the threshold bin sits in the fine part of the histogram. Prefetch is capped proportionally to context length; guaranteed recall fills the rest.
- Graph-friendly cache manager: all metadata on GPU, allocate/free/recall/evict in-graph, no host sync; offload only decode (prefill disables offload because per-query top-k union across a prefill batch can touch all history and PCIe writes compete with recall).

**External numbers (H20, 64 GB/s PCIe Gen5):** 8×H20 serving DeepSeek-V3.2-Exp 4-bit, host pool 1.8M tokens, GPU pool 200K. Generation throughput **2.15× vs SGLang, 4.12× when GPU pool compressed to 110K**; effective batch 102 vs 28 vs 1.5. TTFT +7.9%, ITL +2.7–27.8% (light load pays more), end-to-end +15.9–19.2% at low request rate, ≤7.2% at ≥0.3, <4.6% at high load. Offload overhead measured **0.28% of decode step** (1.15 ms of 409.8 ms); prefetch microbench at hit 0.5 gives 1.29×, at 0.9 gives 1.51×; end-to-end prefetch ≤4% because MoE dominates 70% and hit rate already 0.97–0.99. Inter-query prefill prefetch ≤1.1× (random-selection model; real queries overlap more).

**P100 translation.** On P100, PCIe Gen3 x16 H2D is ~12.5 GB/s internal (vs H20 64 GB/s), so recall is 4–5× more expensive per byte. At 1M, selected KV per decode query is ~21 MB if all 2051 cells ×10 layers ×2 KV heads ×(K+V) ×256 dims ×1 B (int8). All-miss host recall: 21 MB / 12.5 GB/s = **1.68 ms**. At 100 tok/s (10 ms step) that is 17%; at 150 tok/s (6.6 ms) it is 25%. With an 80–90% LRU hit rate, host miss bytes 2–4 MB → 0.17–0.34 ms; prefetch can hide this behind the indexer scan (0.58 ms memory + compute ~1 ms). So the mechanism is worth implementing **only if LRU hit rate is high enough and misses are not already hidden by `STRATA_KV_PREFETCH`**; expected **+5–15% decode at 1M** in the best case, less if MoE/expert misses dominate. Do not expect ECHO's 2–4× throughput on single-user P100; ECHO's gain is batch capacity on an 8-GPU H20 server.

**Implementation notes (sm_60):**
- Reuse existing indexer scan: per layer maintain `threshold_ema` of the k-th selected score (k=512 blocks for QSA, not 2048 tokens). Predict next step's threshold; during score/scan, for any block/cell above `threshold - margin` and not resident, issue async H2D copy of its main KV int8 cells. Cap total prefetch bytes by `prefetch_budget = λ * (estimated indexer scan time * PCIe bandwidth)`.
- At end of scan, compute exact top-512; fetch any missing selected cells (guaranteed recall) with priority; only then run sparse attention. Prefetch does not alter selection IDs.
- Radix histogram: 8-bit bins, 256 counts, two ping-pong buffers in shared/global; shift scores by `threshold_ema` before binning to shrink the threshold bin (ECHO Fig. 15). On P100 use uint32 float-order mapping; avoid 64-bit division; histogram in shared (2 KB) per CTA.
- Overlap: copy stream on a second stream or use `cp.async`? P100 has no `cp.async`; use `cudaMemcpyAsync` on a copy stream plus event, or issue vectorized `LDG` from mapped host in a dedicated warp while other warps score. The latter avoids kernel-launch overhead and works in CUDA Graphs; but L2/TLB behavior of `LDG` from mapped host is PCIe-latency bound—measure. ECHO uses a dedicated copy kernel; P100 can use a 2-warp copy kernel per layer.
- Graph constraints: fixed grid, no host sync, fixed buffer addresses; bucket request lengths/selected counts; eviction decisions must be device-side (second-chance clock) with no `.item()`. Our engine already graphs decode; verify QSA KV path is graph-safe. Do not use CUDA graphs in prefill for this (piecewise/breakable graph only).
- Avoid offloading during prefill: ECHO turns off prefill offload because a prefill chunk's union of top-k across many queries can touch most history; our per-token gather + chunking (Findings 2/3) should keep KV resident in VRAM during prefill if possible, or stream per layer with prefetch.

---

### Finding 7 — P100 attention kernel: FABsum, S3 retile, cuBLAS-GEMM, GQA folding

**Facts.** P100 (GP100, sm_60): no tensor cores, no `cp.async`, no `ldmatrix`, no `DP4A`; full-rate packed FP16 `HFMA2` (~16 TF/s measured, 18.7 peak), HBM2 read ~585–607 GB/s, 48 KB shared-memory cap per block, 64K regs/SM, 56 SMs. Measured `__hfma2` is ~4× emulated int8 dot (15.8 vs 3.95 TOP/s). P100 is **not** a generic Pascal (P40/GTX1080 sm_61 has DP4A and quarter-rate FP16).

**External P100 results:**
- `qr0n/flash-attention-p100`: from-scratch FA2 forward/backward; 3.1–3.9× vs torch SDPA training step; 15.79 TF/s; head dim 64/128 only; no decode KV cache. Lesson: `__hfma2` is +13% in dV/dK contraction but catastrophic in backward outer products (cancellation); decide per matmul.
- FABsum (`ik_llama` #2143/#2510): stock fp16 tile accumulates `kqsum`, `P·V`, and `K·Q` in fp16; error grows with context. FABsum keeps softmax stats FP32 and folds fp16 partials into FP32 every 16 keys for P·V and every 8 half2 along head dim for K·Q. At 32K on P100: same-top vs fp32 **98.73% vs 95.89%**; max KLD **2.8 vs 19.6**; throughput **663 vs 678 tok/s** stock (−2.2%), vs **582** exact fp32 tile (+14%). Scope: tile_f16 D=64/128 only; D=256 routes to vec path and is untouched.
- S3 retile: stages K/V as half2 in shared memory, smem 36,992→28,800 B, lets a second block fit per SM; exact-fp32 accuracy, +4.9% at 32K.
- cuBLAS-GEMM attention (Kmic, in `qr0n/p100-llama-cpp`): **+23.6% pp2048 at 32K depth** on CUDA 12.4; on other cuBLAS versions fp32 fallback +3.4%. cuBLAS 12.8 fp16 HGEMM produced NaN in long prefills; fp32 was clean. Use CUDA 12.4.1 or fp32 fallback with `GGML_CUDA_FA_GEMM_PREC` pattern.
- GQA-6/GQA folding: folding all query heads per KV head improved head_dim 256 GQA by **+26%** (Mrinohk); our geometry is 8 Q heads per KV head (16Q/2KV), so an 8-head fold is natural.
- Occupancy microarchitecture: 2 CTAs/SM with ≤128 regs and ≤~24 KB smem per CTA; 8 warps/CTA = 2 warps/scheduler. Avoid >64 regs/thread if 1024-thread CTA; for 256-thread CTAs 128 regs allows 2 CTAs. PRMT/shift half-rate on sm_60 per internal measurements; prefer LOP3/HFMA2/LUT.

**P100 implementation notes:**
- Apply bounded accumulation to our `qsa_attn_sm60.cuh` and any D=256 HFMA2 attention kernel: softmax max/sum FP32; `Q·K` dot in half2 with FP32 fold every 8 half2 (or every 32–64 head dims), `P·V` half2 partial with FP32 fold every 16 cells; keep output accumulators FP32. This matches FABsum's bounded-error construction; verify D=256 parity/KL/needle.
- Stage K/V as half2 in shared memory where possible (S3 retile) to cut smem and raise occupancy; for int8 KV, dequant to half2 on load (Finding 8) and stage half2 tiles.
- Use cuBLAS HGEMM for dense attention/complete-block tails or when selection is dense (context ≤2055; current QSA dense fallback). For sparse selected cells, cuBLAS isn't directly applicable unless you pack selected cells; custom HFMA2 gather is better.
- Fold all 8 query heads per KV head in one CTA for our 16Q/2KV geometry; each query head has its own softmax stats, but K/V load and dequant/address decode are shared. In decode, 2 KV heads → 2 CTAs or split-K over cells; in prefill, one CTA per (token, KV head).
- Keep `__launch_bounds__` explicit; avoid spills; use `-Xptxas -v --warn-on-spills`; CUDA 12.4.1, `-arch=sm_60`; don't compile with FTZ if using subnormal HFMA2 tricks; check clocks/thermals.

**Expected:** +10–25% on QSA attention from bounded HFMA2 + occupancy + GQA folding; internal attention is 9.1% at 25.7K, so ~+1–2.5% overall at 30K, similar fraction at long context; combined with gather (Finding 3) could reach 1.3–2× attention. Quality may improve vs stock fp16 drift (KLD 19.6→2.8 at 32K in external D128; D256 must be measured).

---

### Finding 8 — KV int8 with fused HFMA2 dequant + hybrid high-precision sinks/window

**Facts.** Main KV is already int8 in our engine (10.31 GiB at 1M; q8_0 main KV ~10.625 GiB, q4_0 ~5.625 GiB). External:
- LMDeploy: int8 per-head/per-token asymmetric; almost lossless; 2× KV blocks; RPS +27% int8, +39% int4 on llama2-7b. int4 slightly lossy.
- 霍墨墨: scale granularity per-tensor/per-head/per-token/per-token-head; per-token-head scale overhead ~3.125% for D128 (2×4 B / (2×128 B)); for D256 ~1.56%. Fused dequant must happen in registers/shared, never materialize FP16 KV.
- HyQuant (EMNLP 2026): low-bit bulk + full-precision vertical-line tokens and local window; fused dequant+attention; **1.32–3.58× decode-kernel speedup, 1.04–1.17× end-to-end** across Llama-3.1-8B, Qwen3-8B/32B, GLM-4-9B; near-lossless.
- P100 warning: qr0n measured f16 KV +24.1% decode vs q8_0 at 74,919 tokens because llama.cpp q8 K dot uses emulated DP4A while f16 uses HFMA2. Our QSA kernel uses custom HFMA2 already, so int8 KV should dequant to half2 then HFMA2; do not call an int8 dot.

**Implementation notes:**
- Keep int8 storage (or q4 for indexer only), with per-head or per-64-group scales; store scales in a small array (per token/head; overhead ~1.6–3% at D256). Use symmetric int8 to avoid zero-point; if asymmetric, fold zero-point into an offset term.
- Dequant path: load 4 or 8 int8 bytes; unpack with `LOP3`/LUT (full-rate) to half2; multiply by scale; immediately HFMA2 into acc; FP32 fold every 8/16; never write FP16 buffer. For q4 indexer, 4-bit nibble unpack + table/LOP3; avoid PRMT-heavy chains.
- Hybrid precision: keep the first N sink cells (e.g. 4–16) and recent 512 cells FP16/FP32, plus high-score “vertical line” tokens if identified; quantize the rest. For QSA, selected cells are top-512 blocks; recent tail is always included; keep tail FP16 for accuracy. HyQuant's vertical-line insight may not map directly to QSA (indexer already selects important cells), but recent tail and sinks are cheap.
- Decode/verify: int8 KV saves bandwidth; on P100 compute is emulated, but dequant+HFMA2 is 4× faster than emulated int8 dot. Measure per-element instruction count; target <2 extra instructions per element.
- Quality gates: forced-token KL vs FP32/FP16 baseline, held-out PPL, needle recall 64K/256K/1M, greedy parity where expected. Indexer cache q4 needs selection overlap gate separately (Finding 4).

**Expected:** Main KV capacity already 2×; indexer q8/q4 adds 4–8× indexer cache reduction. Fused dequant/HFMA2 can give **+5–15% long-context decode** vs a path that materializes FP16 or uses emulated int8 dot; external 1.04–1.17× e2e matches this range. Not a 2× TPOT win because MoE/other layers dominate P100 decode.

---

### Finding 9 — Long-context speculative decoding: FreeLong 2K working set + QSA/MTP reuse + acceptance gate

**Proximity law (FreeLong, arXiv:2612.03576).** Across 12 drafters (EAGLE-3, DFlash, DSpark for Qwen3-4B/8B/14B, Qwen3.5/3.6 DFlash), acceptance length collapses when the text the drafter needs lies farther back than its effective range R (training length × attention window; often 2K–4K), more than when the input merely gets longer (30/36 pairs). FreeLong:
- target model uses 4 semantic retrieval heads (from one layer) to score input tokens by attention from recent output tokens; selects whole sentences to fill a 2K working set (always 512 most recent tokens + highest-scoring sentences + hot copies of top 3 sentences);
- renumbers working-set positions from 0 to 2K, preserving intra-sentence distances; drafter reads only 2K tokens; target verifies draft tokens against the full original context (lossless output);
- results: acceptance **1.8–2.6×** on RULER, **1.2–2.6×** on AgentLongBench; decode **1.6–5.5×** vs target alone on RULER, **2.0–6.6×** on AgentLongBench, **1.2–2.3×** faster than original drafter; needle tasks 2.1–3.0×.
- Kimi-K3 DSpark: acceptance 30.3% at 107K → **2.27% at 196K** → 0.86% at 229K; Block5 checkpoint (3 full-attention MLA layers, block size 5, trained fix) keeps 29–49% through 384K; old checkpoint decode +99.7% at 128K but −26.8% at 256K. So acceptance cliff is real, architecture/training dependent, and can be fixed by giving the drafter full-attention long-range layers or by input placement (FreeLong).

**For Qwen4 MTP/DFlash2 on P100:**
- QSA MTP layers already reuse selected indices across MTP steps (QSA paper). The remaining gap may be the drafter's effective range/training length, not the target's selected set. Test acceptance at 32K/64K/128K/256K/661K on real prose/code/agent prompts (not random; random collapses acceptance, Chinese 掘金 article).
- FreeLong-style placement can be approximated using the target's QSA pooled scores or semantic retrieval heads: choose 2K cells/sentences (512 recent + top-scoring distant blocks/sentences) and renumber positions for the draft model. Since the target still verifies full context, output is lossless.
- Reuse QSA selected block lists for draft/verify tokens; keep draft KV on the same 2K working set; avoid full-context draft attention (draft KV/cost grows with context in strong independent drafters; LongSpec/compressed draft KV literature shows 70% draft memory reduction with compressed memory). In our MTP, draft layers are small; full-context attention may still be cheap, but at 1M the indexer/attention scan matters.
- Adaptive K/draft length: external DFlash2 K=8 acceptance 4.40 vs DSpark 3.75 at C1; K curve flattens; under concurrency optimal K shrinks. If acceptance ≤40%, speculative decoding can be net-negative (Chinese 知乎 RTX 5080 report: ≥40% needed; internal 09 notes acceptance binned 56.6→148.2 tok/s). Disable/limit spec when measured acceptance is low.
- Target verify rows fixed 8 (`STRATA_WINDOW_MAX_T=8`); keep buckets for all widths; avoid padded rows poisoning GDN (bug in P100 fork: zero unused verify columns; `0 * NaN` poisoned recurrent state).

**Expected:** If current long-context acceptance is high (internal 1M request decode 150.7 tok/s suggests decent acceptance), FreeLong placement may add **0–10%**; if acceptance cliff exists at 64K–661K (as in Kimi DSpark), recovering it can add **+10–40% decode**. Must measure acceptance before build. QSA MTP index reuse is already present, so prioritize (a) acceptance instrumentation by context length and (b) draft working-set placement experiment over rewriting the drafter.

---

### Finding 10 — GDN chunkwise WY/parallel prefill + gate-decay warmup

**Facts.** FlashQLA/Qwen blog: GDN chunked prefill forward has 4 steps: (1) `A_i = (I + StrictLower(diag(β_i) Γ_i K_i K_i^T))^-1`; (2) `W_i = A_i diag(β_i) diag(γ_i) K_i`, `U_i = A_i diag(β_i) V_i`; (3) `V_i' = U_i - W_i S_i`, `S_{i+1} = γ_{i,C-1} S_i + K_i^T diag(γ_{i,C-1}/γ_i) V_i'`; (4) output. Chunk C=64; within-chunk matmuls are parallel, inter-chunk state is serial, depth L/C. Gate decay property: α_i ∈ (0,1); 60–80% of linear heads have gate non-constant; influence decays exponentially; 6–8 chunks warmup suffice for piecewise warm-start with zero initial state. FlashQLA: fused kernels, intra-card auto CP when `batch*heads` small/TP, 2–3× forward / 2× backward vs FLA on H200. Lattice PR: C=32 chunked WY scan, 1.55–1.65× prefill on Qwen3.5-0.8B (Apple), logit parity max_abs_diff ≤1.2e-4, 0 argmax flips.

**P100 reality.** Internal profile at 25.7K: GDN recurrence 989 ms (6.6% of prefill) at **2.46 TF/s** vs 16 TF/s roof; 30 GDN layers, state S=128, HK=16, HV=32. Serial FP32 rank-1 recurrence is low utilization. GDN is linear in context, not the superlinear QSA problem, but it is part of the 419 s linear floor at 661K. Chunked WY replaces per-token rank-1 with small (C×C, C×S) matrix multiplies; on P100 no tensor cores, but HFMA2 can still beat scalar FP32 if the triangular solve/extra work is amortized. External 2–3× is H200 tensor-core; P100 transfer likely smaller, maybe 1.5–2× GDN recurrence.

**Implementation notes:**
- Current code gates chunked GDN to Volta (`cc==70`); extend to sm_60 or implement an HFMA2 chunk path. Use C=32 or 64; `A_i` triangular inverse/solve can be done with forward substitution in shared memory (C×C small); W/U and output use HFMA2 GEMM tiles. Keep state and accumulators FP32; fold half2 partials every 8/16.
- Gate-decay warmup for parallelism: for heads with α not ≡1, split the sequence into chunks that can start from zero state + W warmup chunks; compute final state correction only where needed. For exactness, use `gdn_harness` FP64 oracle and compare logits; warmup is approximate, so only if quality gate allows. Auto CP can use idle SMs when batch*heads is small; our model has 16/32 heads, 56 SMs; long sequence chunks provide parallelism even for one request.
- Fuse state-aware operations: internal B already found 480 fewer launches and +9.1% decode from GDN fusions; chunked prefill saves 0.3–0.5 s at 30K if 2× recurrence. Keep rollback/state snapshot semantics; current GDN state F32 62.8 MiB/slot; truncating state for parallel chunks needs snapshot management.
- Quality gate: WY changes sum order; require logits within agreed tolerance (external ≤1.2e-4 for chunked vs serial, 0 argmax flips), needle recall 64K–1M, no regression on code/math; if chunked is slower or inaccurate at C=64 on P100, try C=16/32 or keep serial per-token HFMA2 with 4 state columns/warp (internal B +3.8% prefill).

**Expected:** +2–5% prefill at 30K/661K from GDN recurrence 1.5–2× (989 ms→~500–660 ms at 25.7K); constant share at long context, so it helps the linear floor but does not change the O(T²) shape. Decode GDN is 1.19 ms / 4.3% at short context; chunking is prefill-oriented; maybe small decode gain from fusions.

---

## 3. Integration math: what it takes to reach >1.6k at 600k–1M

**Baseline (internal, measured):**
- 30K: 1,669–1,682 tok/s; 661K: 1,042.9 tok/s (633.9 s); 1M-context read of 18,473 new tokens: 990.8 tok/s (18.64 s), then decode 150.7 tok/s.
- 25.7K stage profile: 15.075 s total; QSA select 519 ms (3.4%); QSA attention 1,372 ms (9.1%); GDN recurrence 989 ms (6.6%); MoE gate/up 2,884 ms + down 1,350 ms + dequant 308 ms + combine 104 ms = 4,646 ms (30.8%); GDN projections 3,332 ms (22.1%); QSA proj 1,054 ms (7.0%); HC 2,015 ms (13.4%); router/shared 573 ms; PLE 180 ms.
- Derived selection work at 661K: `blocks ≈ T/4 = 165,268`; per query-layer FLOPs = `blocks × 4 idx heads × 128 dim × 2 = 1024 × blocks`; sum over queries/layers ≈ `1280 T²` FLOPs ≈ 559 TFLOP. At 2.6 TF/s ≈ 215 s; at 1.6 TF/s ≈ 349 s. Actual split must be measured with `qsa_select_bench` at 661K/1M; `ideal` full-batch throughput may differ from 25K.
- At 1M read (18,473 queries, avg ~250K blocks): scoring ≈ 48 TFLOP; at 2.6 TF/s ≈ 18.5 s, which is essentially the 18.64 s measured — implying either selection is nearly all of that window (and other stages overlap on CPU/other streams) or the effective rate is higher than 2.6. Need stage profile to resolve.

**Arithmetic scenarios at 661K (assume linear rest = 419 s, selection = 215 s):**

| Scenario | Selection speedup | Selection time | Linear rest | Total | Tok/s |
|---|---:|---:|---:|---:|---:|
| Baseline | 1× | 215 s | 419 s | 634 s | 1,043 |
| Scorer only | 2× | 108 s | 419 s | 527 s | 1,255 |
| Scorer only | 3× | 72 s | 419 s | 491 s | 1,346 |
| Scorer only | 4× | 54 s | 419 s | 473 s | 1,397 |
| Scorer 4× + linear −10% | 4× | 54 s | 377 s | 431 s | 1,534 |
| Scorer 4× + linear −15% | 4× | 54 s | 356 s | 410 s | **1,612** |
| Scorer 4× + linear −20% | 4× | 54 s | 335 s | 389 s | 1,699 |
| Scorer 5× + linear −10% | 5× | 43 s | 377 s | 420 s | 1,574 |
| Scorer 5× + linear −15% | 5× | 43 s | 356 s | 399 s | 1,658 |

**Conclusion:** At 661K, reaching >1.6k requires **both** a ≥4× effective scorer (GEMM + fused top-k + pooled cache) **and** a ~15% reduction in linear stages (MoE pipeline, GDN, HC, attention) — or a 5× scorer + 15% linear. At 600K, selection is ~176 s and linear rest ~380 s; 4× scorer (44 s) + 15% linear (323 s) = 367 s → 1,635 tok/s. So 600K is feasible with the same package; 661K is at the edge. At 1M new-token reads, the same selection multiplier plus linear improvements should roughly **2–3× the read throughput** if selection is indeed the dominant term, but CPU/GPU overlap with expert transfer must be profiled; don't promise >1.6k at 1M without measuring.

**What linear-stage gains are available:**
- Internal roadmap 10: MoE prefill pipeline +3–7% at 30K; GDN chunk + HC +3–5%; attention +2–4%; combined +8–15% at 30K, which is below the ~15% needed at 661K unless some gains scale with context (attention, GDN, QSA attention). External P100 forks report bigger prefill gains from MoE/HFMA2 fusions and persistent kernels (Mrinohk 1.75–2.08× prompt; shinbunbun 40K fresh prefill 431→177 s, −58.8% with 32–46 patches) but those are full-stack forks and include scheduler/options, not single isolated changes. A ~15–20% linear reduction at 661K is plausible with MoE pipeline + GDN + attention + HC, but must be measured; it is not guaranteed by QSA work alone.
- If CPU prefill share is already overlapping nonresident experts with GPU selection, reducing selection time may expose CPU/expert transfer as the new floor; at 1M the 18.64 s window may be max(selection, CPU expert path). Instrument both.

---

## 4. What is verified, what is not, and what to reject

### 4.1 Verification notes per major claim
- **QSA paper 7.6×/4.9×**: kernel-level, last 16K chunk, unspecified hardware, not end-to-end. Use as evidence that block-level indexer is cheaper than token-level, not as P100 prediction.
- **SM75 issue #279**: measured on 2×RTX 2080 Ti with tensor cores; 11× cuBLAS indexer speedup is **not** transferable to P100 (no tensor cores). Mechanism (GEMM scoring) transfers; independent v0.3.5 validation shows prefill flat 4K→100K (−4.9%) vs baseline −21.5%; switch default-off caveat documented in issue comments. Baseline commit chain includes qwen-flash/runtime.patch; not directly a P100 patch.
- **rdna D151/D159**: AMD RDNA4/ROCm and Vulkan, not P100. Union blowup percentages (2.2%→15.4/28.7/49.1%) are measured on Qwen4-35B at ~92K; per-token gather conclusion is structural and strong. Kernel times (5.1 ms sparse prefill at 64K) use WMMA on RDNA4; P100 has no WMMA, so numbers don't transfer, but the gather/compact design does.
- **Tsukabe #34013**: 2×RTX 2080 Ti 22 GiB, PCIe Gen3 x16+x4, 32 GiB host RAM. Host pinned memory non-swappable; WSL2 registration failures reported by a user; short-context prefill −40% when GPU KV fits. Do not apply blindly to our engine which already has host KV; verify resident count/hit rate/splits.
- **ECHO**: 8×H20, 96 GB HBM, PCIe Gen5 64 GB/s, DeepSeek-V3.2-Exp 4-bit; host pool 1.8M tokens/1000GB; throughput gains are batch-capacity gains. Laptop/single-user P100 with PCIe Gen3 12.5 GB/s won't see 2–4×; prefetch can only hide recall behind indexer scan. End-to-end ITL can worsen +2.7–27.8% under light load.
- **FABsum/S3/cuBLAS**: P100 measurements but external scopes differ (D=64/128; our QSA head dim 256). cuBLAS 12.8 fp16 HGEMM NaN on one P100; CUDA 12.4.1 known good. Always quality gate.
- **KV int8**: main KV already int8; external RPS gains are mostly capacity/batch. On P100, int8 compute is emulated; only storage should be int8, compute via HFMA2 dequant. q4 indexer is more aggressive; top-k selection can change.
- **FreeLong**: 12 drafters on Qwen3-4B/8B/14B and Qwen3.5/3.6; not Qwen4 MTP. QSA MTP already reuses selected indices, so FreeLong may be partially redundant; effect unknown, must A/B acceptance at 64K–661K. Output lossless (target verifies full context).
- **GDN FlashQLA**: H200 tensor cores; 2–3× not transferable to P100. P100 internal GDN recurrence is only 6.6% at 25.7K and linear in context; chunking likely +2–5% overall.

### 4.2 Ideas to reject or deprioritize for QSA on P100
- **Query-tile union of selected KV cells**: measured union blows up (tile 64 touches 49.1% of pools vs 2.2% per query); mask-skipping saves almost nothing. Only share selection across query heads of the same KV head (8 heads) and reuse within a token, not across neighboring tokens.
- **Token-level scatter for core attention**: QSA selects 4-token blocks; NVIDIA blog notes token-level selection scatters KV and two queries rarely share fetches. Keep block-level selection and gather 4-cell blocks contiguously.
- **Emulated int8 dot / DP4A on P100**: GP100 has no DP4A; emulated int8 is ~4× slower than HFMA2. Store int8, dequant to half2, use HFMA2.
- **FP16 unbounded accumulation in long attention**: stock fp16 32K KLD 19.6 vs FABsum 2.8; at 1M context, drift would be worse. Use FP32 softmax stats and bounded folds.
- **Persistent megakernel / CUDA Graphs as first move**: internal/community P100 reports show graphs can be neutral/negative when already GPU-busy; our engine already graphs decode. Fix scorer/top-k/gather first; graph only if launch-bound.
- **Unconditional Q4 indexer cache**: q4 may change top-k selection; gate with block-ID overlap/needle. q8 pooled-only is the safe first step.
- **QSA prefill offload**: union of per-query selections across a prefill batch can touch most history; ECHO disables offload in prefill for this reason. Keep prefill KV resident or stream per layer/chunk; use host offload for decode.

---

## 5. Recommended build order / gates

1. **Measure the 661K/1M stage split** (`STRATA_PREFILL_TIMING=1`, `qsa_select_bench` at 32K/128K/256K/661K/1M, `STRATA_SEL_OVERLAP`, LRU hit/miss/splits). Without score vs top-k vs attention split, stop.
2. **Bit-exact wins first**: enable `STRATA_PATTN_SM60=1` after `qsa_pattn_parity`; fix `block_topk_reg_kernel<33>` spill by specializing `PER`; extend `STRATA_TOPK_ACTIVE_ANY` default to sm_60. These are low risk and already measured partially.
3. **Scorer GEMM + fused top-k prototype** (Findings 1/2): start with preconverted half2 pooled keys + cuBLAS HGEMM on query batch 256, block tiles 128; keep existing top-k as reference; then fuse streaming threshold/radix top-k; gate selected-ID parity and speed at 661K.
4. **Per-token gather + GQA kernel** (Finding 3): `(token, KV_head)` CTA, 8 query heads share list, compact block/cell indices, int8 dequant to half2; benchmark vs PATTN.
5. **Indexer cache compaction** (Finding 4): K-only, pooled block-major, q8; measure VRAM and decode indexer scan; then q4 with selection-overlap gate.
6. **P100 attention microkernel** (Finding 7/8): FABsum bounded folds, 2-CTA occupancy, GQA folding, fused int8→half2 dequant; quality gate D=256.
7. **Decode offload/LRU/ECHO** (Findings 5/6): instrument existing host KV path; add device-side LRU second-chance and EMA-threshold prefetch only after measuring miss cost; verify graph capture and no host sync; do not offload prefill.
8. **Speculative long-context** (Finding 9): measure MTP acceptance vs context; test 2K working-set/renumbering with QSA selected cells + recent tail; adaptive K; disable if acceptance <40%.
9. **GDN chunked HFMA2** (Finding 10): extend `gdn_chunk_available` to sm_60, C=32/64, HFMA2; compare with 4-columns/warp serial; gate via `gdn_harness` and logit parity.
10. **Integrate with linear-stage MoE/HC work** from internal 01/10; target ≥15% linear reduction at 661K; run full quality bundle: needle 64K/128K/256K/661K/1M, forced-token KL, PPL, code/math/prose/agent smoke, no NaN/VRAM leak/thermal throttle; paired A/B with clocks/thermals recorded.

---

## 6. Chinese-language source index (what each establishes)

| Source | URL | What it establishes |
|---|---|---|
| Qwen3.8-Flash-Next report / blog | [arxiv 2608.30320](https://arxiv.org/abs/2608.30320), [qwen.ai blog](https://qwen.ai/blog?id=qwen3.8-flash-next) | QSA block-level indexer, O(n²/r), 1M kernel 7.6×/4.9×, last-16K chunk caveat, MTP reuse, RULER/MRCR |
| blueqat QSA analysis | [news.blueqat.app/zh/post/3574](https://news.blueqat.app/zh/post/3574) | Block scoring details, 512 blocks/2048 tokens, tail block, MTP index reuse, 1M caveat |
| CSDN DSA/NSA analysis | [blog.csdn.net/v_JULY_v/article/details/155578958](https://blog.csdn.net/v_JULY_v/article/details/155578958) | DSA vs NSA token vs block selection, fine-grained indexing |
| LLM Infra Atlas sparse frontier | [llm-infra-atlas.github.io/.../05_sparse_dsa_frontier](https://llm-infra-atlas.github.io/attention/mechanisms/05_sparse_dsa_frontier/) | DSA indexer code, QSA/CSA/HCA comparison, CP implications |
| CB notes Qwen3.8 attention | [cbphcr.github.io/notes/qwen3.8-flash-next/attention](https://cbphcr.github.io/notes/qwen3.8-flash-next/attention/) | Explicit O(n²/r) indexer prefill caveat; KV history not reduced by selection budget |
| AsterZephyr Qwen3.8 report read | [asterzephyr.xyz/...](https://www.asterzephyr.xyz/blog/qwen38-next-%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A%E6%B7%B1%E8%AF%BB/) | 1M indexer 15ms of 25ms, 2048 budget is retrieval not KV truncation |
| zyaochen ch23 Qwen4-35B | [zyaochen.github.io/zero-to-llama/23-qwen4-35b-a3b](https://zyaochen.github.io/zero-to-llama/23-qwen4-35b-a3b/) | raw|pooled 256 dims indexer layout; 25KiB/tok F16, q8 2.656GiB, q4 1.406GiB at 1M; vLLM/SGLang 0.31GiB; 1M indexer scan ~340MB/step; 1M KV/Indexer/GDN ledgers |
| zyaochen ch8 KV/context | [zyaochen.github.io/zero-to-llama/08-kv-context](https://zyaochen.github.io/zero-to-llama/08-kv-context/) | KV cache depth scaling, attention cost |
| zyaochen ch30 linear attention | [zyaochen.github.io/zero-to-gpu/30-linear-attention](https://zyaochen.github.io/zero-to-gpu/30-linear-attention/) | GDN chunkwise parallel, KDA, prefill |
| syt-nju GDN article | [syt-nju.github.io/files/visual-reading/qwen35-gated-deltanet](https://syt-nju.github.io/files/visual-reading/qwen35-gated-deltanet/) | GDN chunk=64 WY, sequence parallel, prefill boundary, 512–4K vs 16K+ behavior |
| FlashQLA official | [qwen.ai/blog?id=flashqla](https://qwen.ai/blog?id=flashqla), [GitHub](https://github.com/QwenLM/FlashQLA) | 4-step chunked GDN, gate-decay warmup 6–8 chunks, 60–80% heads; H200 2–3× |
| 知乎 FlashQLA | [zhuanlan.zhihu.com/p/2032898276207350901](https://zhuanlan.zhihu.com/p/2032898276207350901) | Chinese summary of FlashQLA/TileLang GDN chunked prefill |
| coderliang FlashQLA talk | [coderliang.com/posts/9733b61c-0067-4211-bbb8-21b8eaf538fd](https://coderliang.com/posts/9733b61c-0067-4211-bbb8-21b8eaf538fd) | Auto CP formula, gate decay, SFU exp cost, two-stage pipeline, performance |
| training-alignment GDN | [training-alignment.github.io/.../linear-attention](https://training-alignment.github.io/training-alignment-handbook/zh/3-kernels/linear-attention/) | Chunk boundary/order, exactness, batch invariance |
| 掘金 SGLang/Tair hierarchical sparse | [juejin.cn/post/7598081541563727912](https://juejin.cn/post/7598081541563727912) | DSA select-then-compute; GPU memory 8GB→200MB; 5× batch; 2–3× throughput; incremental diff top-k overlap 80–90%; LRU 4K–8K |
| 知乎 ECHO OSDI'26 | [marsggbo.github.io/blog/2026/20260729-echo](https://marsggbo.github.io/blog/2026/20260729-echo/) | ECHO lossless prefetch, EMA threshold, radix histogram, graph cache manager, 2.15–4.12×, 0.28% overhead, prefetch 1.29–1.51× |
| vLLM Ascend CN sparse offload | [docs.vllm.ai/projects/ascend/...](https://docs.vllm.ai/projects/ascend/zh-cn/v0.27.1rc/developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.html) | Prefill layer offload vs decode sparse top-k miss offload; P/D split; token-row transfer |
| NVIDIA CN sparse co-design | [developer.nvidia.cn/blog/co-designing-sparse-attention...](https://developer.nvidia.cn/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) | Indexer+topk 47% of prefill layer at 128K; top-k cost vs keys scored; fused top-k; guess-verify 2.1–2.4×; block vs token; GQA group |
| SegmentFault TLE top-k | [segmentfault.com/a/1190000047706651](https://segmentfault.com/a/1190000047706651) | Radix selection, TLE multi-block cluster, 0.030ms at 131K; TRT-LLM four-stage; TileLang early stop |
| DeepSelect tutorial | [tilelang-tutorial.huandu.me/37-deepselect-topk](https://tilelang-tutorial.huandu.me/37-deepselect-topk/) | Scan-filter-compact, threshold+candidate, random block order, O(k log(N/k)) |
| LMDeploy KV quant | [lmdeploy.readthedocs.io/zh-cn/latest/quantization/kv_quant.html](https://lmdeploy.readthedocs.io/zh-cn/latest/quantization/kv_quant.html) | INT8 KV nearly lossless; 2× KV blocks; RPS +27% int8 |
| MSModelSlim KV per-channel | [msmodelslim.readthedocs.io/zh-cn/.../term_kv_cache_perchannel](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/knowledge_base/quantization_mode/kv_cache_quantization/term_kv_cache_perchannel/) | INT8 per-channel symmetric/asymmetric spec |
| 霍墨墨 KV quant | [hd9568.github.io/blog/inference-kv-cache-quantization](https://hd9568.github.io/blog/inference-kv-cache-quantization/) | Scale granularity, byte accounting, fused dequant, why speedup not linear |
| 知乎 P100 16G 200+ tok/s | [zhuanlan.zhihu.com/p/2040709598194160423](https://zhuanlan.zhihu.com/p/2040709598194160423) | Community P100/llama.cpp quant/spec decode numbers, acceptance ≥40% threshold (note: RTX 5080 not P100) |
| cnblogs Pascal vLLM optimization | [cnblogs.com/boydfd/p/18606571](https://www.cnblogs.com/boydfd/p/18606571) | `cublasHgemm` slow path on Pascal; `cublasGemmEx` compute 32F 134s→3s; P100 has full FP16 |
| 博客园 GPU instruction throughput | [cnblogs.com/wujianming-110117/p/15037868.html](https://www.cnblogs.com/wujianming-110117/p/15037868.html) | HFMA2 vs FFMA issue rate, half/quarter throughput instructions, PRMT/LOP3 behavior, dispatch ports |
| LeetCUDA bit/logic ISA | [leetcuda.readthedocs.io/en/latest/cute-zhihu/reed-isa-06-bitwise-logic.html](https://leetcuda.readthedocs.io/en/latest/cute-zhihu/reed-isa-06-bitwise-logic.html) | PRMT/LOP3 semantics; LUT logic; SASS bit operations |
| 控场AI FreeLong | [kongchang.com/articles/chang-shang-xia-wen-tou-ji-jie-ma-ping-jing-ju-chi-er-fei-chang-du](https://kongchang.com/articles/chang-shang-xia-wen-tou-ji-jie-ma-ping-jing-ju-chi-er-fei-chang-du) | Proximity law, 2K working set, 1.8–2.6× acceptance, 1.6–6.6× decode |
| 玄武志 DFlash2/DSpark | [blog.yinxuanwu.com/article/speculative-decoding-block-diffusion](https://blog.yinxuanwu.com/article/speculative-decoding-block-diffusion) | DFlash2 vs DSpark acceptance, K sweep, concurrency |
| 掘金 GPUStack Kimi K3 | [juejin.cn/post/7667933354080960550](https://juejin.cn/post/7667933354080960550) | Long-context speculative acceptance collapses on random data; DCP vs spec tradeoff |
| QSA implementation docs | [vLLM qsa.py](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa.py), [Megatron Bridge QSA](https://docs.nvidia.com/nemo/megatron-bridge/nightly/apidocs/bridge/bridge.models.qwen.modeling_qwen4_exp.qsa.html), [SGLang NPU PR 37570](https://github.com/sgl-project/sglang/pull/37570) | QSA-indexer/Triton/CUDA semantics, block selection, MTP reuse, sparse gather/mask |
| Qwen4 P100 forks | [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp), [shinbunbun patches](https://github.com/shinbunbun/llama-cpp-p100-patches), [Mrinohk](https://github.com/Joe11221/p100-llama-cpp) | cuBLAS-GEMM attention +23.6%, FABsum, QSA gather/pad 12.9→2.0GiB, f16 KV +24% decode, Qwen4 fusions |

---

## 7. Bottom line for the team

The Chinese/community QSA literature and Qwen4 ports converge on one diagnosis: **the QSA indexer is a batched GEMM plus top-k, and on P100 both halves are running far below the card's HFMA2/HBM roof**. The concrete path to >1.6k at 600k–1M is:
- make scoring a GEMM (2–4×),
- fuse streaming exact top-k and chunk prefill (+5–18%, memory),
- gather per token with 8-head GQA sharing (1.3–2× attention),
- compact the indexer cache to pooled-only q8/q4 (free 1.3–2.3 GiB, cut decode scan),
- use bounded HFMA2 accumulation and 2-CTA occupancy in attention,
- and pair it with the existing linear-stage MoE/GDN/HC pipeline to get the remaining ~15%.

Do **not** expect QSA alone to hit 1.6k at 661k; the arithmetic says a 4× scorer + ~15% linear reduction is required. Also do not port query-tile union or int8 dot from other architectures; both are measured losers on QSA/P100. Decode at 1M benefits most from indexer-cache compaction + LRU/prefetch + speculative acceptance checks; prefill at 600k–661k benefits most from GEMM scorer + fused top-k + chunking. All non-bit-exact arms need the full quality bundle (selected-block overlap, forced-token KL, PPL, needle recall 64K–1M, code/math/prose/agent smoke) before default-on.


