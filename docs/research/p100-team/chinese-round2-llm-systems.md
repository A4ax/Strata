# Chinese-language + primary-source round 2 — LLM inference systems for one 16 GB Tesla P100

**Date:** 2026-12-23  
**Target:** Qwen4-35B-A3B `Q4_K_XL`, 1M context, DFlash2 spec8, one Tesla P100-PCIE-16GB (sm_60), 20-core Broadwell Xeon, CPU prefill share currently enabled.  
**Task:** research only; no repo, engine, or Terra edits. All "expected P100 gains" are estimates to be measured, not measured P100 results.

**Evidence labels**  
- **[P]** primary paper, official model/config/doc, or upstream PR/repo.  
- **[M]** author/community measured result; useful but not independently replicated.  
- **[C]** Chinese secondary source/blog/repost; used for mechanism or orientation, numbers flagged.  
- **[U]** marketing, single-run, or insufficiently documented; do not treat as a general speedup.  
- **[X]** explicitly rejected for this target.

---

## 0. Executive summary — top 10 actionable findings

| # | Finding | Best evidence | Reported gain (their hardware) | Expected on one P100 | Effort / risk |
|---:|---|---|---|---|---|
| 1 | **Cross-layer static GPU expert pool + split short-prefill execution** (Ostinato): resident routes on GPU, cold routes packed on CPU, no PCIe copies for short prompts | [P] arXiv 2611.11533; [C] AI Trend | Tool-turn wait **2.5–6.6×** shorter; sessions **1.36–3.83×** faster; static pool covers **84.6%** of routes with **51.8%** of bytes on DeepSeek-V4-Flash; **75.4%** of Qwen3.8-Flash-Next routes with **48.4%** bytes | Short-turn TTFT **−30–60%**; agent session **+20–50%**; removes PCIe copy bursts on tool-return prefills | High / medium |
| 2 | **DFlash2 sliding-window KV ring + QSA KV Q8_K/Q4_V (or Q4 both with quality gate)** | [P] RadixArk DFlash2 card/config; [P] vLLM Qwen4 blog; [C] AI Pulse; [M] DCU INT8 KV | Draft KV **5,120 B/token**; full 1M = **5.0 GiB**, sliding window 2048 = **10 MiB**. Qwen4 trained with NVFP4 KV; vLLM fits 1M in **8 GiB**; BF16 QSA is **20.6 GiB** | Frees **~1.25 GiB** draft KV at 256K and **~5 GiB** at 1M; Q8K+Q4V cuts target KV another ~25%; frees expert-cache slots, cuts long-context KV traffic | Medium / medium |
| 3 | **Adaptive DFlash2 verification width / per-request prefix truncation** | [P] vLLM adaptive verification; [C] babyno, AIInfraGuide, DSpark, CurveK; [M] P100 logs | P100 spec8 shows **66.7%** raw acceptance and only **3.39 tokens/window**; DFlash2 card gets **4.35 (T=1) / 4.66 greedy** at 40K on GB300. Adaptive verification cuts wasted verify rows | **5–12% decode**, larger on low-acceptance code/chat; verify rows from 8 toward **5–6** average | Medium / low-medium |
| 4 | **Reuse QSA selection across DFlash2 verify rows (“IndexShare” for verification) + FP8 indexer** | [P] SGLang Qwen3.8 blog; [P] Qwen4/vLLM; [C] Zhihu QSA | SGLang IndexShare reduces draft indexer work from **N invocations to one** and reports accept length unchanged; QSA index cache **−80%** via pooled keys | **2–5% long-context decode**; potentially more at 256K–1M; measure top-512 overlap first | Low-medium / medium |
| 5 | **Activation-aware CPU/GPU miss split (HeteroMoE-style) + calibrated CPU share** | [P] arXiv 2611.40668; [P] llama.cpp MoE cache docs/PR | HeteroMoE policy alone **1.8–2.0×** over HybriMoE in one A6000 comparison; sends **17.9–21.2%** of active experts to GPU instead of **34.9–49.6%**; transfers **36–54** experts vs **78–183**; llama.cpp share **0.5** best at 37% cache, **0** at ≥55%, **1.0** can be **17% slower** | **3–8% prefill**, **2–5% decode** on miss-heavy windows; avoids sending hot experts to CPU | Medium / low-medium |
| 6 | **QSA dense fast path when sequence ≤ 2051 tokens** | [P] NVIDIA Megatron-Bridge QSA docs; [P] Qwen4 blog | At ≤ `budget + compress_ratio − 1` (2048+3), every visible token is selected; reference uses dense causal attention and skips indexer scoring | **1–5% short-prompt prefill**; exact math; very low effort | Low / low |
| 7 | **Adaptive grouped-GEMM / low-M path: sort, bucket, dynamic grouped-vs-individual, host tile map** | [P] Tencent HPC-Ops; [P] SGLang FusedMoE; [C] EPS-MoE summary; [M] Switchboard | Grouped GEMM up to **1.88×** vs DeepGEMM at batch ≤64 (H20); grouped **1.4–1.8×** vs naive in community tests; naive per-expert path has many tiny 32×32 tiles; host precomputed tile→expert map avoids O(E) scan | **2–6% prefill**, **5–15% of MoE GEMM**; larger on short prompts; reduce padding | Medium / low |
| 8 | **GDN chunked WY prefill + optional block-adjacent sparse recurrent events** | [P] InfoQ FlashQLA; [P] SparseGDN; [P] llama.cpp GDN chunked PR; [M] CSDN GDN | FlashQLA **2–3×** GDN forward vs FLA on Hopper; SparseGDN **1.50–1.94×** GDN-core with **~29%** events and RULER Δ ≤0.7; llama.cpp chunked **+11.8–12.1%** pp2048/8192 | **2–4% total prefill** now (GDN recurrence is ~6.6% of the 25.7K prefill budget); bigger at 1M; quality gate for sparse variant | High / medium |
| 9 | **Approximate MoE research bet: low-score expert substitution + Keep-Orig top-k trim** | [P] SMoE ISCA 2026; [P] fewer-experts paper via AILog | SMoE: **−24%** TPOT batch1, **−35%** batch3, up to **−48%** on A6000, hit >60%, near-lossless at threshold <0.35. Top-8→4 Keep-Orig: **1.18–1.29×** batch speed, MATH 85.6 vs 85.2, GPQA 67.3 vs 68.2 | **10–30% decode** if quality holds, but it changes target math; must be gated and not default | Medium-high / high |
| 10 | **Trace-driven autotuner / policy selector (COPE + llama.cpp `--moe-cache-fit`)** | [P] llama.cpp PR 34318; [C] COPE via AI Trend; [P] AdaOffload | Untuned `-cmoe` runs **1.8–3.1× slower** than tuned args on same machine; Qwen4 35B on 24 GB card **84→149 tok/s** with fit; adaptive q reaches **94.8–99.2%** of best fixed q | **10–30%** over a hand-picked config when model/quant/context changes; prevents regressions from #1/#5/#7 | Low-medium / low |

**Bottom line:** the largest P100-specific win is not a new tensor-core kernel. It is **eliminating unnecessary PCIe expert copies and CPU/GPU serialization on short prompts (#1/#5)**, then **removing wasted DFlash2/QSA work on verification windows (#2–#4)**, then **reducing MoE padding/launch overhead (#7)** and **GDN serial prefill (#8)**. Everything else is secondary.

---

## 1. Target reality check

### 1.1 Qwen4-35B-A3B architecture (primary)

From [HuggingFace Qwen4 blog](https://huggingface.co/blog/qwen4), [Qwen4 config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json), and [vLLM day-0 post](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b):

- 40 layers = **10 × (3 × Gated DeltaNet → MoE, then 1 × QSA → MoE)**. Only the 10 QSA layers keep growing KV; 30 GDN layers keep fixed recurrent state.
- **256 routed experts, top-8 + 1 shared expert**, expert intermediate size **512**, hidden **2048**.
- **QSA:** 16 query heads, 2 KV heads, head_dim 256; indexer 4 query heads + 1 shared key head, dim 128; **blocks of 4 tokens**, keep **top 512 blocks = 2048 tokens**, plus incomplete current block (0–3 tokens), so at most **2051 positions**; final softmax uses **uncompressed original K/V**.
- **PLE** ~20.5B n-gram embedding parameters at layer 2; each token reads only 16 rows. Must stay in RAM/stream, not VRAM.
- **MTP**: 1 layer, multi-step trained. **DFlash2** is a separate 5-layer draft model; see §2.2.
- Native 1M context; Qwen4 is trained for **NVFP4 KV cache** ([vLLM](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)).
- On 1M context, vLLM reports **8 GiB** NVFP4 KV (only the 10 QSA layers); BF16 QSA KV is ~**20.6 GiB** (20,625 bytes/token including pooled indexer keys, per [Sebastian Raschka’s calculation](https://sebastianraschka.com/llm-architecture-gallery/qwen4-35b-a3b)). A 16 GB P100 cannot hold full 1M BF16 KV plus experts.

### 1.2 P100 constraints that invalidate many cloud results

- GP100/sm_60: 56 SMs, no tensor cores, **no `DP4A`**, full-rate FP16 `half2` only; prior-round measured ceilings ~16 TFLOP/s HFMA2, ~607 GB/s read, ~499 GB/s read+write. See local `docs/research/p100-kernel-driver-cuda.md` and `docs/research/p100-team/chinese-research-A.md`.
- PCIe 3.0 x16 practical ~9–12 GB/s; expert upload is expensive relative to CPU reading host RAM. This is the central fact behind #1/#5.
- `cublasHgemmStridedBatched` on Pascal is not tensor-core GEMM; grouped GEMM wins come from reducing launches/padding/behavior, not TFLOPs.
- Engine baseline (from local docs and P100 reports): Qwen4 UD-Q4_K_XL on one P100 around **100–109 tok/s decode**, **~1,000–1,200 tok/s prefill**; prior internal profile at 25,748 tokens: **15,075 ms GPU prefill**, **27.6 ms/window** decode, median **102.5 tok/s**; MoE GEMM marks ~28% of prefill, GDN recurrence ~6.6%, QSA select ~3.4%, QSA attention ~9.1%, CPU-miss wait/copy ~7.3% of decode.
- **Config caveat:** the brief says CPU prefill share is enabled now, but earlier internal logs showed `STRATA_PREFILL_CPU_SHARE=0` with `STRATA_PREFILL_CPU_SHARE_MAX=6144`. Confirm the live value before acting on #1/#5.

---

## 2. Top 10 findings in detail

### 2.1 #1 — Ostinato: cross-layer static GPU pool + split short-prefill execution

**URLs**
- Primary: [Ostinato, arXiv:2611.11533](https://arxiv.org/abs/2611.11533) (HTML: [arxiv.org/html/2611.11533](https://arxiv.org/html/2611.11533))
- Chinese deep read: [AI Trend, “MoE 专家卸载：在 GPU 之外运行超大模型”](https://ai-trend.me/zh/study/moe-expert-offloading/)
- Strata Chinese mechanics: [How Strata Works](https://momoyeyu.github.io/posts/ai-infra-strata)
- Strata-specific P100 setup: [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)

**Mechanism**
Ostinato targets prefix-cached local-agent sessions that alternate single-token decode with **short tool-return prefills** (median 245 new tokens on SWE, 63 on τ²-bench; 85% of post-first turns prefill <512 tokens). Two facts make a single CPU-or-GPU path wrong:

1. Short prefills touch many experts (51–74% of all experts on DeepSeek-V4-Flash; 93.1 GB average), but a **static cross-layer GPU pool** already covers **84.6% of routes from 51.8% of expert bytes** on DeepSeek-V4-Flash, and **75.4% of routes from 48.4% of bytes** on Qwen3.8-Flash-Next. The remaining cold routes hit **3.3–5.5 tokens per cold expert**, far below the ~11-token PCIe-copy break-even measured on their PCIe 4.0 / 87 GB/s host.
2. Existing engines either copy the prefill’s missed experts over PCIe (tens of GB per turn) or run **every** route on CPU and leave resident GPU experts idle. Both stall: 2.4–3.4 s after a tool output on DeepSeek-V4-Flash vs **0.82 s** with Ostinato.

Ostinato keeps **one static GPU-resident expert pool per GPU** ranked by routing frequency across all layers (not uniform per-layer quotas), computes resident routes on GPU in place, packs cold routes into a CPU branch, and switches once by prefill length `N_p` (~512 tokens on their workstation):
- `n < N_p`: **split execution**, zero expert-weight PCIe copies; resident GPU + packed CPU cold branch overlap.
- `n ≥ N_p`: **deduplicated upload** of touched cold experts once, with a hot-prefix split if partially resident.
- Decode: zero-slot GPU placeholders + device-side mailbox/gather so cold positions do not create host callbacks and all layers on a GPU can stay in one CUDA graph when applicable.
- It also lends idle prefill workspace as “borrowed” decode slots (up to 136 slots/GPU on their setup), useful on a 16 GB card.

**Reported numbers**
- Tool-turn wait: **2.5–6.6× shorter**; sessions **1.36–3.83× faster** vs default baselines; **1.30–1.94×** vs baselines with aligned upload threshold/weight loading.
- Qwen3.8-Flash-Next, 2×RTX 4090D: tool wait **3.82→0.67 s** (SWE), **3.06→0.52 s** (τ²), TPOT **27.6→16.3 ms**, total **1,884.5→858.4 s**.
- Cross-layer pool cuts cold decode routes **2.2–8.5×** vs whole-layer placement and **12.2–55.1%** vs an optimal uniform per-layer quota.
- Chinese Strata article illustrates the same effect: 2,048-slot cache 45.23 tok/s, split misses 48.23 tok/s; 14,605 slots (59.4% of experts) carry **92.8%** of routing visits and reach 90.26 tok/s.

**Why it fits our engine**
Current Strata already has a 40×256 expert profile, a VRAM expert cache, CPU miss dispatch, and pinned host arena. The missing pieces appear to be:
1. A **global cross-layer residency ranking** rather than fixed per-layer slots or decode-only hotness.
2. **Route-level split during short prefill**: compute resident hits on GPU, only cold token rows on CPU, and **never upload expert weights** for short prompts.
3. A **prefix-length threshold** (calibrate 256–512 tokens on P100) separating split execution from deduplicated upload.
4. Protecting the static decode pool from long-prefill eviction; use borrowed scratch slots only for transient hot misses.

**Expected P100 impact**
Short tool turns are latency-dominated by CPU/PCIe copies; with Qwen4 experts ~1.8–2.0 MB Q4, a 3–5 token cold expert costs ~0.2 ms PCIe vs ~0.04–0.08 ms CPU read+compute. A 128–512 token turn touching 50–70% of experts will see the largest gain. Estimate **−30–60% short-turn TTFT** and **+20–50% agent session speed**. The 2.5–6.6× figure is from 4×4090D and should not be promised on one P100.

**Risks / gates**
- Must preserve unmodified routing/weights; token packing must reorder and restore activations exactly.
- Do not let long-prefill uploads permanently evict the static pool; keep a small dynamic/borrowed region.
- CPU branch needs deterministic rank-ordered reduction; leave ≥2 cores free.
- Greedy parity on exact paths; top-1/KL on FP16 paths; p90 tool-turn wait and session completion time, not only tok/s.

---

### 2.2 #2 — DFlash2 sliding-window KV ring + QSA KV Q8_K/Q4_V

**URLs**
- [RadixArk/Qwen4-35B-A3B-Dflash2 model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- [DFlash2 config.json](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/raw/main/config.json)
- [vLLM Qwen4 day-0: NVFP4 KV, 8 GiB for 1M](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)
- [AI Pulse: KV quantization test on Qwen3.8-27B](https://ai-pulse-lab.com/articles/2026-11-08/effects-of-kv-cache-quantization-on-qwen38-27b)
- [Lin Blog: attention backend and KV precision drift](https://linlog.top/article/1331)
- [DCU INT8 KV/MMAC optimization (Chinese, primary experiment)](https://github.com/sinpeyw/qwen3.5-vllm-dcu-optimization/blob/main/blogs/01-gfx936%20DCU%E4%B8%8A%E5%AE%9E%E7%8E%B0INT8%20KV%E4%B8%8EINT8%20MMAC%20Attention%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96.md)
- [Anthony Morley: INT8 KV capacity/performance caveat](https://anthonymorley.com/projects/prism/half-the-memory-int8-kv-cache)

**Mechanism A — DFlash2 draft KV ring**
The DFlash2 config is explicit: 5 layers, 16 query / 2 KV heads, head_dim 128, **`sliding_window: 2048`**, all 5 layers sliding attention, block size 8, rank-256 selector/top-16. Draft KV is **5,120 bytes/token** in BF16:
- At 256K context: **1.25 GiB**; at 1M: **5.0 GiB**.
- With a **2048-token ring buffer** per sequence: **10 MiB**, independent of context.
This is a pure implementation win if the engine currently allocates draft KV proportional to max context. It changes no math because the draft’s attention window is 2048. Verify live allocation; Qwen4 P100 repos use 256K profiles where 1.25 GiB is still meaningful on 16 GB.

**Mechanism B — QSA KV compression**
Current P100 configs use **int8 KV streaming** (per Qwen4 P100 reports). Qwen4 is trained for **NVFP4 KV**; vLLM uses NVFP4 at 1M and reports 8 GiB total, 3.6× smaller than BF16. On P100 there is no FP4/INT8 tensor core, and GP100 has no DP4A; **int8/4-bit dot products are not the win**. The win is **bytes read from VRAM/RAM**, provided dequantization is fused into the attention load and not written back as a full BF16 tensor.

Conservative layout: **K q8_0, V q4_0** (K has channel outliers; V is more tolerant), per-32/64 block scales. From 20.625 KiB/token BF16:
- int8 K/V: ~10.5 KiB/token (~10.5 GiB at 1M).
- Q8K+Q4V: ~8.3 KiB/token (~8.3 GiB at 1M).
- Q4 K+V: ~6.0 KiB/token (~6.0 GiB at 1M).

Chinese/primary caveats:
- AI Pulse: 8-bit KV is nearly free in llama.cpp/EXL3 (KLD movement <0.00012); vLLM FP8 adds ~0.0004–0.0006 KLD; 4-bit penalty grows with context (64 KiB/token f16 → 34 KiB q8 → 18 KiB q4 on Qwen3.8-27B).
- Lin Blog: INT8 KV was risk-controlled on a 100K agent/tool-call trace (one tool-call error recovered), while INT4 did not recover. One experiment, not a law; Qwen4’s NVFP4 training makes Q4 more defensible, but must be tested on tool calls/needle recall.
- DCU Qwen3.5-27B: **storage-only INT8** (read int8 → dequant to BF16 → BF16 attention) gave only **0.71–1.00×**; full native INT8 path was **1.0613×** end-to-end on attention lifecycle, first prefill **0.914×**, winning only after ≥4K history; end-to-end service gain only **+0.536%** because attention was ~7.6% prefill / ~3.9% decode. **Do not add a separate dequant kernel or materialize BF16 KV.**
- Anthony Morley: INT8 KV increased capacity 1.8–1.9× and plain decode, but their DFlash path at 128K regressed badly (13 tok/s vs 101.7) due to backend/kernel interaction. Measure with DFlash2, not only plain decode.

**Why it fits**
Frees ~1.25–5 GiB draft KV and ~2–4.5 GiB target KV at 1M, which can become **~1,500–4,000 additional expert slots** at ~1.8 MB/expert. It also halves/quarters long-context QSA KV reads. On P100, QSA attention is ~8.3% of decode and ~9.1% of prefill at 25.7K; at 1M the KV read dominates QSA.

**Implementation**
1. Ring-allocate DFlash2 draft KV to 2048 tokens; confirm no context-length indexing goes out of range.
2. Keep QSA indexer pooled keys at 8-bit/FP8 (vLLM uses `indexer_kv_dtype=fp8`); small but read every query.
3. Add dual-format QSA KV cache: K q8_0 + V q4_0 first. Fuse dequant into QSA gather/HFMA2 attention; never write BF16 K/V back.
4. Calibrate Q4 K only after Q8K+Q4V passes needle/tool-call/KL gates.
5. Keep K/V scales compact; include scale bytes in VRAM planner (DCU OOM lesson).

**Expected gain**
Immediate memory: **−1.25 GiB @256K** and **−5 GiB @1M** for draft ring; **−2 to −4.5 GiB** target KV at 1M. Speed: **1–4% long-context decode**, primarily via lower QSA KV traffic and better expert residency; plain short-context decode may be neutral/slightly worse from dequant overhead. Do not promise more without long-context profile.

---

### 2.3 #3 — Adaptive DFlash2 verification width / per-request prefix truncation

**URLs**
- [vLLM adaptive verification docs](https://docs.vllm.ai/en/stable/features/speculative_decoding/adaptive_verification/) (linked from babyno)
- [babyno: speculative decoding performance tuning (Chinese)](https://babyno.top/posts/2026/12/speculative-decoding-performance-tuning)
- [AIInfraGuide 5.4: benefit boundary and adaptive verification](https://caomaolufei.github.io/AIInfraGuide/inference/%E6%A8%A1%E5%9D%97%E5%9B%9B-%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96/%E7%AC%AC5%E7%AB%A0-speculative-decoding/54-%E6%94%B6%E7%9B%8A%E8%BE%B9%E7%95%8C%E4%B8%8E%E9%99%90%E5%88%B6)
- [DSpark/DeepInfer confidence-head prefix scheduler](https://pinghaoyang.com.cn/articles/insights/posts/deepinfer-speculative-decoding)
- [CurveK: batched speculative decoding throughput curve](https://liuzhao09.github.io/papers/curvek-batched-speculative-decoding.html)
- [shalfun: speculative decoding cost and selection bias](https://shalfun.github.io/blog/speculative-decoding.zh.html)
- [DFlash2 Qwen4 model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

**Mechanism**
A fixed verification width `K=8` (anchor + 7 proposals) verifies rows that are increasingly unlikely to survive. On P100, every extra verify row increases QSA rows, distinct experts, and CPU-miss jobs. P100 logs show raw acceptance 57–75% and only **1.7–4.5 emitted tokens/window**, median **3.39** at spec8; the [DFlash2 Qwen4 card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) reports **4.354 AL at T=1 / 4.664 greedy** at 40K on GB300, so the P100 gap is real and tail rows are likely wasted.

Adaptive verification does **not** change target-model verification math if you simply propose/verify a prefix of length `k` (standard speculative decoding remains exact). DSpark goes further: a confidence head estimates prefix-survival probability `p_k`; a hardware-aware scheduler chooses per-request verification length using the current throughput profile. CurveK gives the marginal rule (linear per-position draft cost):
`verify k only while p_k ≥ c_r · R(k−1)`, where `p_k` is the probability the whole prefix through k is accepted and `c_r` is draft-position cost relative to one target decode step. Shalfun warns about selection bias if you condition on the actually sampled draft token; use a calibrated, held-out acceptance estimator, not a biased token-specific confidence.

**Implementation on our engine**
1. Log per-position acceptance `p_i` for DFlash2 positions 1..7, bucketed by context length and task (code/chat/tool), plus verify-stage time vs `k` from 2..8.
2. Start with a simple online estimator (recent 64 windows) and a cost table; choose `k*` per request/window.
3. Use DFlash2 selector scores (top-16 candidate score margin) as a feature, but calibrate on held-out prompts; do not assume top-1 probability equals acceptance.
4. Hard floor `k=1`, ceiling 8; disable truncation when target is compute-heavy/low batch (opposite regime) or when measured cost says full block wins.
5. Gate: greedy output byte-identical to fixed spec for the same accepted prefix; sampling distribution check; accept length and tokens/s, not raw accept rate.

**Expected gain**
Average verify rows 8 → ~5–6; verify MoE/QSA work **−15–30%** on low-acceptance windows. Estimate **5–12% decode**, larger on requests with raw acceptance <50% (current median 56.6 tok/s bin vs 148 tok/s at ≥85%). The highest-value regime is exactly P100’s low-acceptance requests.

---

### 2.4 #4 — Reuse QSA selection across DFlash2 verify rows + FP8 indexer

**URLs**
- [SGLang Qwen3.8-Flash-Next blog — IndexShare MTP, QSA cache, 80% index cache reduction](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next)
- [Qwen4 HF blog](https://huggingface.co/blog/qwen4)
- [vLLM Qwen4 blog — `indexer_kv_dtype fp8`](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)
- [Chinese QSA explainer (Zhihu)](https://zhuanlan.zhihu.com/p/2086422197103604035)
- [Chinese QSA architecture notes (CSDN)](https://deepseek.csdn.net/6a8ef95210ee7a33f29f0bc1.html)

**Mechanism**
QSA scores every visible **compressed 4-token block** with 4 indexer heads + 1 shared key head, then keeps top 512 blocks (2048 tokens). For a DFlash2 verify block of 8 rows, the 8 queries are adjacent positions sharing almost all context. SGLang’s IndexShare for MTP notes that QSA selection can be computed once in the draft-extend pass and reused across draft steps; draft indexer work drops from **N invocations to one**, and acceptance length was unchanged in their tests. The same idea applied to target verification is a **new but natural extension**: compute top-512 block list for the anchor/accepted row, reuse it for the 7 draft rows plus newly drafted positions, and let final softmax still read original uncompressed K/V.

SGLang also reports:
- QSA adds only **one FP16/BF16 compressed index key per 4 tokens**, with a 4-slot ring for the incomplete block, cutting **index-cache overhead by ~80%**.
- vLLM serves Qwen4 with **FP8 QSA indexer** (`--attention-config.indexer_kv_dtype fp8`), so production already trusts lower-precision indexer keys.

**Why it fits**
At 25.7K internal prefill, QSA select is 519 ms (3.4%) and QSA attention 1,372 ms (9.1%). At 256K–1M, indexer scan (`L/4` compressed keys × 10 layers × 8 verify rows) becomes a major decode cost. Reusing one selection per 8-row verify block cuts indexer scoring and index-cache reads by up to **8×** for that window.

**Implementation**
1. Instrument **top-512 overlap** between anchor and positions +1..+7 at 64K, 256K, 1M. If overlap is ≥90–95% for most layers, reuse is safe enough to test.
2. For each QSA layer, compute compressed keys and `selected_blocks` for the anchor row; for other rows copy `selected_blocks` and append the last ≤7 drafted positions to attention set. Keep exact causal mask and original K/V reads.
3. Use FP8/FP16 pooled indexer keys; verify `STRATA_IDX_FP16_CHECK`/selection agreement before moving to FP8.
4. Gate: accepted length, greedy text, needle recall, long-context KL; this is an approximation, not bit-exact.
5. If the engine already stores pooled index keys (it likely does), skip the cache part and implement only selection reuse.

**Expected gain**
Long-context decode **2–5%** now; potentially **5–10% at 256K–1M**, where indexer dominates. Index-cache memory is small at 1M (tens–hundreds of MiB) but read every query; FP8 halves it. Low-medium effort, medium risk.

---

### 2.5 #5 — Activation-aware CPU/GPU miss split + calibrated CPU share

**URLs**
- [HeteroMoE, arXiv:2611.40668 / alphaXiv Chinese](https://www.alphaxiv.org/zh/abs/2611.40668)
- [llama.cpp MoE cache docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- [llama.cpp PR #34318: `--moe-cache-fit`](https://github.com/ggml-org/llama.cpp/pull/34318)
- [LLMNews Chinese analysis of CPU share](https://ai-v5.github.io/LLMNews/2026/11/08/llama-cpp-moe-cache-cpu-share)
- [EOGEE Chinese summary of PR #30966](https://eogee.com/article/337)

**Mechanism**
HeteroMoE models a **fused** CPU MoE call, not independent per-expert CPU timings:
- CPU time ≈ max(distinct cold expert bytes / host read BW, routed tokens × CPU compute per token).
- GPU branch time ≈ PCIe transfer of selected cold experts + GPU GEMM time.
- For each MoE call, sort uncached active experts by token count `M_e`; try each possible number `k` of experts to transfer (hottest first); choose `k` minimizing `max(CPU, GPU+PCIe)`.
- Only one host synchronization per layer; CPU branch runs a fused kernel.

Their A6000 policy-only table (batch 360/600): HeteroMoE cost model **113.77 / 140.04 tok/s** vs HybriMoE rule **63.09 / 70.18**; GPU share **17.9% / 21.2%** vs **34.9% / 49.6%**; transfers **36–54** experts vs **78–183**. End-to-end on H100 DeepSeek-R1 **1.45–4.40×** vs strongest baseline; A6000 **1.16–3.86×**. Offline large-batch numbers on big GPUs; magnitudes directional, **minimax hot-expert selection** transferable.

llama.cpp gives practical share rules:
- CPU share applies only to **deduplicated cache-miss experts**, once cache is full; fraction of misses, not half the model.
- Qwen4-35B-A3B UD-Q4_K_M (19,216 MiB experts) on RTX 5090/EPYC: cache 1,750 MiB (9%) share0 **11.65 ms/tok** vs share0.75 **13.78**; cache 6,000 MiB (31%) share0 **6.66** vs share0.75 **9.78** — here any share lost.
- RTX PRO 6000/Ryzen 9700X: cache 3,300 MiB (10%) share0 **18.80** → share0.75 **12.22**; cache 6,600 (20%) 12.25→8.97; cache 12,000 (37%) 7.24→6.58 at share0.5; cache 24,000 (74%) share0 **5.01** vs share0.75 **5.37**.
- PR #34318: untuned `-cmoe --moe-cache-mib N` **1.8–3.1× slower** than tuned args; `--moe-cache-cpu-share` is deliberately not auto-picked because “on an RTX 5090 every share is slower; on an RTX PRO 6000 share 0.75 takes a third off; on DGX Spark share is 3–6× slower.” **Share=1.0** can silently degrade once cache is full: on RX 6400 Qwen4 UD-IQ2_XXS, share0.85 23.7 tok/s at 73% hit, share1.0 17.6 tok/s at 11% hit, 14% slower than no share.
- CPU share only used with pinned host experts for in-graph lookup; needs **≥2 free CPUs**; with mmap’d/other programs using all CPUs, host lookup is much slower.

**Back-of-envelope for our P100/Qwen4**
Q4_K_XL expert ≈ 3 × 2048 × 512 × ~4.5/8 bytes ≈ **1.8–2.0 MB**. PCIe 3.0 x16 practical ~10 GB/s → **0.18–0.20 ms/expert upload**. Host read ~60–80 GB/s → **0.025–0.03 ms/expert**; CPU compute ~3.1M params × 2 FLOP × M_e at ~0.4–0.6 TFLOP/s practical → **0.01–0.02 ms × M_e**. Break-even upload vs CPU is around **M_e ≈ 15–30 tokens/expert**. A short 128–512 token prompt has average M_e = 4–16 (8 experts/256 per layer), exactly where CPU cold execution wins; a long 25K prefill with M_e average ~800, hot experts must go to GPU.

**Implementation**
1. Keep per-expert `M_e` vector from routing.
2. Estimate `t_cpu` from max(host read of distinct cold bytes, CPU FLOPs) with calibrated constants; estimate `t_gpu` from PCIe bytes + GPU GEMM; pick `k` hottest to GPU; CPU gets rest.
3. Run CPU as a fused packed call, not per-expert launches; overlap CPU with GPU resident hits; one join per layer.
4. Calibrate share/cache/threads per machine using a short trace; never use share=1.0 blindly; leave ≥2 cores; test pinned vs mmap.
5. For **short prefill**, default to “GPU resident hits + CPU cold” with **no upload** unless measured threshold says otherwise (same principle as Ostinato #1).

**Expected gain**
**3–8% prefill**, **2–5% decode** on miss-heavy requests; prevents fixed 0.9–1.0 share regressions.

---

### 2.6 #6 — QSA dense fast path for sequence ≤2051 tokens

**URLs**
- [NVIDIA Megatron-Bridge QSA docs: “Sequences with at most `budget + compress_ratio - 1` tokens select every visible token … dense core attention is used”](https://docs.nvidia.com/nemo/megatron-bridge/latest/apidocs/bridge/bridge.models.qwen.modeling_qwen4_exp.qsa.html)
- [Qwen4 HF blog: top 512 blocks / 2048 tokens + up to 3 tail](https://huggingface.co/blog/qwen4)
- [QSA Chinese explainer](https://zhuanlan.zhihu.com/p/2086422197103604035)

**Mechanism**
For QSA budget 2048 and compression ratio 4, any sequence ≤ **2051** tokens has at most 512 complete blocks, so top-512 selects **every** visible block. The reference implementation proves this from physical sequence shape (`all_selected`) and **skips the indexer entirely**, running dense causal core attention. For short prompts (<2051), running query-index projection, block scoring, top-k, and gather is pure overhead and can add spills/launches.

**Implementation**
- Add shape-proven shortcut: if maximum document length in batch ≤2051, route QSA layers to dense causal HFMA2 attention; **still compute and store pooled indexer K** as side-effect if future decode may cross 2051 (or rebuild pooled keys lazily from raw K). Do not skip index-cache production if it breaks later long-context decode.
- Keep exact dense causal mask and output gate; no quality change.
- For packed batches use document-relative lengths; THD conservative check per Megatron.

**Expected gain**
**1–5% short-prompt prefill**, exact; mostly removes top-k/gather/launch overhead at <512 tokens. Low effort, low risk.

---

### 2.7 #7 — Adaptive grouped GEMM / low-M expert path

**URLs**
- [Tencent HPC-Ops (GroupGEMM/FusedMoE/Attention)](https://cloud.tencent.com/developer/article/2628442)
- [SGLang FusedMoE source breakdown: 2E+1 launches, padding, M<16](https://pinghaoyang.com.cn/articles/insights/posts/sglang-fused-moe-grouped-gemm)
- [EPS-MoE dynamic grouped-vs-dense (Chinese summary)](https://jishuzhan.net/article/2082709024981532673)
- [acytoo grouped GEMM benchmark](https://acytoo.com/ladder/llm-tut-15-modern-moe/)
- [Switchboard MoE design notes: host tile_expert map](https://github.com/ChaoyuWang04/Switchboard_MoE-DeepEP/blob/main/docs/design_notes.md)
- [DeepGEMM CSDN article — unverified/AI-like, use only as background](https://blog.csdn.net/weixin_29081101/article/details/167436216)

**Mechanism**
- Qwen4 routed experts are tiny (width 512, hidden 2048). On decode/short prefill most experts have `M=1–8`; per-expert cuBLAS launches are launch-bound, and padding to group max wastes work. Grouped GEMM reduces launches and improves tile distribution, but **not always**: EPS-MoE reports grouped wins at batch <64 (1.00 vs 0.72), crosses near 128, dense wins at 512 (0.78 vs 1.00), with DeepSeek-V2 prefill +21–52% using dynamic selection. Treat exact crossover as hardware-specific; dynamic policy is sound.
- Tencent HPC-Ops reports GroupGEMM up to **1.88×** vs DeepGEMM at batch ≤64 and ~1.1× at large batch; FusedMoE up to **1.49×** vs TensorRT-LLM in TP; production QPM +30% Hunyuan / +17% DeepSeek. H20/Hopper `wgmma` results, **not P100**; mechanism transfers, numbers do not.
- Switchboard: naive per-expert 1.00×, `torch_vec` 1.30–1.40×, grouped Triton v2 1.58× at 4096 tokens, but v1 with in-kernel O(E) scan collapsed to 0.51× at 16K; host precomputed `tile_expert` via searchsorted essential. Fused gate/up+SwiGLU 2.22× at 4096.
- Current P100 engine: `p100_batch` uses FP16 dequant + `cublasHgemmStridedBatched`, groups small experts 8 down / 4 gate-up padded to group max, large experts (`>1024`) individually. Threshold 1024 is very high for short prompts; every expert is “small” but groups are padded to hottest member.

**Implementation**
1. Sort active experts by token count per layer; bucket counts (1–8, 9–32, 33–128, >128) rather than fixed expert-ID groups.
2. For each bucket choose group size minimizing `launch_count + padding_rows + tile imbalance`; split-K for M<16; individual `cublasHgemm` only for hot experts above measured threshold (test 128/256/512, not assume 1024).
3. Precompute host **tile→expert** map and offsets so GPU kernel does O(1) lookup per tile; never scan all E per tile.
4. Fuse gate/up and SwiGLU where current P100 path supports; avoid writing `x1/x3` intermediates.
5. Add env knobs for group sizes/thresholds; benchmark short (32/128/512), medium, long (8K/25K) shapes.

**Expected gain**
**2–6% total prefill**, **5–15% of MoE GEMM**; more short prompts where launch/padding dominate. Low risk if exact math preserved.

---

### 2.8 #8 — GDN chunked WY prefill + optional sparse recurrent events

**URLs**
- [InfoQ: FlashQLA / Qwen GDN high-performance optimization (Chinese, Alibaba Qwen)](https://www.infoq.cn/article/o9OcWNkkwgKvsZmgY45d)
- [SparseGDN, arXiv:2610.41420 (Zhejiang Univ. / ByteDance)](https://arxiv.org/html/2610.41420)
- [llama.cpp GDN chunked prefill PR #26001](https://github.com/ggml-org/llama.cpp/pull/26001)
- [Chinese GDN/chunked-prefill wiki](https://www.weigao.cc/ai-systems/llm-inference/gdn-chunked-prefill)
- [CSDN/Huawei: GDN inference full-chain, launch fusion](https://hwcomputing.csdn.net/6b079c5040858c2d881de57b.html)

**Mechanism**
- GDN prefill is recurrence `S_t = g_t S_{t-1} + update(k_t,v_t)`; token-by-token is serial. **WY/UT transform** groups 64 tokens (or 32 on smaller shared memory) into dense matrix products plus triangular solve; chunk state passed between chunks. InfoQ reports **2–3× forward** vs FLA Triton on Hopper, and notes 60–80% of heads have `alpha != 1`, enabling **sliding-window warmup** for sequence-parallel chunks (skip expensive correction matrix for those heads). Hopper/Blackwell code, hardware-independent algebra.
- SparseGDN: block-adjacent 16-token solve + dynamic recurrent-event selection; retains **~29%** of recurrent events, **1.50–1.94×** GDN-core prefill speedup over native FLA, RULER Δ **+0.017 / −0.115** aggregate and worst single-length drop ≤0.692. Approximate: skipped chunks preserve decay but omit read correction/write; outputs computed via group-local reconstruction. Needs quality gate.
- llama.cpp chunked GDN PR: +**11.8% pp2048**, +**12.1% pp8192** vs recurrent, byte-identical output; enabled only ≥128 tokens and Ampere+ BF16 tensor core, otherwise recurrent fallback. On P100 **no tensor cores**, so implement chunk matmuls with FP16 HFMA2 and test chunk 32/64; keep recurrent for short prompts/decode.
- CSDN GDN: decode prepare split into five kernel launches caused **49% NPU idle**; merging to one Triton launch improved **169.8→217.0 tok/s (+27.8%)**, TPOT **91.4→70.9 ms** on 910B2. GDN state is **not** quantized because state errors accumulate; keep FP32 accumulation/high precision. Launch-fusion lesson transfers to P100.

**Implementation**
1. For sm_60 add chunked WY/UT prefill behind threshold (e.g. ≥128 tokens) using HFMA2 with FP32 state/accumulation; keep recurrent for decode/short prompts.
2. Tune chunk size 32 vs 64 for P100 shared memory/occupancy; 128×128 state per head is large.
3. Eliminate tiny prepare launches (norm, split, reshape, l2norm, conv/gate) by fusing into GDN input/convs; check current `gdn_rec_cols_pipe_kernel` vs chunk path.
4. Optional later: block-adjacent 4×16 solve + dynamic event selection (SparseGDN), only after exact chunked path passes quality gates; RULER/needle at 64K–1M and tool-call tests.
5. Quality gates: exact chunked path acceptance-equivalent; sparse path KL/perplexity/needle.

**Expected gain**
Current GDN recurrence ~989 ms + conv ~106 ms in a 15,075 ms prefill (**~7.3%**). 1.5–2× recurrence win saves **~330–500 ms (~2.2–3.6% total prefill)** at 25.7K; at 1M/long prompts GDN share grows and gain is larger. Low risk for chunked, medium for sparse.

---

### 2.9 #9 — Approximate MoE research bet: low-score substitution + Keep-Orig top-k trim

**URLs**
- [Nanjing University ISCA 2026 SMoE summary (Chinese)](https://cs.nju.edu.cn/lm/post/2026-04-17-isca-2026-smoe-edge-inference/index.html)
- [SMoE arXiv:2508.18983](https://arxiv.org/abs/2508.18983)
- [AI Trend: MoE offloading, SMoE caveats](https://ai-trend.me/zh/study/moe-expert-offloading/)
- [AILog: fewer experts / Keep-Orig / stopping (Chinese)](https://aimodeling.com/news/slug/moe-fewer-experts-routing-gain)
- [Original paper arXiv:2612.20396](https://arxiv.org/abs/2612.20396) (linked by AILog)

**Mechanism**
- **SMoE** observes top-k active experts have very unequal gate scores; low-score experts contribute little. If a low-score active expert is not resident, substitute a cached idle expert with similar historical score instead of PCIe/CPU work; prefetch only high-score predicted experts; balance CPU vs PCIe with two-pointer scheduler. Reported: batch1 **−24%**, batch3 **−35%**, A6000 up to **−48%** latency, hit >60%, near-lossless quality at threshold <0.35 on Gaokao/MMLU/HumanEval. **Not exact**; changes output. Gate distribution on Qwen4 unknown and top-8 weights may be flatter/sharp than Mixtral/Qwen1.5-MoE.
- **Fewer experts with Keep-Orig**: Qwen3-30B-A3B top-8→4, keep original (un-renormalized) weights: batch speed **1.26× / 1.29× / 1.18×** on MATH/GPQA/AIME; quality MATH **85.6 vs 85.2**, GPQA **67.3 vs 68.2**, AIME **53.8 vs 50.0**. Key: **do not renormalize** (Renorm hurt GPQA/AIME and lengthened outputs). End-to-end wall time improves only if extra generated tokens do not eat gain (MATH Keep-Orig 989.4 s vs full 1,264.5 s; Renorm 1,299.5 s). GPT-OSS/Gemma needed different rules.

**Why it fits**
On 16 GB P100, every avoided cold expert is ~0.2 ms PCIe or CPU work; cutting active experts 8→6 or 8→4 also cuts expert weight reads and verify MoE work roughly proportionally. Only family with **10–30% decode** potential without new hardware.

**Implementation / guardrails**
1. Do **not** enable by default. Log gate-score distributions per layer for Qwen4; find fraction top-8 scores below thresholds 0.02/0.05/0.1.
2. Off-by-default “low-score tail substitution”: if `score_i < τ` and chosen expert non-resident, substitute best resident expert with closest historical score; otherwise exact. Exact fallback for tool-call/code modes until proven.
3. Top-k trim start top-6 with Keep-Orig; test top-4 only non-critical workloads. Never renormalize; measure output length and early-stop.
4. Quality gates: MATH/GPQA/AIME-style, HumanEval/MBPP/LiveCodeBench, tool-call closure, long-context needle, KL vs exact. Reject if p90 session time or accuracy regresses even if tok/s rises (AILog warning).
5. Treat SMoE and top-k trim as **separate** experiments; do not combine until each characterized.

**Expected gain**
SMoE **10–25% decode** on miss-heavy P100 windows (not 48% A6000 headline); top-6 Keep-Orig **5–12% decode** if quality holds. High uncertainty; rank below exact wins.

---

### 2.10 #10 — Trace-driven autotuner / policy selector

**URLs**
- [llama.cpp PR #34318 (`--moe-cache-fit`)](https://github.com/ggml-org/llama.cpp/pull/34318)
- [llama.cpp MoE cache docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- [AI Trend: COPE and adaptive offloading policies](https://ai-trend.me/zh/study/moe-expert-offloading/)
- [AdaOffload alphaXiv Chinese](https://www.alphaxiv.org/zh/abs/2611.10219)

**Mechanism**
Best policy depends on model quant, cache size, CPU/RAM speed, PCIe generation, batch/context, and prompt type:
- llama.cpp PR #34318: untuned args **1.8–3.1× slower** than tuned; Qwen4 35B on 24 GB fit 84→149 tok/s; on 8 GB 70→104; on 16 GB Mac mini auto-fit ~5% slower than manual sweep. `--moe-cache-cpu-share` left to measurement because optimal was 0 on RTX 5090 and 0.75 on RTX PRO 6000.
- HeteroMoE and AdaOffload: adaptive q reaches **94.8%** (concurrency 1) and **99.2%** (concurrency 8) of best exhaustive fixed q across four platforms; online sensing cost ~4.04% in sampled forwards. Prefill policy switches between prefetch (long prefill, nearly all experts) and mixed CPU/GPU (short prefill).
- COPE: hardware/workload changes can reorder policy rankings; measuring operator combinations on target + replaying offline routing traces predicts fastest policy **24–100% more accurately** than baselines.

**Implementation**
1. Tiny calibration harness: 2 cache sizes × shares {0, 0.25, 0.5, 0.75, 0.9} × ubatch {512, 2048, 4096} × grouped threshold {64, 128, 256, 512}; record routing trace and per-stage times. Mirrors llama.cpp `moe-cache-tune.py` and HeteroMoE calibration.
2. Fit per-token time model: base + upload + CPU + split + overlap (llama.cpp model template). Replay traces to choose cache size, share, ubatch, threaded count, grouped threshold.
3. Add policy selection for spec width and residency; refresh after model/quant/context/driver changes. Log equivalent config.
4. Use offline traces + holdout prompts; avoid overfitting one story prompt; include code/chat/tool-call and short/long context.
5. Gate: compare predicted vs measured within 10% (llama.cpp script errors if worse); re-run on held-out workload.

**Expected gain**
**10–30%** over an untuned/hand-guessed config; mostly protects other wins from config drift. Low-medium effort; low risk.

---

## 3. Topic-by-topic survey (additional notes)

### 3.1 MoE offload, cache, placement, prefetch, CPU+GPU, PCIe

- **Ostinato** (above) is the strongest match for `16 GB + local-agent short prefills`. Key numbers: 84.6% route coverage from 51.8% bytes (DeepSeek), 75.4% from 48.4% (Qwen3.8), cold 3.3–5.5 tokens, 0.82 s vs 2.4–3.4 s wait, 2.5–6.6× wait reduction. [P]
- **HeteroMoE** (above) gives minimax cost model + hottest-first transfer; 0.10–0.17 ms host decision on A6000; GPU share drops to 18–21%. [P] Chinese alphaXiv summary.
- **Strata Chinese article**: cache 2,048 slots 45.23 tok/s, split misses 48.23; 14,605 slots 90.26/91.92; 59.4% experts carry 92.8% routes; split matters more when cache is small. [M] [URL](https://momoyeyu.github.io/posts/ai-infra-strata)
- **llama.cpp CPU share**: share only misses once cache full, dedup expert count not tokens, optimal 0.5 at 37% cache, 0 at 55%+, share1.0 warning, needs ≥2 free CPUs, pinned host experts; untuned 1.8–3.1× slower. [P]/[M]
- **ExpertFlow** (DAC 2026, Chinese blog): T5-style RPP 7.21 MB predicts all token/layer routing in one forward (95% in-domain, 5–10 pt cross-domain drop); token scheduling +17% Switch-128 / +3% Switch-32; ECE cross-layer slots hit **91.96%**, **+61.15%** over LRU; 10× only extreme, normal 1.5–2×. [P-ish blog] [URL](https://marsggbo.github.io/blog/2026/DAC2026-ExpertFlow%E9%AB%98%E6%95%88-MoE-%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F%E5%8D%95%E5%8D%A1%E9%83%A8%E7%BD%B2%E7%9C%81%E5%86%85%E5%AD%98%E6%8F%90%E9%80%9F%E5%BA%A6)
- **Prefetch is not always good**: Bevy (via AI Trend) argues with GPU cache, prediction gets less accurate; schedule runahead instead; up to **3.46×** vs llama.cpp on concurrent requests. On single-user P100, only limited applicability; for multi-request server, runahead can expose real next-layer needs. [P] [C]
- **Speculative decoding + offload**: SP-MoE/Specter use draft tokens to prefetch experts; verification increases distinct experts and PCIe contention; Specter reports 1.50× average / 1.88× max TPOT improvement single-request. Important interaction with our DFlash2 spec8: more verify rows means more distinct cold experts; cap verify width when misses dominate. [P] via AI Trend.
- **PagedMoE** SSD + cross-precision expert caching (avg 2.5 bits, 397B 8.89 tok/s with 24 GiB cache, near INT4 quality). Not needed for 16GB + RAM, but the “bits are part of placement policy” idea is relevant if RAM pressure grows. [P] via AI Trend.
- **AdaOffload**: adaptive q near oracle; prefills choose prefetch vs mixed CPU/GPU by observed prompt length; 94.8–99.2% of best fixed q; online sensing ~4%. [P] [alphaXiv](https://www.alphaxiv.org/zh/abs/2611.10219)

### 3.2 Grouped GEMM, low-M experts, all-expert routing

- **Qwen4 low-M reality**: at 25.7K prefill average M_e ≈ 805 (8/256 per token), but at short tool returns (64–512 tokens) average M_e ≈ 2–16; grouped GEMM and padding policy must be shape-aware. Current groups of 4/8 often pad cold experts to hottest member.
- **EPS-MoE**: dynamic grouped vs dense; grouped wins <64, dense >256, +21–52% prefill on DeepSeek-V2. Directional, not P100. [C] [URL](https://jishuzhan.net/article/2082709024981532673)
- **acytoo**: grouped vs naive on Qwen/DeepSeek-style 256 experts; batch1 1.72–1.75×, diverse batch128 1.81×; with 8 experts/repeated prompts grouped can lose (0.94–0.95×) due fixed scatter/cumsum when only 2 experts active. Lesson: dynamic grouped is not automatic. [M] [URL](https://acytoo.com/ladder/llm-tut-15-modern-moe/)
- **Switchboard**: naive per-expert 1.00×, grouped v2 1.58× at 4096, but v1 O(E) scan 0.51× at 16K; host precomputed tile map essential; fused gate/up/SwiGLU 2.22× at 4096. [M] [URL](https://github.com/ChaoyuWang04/Switchboard_MoE-DeepEP/blob/main/docs/design_notes.md)
- **Tencent HPC-Ops**: GroupGEMM 1.88× vs DeepGEMM at batch≤64 (H20), FusedMoE 1.49× vs TRT-LLM; production QPM +30%/+17%; the mechanism is persistent/tile scheduling/AB swap/padding reduction, not applicable to P100 as numbers. [M]/[P self-report] [URL](https://cloud.tencent.com/developer/article/2628442)
- **SGLang FusedMoE**: per-expert loop up to `2E+1` launches; M<16 cuBLAS poor; align/pad to `BLOCK_SIZE_M`; `expert_ids` per tile; static shapes for CUDA Graph; padding cost controlled by block size. [P] [URL](https://pinghaoyang.com.cn/articles/insights/posts/sglang-fused-moe-grouped-gemm)
- **All-expert routing [X]**: Qwen4 is top-8 of 256 (3.125%); all-expert routing multiplies MoE FLOPs and expert weight reads by **32×**. At 25.7K prefill, routed MoE is ~51.84 TFLOP; all-expert would be ~1.66 PFLOP → ~104 s at 15 TF/s vs ~15 s total now. Decode would stream all ~18 GB Q4 experts per token → ≥30 ms/token (~33 tok/s ceiling) before dense layers. **Do not implement.** Dynamic active-expert increase only helps arithmetic intensity at large batch; it does not improve throughput when compute/bandwidth are already used (Chinese survey notes this explicitly). [X]
- **Low-score / fewer experts**: see §3.5 and #9; reducing active experts can help but changes math and can lengthen reasoning.

### 3.3 Short-prompt prefill bottlenecks

- **Where time goes**: weight reads + launch/underutilization, not FLOPs. A 64-token prompt gives tiny GEMMs, many experts with M=1–2, QSA selection/gather overhead, and CPU/PCIe split overhead.
- **Ostinato** (#1): short tool turns touch many experts but a static cross-layer pool covers most routes; cold experts receive 3–5 tokens, below copy break-even, so compute cold on CPU and keep GPU hits in place. 2.4–3.4 s → 0.82 s wait on DeepSeek; Qwen3.8 3.82→0.67 s. [P]
- **QSA dense shortcut** (#6): ≤2051 tokens no sparse selection needed; NVIDIA/Megatron explicitly skips indexer and uses dense causal attention. [P]
- **LAPS — length-aware prefill serving** (MLSys 2026): separate short-prefill and long-prefill pools/queues; short-prefill batch waiting window + length bucketing + CUDA Graph; reports **>30% lower prefill latency**, **+35% throughput** (Qwen2.5-32B prefill, H200), **28% fewer SLO violations**; short 64-token prompts with 4096 token budget can batch up to 64 requests to fill GPU. [P] [PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/bbb7506579431a85861a05fff048d3e1-Paper-Conference.pdf) Chinese explainer: [zhangge.dev](https://zhangge.dev/model-inference/length-aware-scheduling/). Not directly useful for strict single-user P100; useful if server handles concurrent short prompts.
- **Speculative Prefill — marketing/unverified [U]**: Zhihu post claims Qwen3.6-35B on Mac with `Qwen3.5-4B-DFlash` draft and `keep_pct=0.2` turned a 28-token prompt from **18.7→66.2 tok/s (3.5×)**; same post says extremely short (<100) and long (20K+) prompts don’t benefit and MTP was disabled. Single setup, no independent replication, and model/engine differ; **do not treat as P100 evidence**. [URL](https://zhuanlan.zhihu.com/p/2053193167466402148) [C/U]
- **Prefix cache**: Zhihu/SARATHI notes at small batch decode cost per token can be ~200× prefill cost per token; caching generated history avoids recompute; vLLM/SGLang prefix/radix cache can cut multi-turn TTFT substantially. Juejin GLM-5.2/Kimi-K3 report 77–82% cache hit and an 18× throughput gap between online and offline. On Qwen4 hybrid, prefix cache must include QSA compressed index keys and GDN state checkpoint or it will miss/rewrite. [C]/[P] [URL](https://zhuanlan.zhihu.com/p/693556044), [Juejin](https://juejin.cn/post/7681426752795918388)
- **ContextPilot** (Zhihu): detect overlapping context blocks, reorder/dedup, reuse KV cache, add annotations to preserve semantics; claims **3× prefill** with quality maintained on RAG/agent workloads. Single blog/paper claim; high complexity for non-prefix reuse; consider only for repeated RAG docs/agents. [C] [URL](https://zhuanlan.zhihu.com/p/2010425058682770994)

### 3.4 Prefill/decode disaggregation

- **Cluster wins**:
  - Tencent TKE/NVIDIA Dynamo on vLLM: P90 TTFT **30–40%** of baseline, ITL ~**30%** better, throughput **1.3–1.5×** at 64–128 concurrency. [M] [URL](https://developer.cloud.tencent.com/article/2515122)
  - NVIDIA Dynamo 72B, mostly short context up to 32K: P TP1 on high-compute GPU, D TP2 on high-bandwidth GPU, **P:D ≈ 1:3**; response time halved, cost −50%. [M vendor] [URL](https://developer.nvidia.com/zh-cn/blog/deploying-a-72b-model-using-nvidia-dynamo-to-improve-pd-separation-performance)
  - Juejin GLM-5.2 B300 2P2D with Mooncake RDMA: 4,740 tok/s offline; Kimi-K3 single instance + router beat cross-machine RDMA due transfer overhead; 82% cache hit drove 18× throughput gap. [M] [URL](https://juejin.cn/post/7681426752795918388)
  - LMCache says DPD only pays if KV transfer between pools is faster than recompute; with NIXL/EFA reports up to 66% lower per-token latency and 64% more output throughput on Llama 3.3 70B. [M vendor] [URL](https://blog.lmcache.ai/zh/2026/12/14/lmcache-x-amazon-sagemaker-hyperpod%EF%BC%9A%E5%AE%9E%E7%8E%B0-prefill-decode-%E5%88%86%E7%A6%BB/)
  - DistServe paper: up to 7.4× more requests / 12.6× tighter SLO; specific models/clusters, not universal. [C summary] [URL](https://juejin.cn/post/7706107738241138697)
- **Small-cluster negative**: TT Lab same-server split with small prefixes: TTFT p50 **34→286 ms**, p99 **73→592 ms**, req/s **10.9→6.5** at 2 prefixes/concurrency 4; at 24 prefixes c4 64→518 ms, 8.1→4.8 req/s. Splitting on a slow/shared link adds transfer and loses locality. [M] [URL](https://ttlab.hopto.org/blog/dynamo-adoption-04-disaggregated-serving-on-small-cluster?lang=zh)
- **For one 16 GB P100**: spatial P/D separation is **not applicable** (no second device; moving 1M int8 KV ~10 GiB over PCIe 3 takes ~1 s and competes with expert traffic; decode still can't hold full KV). Prefer **temporal disaggregation**: LAPS-style separate short/long prefill queues on the same engine, chunked prefill, decode guard budgets, and prefix cache. Keep long-prefill chunks bounded so decode TPOT stays stable. [C]/[P]

### 3.5 Speculative decoding (MTP/EAGLE/Medusa/DFlash/tree/adaptive)

- **MTP**: DeepSeek-V3 second-token acceptance 85–90%, ~1.8× decode; Qwen4 has 1-layer MTP, multi-step trained; llama.cpp on M5 +22% with 3 drafts. [P]/[C] [Zhihu DFlash2](https://zhuanlan.zhihu.com/p/2075674207401395413)
- **EAGLE/EAGLE-3**: feature-level autoregressive draft, accept length 3.8–6, 2.7–3.5×; EAGLE-2 dynamic tree +20–40% at same verification budget. No Qwen4 EAGLE checkpoint; not directly usable. [P papers] [Chinese breakdown](https://pinghaoyang.com.cn/articles/insights/posts/eagle2-dynamic-draft-tree)
- **Medusa**: parallel heads, no draft model, lower acceptance, 50–70%; no Qwen4 heads. Not applicable without training. [P]
- **DFlash/DFlash2**: block diffusion draft, target feature KV injection into every draft layer, one forward produces block; DFlash2 adds rank-256/top-16 path selector (+0.6% cycle, AL 4.27→4.61 T0 / 3.78→4.25 T1 on a Qwen3-4B test) and 2-tap dynamic conv (16.5M params, +0.7% cycle) fixing suffix decay; Qwen4 card: **AL 4.354 T=1 / 4.664 greedy** at 40K, concurrency 64 on GB300; block size 8, 5 layers, sliding window 2048, draft KV 5120 B/token. [P] [txtmix Chinese](https://txtmix.com/posts/tech/dflash-block-diffusion-speculative-decoding-guide) [Zhihu](https://zhuanlan.zhihu.com/p/2075674207401395413)
- **P100 gap**: Reddit P100 table (single 16 GB P100, 256K, int8 KV, Unsloth MTP IQ4_NL vs RadixArk DFlash2): DFlash2 ~108.7 tok/s avg, median 117, raw acc 66.7%; Dec7 MTP ~106.8 avg, median 116.6, acc 71.9%; long 64–128K MTP ~95.4–95.7 tok/s, DFlash2 ~95.1. DFlash2 helps short/max burst (131.3 max), MTP helps long-context acceptance. [M community] [URL](https://www.reddit.com/r/P100Users/comments/1yf9dso/anyone_else_tested_the_new_qwen435ba3b_mtp) Treat as anecdotal; but confirms **adaptive draft-source routing** (DFlash2 short/code, MTP long/low-accept) is worth testing.
- **Tree attention**: tree mask requires custom mask kernel; helps EAGLE/Medusa; DFlash2 is block-parallel and uses block verification, so tree not needed unless adding multiple paths from top-16 selector. DFlash2 selector already chooses one path; a tree/top-k path search could improve AL at cost; not first priority.
- **Adaptive policies**:
  - vLLM Dynamic Speculative Decoding: `[[1,64,3],[65,128,1],[129,512,0]]` by batch size; Adaptive Verification per request using calibrated acceptance + measured cost curves; requires full CUDA Graph, no LoRA/PP; supported for EAGLE/MTP/DFlash/DSpark/standalone per docs, with version caveats. [P docs via babyno]
  - DSpark: confidence head gives prefix-survival probability; hardware-aware prefix scheduler chooses verify length; avoids verifying likely-rejected suffix. [C/P DeepInfer]
  - CurveK: use marginal `p_k >= c_r R(k-1)`; arm feedback from actual verify results; request-level smoothing; avoid only first-position acceptance. [P/C]
  - Shalfun caution: adaptive stop must not condition on sampled draft token identity in a way that changes proposal distribution; calibrate probabilities; correctness proof assumes original Q.
  - vLLM Qwen4 small-model overhead: MTP drafts 2/3 replayed as one CUDA graph via in-place metadata; parallel sampling masks across SMs; PDL overlap; 514 tok/s single request B300. Shows launch/metadata overhead is material at 3B active; P100 has even more launch overhead. [P vLLM blog]

### 3.6 KV cache compression, int8, paging

- **Qwen4 trained NVFP4 KV**: vLLM 1M in 8 GiB NVFP4, 3.6× smaller than BF16, only 10 QSA layers; 30 GDN layers no growing KV. This is the strongest argument that Q4 target KV is in-distribution for Qwen4, unlike generic models. [P]
- **8-bit vs 4-bit quality**: AI Pulse 35 weight quant combos: 8-bit nearly free (llama q8_0/EXL3 KLD movement <0.00012; vLLM FP8 +0.0004–0.0006); 4-bit penalty grows with context; 64k cache 4 GiB f16 → 2.13 GiB q8 → 1.13 GiB q4. [C/M] Lin Blog: INT8 risk-controlled, INT4 broke tool call on 100K agent trace; INT8 one error recovered. [C/M]
- **P100 compute caveat**: GP100 no DP4A/INT8 tensor cores; int8 dot is emulated (round 1 measured ~3.95 TOP/s vs 15.8 FP16). DCU experiment: storage-only int8 0.71–1.00×; need native low-precision consume and fused dequant; first prefill 0.914× so don't use int8 path on first/short chunk; end-to-end attention only 3.9–7.6% so service gain small (+0.536%). On P100, the win is memory bytes and cache slots, not arithmetic. Fuse into QSA/HFMA2 and avoid BF16 materialization. [M]
- **Paging**: PagedAttention reduces fragmentation and enables prefix sharing/swap, but single-sequence long context has no fragmentation problem; a paged-vs-contiguous benchmark found paged throughput **0.32–0.77×** contiguous, memory equal within 0.9%, because paging copies and preallocates pool (random-weight small model, caveat). vAttention/VMM decouples allocation from kernel and keeps contiguous VA; Chinese survey covers both. For our single P100, **do not add paging for speed**; use contiguous/streamed QSA KV, ring for DFlash2, prefix/radix cache for sharing. [C] [cnblogs survey](https://www.cnblogs.com/wujianming-110117/p/19019552), [paged analysis](https://github.com/Suraj-Sedai/paged-kv-cache-analysis)
- **Prefix/radix**: caching prefix + generated KV is high value for agent system prompts/tool definitions; QSA hybrid requires indexer cache ownership aligned to pages (`full_slot/4`) and GDN state checkpoints; vLLM/SGLang support prefix caching on Qwen4. [P LMSYS/vLLM]

### 3.7 Linear attention / GDN

- **FlashQLA (Alibaba Qwen, InfoQ)**: GDN chunked WY; four steps (KKᵀ + inverse, W/U projection, chunk recurrence, output); only recurrence step serial. FLA materializes W/U/S to HBM each kernel → bandwidth waste. FlashQLA splits into two fused kernels, auto intra-GPU sequence parallel based on SM occupancy and sequence length, and exploits sliding-window property (60–80% heads alpha !=1) to skip correction matrix via warmup. 2–3× forward, ~2× backward vs FLA on Hopper; auto CP helps large TP/small models; not bit-deterministic with CP on. [P] [InfoQ](https://www.infoq.cn/article/o9OcWNkkwgKvsZmgY45d)
- **SparseGDN**: ~29% events, 1.50–1.94× core, RULER aggregate ±0.1, worst −0.692; approximation boundary; block-adjacent solve + dynamic selector; 4×16 blocks; deferred W; CSR events; 2-chunk group output reconstruction. Quality good on Qwen3.5-4B/9B at 4K–128K, but Qwen4-35B at 1M/tool use must be tested. [P] [arXiv](https://arxiv.org/html/2610.41420)
- **llama.cpp chunked GDN**: chunked path only Ampere+ BF16 tensor core, ≥128 tokens; +11.8–12.1% pp, byte-identical; fallback recurrent. P100 must write own HFMA2 chunk path. [P PR #26001]
- **GDN state precision/launch**: CSDN/Huawei says state must stay high precision (FP32 accumulation), don't quantize state; five prepare kernels caused 49% idle, fusion gave +27.8% tok/s; chunk size depends on UB/shared memory (32/64). For P100, fuse small GDN ops, keep state FP32, test chunk 32/64. [M/C] [CSDN](https://hwcomputing.csdn.net/6b079c5040858c2d881de57b.html)
- **GDN + speculative**: verify multiple tokens needs state rollback/recovery (GDN-RecoverSSM); DFlash2 draft has its own state; target verify must roll back GDN state to accepted prefix. Internal engine handles commit, but adaptive verify width should ensure state rollback path is cheap. [C]

### 3.8 QSA / sparse attention / KV selection

- **QSA is trained, not post-hoc**: block-4 mean-pooled compressed index keys, 4 indexer heads + 1 shared key, top-512 blocks, 2051 max positions, final softmax on original uncompressed K/V. Do not replace with Quest/H2O token dropping; QSA already selects blocks and was trained with hard top-k. [P]
- **QSA index cache 80%**: only one BF16 compressed key per 4 tokens + 4-slot ring; page-aligned `full_slot/4` for radix cache; avoids retaining raw index keys. If engine keeps raw index keys, adopt. [P LMSYS]
- **QSA dense shortcut**: ≤2051 tokens selects all; reference skips indexer. [P NVIDIA]
- **QSA selection reuse**: IndexShare MTP (SGLang) and our proposed verify-row reuse; measure overlap first. [P + hypothesis]
- **QSA top-k cost**: internal P100 QSA select 519 ms at 25.7K (3.4%), `block_topk_reg_kernel<33>` spills 344 B; long context top-k can dominate. Prior round suggests radix/top-k fusion and reducing spill; not new in this round. [internal]
- **Quest** (query-aware page min/max) is a post-hoc page selector for standard attention; QSA's learned compressed indexer is better aligned with Qwen4; do not bolt Quest on top unless QSA misses recall. Chinese breakdown: [pinghaoyang Quest](https://pinghaoyang.com.cn/articles/insights/posts/quest-page-sparse-attention). [C]

### 3.9 Adaptive policies

- **Single knob does not transfer**: EV/quant/context/CPU change optimal cache/share/ubatch/spec width. llama.cpp PR #34318, COPE, AdaOffload, HeteroMoE all converge on **measured cost model + replay**.
- **Policy state dimensions**: prompt length bucket (short tool turn vs long prefill), cache fullness, distinct cold experts, tokens per cold expert, context length, batch/concurrency, DFlash2 raw acceptance/last-window AL.
- **Actions**: (a) spec verify width / draft source; (b) prefill split vs upload threshold; (c) hottest-k transfer to GPU; (d) grouped GEMM bucket/threshold; (e) cache residency refresh; (f) QSA selection reuse only if overlap high.
- **Instrumentation**: log gate score histogram, top-512 overlap, per-position acceptance, cold expert M distribution, cache hit by VRAM vs tier (internal logs already show inconsistent hit accounting: 91–98% vs one 38.2% request), CPU miss wait, PCIe bytes, per-layer join time.
- **Safety**: approximate policies (SMoE, top-k trim, SparseGDN, selection reuse) need per-task quality gates and exact fallback; do not mix several approximations at once.

---

## 4. Negative results and marketing/unverified claims

1. **All-expert routing [X]**: 32× more MoE compute/weight reads for Qwen4 top-8/256; not viable. Increasing active experts only helps arithmetic intensity at large batch; no throughput win here.
2. **Fixed CPU share near 1.0 [X]**: llama.cpp measured share1.0 14% slower than no share on Qwen4/RX6400; share0.9/0.75 can lose on large cache; always calibrate. CPU share only after cache full, dedup misses, leave 2 cores.
3. **PagedAttention as a P100 speedup [X for single sequence]**: paging is for fragmentation/sharing; one long sequence can be contiguous/streamed. One benchmark measured paged 0.32–0.77× contiguous (random weights caveat). Use paging only for multi-request/prefix sharing.
4. **INT8 KV storage-only [X]**: DCU 0.71–1.00×; P100 lacks DP4A/INT8 tensor cores. Must fuse dequant into HFMA2 attention and avoid BF16 writeback; expect memory gain first, modest speed.
5. **4-bit KV without quality gate [X]**: Lin Blog INT4 broke tool call; AI Pulse 4-bit cost grows with context. Qwen4 NVFP4 training helps but does not remove need for needle/tool-call/KL tests.
6. **DFlash2/INT8 backend interaction [caution]**: Anthony Morley's INT8 KV + DFlash at 128K collapsed to 13 tok/s vs 101.7 BF16; test full path, not just attention.
7. **Prefetch always helps [X]**: Bevy shows with GPU cache, predictions can be inaccurate and waste PCIe; runahead/concurrent requests can beat prefetch. For single-user, don't build a heavy predictor before measuring; static cross-layer pool first.
8. **PD separation on one GPU / small cluster [X]**: TT Lab same-server split increased TTFT ~8–10× and cut throughput; cross-machine only with fast RDMA/NVLink and when transfer < recompute. Single P100: no spatial P/D.
9. **Speculative Prefill 3.5× [U]**: single Zhihu setup, Mac/MLX, Qwen3.5-4B DFlash draft, no replication; own post says extreme short/long don't benefit. Do not prioritize for P100.
10. **DeepGEMM CSDN numbers [U]**: article looks AI-generated with convenient 35%→78% utilization tables; no reproducible repo details. Use Tencent/Switchboard/primary for grouped GEMM.
11. **HPC-Ops 1.88× GroupGEMM [hardware-specific]**: H20/Hopper wgmma; not P100. Mechanism only.
12. **SMoE 48% / ExpertFlow 10× [conditional]**: A6000 edge / extreme constrained scenarios; normal ExpertFlow 1.5–2×; SMoE quality only tested on selected benchmarks and threshold <0.35; not exact. Do not quote as P100 defaults.
13. **Fewer experts can be slower end-to-end [caution]**: k=4 Renorm lengthened MATH/GPQA outputs and total time; only Keep-Orig with natural stopping held up in one study. Always measure wall-clock and output length, not fixed-token tok/s.
14. **Qwen4 DFlash2 AL 4.66 [not P100]**: measured on GB300, 40K, concurrency 64, NVFP4 target; P100 measured tokens/window 3.39. Do not use vendor AL to predict P100.
15. **CPU prefill share config mismatch**: brief says enabled, earlier internal logs say 0. Verify live; per-row split findings depend on actual current path.

---

## 5. Implementation roadmap for our engine

### P0 — exact, low-risk, measure immediately

1. **DFlash2 draft KV ring 2048** (#2A): no math change; frees 1.25 GiB @256K / 5 GiB @1M.
2. **QSA dense shortcut ≤2051** (#6): exact; removes top-k/gather for short prompts.
3. **Instrument** top-512 overlap, per-position DFlash2 acceptance, per-expert M_e histogram, cold-expert counts, cache hit VRAM vs tier, CPU/PCIe time. This enables #3/#4/#5.
4. **Tune CPU share** per current cache size/PCIe/CPU; test share 0/0.25/0.5/0.75/0.9; verify no fixed 0.9–1.0; leave 2 cores. (#5 partial)
5. **DFlash2 adaptive verify** simple per-position policy (last 64 windows + cost table) (#3); exact if only prefix truncated.
6. **Grouped GEMM group/threshold sweep** (#7): sort experts, test thresholds 128/256/512, split-K small M.

### P1 — medium effort, likely largest gains

7. **Ostinato-style global pool + split short prefill** (#1): start with offline 40×256 frequency profile, global slots, route-level GPU resident/CPU cold, no upload for n<256/512; borrowed scratch slots. This is the main architectural change.
8. **HeteroMoE minimax hot-expert split** (#5): replace fraction split with per-expert M sorted `k`; fused CPU floor; calibration constants; only for misses.
9. **QSA KV Q8K+Q4V fused** (#2B): after ring; benchmark 64K/256K/1M, DFlash2 path included; quality gates.
10. **QSA IndexShare for verify rows** (#4): after overlap measurement; if ≥90–95% overlap, implement anchor selection reuse + FP8 indexer.
11. **GDN chunked WY sm_60** (#8): FP16 HFMA2, chunk 32/64, ≥128 tokens; measure exact parity; optional sparse later.

### P2 — research / approximation, gated

12. **SMoE low-score substitution + top-6 Keep-Orig** (#9): log gate distributions first; separate A/B; never default until quality and p90 session time hold.
13. **Autotuner / policy selector** (#10): calibrate cache/share/ubatch/grouped/spec width; replay traces; include code/chat/tool workloads.
14. **LAPS dual-queue / prefix-aware scheduler** if multi-request: short/long prefill queues, length buckets, prefix/radix cache including QSA pooled keys.
15. **PD separation**: do not implement on single P100; revisit only with second GPU + NVLink/fast interconnect and measured KV transfer.

### Indicative combined target (non-additive)

- P0 exact/tuning: median decode **+5–12%**, short prompt **+3–8%**, memory **−1.25 GiB @256K**.
- P1: another **+8–20% decode** (spec + IndexShare + KV/cache), **+5–15% short-turn session** (Ostinato), **+4–10% prefill** (GDN/grouped/HeteroMoE), memory **−3–7 GiB @1M**.
- Caveat: current baseline is already tuned on P100; do not add vendor percentages. Measure interleaved, same clocks/temp, same prompts, p50/p90 session and low-accept bins.

### Validation matrix

- **Exact paths**: DFlash2 ring, QSA dense, grouped threshold, CPU/GPU split, QSA selection reuse if exact? Greedy output byte/token-identical on 20+ prompts; parity binaries where available.
- **Approximate paths**: QSA selection reuse, Q4 K/V, SMoE, top-k trim, SparseGDN: forced-token KL/perplexity, needle at 64K/256K/1M, tool-call closure, code/math, p90 session time, output length.
- **Operational**: free VRAM under load, graph recaptures, temp/clocks (1328/715 MHz, <82°C), cache hit by tier, PCIe bytes, CPU miss wait, tokens/window, acceptance by position/context.
- **Adversarial**: repeated system prompt/prefix, long tool outputs, mixed short/long concurrent requests, low-acceptance chat, long reasoning, 1M needle; ensure long-prefill doesn't evict static pool.

---

## 6. Source index (by site)

### Primary papers / model cards / upstream
- Ostinato: [arXiv:2611.11533](https://arxiv.org/abs/2611.11533)
- HeteroMoE: [arXiv:2611.40668](https://arxiv.org/abs/2611.40668), [Chinese alphaXiv](https://www.alphaxiv.org/zh/abs/2611.40668)
- SparseGDN: [arXiv:2610.41420](https://arxiv.org/html/2610.41420)
- SMoE: [arXiv:2508.18983](https://arxiv.org/abs/2508.18983)
- Fewer experts: [arXiv:2612.20396](https://arxiv.org/abs/2612.20396)
- AdaOffload: [arXiv:2611.10219](https://arxiv.org/abs/2611.10219)
- LAPS: [MLSys 2026 PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/bbb7506579431a85861a05fff048d3e1-Paper-Conference.pdf)
- Qwen4: [HF blog](https://huggingface.co/blog/qwen4), [config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json), [vLLM](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)
- DFlash2 Qwen4: [RadixArk card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [config](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/raw/main/config.json)
- QSA: [NVIDIA Megatron-Bridge docs](https://docs.nvidia.com/nemo/megatron-bridge/latest/apidocs/bridge/bridge.models.qwen.modeling_qwen4_exp.qsa.html)
- SGLang Qwen3.8: [LMSYS blog](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next)
- llama.cpp MoE cache: [docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md), [PR #34318](https://github.com/ggml-org/llama.cpp/pull/34318)
- llama.cpp GDN: [PR #26001](https://github.com/ggml-org/llama.cpp/pull/26001)

### 知乎
- QSA explainer: https://zhuanlan.zhihu.com/p/2086422197103604035
- DFlash2 explainer: https://zhuanlan.zhihu.com/p/2075674207401395413
- Speculative Prefill + TurboQuant (unverified): https://zhuanlan.zhihu.com/p/2053193167466402148
- ContextPilot 3× prefill: https://zhuanlan.zhihu.com/p/2010425058682770994
- Prefix cache/radix: https://zhuanlan.zhihu.com/p/693556044
- Chunked prefill: https://zhuanlan.zhihu.com/p/1990066445888017077 , https://zhuanlan.zhihu.com/p/14689463165
- Qwen4 architecture/QSA: https://zhuanlan.zhihu.com/p/2113883438671476514
- 16G Qwen3.6 MoE llama.cpp ngram: https://zhuanlan.zhihu.com/p/2040709598194160423
- SMoE summary (Top): https://zhuanlan.zhihu.com/p/2064463802603721711
- KV cache quantization: https://zhuanlan.zhihu.com/p/4335176084

### CSDN / 博客园 / 技术栈 / 个人中文
- DeepGEMM grouped GEMM (unverified/AI-like): https://blog.csdn.net/weixin_29081101/article/details/167436216
- Qwen3.8 QSA architecture: https://deepseek.csdn.net/6a8ef95210ee7a33f29f0bc1.html
- GDN full chain (Huawei CSDN): https://hwcomputing.csdn.net/6b079c5040858c2d881de57b.html
- PagedAttention/KV survey (博客园): https://www.cnblogs.com/wujianming-110117/p/19019552
- Pascal vLLM cublasGemmEx (prior): https://www.cnblogs.com/boydfd/p/18606571
- MoE inference tuning (技术栈): https://jishuzhan.net/article/2082709024981532673
- MTP/DFlash/adaptive tuning (babyno): https://babyno.top/posts/2026/12/speculative-decoding-performance-tuning
- CurveK: https://liuzhao09.github.io/papers/curvek-batched-speculative-decoding.html
- shalfun speculative cost: https://shalfun.github.io/blog/speculative-decoding.zh.html
- AI Pulse KV quant: https://ai-pulse-lab.com/articles/2026-11-08/effects-of-kv-cache-quantization-on-qwen38-27b
- Lin Blog KV/attention drift: https://linlog.top/article/1331
- Strata Chinese: https://momoyeyu.github.io/posts/ai-infra-strata
- AI Trend MoE offloading: https://ai-trend.me/zh/study/moe-expert-offloading/
- ExpertFlow Chinese: https://marsggbo.github.io/blog/2026/DAC2026-ExpertFlow%E9%AB%98%E6%95%88-MoE-%E6%8E%A8%E7%90%86%E7%B3%BB%E7%BB%9F%E5%8D%95%E5%8D%A1%E9%83%A8%E7%BD%B2%E7%9C%81%E5%86%85%E5%AD%98%E6%8F%90%E9%80%9F%E5%BA%A6
- MTP/DSpark DeepInfer: https://pinghaoyang.com.cn/articles/insights/posts/deepinfer-speculative-decoding
- EAGLE-2 dynamic tree: https://pinghaoyang.com.cn/articles/insights/posts/eagle2-dynamic-draft-tree
- SGLang FusedMoE breakdown: https://pinghaoyang.com.cn/articles/insights/posts/sglang-fused-moe-grouped-gemm
- Quest breakdown: https://pinghaoyang.com.cn/articles/insights/posts/quest-page-sparse-attention
- GDN chunked wiki: https://www.weigao.cc/ai-systems/llm-inference/gdn-chunked-prefill
- Length-aware scheduling: https://zhangge.dev/model-inference/length-aware-scheduling/
- grouped GEMM tutorial: https://acytoo.com/ladder/llm-tut-15-modern-moe/
- AILog fewer experts: https://aimodeling.com/news/slug/moe-fewer-experts-routing-gain
- LAPS Chinese notes: https://zhangge.dev/model-inference/length-aware-scheduling/

### 掘金
- PD separation DeepSeek-V3 W8A8: https://juejin.cn/post/7586901995429838857
- GLM-5.2/Kimi-K3 B300 PD/cache/spec: https://juejin.cn/post/7681426752795918388
- PD separation explainer: https://juejin.cn/post/7706107738241138697
- Qwen4-35B-A3B Strata 1M local build: https://juejin.cn/post/7717924574780751910
- Strata 125B cache nonlinearity (prior): https://juejin.cn/post/7702145042349752363

### 腾讯云 / 阿里云 / 华为 / InfoQ
- Tencent HPC-Ops: https://cloud.tencent.com/developer/article/2628442
- Tencent HPC-Ops update (prior): https://cloud.tencent.com/developer/article/2688857
- Tencent TKE Dynamo PD: https://developer.cloud.tencent.com/article/2515122
- Alibaba RTP-LLM relevance MoE dynamic tuning: https://developer.aliyun.com/article/1709230
- Alibaba PAI Megatron-Core grouped GEMM (prior): https://developer.aliyun.com/article/1430284
- InfoQ FlashQLA GDN: https://www.infoq.cn/article/o9OcWNkkwgKvsZmgY45d
- InfoQ Kuaishou grouped GEMM (prior): https://www.infoq.cn/article/jmgdd6n1vgc64kjikxyp
- Huawei/Ascend GDN: https://hwcomputing.csdn.net/6b079c5040858c2d881de57b.html

### Bilibili / Gitee / GitHub / community
- P100 Qwen4 field observation (MTP vs DFlash2 anecdotal): https://www.bilibili.com/video/BV1VemUzcE8r/
- Dual P100 16G (prior): https://www.bilibili.com/video/BV19c411w7wd/
- P100 Strata kernels/Qwen4 configs: https://github.com/zzzprojectpage/P100-Strata-Special-Kernels
- Scream-P100 Qwen4 two-card 768K: https://github.com/Megla123/Scream-P100/blob/main/docs/QWEN4-35B.md
- Strata upstream: https://github.com/Niko1221/Strata
- qwen4-p100 llama.cpp bring-up: https://github.com/doteyeso-ops/qwen4-p100
- Switchboard grouped GEMM notes: https://github.com/ChaoyuWang04/Switchboard_MoE-DeepEP/blob/main/docs/design_notes.md
- DCU INT8 KV: https://github.com/sinpeyw/qwen3.5-vllm-dcu-optimization
- llama.cpp PR #30966 CPU share: https://github.com/ggml-org/llama.cpp/pull/30966
- P100 multi-card Q4/Q6 Qwen4: https://github.com/Megla123/Scream-P100
- No relevant Gitee/GitCode code was found in this round; GitHub was the primary code host for these projects.

### English community supplementary (P100 measurements)
- P100 MTP/DFlash2 table: https://www.reddit.com/r/P100Users/comments/1yf9dso/anyone_else_tested_the_new_qwen435ba3b_mtp
- P100 100 tok/s Qwen4 report: https://llamaperf.com/report/3659be41-7b8a-4407-a00c-ec1c8a5ce1fe
- 16 GB Mac mini M4 `--moe-cache-fit` comparison (llama.cpp PR comment): https://github.com/ggml-org/llama.cpp/pull/34318

---

## 7. Open measurements

1. Live `STRATA_PREFILL_CPU_SHARE` and per-layer share policy; measure short 32/128/512/2048 prompts, not only 25K.
2. DFlash2 draft KV allocation: full-context vs 2048 ring; confirm actual VRAM at 256K/1M.
3. Top-512 QSA block overlap between adjacent verify rows at 4K/64K/256K/1M; if <80%, drop #4.
4. Per-position DFlash2 acceptance and verify time for k=1..8 across code/chat/tool; fit adaptive k*.
5. Cold-expert M distribution for Qwen4 short turns; if cold experts have >30 tokens, CPU branch may lose; adjust Ostinato threshold.
6. Trace-driven cross-layer pool coverage on 40×256 Qwen4: fraction of routes from 5,438 slots; compare uniform per-layer vs global frequency ranking.
7. Q8K+Q4V KLD/tool-call/needle at 64K–1M with DFlash2 enabled; test dequant overhead on HFMA2.
8. GDN chunk 32/64 shared-memory/register pressure on P100; exact parity vs recurrent.
9. Gate-score histogram for Qwen4 top-8 to estimate SMoE/top-6 potential; measure output length and p90 session, not fixed-token tok/s.
10. `--moe-cache-fit`-style calibration on the exact 20-core Broadwell + P100 + Q4_K_XL configuration; derive share/cache/ubatch map.
