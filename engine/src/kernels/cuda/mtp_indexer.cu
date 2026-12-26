#include "strata/kernels/mtp_indexer.hpp"
#include "strata/kernels/mrope.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
static_assert(D == 128 && R == 4 && ROT == 64, "mtp_indexer fixed geometry");

__device__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        float c, s;
        if (!(rt.cos != nullptr && rope_tab_cs(rt, zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
            const float theta_extrap = (zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}

__device__ __forceinline__ void append_one(const float* raw, int pos, int pos_base,
                                           const float* gamma, float epsilon,
                                           float* tail, float* dead, float* pooled, int64_t ring_blocks,
                                           int max_cells, float theta_scale, float freq_scale, float corr_low,
                                           float corr_high, float ext_factor, float mscale,
                                           const int32_t* mtab, const RopeTab& rt,
                                           float* values, float* partials) {
    const int d = threadIdx.x;
    if (pos >= 0 && pos < max_cells) {
        const int slot = pos % R;
        float incoming = 0.0f;
        if (d < D) {
            incoming = __half2float(__float2half_rn(raw[d]));
            if (slot < R - 1) tail[slot * D + d] = incoming;
        }
        if (pos == 0 || slot == R - 1) {
            float mean = 0.0f;
            if (d < D) {
                float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                for (int j = 1; j < R; ++j)
                    sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
                mean = __fmaf_rn(0.25f, sum, 0.0f);
            }
            float sq = d < D ? mean * mean : 0.0f;
            sq = warp_sum(sq);
            const int lane = d % 32;
            if (lane == 0) partials[d / 32] = sq;
            __syncthreads();
            sq = lane < THREADS / 32 ? partials[lane] : 0.0f;
            sq = warp_sum(sq);
            const float scale = rsqrtf(sq / D + epsilon);
            if (d < D) values[d] = scale * mean * gamma[d];
            __syncthreads();
            if (d < D) {
                const int b = pos / R;
                const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
                const float y = pooled_value(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                             ext_factor, mscale, mtab, pos == 0, rt);
                pooled[(std::size_t) (b % ring_blocks) * D + d] = y;
                if (pos == 0) dead[d] = y;
            }
        }
    }
    __syncthreads();
}

__global__ void append_steps_kernel(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                                    int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma,
                                    float epsilon, float* __restrict__ tail, float* __restrict__ dead,
                                    float* __restrict__ pooled, int64_t ring_blocks, int max_cells,
                                    float theta_scale, float freq_scale, float corr_low, float corr_high,
                                    float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    __shared__ float values[D];
    __shared__ float partials[32];
    for (int s = 0; s < n_steps; ++s) {
        const int pos = pos_dev[(std::size_t) s * pos_stride];
        append_one(raw + (std::size_t) s * D, pos, pos_base, gamma, epsilon, tail, dead, pooled, ring_blocks,
                   max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt,
                   values, partials);
        __syncthreads();
    }
}

__global__ void append_first_kernel(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                                    float* __restrict__ dead, float* __restrict__ pooled, float theta_scale,
                                    float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                                    const int32_t* __restrict__ mtab, RopeTab rt) {
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        const float incoming = __half2float(__float2half_rn(raw[d]));
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    float sq = d < D ? mean * mean : 0.0f;
    sq = warp_sum(sq);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = sq;
    __syncthreads();
    sq = lane < THREADS / 32 ? partials[lane] : 0.0f;
    sq = warp_sum(sq);
    if (d < D) values[d] = rsqrtf(sq / D + epsilon) * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const float y = pooled_value(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                 mtab, true, rt);
    pooled[d] = y;
    dead[d] = y;
}

__global__ void append_blocks_kernel(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                                     const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                                     float* __restrict__ pooled, int64_t ring_blocks,
                                     int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                                     float corr_low, float corr_high, float ext_factor, float mscale,
                                     const int32_t* __restrict__ mtab, RopeTab rt) {
    const int64_t b = first_block + blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0 ? __half2float(__float2half_rn(raw[(cell - p0) * D + d])) : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    float sq = d < D ? mean * mean : 0.0f;
    sq = warp_sum(sq);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = sq;
    __syncthreads();
    sq = lane < THREADS / 32 ? partials[lane] : 0.0f;
    sq = warp_sum(sq);
    if (d < D) values[d] = rsqrtf(sq / D + epsilon) * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const int rope_pos = pos_base + R * (int) b;
    const float y = pooled_value(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                 mtab, false, rt);
    pooled[(std::size_t) (b % ring_blocks) * D + d] = y;
    (void) last_block;
}

__global__ void append_tail_kernel(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;
    if (cell < p0) return;
    tail[s * D + d] = __half2float(__float2half_rn(raw[(cell - p0) * D + d]));
}

__global__ void local_step_kernel(const int32_t* __restrict__ global_steps, int64_t window_cells,
                                  int idx_top_k, int idx_block, int32_t* __restrict__ local_steps,
                                  int32_t* __restrict__ offsets) {
    const int64_t qi = blockIdx.x;
    const int32_t* g = global_steps + qi * 4;
    const int64_t n_kv = g[1], n_bid = g[2];
    const int64_t window_blocks = window_cells > 0 ? window_cells / idx_block : 0;
    const int64_t first = window_blocks > 0 && n_bid > window_blocks ? n_bid - window_blocks : 0;
    const int64_t ln = n_kv - first * idx_block;
    const int64_t width = ln < (idx_top_k + idx_block - 1) ? ln : (idx_top_k + idx_block - 1);
    int32_t* o = local_steps + qi * 4;
    o[0] = (int32_t) (ln > 0 ? ln - 1 : 0);
    o[1] = (int32_t) ln;
    o[2] = (int32_t) (ln / idx_block);
    o[3] = (int32_t) width;
    offsets[qi] = (int32_t) (first * idx_block);
}

__global__ void compact_kernel(const float* __restrict__ ring_pooled, const int32_t* __restrict__ global_steps,
                               int64_t ring_blocks, int idx_block, int64_t window_blocks,
                               float* __restrict__ compact) {
    const int64_t qi = blockIdx.y;
    const int64_t i = blockIdx.x;
    const int32_t* g = global_steps + qi * 4;
    const int64_t n_kv = g[1], n_bid = g[2];
    const int64_t first = window_blocks > 0 && n_bid > window_blocks ? n_bid - window_blocks : 0;
    const int64_t ln = n_kv - first * idx_block;
    const int64_t local_bid = ln / idx_block;
    if (i >= local_bid) return;
    const int d = threadIdx.x;
    if (d >= D) return;
    const int64_t src = (first + i) % ring_blocks;
    compact[(std::size_t) (qi * window_blocks + i) * D + d] = ring_pooled[(std::size_t) src * D + d];
}

__global__ void __launch_bounds__(256) scores_kernel(const float* __restrict__ ring_pooled,
                                                       const float* __restrict__ dead,
                                                       const float* __restrict__ q_idx,
                                                       const int32_t* __restrict__ global_step,
                                                       int64_t ring_blocks, int64_t window_blocks,
                                                       int64_t max_blocks, float* __restrict__ out) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int64_t n_kv = global_step[1], n_bid = global_step[2];
    const int64_t first = window_blocks > 0 && n_bid > window_blocks ? n_bid - window_blocks : 0;
    const int64_t ln = n_kv - first * R;
    const int64_t local_bid = ln / R;
    if (b > local_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = b == local_bid ? dead : ring_pooled + ((first + b) % ring_blocks) * D;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * D);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == local_bid && ln % R != 0) score += 1e9f;
        out[b] = score;
    }
}

__global__ void offset_ids_kernel(const int32_t* __restrict__ local_ids, const int32_t* __restrict__ local_steps,
                                  const int32_t* __restrict__ offsets, int64_t cap, int32_t* __restrict__ ids) {
    const int64_t qi = blockIdx.x;
    const int width = local_steps[qi * 4 + 3];
    const int off = offsets[qi];
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        ids[qi * cap + i] = local_ids[qi * cap + i] + off;
}
}  // namespace

void mtp_indexer_append_steps(const float* raw, const int32_t* pos_dev, int pos_stride, int n_steps,
                              int32_t pos_base, const float* gamma, float epsilon,
                              float* tail, float* dead, float* pooled, int64_t ring_blocks,
                              const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || !stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        ring_blocks <= 0 || max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("mtp indexer append_steps: bad geometry or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    append_steps_kernel<<<1, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, ring_blocks, int(max_cells),
        theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void mtp_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base,
                              const float* gamma, float epsilon,
                              float* tail, float* dead, float* pooled, int64_t ring_blocks,
                              const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n <= 0 || !stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        ring_blocks <= 0 || p0 < 0 || max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("mtp indexer append_batch: bad geometry or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* mtab = mrope_table();
    const RopeTab rt = rope_table_for(scaling);
    if (p0 == 0)
        append_first_kernel<<<1, THREADS, 0, st>>>(raw, gamma, epsilon, dead, pooled, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;
    if (hi >= first)
        append_blocks_kernel<<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(
            raw, n, p0, pos_base, gamma, epsilon, tail, pooled, ring_blocks, first, hi,
            theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    append_tail_kernel<<<R - 1, D, 0, st>>>(raw, n, p0, tail);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void mtp_indexer_local_step(const int32_t* global_steps, int64_t nq, int64_t window_cells,
                            const QsaShapes& s, int32_t* local_steps, int32_t* offsets, void* stream) {
    if (nq <= 0 || !stream) return;
    local_step_kernel<<<(unsigned) nq, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        global_steps, window_cells, (int) s.idx_top_k, (int) s.idx_block, local_steps, offsets);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void mtp_indexer_scores(const float* ring_pooled, const float* dead, const float* q_idx,
                        const int32_t* global_steps, int64_t ring_blocks, int64_t window_blocks,
                        int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (!stream || max_blocks <= 0) return;
    const unsigned grid = (unsigned) ((max_blocks + 7) / 8);
    scores_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        ring_pooled, dead, q_idx, global_steps, ring_blocks, window_blocks, max_blocks, scores);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    (void) s;
}

void mtp_indexer_offset_ids(const int32_t* local_ids, const int32_t* local_steps, const int32_t* offsets,
                            int64_t nq, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream) {
    (void) s;
    if (nq <= 0 || !stream) return;
    offset_ids_kernel<<<(unsigned) nq, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        local_ids, local_steps, offsets, cap, ids);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace strata::kernels
