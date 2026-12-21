#include "strata/prefill/p100_moe_hfma2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill {
namespace {

constexpr int kThreads = 128;
constexpr int kTL = 6;
constexpr int kRL = 8;
constexpr int kTB = 48;
constexpr int kKU = 16;
constexpr int kFold = 4;

struct __attribute__((packed)) Q4KB {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct __attribute__((packed)) Q5KB {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct __attribute__((packed)) Q6KB {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(Q4KB) == 144, "Q4_K block");
static_assert(sizeof(Q5KB) == 176, "Q5_K block");
static_assert(sizeof(Q6KB) == 210, "Q6_K block");

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ __half2 h2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t u32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ uint4 pack4(__half2 a, __half2 b, __half2 c, __half2 d) {
    return make_uint4(u32(a), u32(b), u32(c), u32(d));
}

// Decode 128 consecutive values (half 0 or 1 of a 256-value K-quant block) into 16 uint4 (8 half each).
template <int WT>
__device__ __forceinline__ void decode_half128(const void* blk, int half, uint4* out) {
    if constexpr (WT == 12) {
        const Q4KB* b = reinterpret_cast<const Q4KB*>(blk);
        const float d = __half2float(__ushort_as_half(b->d));
        const float dm = __half2float(__ushort_as_half(b->dmin));
#pragma unroll
        for (int cc = 0; cc < kKU; ++cc) {
            const int v = cc * 8;
            const int sbl = v >> 5;
            const int g = (v >> 3) & 3;
            const int sb = half * 4 + sbl;
            const int il = sb >> 1;
            const int hi = sb & 1;
            int sc, mn;
            scale_min_k4(sb, b->scales, sc, mn);
            const float dd = d * (float) sc, mm = dm * (float) mn;
            const uint8_t* q = b->qs + 32 * il + g * 8;
            __half2 o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = hi ? (q[2 * j] >> 4) : (q[2 * j] & 15);
                const int c1 = hi ? (q[2 * j + 1] >> 4) : (q[2 * j + 1] & 15);
                o[j] = __floats2half2_rn(dd * (float) c0 - mm, dd * (float) c1 - mm);
            }
            out[cc] = pack4(o[0], o[1], o[2], o[3]);
        }
    } else if constexpr (WT == 13) {
        const Q5KB* b = reinterpret_cast<const Q5KB*>(blk);
        const float d = __half2float(__ushort_as_half(b->d));
        const float dm = __half2float(__ushort_as_half(b->dmin));
#pragma unroll
        for (int cc = 0; cc < kKU; ++cc) {
            const int gv = half * 128 + cc * 8;
            const int il = gv >> 6;
            const int j0 = gv & 63;
            const bool high = j0 >= 32;
            const int idx = high ? (j0 - 32) : j0;
            const int sb = 2 * il + (high ? 1 : 0);
            int sc, mn;
            scale_min_k4(sb, b->scales, sc, mn);
            const float dd = d * (float) sc, mm = dm * (float) mn;
            const uint8_t* qs = b->qs + 32 * il + idx;
            const uint8_t* qh = b->qh + idx;
            const uint8_t bit = (uint8_t) (1u << (2 * il + (high ? 1 : 0)));
            __half2 o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = (qs[2 * j] & 15) + ((qh[2 * j] & bit) ? 16 : 0);
                const int c1 = (qs[2 * j + 1] & 15) + ((qh[2 * j + 1] & bit) ? 16 : 0);
                o[j] = __floats2half2_rn(dd * (float) c0 - mm, dd * (float) c1 - mm);
            }
            out[cc] = pack4(o[0], o[1], o[2], o[3]);
        }
    } else {   // WT == 14
        const Q6KB* b = reinterpret_cast<const Q6KB*>(blk);
        const float d = __half2float(__ushort_as_half(b->d));
#pragma unroll
        for (int cc = 0; cc < kKU; ++cc) {
            const int sb_local = cc >> 1;
            const int half_sb = cc & 1;
            const int sb = half * 8 + sb_local;
            const float ds = d * (float) b->scales[sb];
            const int h = sb >> 3;
            const int q = (sb >> 1) & 3;
            const int lo_hi = sb & 1;
            const int off = 16 * lo_hi + 8 * half_sb;
            const int l_sh = (q & 2) << 1;
            const int h_sh = q << 1;
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(b->ql + 64 * h + 32 * (q & 1) + off);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(b->qh + 32 * h + off);
            __half2 o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t qlv = __ldg(ql16 + j);
                const uint32_t qhv = __ldg(qh16 + j);
                const int q0 = int(((qlv >> l_sh) & 0xFu) | (((qhv >> h_sh) & 3u) << 4)) - 32;
                const int q1 = int(((qlv >> (l_sh + 8)) & 0xFu) | (((qhv >> (h_sh + 8)) & 3u) << 4)) - 32;
                o[j] = __floats2half2_rn(ds * (float) q0, ds * (float) q1);
            }
            out[cc] = pack4(o[0], o[1], o[2], o[3]);
        }
    }
}

__device__ __forceinline__ void fold_one(__half2 h, float& s) {
    const float2 f = __half22float2(h);
    s += f.x + f.y;
}

template <int WT, bool GU>
__global__ void __launch_bounds__(kThreads, 1)
p100_moe_kernel(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
                const uint8_t* __restrict__ down, int64_t row_bytes,
                const uint16_t* __restrict__ Xp, uint16_t* __restrict__ Yp,
                int64_t T, int K, int64_t n_ff, int64_t N, int row_tiles) {
    extern __shared__ __align__(16) uint4 smem[];
    uint4* sw = smem;                       // [128 rows][16]
    uint4* sx = smem + 128 * kKU;           // [48 tokens][16]

    const int tid = int(threadIdx.x);
    const int tile = int(blockIdx.x);
    const int tok_tile = tile / row_tiles;
    const int row_tile = tile - tok_tile * row_tiles;
    const int64_t tok0 = (int64_t) tok_tile * kTB;
    const int valid = int((T - tok0 < kTB) ? (T - tok0) : kTB);
    if (valid <= 0) return;

    // This thread decodes weight row tid of the block's 128-row tile.
    const uint8_t* wrow;
    if constexpr (GU) {
        const int wrow_id = row_tile * 128 + tid;
        const int pair = wrow_id >> 1;
        wrow = ((wrow_id & 1) ? up : gate) + (int64_t) pair * row_bytes;
    } else {
        wrow = down + (int64_t) (row_tile * 128 + tid) * row_bytes;
    }

    const int tg = tid >> 4;        // 0..7 -> tokens [6*tg, 6*tg+6)
    const int rg = tid & 15;        // 0..15 -> rows [8*rg, 8*rg+8)
    const int tok_base = tg * kTL;
    const int row_base = rg * kRL;
    const int x_stride = K;
    const int nkc = K / 128;
    const int block_bytes = (WT == 12) ? (int) sizeof(Q4KB) : (WT == 13) ? (int) sizeof(Q5KB) : (int) sizeof(Q6KB);

    float acc[kTL][kRL];
#pragma unroll
    for (int i = 0; i < kTL; ++i)
#pragma unroll
        for (int r = 0; r < kRL; ++r) acc[i][r] = 0.0f;

    for (int kc = 0; kc < nkc; ++kc) {
        // Decode 128 weights for this thread's row into shared memory.
        {
            uint4 dec[kKU];
            decode_half128<WT>(wrow + (int64_t) (kc >> 1) * block_bytes, kc & 1, dec);
            const int swz = tid >> 3;
#pragma unroll
            for (int cc = 0; cc < kKU; ++cc) sw[tid * kKU + (cc ^ (swz & 15))] = dec[cc];
        }

        // Load the 48-token activation tile (128 values per token).
        for (int idx = tid; idx < kTB * kKU; idx += kThreads) {
            const int t = idx >> 4, cc = idx & 15;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t < valid) {
                const uint16_t* src = Xp + (int64_t) t * x_stride + (int64_t) kc * 128 + cc * 8;
                v = __ldg(reinterpret_cast<const uint4*>(src));
            }
            sx[t * kKU + (cc ^ ((t / kTL) & 15))] = v;
        }
        __syncthreads();

        __half2 h[kTL][kRL];
#pragma unroll
        for (int i = 0; i < kTL; ++i)
#pragma unroll
            for (int r = 0; r < kRL; ++r) h[i][r] = __float2half2_rn(0.0f);

#pragma unroll
        for (int cc = 0; cc < kKU; ++cc) {
            uint4 xr[kTL];
#pragma unroll
            for (int i = 0; i < kTL; ++i) {
                const int row = tok_base + i;
                xr[i] = sx[row * kKU + (cc ^ ((row / kTL) & 15))];
            }
            uint4 wr[kRL];
#pragma unroll
            for (int r = 0; r < kRL; ++r) {
                const int row = row_base + r;
                wr[r] = sw[row * kKU + (cc ^ ((row >> 3) & 15))];
            }
#pragma unroll
            for (int i = 0; i < kTL; ++i) {
#pragma unroll
                for (int r = 0; r < kRL; ++r) {
                    const __half2 w0 = h2(wr[r].x), w1 = h2(wr[r].y), w2 = h2(wr[r].z), w3 = h2(wr[r].w);
                    __half2 v = __hmul2(w0, h2(xr[i].x));
                    v = __hfma2(w1, h2(xr[i].y), v);
                    v = __hfma2(w2, h2(xr[i].z), v);
                    v = __hfma2(w3, h2(xr[i].w), v);
                    h[i][r] = __hadd2(h[i][r], v);
                }
            }
            if ((cc & (kFold - 1)) == (kFold - 1)) {
#pragma unroll
                for (int i = 0; i < kTL; ++i)
#pragma unroll
                    for (int r = 0; r < kRL; ++r) {
                        fold_one(h[i][r], acc[i][r]);
                        h[i][r] = __float2half2_rn(0.0f);
                    }
            }
        }
        __syncthreads();
    }

    if constexpr (GU) {
        // Rows are gate/up interleaved: (2r, 2r+1) = (gate, up) for pair r.
#pragma unroll
        for (int i = 0; i < kTL; ++i) {
            const int t = tok_base + i;
            if (t >= valid) continue;
            const int64_t out_row = (tok0 + t) * n_ff;
#pragma unroll
            for (int rp = 0; rp < kRL / 2; ++rp) {
                const float g = acc[i][2 * rp];
                const float u = acc[i][2 * rp + 1];
                float v = (g / (1.0f + __expf(-g))) * u;
                if (!isnan(v)) v = fminf(fmaxf(v, -65504.0f), 65504.0f);
                const int pair = row_tile * 64 + rg * (kRL / 2) + rp;
                Yp[out_row + pair] = __half_as_ushort(__float2half_rn(v));
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < kTL; ++i) {
            const int t = tok_base + i;
            if (t >= valid) continue;
            const int64_t out_row = (tok0 + t) * N;
#pragma unroll
            for (int r = 0; r < kRL; ++r) {
                float v = acc[i][r];
                if (!isnan(v)) v = fminf(fmaxf(v, -65504.0f), 65504.0f);
                const int col = row_tile * 128 + row_base + r;
                Yp[out_row + col] = __half_as_ushort(__float2half_rn(v));
            }
        }
    }
}

inline int block_bytes_for(int t) { return t == 12 ? 144 : t == 13 ? 176 : t == 14 ? 210 : 0; }
inline bool supported_type(int t) { return t == 12 || t == 13 || t == 14; }

} // namespace

bool p100_moe_hfma2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_P100_MOE_HFMA2");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

bool p100_moe_hfma2_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    return p100_moe_hfma2_enabled() && supported_type(gu_type) && supported_type(d_type) &&
           n_embd > 0 && n_embd % 256 == 0 && n_ff > 0 && n_ff % 128 == 0 &&
           n_embd % 128 == 0 && n_ff * 2 % 128 == 0;
}

bool p100_moe_hfma2_gu(int gu_type, const void* gate, const void* up, const uint16_t* X, uint16_t* Hh,
                       int64_t T, int64_t K, int64_t n_ff, void* stream) {
    if (!supported_type(gu_type) || T <= 0 || K % 256 != 0 || (n_ff * 2) % 128 != 0 || n_ff <= 0) return false;
    const int row_bytes = (int) ((K / 256) * block_bytes_for(gu_type));
    const int row_tiles = (int) ((n_ff * 2) / 128);
    const int tok_tiles = (int) ((T + kTB - 1) / kTB);
    const dim3 grid((unsigned) (row_tiles * tok_tiles));
    const size_t smem = (size_t) (128 * kKU + kTB * kKU) * sizeof(uint4);
    const auto* g = reinterpret_cast<const uint8_t*>(gate);
    const auto* u = reinterpret_cast<const uint8_t*>(up);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    int ntod = 0;
    cudaGetDevice(&ntod);
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ntod);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, ntod);
    if (major != 6 || minor != 0) return false;
#define STRATA_P100_GU(TY)                                                                                   \
    p100_moe_kernel<TY, true><<<grid, kThreads, smem, s>>>(g, u, nullptr, row_bytes, X, Hh, T, (int) K, n_ff, 0, row_tiles)
    switch (gu_type) {
        case 12: STRATA_P100_GU(12); break;
        case 13: STRATA_P100_GU(13); break;
        case 14: STRATA_P100_GU(14); break;
        default: return false;
    }
#undef STRATA_P100_GU
    return cudaGetLastError() == cudaSuccess;
}

bool p100_moe_hfma2_down(int d_type, const void* down, const uint16_t* H, uint16_t* Dm,
                         int64_t T, int64_t K, int64_t N, void* stream) {
    if (!supported_type(d_type) || T <= 0 || K % 256 != 0 || N % 128 != 0 || N <= 0) return false;
    const int row_bytes = (int) ((K / 256) * block_bytes_for(d_type));
    const int row_tiles = (int) (N / 128);
    const int tok_tiles = (int) ((T + kTB - 1) / kTB);
    const dim3 grid((unsigned) (row_tiles * tok_tiles));
    const size_t smem = (size_t) (128 * kKU + kTB * kKU) * sizeof(uint4);
    const auto* d = reinterpret_cast<const uint8_t*>(down);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major != 6 || minor != 0) return false;
#define STRATA_P100_DOWN(TY)                                                                                 \
    p100_moe_kernel<TY, false><<<grid, kThreads, smem, s>>>(nullptr, nullptr, d, row_bytes, H, Dm, T, (int) K, 0, N, row_tiles)
    switch (d_type) {
        case 12: STRATA_P100_DOWN(12); break;
        case 13: STRATA_P100_DOWN(13); break;
        case 14: STRATA_P100_DOWN(14); break;
        default: return false;
    }
#undef STRATA_P100_DOWN
    return cudaGetLastError() == cudaSuccess;
}

} // namespace strata::prefill
