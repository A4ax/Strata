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

// Config B: M=64 rows x N=128 tokens per CTA, K_step=64, 128 threads, 2 CTAs/SM.
// Shared: Wsh[2][8cc][8r][8rg] uint4 (16 KB) + Xsh[8cc][8i][16tg] uint4 (16 KB) = 32 KB.
__device__ __forceinline__ void scale_min_words(int j, uint32_t w0, uint32_t w1, uint32_t w2, int& d, int& m) {
    auto byte = [&](int i) -> uint32_t {
        const uint32_t w = (i < 4) ? w0 : ((i < 8) ? w1 : w2);
        return (w >> (8 * (i & 3))) & 255u;
    };
    if (j < 4) {
        d = int(byte(j) & 63u);
        m = int(byte(j + 4) & 63u);
    } else {
        d = int((byte(j + 4) & 15u) | ((byte(j - 4) >> 6) << 4));
        m = int((byte(j + 4) >> 4) | ((byte(j) >> 6) << 4));
    }
}
struct WPrefetch {
    uint2 hdr0[4], hdr1[4], qs[4], qh[4];
};

constexpr int kTLV2 = 8;
constexpr int kRLV2 = 8;

template <int WT, bool GU>
__global__ void __launch_bounds__(kThreads, 2)
p100_moe_v2_kernel(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
                   const uint8_t* __restrict__ down, int64_t row_bytes,
                   const uint16_t* __restrict__ Xp, uint16_t* __restrict__ Yp,
                   int64_t T, int K, int64_t n_ff, int64_t N) {
    extern __shared__ __align__(16) uint4 smem[];
    uint4* Wsh = smem;              // 2 * 512 uint4 = 16 KB
    uint4* Xsh = smem + 1024;       // 1024 uint4 = 16 KB

    const int tid = int(threadIdx.x);
    const int rg = tid & 7;         // row group: rows rg*8 .. rg*8+7
    const int tg = tid >> 3;        // token group: tokens tg*8 .. tg*8+7
    const int row_tile = int(blockIdx.x);
    const int tok_tile = int(blockIdx.y);
    const int64_t tok0 = (int64_t) tok_tile * 128;
    const int valid = int((T - tok0 < 128) ? (T - tok0) : 128);
    if (valid <= 0) return;
    const int nsteps = K / 64;
    const int block_bytes = (WT == 12) ? 144 : (WT == 13) ? 176 : 210;
    const int warp = tid >> 5;
    const bool warp_active = warp * 32 < valid;

    // Hoist the 4 weight-row base pointers and X token row pointer out of the K loop.
    const uint8_t* rowbase[4];
    int row_rg[4], row_r[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int row = pass * 16 + (tid >> 3);
        const int wrow_id = row_tile * 64 + row;
        if constexpr (GU) {
            const int pair = wrow_id >> 1;
            rowbase[pass] = ((wrow_id & 1) ? up : gate) + (int64_t) pair * row_bytes;
        } else {
            rowbase[pass] = down + (int64_t) wrow_id * row_bytes;
        }
        row_rg[pass] = row >> 3;
        row_r[pass] = row & 7;
    }
    const int st_tg = tid & 15, st_i = (tid >> 4) & 7;
    const int st_local = st_tg * 8 + st_i;
    const uint16_t* xrow = Xp + (tok0 + st_local) * (int64_t) K;

    auto stage_x = [&](int ks) {
        const uint16_t* p = xrow + (int64_t) ks * 64;
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (st_local < valid) v = __ldg(reinterpret_cast<const uint4*>(p + cc * 8));
            Xsh[cc * 128 + st_i * 16 + st_tg] = v;
        }
    };

    auto prefetch_w = [&](int ks, WPrefetch& pf) {
        if constexpr (WT == 12 || WT == 13) {
            const int sub = ks & 3, super = ks >> 2;
            const int g = tid & 3;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const uint8_t* blk = rowbase[pass] + (int64_t) super * block_bytes;
                pf.hdr0[pass] = __ldg(reinterpret_cast<const uint2*>(blk));
                pf.hdr1[pass] = __ldg(reinterpret_cast<const uint2*>(blk + 8));
                const int qs_off = (WT == 12) ? 16 : 48;
                pf.qs[pass] = __ldg(reinterpret_cast<const uint2*>(blk + qs_off + 32 * sub + 8 * g));
                if constexpr (WT == 13) pf.qh[pass] = __ldg(reinterpret_cast<const uint2*>(blk + 16 + 8 * g));
            }
        }
    };

    auto decode_w = [&](int buf, int ks, const WPrefetch& pf) {
        uint4* Wb = Wsh + buf * 512;
        const int lane = tid & 7;
        const int g = lane & 3, hi = lane >> 2;
        const int sub = ks & 3;
        const int super = ks >> 2;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint8_t* blk = rowbase[pass] + (int64_t) super * block_bytes;
            uint4 out;
            if constexpr (WT == 12 || WT == 13) {
                const int sb = 2 * sub + hi;
                int sc, mn;
                scale_min_words(sb, pf.hdr0[pass].y, pf.hdr1[pass].x, pf.hdr1[pass].y, sc, mn);
                const uint32_t dmraw = pf.hdr0[pass].x;
                const float d = __half2float(__ushort_as_half((uint16_t) (dmraw & 0xFFFFu)));
                const float dm = __half2float(__ushort_as_half((uint16_t) (dmraw >> 16)));
                const float dd = d * (float) sc, mm = dm * (float) mn;
                const uint2 qraw = pf.qs[pass];
                uint2 qhraw = make_uint2(0, 0);
                if constexpr (WT == 13) qhraw = pf.qh[pass];
                const uint32_t qlo = qraw.x, qhi = qraw.y;
                const uint32_t hlo = qhraw.x, hhi = qhraw.y;
                const uint32_t bit = (WT == 13) ? (1u << (2 * sub + hi)) : 0u;
                __half2 o[4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t w0 = (j == 0) ? qlo : qhi;
                    const uint32_t h0 = (j == 0) ? hlo : hhi;
                    const uint8_t b0 = (uint8_t) (w0 & 0xFFu), b1 = (uint8_t) ((w0 >> 8) & 0xFFu);
                    const uint8_t b2 = (uint8_t) ((w0 >> 16) & 0xFFu), b3 = (uint8_t) ((w0 >> 24) & 0xFFu);
                    const uint8_t hb0 = (uint8_t) (h0 & 0xFFu), hb1 = (uint8_t) ((h0 >> 8) & 0xFFu);
                    const uint8_t hb2 = (uint8_t) ((h0 >> 16) & 0xFFu), hb3 = (uint8_t) ((h0 >> 24) & 0xFFu);
                    int c0 = hi ? (b0 >> 4) : (b0 & 15);
                    int c1 = hi ? (b1 >> 4) : (b1 & 15);
                    int c2 = hi ? (b2 >> 4) : (b2 & 15);
                    int c3 = hi ? (b3 >> 4) : (b3 & 15);
                    if constexpr (WT == 13) {
                        c0 += ((hb0 & bit) ? 16 : 0);
                        c1 += ((hb1 & bit) ? 16 : 0);
                        c2 += ((hb2 & bit) ? 16 : 0);
                        c3 += ((hb3 & bit) ? 16 : 0);
                    }
                    o[2 * j + 0] = __floats2half2_rn(dd * (float) c0 - mm, dd * (float) c1 - mm);
                    o[2 * j + 1] = __floats2half2_rn(dd * (float) c2 - mm, dd * (float) c3 - mm);
                }
                out = pack4(o[0], o[1], o[2], o[3]);
            } else {
                const int sb = sub * 4 + (lane >> 1);
                const int half_sb = lane & 1;
                const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
                const int8_t scv = __ldg(reinterpret_cast<const int8_t*>(blk + 192 + sb));
                const float ds = d * (float) scv;
                const int h = sb >> 3;
                const int q = (sb >> 1) & 3;
                const int lo_hi = sb & 1;
                const int off = 16 * lo_hi + 8 * half_sb;
                const int l_sh = (q & 2) << 1;
                const int h_sh = q << 1;
                const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(blk + 64 * h + 32 * (q & 1) + off);
                const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(blk + 128 + 32 * h + off);
                __half2 o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t qlv = __ldg(ql16 + j);
                    const uint32_t qhv = __ldg(qh16 + j);
                    const int q0 = int(((qlv >> l_sh) & 0xFu) | (((qhv >> h_sh) & 3u) << 4)) - 32;
                    const int q1 = int(((qlv >> (l_sh + 8)) & 0xFu) | (((qhv >> (h_sh + 8)) & 3u) << 4)) - 32;
                    o[j] = __floats2half2_rn(ds * (float) q0, ds * (float) q1);
                }
                out = pack4(o[0], o[1], o[2], o[3]);
            }
            Wb[(lane * 8 + row_r[pass]) * 8 + row_rg[pass]] = out;
        }
    };

    __half2 h[kTLV2][kRLV2];
    float acc[kTLV2][kRLV2];
#pragma unroll
    for (int i = 0; i < kTLV2; ++i)
#pragma unroll
        for (int r = 0; r < kRLV2; ++r) { h[i][r] = __float2half2_rn(0.0f); acc[i][r] = 0.0f; }

    WPrefetch pf0;
    prefetch_w(0, pf0);
    stage_x(0);
    decode_w(0, 0, pf0);
    __syncthreads();

    for (int ks = 0; ks < nsteps; ++ks) {
        const int buf = ks & 1;
        WPrefetch pf;
        if (ks + 1 < nsteps) prefetch_w(ks + 1, pf);
        const uint4* Wb = Wsh + buf * 512;
        if (warp_active) {
#pragma unroll
            for (int cc = 0; cc < 8; ++cc) {
                uint4 wr[kRLV2];
#pragma unroll
                for (int r = 0; r < kRLV2; ++r) wr[r] = Wb[cc * 64 + r * 8 + rg];
#pragma unroll
                for (int i = 0; i < kTLV2; ++i) {
                    const uint4 xr = Xsh[cc * 128 + i * 16 + tg];
                    const __half2 x0 = h2(xr.x), x1 = h2(xr.y), x2 = h2(xr.z), x3 = h2(xr.w);
#pragma unroll
                    for (int r = 0; r < kRLV2; ++r) {
                        __half2 hv = h[i][r];
                        hv = __hfma2(h2(wr[r].x), x0, hv);
                        hv = __hfma2(h2(wr[r].y), x1, hv);
                        hv = __hfma2(h2(wr[r].z), x2, hv);
                        hv = __hfma2(h2(wr[r].w), x3, hv);
                        h[i][r] = hv;
                    }
                }
            }
            // fold every 2 K-steps (128 K values)
            if ((ks & 1) != 0) {
#pragma unroll
                for (int i = 0; i < kTLV2; ++i)
#pragma unroll
                    for (int r = 0; r < kRLV2; ++r) {
                        const float2 f = __half22float2(h[i][r]);
                        acc[i][r] += f.x + f.y;
                        h[i][r] = __float2half2_rn(0.0f);
                    }
            }
        }
        __syncthreads();
        if (ks + 1 < nsteps) {
            stage_x(ks + 1);
            decode_w((ks + 1) & 1, ks + 1, pf);
        }
        __syncthreads();
    }

    if constexpr (GU) {
#pragma unroll
        for (int i = 0; i < kTLV2; ++i) {
            const int tok = int(tok0) + tg * 8 + i;
            if (tok >= T) continue;
            uint16_t o[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float g = acc[i][2 * p], u = acc[i][2 * p + 1];
                float v = (g / (1.0f + __expf(-g))) * u;
                if (!isnan(v)) v = fminf(fmaxf(v, -65504.0f), 65504.0f);
                o[p] = __half_as_ushort(__float2half_rn(v));
            }
            const int pair_col = row_tile * 32 + rg * 4;
            *reinterpret_cast<uint2*>(Yp + (int64_t) tok * n_ff + pair_col) =
                make_uint2((uint32_t) o[0] | ((uint32_t) o[1] << 16),
                           (uint32_t) o[2] | ((uint32_t) o[3] << 16));
        }
    } else {
#pragma unroll
        for (int i = 0; i < kTLV2; ++i) {
            const int tok = int(tok0) + tg * 8 + i;
            if (tok >= T) continue;
            uint16_t o[8];
#pragma unroll
            for (int r = 0; r < kRLV2; ++r) {
                float v = acc[i][r];
                if (!isnan(v)) v = fminf(fmaxf(v, -65504.0f), 65504.0f);
                o[r] = __half_as_ushort(__float2half_rn(v));
            }
            const int col = row_tile * 64 + rg * 8;
            *reinterpret_cast<uint4*>(Yp + (int64_t) tok * N + col) =
                make_uint4((uint32_t) o[0] | ((uint32_t) o[1] << 16),
                           (uint32_t) o[2] | ((uint32_t) o[3] << 16),
                           (uint32_t) o[4] | ((uint32_t) o[5] << 16),
                           (uint32_t) o[6] | ((uint32_t) o[7] << 16));
        }
    }
}

template <int WT, bool GU>
inline void configure_v2() {
    static bool once = [] {
        cudaFuncSetAttribute(p100_moe_v2_kernel<WT, GU>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        int b = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, p100_moe_v2_kernel<WT, GU>, kThreads, 32768);
        std::fprintf(stderr, "p100 v2 WT=%d GU=%d blocks/SM=%d\n", WT, GU ? 1 : 0, b);
        return true;
    }();
    (void) once;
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
    const int row_tiles = (int) ((n_ff * 2) / 64);
    const int tok_tiles = (int) ((T + 127) / 128);
    const dim3 grid((unsigned) row_tiles, (unsigned) tok_tiles);
    const size_t smem = 32768;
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
    do { configure_v2<TY, true>(); p100_moe_v2_kernel<TY, true><<<grid, kThreads, smem, s>>>(g, u, nullptr, row_bytes, X, Hh, T, (int) K, n_ff, 0); } while (0)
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
    const int row_tiles = (int) (N / 64);
    const int tok_tiles = (int) ((T + 127) / 128);
    const dim3 grid((unsigned) row_tiles, (unsigned) tok_tiles);
    const size_t smem = 32768;
    const auto* d = reinterpret_cast<const uint8_t*>(down);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major != 6 || minor != 0) return false;
#define STRATA_P100_DOWN(TY)                                                                                 \
    do { configure_v2<TY, false>(); p100_moe_v2_kernel<TY, false><<<grid, kThreads, smem, s>>>(nullptr, nullptr, d, row_bytes, H, Dm, T, (int) K, 0, N); } while (0)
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
