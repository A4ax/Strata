// qsa_attn_sm60_union.cuh - P100 prompt QSA attention over a 2-query union of selected cells.
#pragma once
#include "qsa_attn_sm60.cuh"
namespace strata::kernels::sm60_attn {

union Union2Sm {
    float sp[8][128];
    __half2 spt_dup[128][8];
    __half2 s_red_h2[4][4][kHD / 2];
};

__global__ void union2_build_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                    int n_q, int cap, int ucap, uint32_t* __restrict__ uids,
                                    uint8_t* __restrict__ umask, int32_t* __restrict__ un) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_pairs = (n_q + 1) >> 1;
    if (pair >= n_pairs) return;
    const int q0 = pair * 2, q1 = q0 + 1;
    const int n0 = __ldg(steps + (size_t) q0 * kStepCount + kStepWidth);
    const int n1 = q1 < n_q ? __ldg(steps + (size_t) q1 * kStepCount + kStepWidth) : 0;
    const int32_t* a = ids + (size_t) q0 * cap;
    const int32_t* b = ids + (size_t) q1 * cap;
    uint32_t* out = uids + (size_t) pair * ucap;
    uint8_t* mk = umask + (size_t) pair * ucap;
    int i = 0, j = 0, k = 0;
    while (i < n0 || j < n1) {
        const int32_t va = i < n0 ? a[i] : 0x7fffffff;
        const int32_t vb = j < n1 ? b[j] : 0x7fffffff;
        if (va == vb) { out[k] = (uint32_t) va; mk[k] = 3u; ++i; ++j; }
        else if (va < vb) { out[k] = (uint32_t) va; mk[k] = 1u; ++i; }
        else { out[k] = (uint32_t) vb; mk[k] = 2u; ++j; }
        ++k;
    }
    un[pair] = k;
}

template <int kG>
__global__ void __launch_bounds__(256, 2)
attn_union2_sm60_kernel(const float* __restrict__ q, QsaAttnPools p,
                        const uint32_t* __restrict__ uids, const uint8_t* __restrict__ umask,
                        const int32_t* __restrict__ un, int ucap, int n_q,
                        int n_kv_heads, int page_size, float scale,
                        float* __restrict__ attn, int n_head) {
    static_assert(kG == 8, "union2 is specialized for 8 query heads per KV head");
    static_assert(KV_Q8_GROUP == 64, "sm60 HFMA2 attention requires KV_Q8_GROUP == 64");
    constexpr int W = 4;
    constexpr int TILE_C = 128;
    const int t = threadIdx.x;
    const int sub = t >> 7;
    const int tt = t & 127;
    const int lane = t & 31;
    const int warp = tt >> 5;
    const int pair = blockIdx.z;
    const int kvh = blockIdx.y;
    const int qi = pair * 2 + sub;
    const bool live = qi < n_q;
    const int n_ids = __ldg(un + pair);
    const uint32_t* ids = uids + (size_t) pair * ucap;
    const uint8_t* mask = umask + (size_t) pair * ucap;
    const int q_safe = live ? qi : (pair * 2 < n_q ? pair * 2 : 0);
    const float* qbase = q + (size_t) q_safe * n_head * kHD;
    float* attn_q = live ? attn + (size_t) qi * n_head * kHD : nullptr;
    const int total_tiles = (n_ids > 0) ? ((n_ids + TILE_C - 1) / TILE_C) : 0;
    if (total_tiles == 0) {
        if (live && attn_q != nullptr) {
#pragma unroll
            for (int h = 0; h < kG; ++h)
                *reinterpret_cast<float2*>(&attn_q[((size_t) kvh * kG + h) * kHD + 2 * tt]) = make_float2(0.0f, 0.0f);
        }
        return;
    }
    const int tile_beg = 0, tile_end = total_tiles;

    __shared__ __align__(16) __half2 sq_h2[2][kG][2][16][4];
    __shared__ __align__(16) Union2Sm sm[2];
    __shared__ int srow[2][TILE_C];
    __shared__ float sq_fac[2][kG], s_mrun[2][kG], s_lrun[2][kG], s_alpha[2][kG];

    for (int h = warp; h < kG; h += W) {
        const float* qh = qbase + (size_t) (kvh * kG + h) * kHD;
        float qv[8];
        float amax = 0.0f;
        if (live) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = qh[lane * 8 + j];
                qv[j] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) qv[j] = 0.0f;
        }
        amax = wmax(amax);
        const float fac = (amax > 1e-30f) ? (amax * (1.0f / 16.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (16.0f / amax) : 1.0f;
        if (lane == 0) {
            sq_fac[sub][h] = fac * scale;
            s_mrun[sub][h] = -FLT_MAX;
            s_lrun[sub][h] = 0.0f;
        }
        const int q_part = lane & 1, q_l16 = lane >> 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sq_h2[sub][h][q_part][q_l16][j] = __floats2half2_rn(qv[2 * j] * inv, qv[2 * j + 1] * inv);
        }
    }
    __syncthreads();

    float2 out_acc[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) out_acc[h] = make_float2(0.0f, 0.0f);

    const int hw_id  = tt >> 4;
    const int lane16 = tt & 15;
    const int k_grp  = lane16 >> 2;
    const int hd16   = lane16 >> 1;
    const int v_grp  = lane >> 3;

    const uint4* k16 = reinterpret_cast<const uint4*>(p.k_q);
    const uint2* v8  = reinterpret_cast<const uint2*>(p.v_q);
    const __half2 z2 = __float2half2_rn(0.0f);

    auto tile_row = [&](int tile) -> int {
        if (tt >= TILE_C) return -1;
        const int c0 = tile * TILE_C;
        if (tt >= min(TILE_C, n_ids - c0)) return -1;
        if (!live || !(mask[c0 + tt] & (1u << sub))) return -1;
        const int cell = __ldg(ids + c0 + tt);
        int page, rem;
        if (page_size == 4) {
            page = __ldg(p.page_table + (cell >> 2));
            rem = cell & 3;
        } else {
            page = __ldg(p.page_table + cell / page_size);
            rem = cell % page_size;
        }
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + rem : -1;
    };
    int rnext = (tt < TILE_C) ? tile_row(tile_beg) : -1;
    if (tt < TILE_C) srow[sub][tt] = rnext;
    __syncthreads();
    for (int tile = tile_beg; tile < tile_end; ++tile) {
        const int c0 = tile * TILE_C;
        const int n_here = min(TILE_C, n_ids - c0);
        // hide the next tile's ids/page-table lookup behind this tile's Q.K and P.V
        rnext = (tt < TILE_C && tile + 1 < tile_end) ? tile_row(tile + 1) : -1;

        // 1. Q.K score phase: 8 half-warps, 2 cells in flight per half-warp (LDG.128)
        for (int iter = 0; iter < TILE_C; iter += 16) {
            const int ca = iter + hw_id;
            const int cb = iter + 8 + hw_id;
            const int ra = (ca < n_here) ? srow[sub][ca] : -1;
            const int rb = (cb < n_here) ? srow[sub][cb] : -1;

            if (ra >= 0 && rb >= 0) {
                const uint4 ka = __ldg(k16 + (long long) ra * 16 + lane16);
                const uint4 kb = __ldg(k16 + (long long) rb * 16 + lane16);
                const float ksca = __half2float(__ushort_as_half(__ldg(p.k_scale + (long long) ra * 4 + k_grp)));
                const float kscb = __half2float(__ushort_as_half(__ldg(p.k_scale + (long long) rb * 4 + k_grp)));
                __half2 kha[8], khb[8];
                s8x4_to_h2(ka.x, kha[0], kha[1]); s8x4_to_h2(ka.y, kha[2], kha[3]);
                s8x4_to_h2(ka.z, kha[4], kha[5]); s8x4_to_h2(ka.w, kha[6], kha[7]);
                s8x4_to_h2(kb.x, khb[0], khb[1]); s8x4_to_h2(kb.y, khb[2], khb[3]);
                s8x4_to_h2(kb.z, khb[4], khb[5]); s8x4_to_h2(kb.w, khb[6], khb[7]);

                float pa[kG], pb[kG];
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                    const uint4 qa = *reinterpret_cast<const uint4*>(&sq_h2[sub][h][0][lane16][0]);
                    const uint4 qb = *reinterpret_cast<const uint4*>(&sq_h2[sub][h][1][lane16][0]);
                    const __half2* q0 = reinterpret_cast<const __half2*>(&qa);
                    const __half2* q1 = reinterpret_cast<const __half2*>(&qb);
                    {
                        __half2 a0 = __hmul2(kha[0], q0[0]);
                        __half2 a1 = __hmul2(kha[1], q0[1]);
                        a0 = __hfma2(kha[2], q0[2], a0); a1 = __hfma2(kha[3], q0[3], a1);
                        a0 = __hfma2(kha[4], q1[0], a0); a1 = __hfma2(kha[5], q1[1], a1);
                        a0 = __hfma2(kha[6], q1[2], a0); a1 = __hfma2(kha[7], q1[3], a1);
                        const float2 f = __half22float2(__hadd2(a0, a1));
                        pa[h] = (f.x + f.y) * ksca;
                    }
                    {
                        __half2 b0 = __hmul2(khb[0], q0[0]);
                        __half2 b1 = __hmul2(khb[1], q0[1]);
                        b0 = __hfma2(khb[2], q0[2], b0); b1 = __hfma2(khb[3], q0[3], b1);
                        b0 = __hfma2(khb[4], q1[0], b0); b1 = __hfma2(khb[5], q1[1], b1);
                        b0 = __hfma2(khb[6], q1[2], b0); b1 = __hfma2(khb[7], q1[3], b1);
                        const float2 f = __half22float2(__hadd2(b0, b1));
                        pb[h] = (f.x + f.y) * kscb;
                    }
                }
                if constexpr (kG == 8) {
                    const float sa = reduce8_16(pa[0], pa[1], pa[2], pa[3], pa[4], pa[5], pa[6], pa[7], lane16);
                    const float sb = reduce8_16(pb[0], pb[1], pb[2], pb[3], pb[4], pb[5], pb[6], pb[7], lane16);
                    if ((lane16 & 1) == 0) {
                        const float fac = sq_fac[sub][hd16];
                        sm[sub].sp[hd16][ca] = sa * fac;
                        sm[sub].sp[hd16][cb] = sb * fac;
                    }
                } else {
                    const float sa = reduce12_16(pa, lane16);
                    const float sb = reduce12_16(pb, lane16);
                    if (lane16 < kG) {
                        const float fac = sq_fac[sub][lane16];
                        sm[sub].sp[lane16][ca] = sa * fac;
                        sm[sub].sp[lane16][cb] = sb * fac;
                    }
                }
            } else {
                auto do_one = [&](int c, int r) {
                    if (r < 0) {
                        if (lane16 < kG) sm[sub].sp[lane16][c] = -FLT_MAX;
                        return;
                    }
                    const uint4 k = __ldg(k16 + (long long) r * 16 + lane16);
                    const float ksc = __half2float(__ushort_as_half(__ldg(p.k_scale + (long long) r * 4 + k_grp)));
                    __half2 kh[8];
                    s8x4_to_h2(k.x, kh[0], kh[1]); s8x4_to_h2(k.y, kh[2], kh[3]);
                    s8x4_to_h2(k.z, kh[4], kh[5]); s8x4_to_h2(k.w, kh[6], kh[7]);
                    float pp[kG];
#pragma unroll
                    for (int h = 0; h < kG; ++h) {
                        const uint4 qa = *reinterpret_cast<const uint4*>(&sq_h2[sub][h][0][lane16][0]);
                        const uint4 qb = *reinterpret_cast<const uint4*>(&sq_h2[sub][h][1][lane16][0]);
                        const __half2* q0 = reinterpret_cast<const __half2*>(&qa);
                        const __half2* q1 = reinterpret_cast<const __half2*>(&qb);
                        __half2 a0 = __hmul2(kh[0], q0[0]);
                        __half2 a1 = __hmul2(kh[1], q0[1]);
                        a0 = __hfma2(kh[2], q0[2], a0); a1 = __hfma2(kh[3], q0[3], a1);
                        a0 = __hfma2(kh[4], q1[0], a0); a1 = __hfma2(kh[5], q1[1], a1);
                        a0 = __hfma2(kh[6], q1[2], a0); a1 = __hfma2(kh[7], q1[3], a1);
                        const float2 f = __half22float2(__hadd2(a0, a1));
                        pp[h] = (f.x + f.y) * ksc;
                    }
                    if constexpr (kG == 8) {
                        const float s = reduce8_16(pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], pp[7], lane16);
                        if ((lane16 & 1) == 0) sm[sub].sp[hd16][c] = s * sq_fac[sub][hd16];
                    } else {
                        const float s = reduce12_16(pp, lane16);
                        if (lane16 < kG) sm[sub].sp[lane16][c] = s * sq_fac[sub][lane16];
                    }
                };
                do_one(ca, ra);
                do_one(cb, rb);
            }
        }
        __syncthreads();

        // 2. Online softmax + pre-broadcast spt_dup
        constexpr int K_ITER = (kG + W - 1) / W;
        if constexpr (TILE_C == 64) {
            float ea_r[K_ITER], eb_r[K_ITER];
            for (int k = 0; k < K_ITER; ++k) {
                const int h = warp + W * k;
                const float a = sm[sub].sp[h][lane];
                const float b = sm[sub].sp[h][lane + 32];
                const float m_tile = wmax(fmaxf(a, b));
                const float m_old = s_mrun[sub][h];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                const float ea = (lane < n_here && srow[sub][lane] >= 0 && m_new > -FLT_MAX) ? __expf(a - m_new) : 0.0f;
                const float eb = (lane + 32 < n_here && srow[sub][lane + 32] >= 0 && m_new > -FLT_MAX) ? __expf(b - m_new) : 0.0f;
                ea_r[k] = ea; eb_r[k] = eb;
                const float l_tile = wsum(ea + eb);
                if (lane == 0) {
                    s_alpha[sub][h] = alpha;
                    s_mrun[sub][h] = m_new;
                    s_lrun[sub][h] = s_lrun[sub][h] * alpha + l_tile;
                }
            }
            __syncthreads();
            for (int k = 0; k < K_ITER; ++k) {
                const int h = warp + W * k;
                sm[sub].spt_dup[lane][h]      = __float2half2_rn(ea_r[k]);
                sm[sub].spt_dup[lane + 32][h] = __float2half2_rn(eb_r[k]);
            }
            __syncthreads();
        } else {
            float e0_r[K_ITER], e1_r[K_ITER], e2_r[K_ITER], e3_r[K_ITER];
            for (int k = 0; k < K_ITER; ++k) {
                const int h = warp + W * k;
                const float a0 = sm[sub].sp[h][lane];
                const float a1 = sm[sub].sp[h][lane + 32];
                const float a2 = sm[sub].sp[h][lane + 64];
                const float a3 = sm[sub].sp[h][lane + 96];
                const float m_tile = wmax(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
                const float m_old = s_mrun[sub][h];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                const float e0 = (lane < n_here && srow[sub][lane] >= 0 && m_new > -FLT_MAX) ? __expf(a0 - m_new) : 0.0f;
                const float e1 = (lane + 32 < n_here && srow[sub][lane + 32] >= 0 && m_new > -FLT_MAX) ? __expf(a1 - m_new) : 0.0f;
                const float e2 = (lane + 64 < n_here && srow[sub][lane + 64] >= 0 && m_new > -FLT_MAX) ? __expf(a2 - m_new) : 0.0f;
                const float e3 = (lane + 96 < n_here && srow[sub][lane + 96] >= 0 && m_new > -FLT_MAX) ? __expf(a3 - m_new) : 0.0f;
                e0_r[k] = e0; e1_r[k] = e1; e2_r[k] = e2; e3_r[k] = e3;
                const float l_tile = wsum((e0 + e1) + (e2 + e3));
                if (lane == 0) {
                    s_alpha[sub][h] = alpha;
                    s_mrun[sub][h] = m_new;
                    s_lrun[sub][h] = s_lrun[sub][h] * alpha + l_tile;
                }
            }
            __syncthreads();
            for (int k = 0; k < K_ITER; ++k) {
                const int h = warp + W * k;
                sm[sub].spt_dup[lane][h]      = __float2half2_rn(e0_r[k]);
                sm[sub].spt_dup[lane + 32][h] = __float2half2_rn(e1_r[k]);
                sm[sub].spt_dup[lane + 64][h] = __float2half2_rn(e2_r[k]);
                sm[sub].spt_dup[lane + 96][h] = __float2half2_rn(e3_r[k]);
            }
            __syncthreads();
        }

        // 3. P.V: 4-way unrolled LDG.64 (1 warp per cell, 8 dims/lane)
        __half2 tacc[kG][4];
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            tacc[h][0] = z2; tacc[h][1] = z2; tacc[h][2] = z2; tacc[h][3] = z2;
        }

        auto fold_v8 = [&](int c, uint2 vraw, uint16_t vsc_b) {
            __half2 vh0, vh1, vh2, vh3;
            s8x4_to_h2(vraw.x, vh0, vh1);
            s8x4_to_h2(vraw.y, vh2, vh3);
            const __half2 sc2 = __half2half2(__ushort_as_half(vsc_b));
            vh0 = __hmul2(vh0, sc2); vh1 = __hmul2(vh1, sc2);
            vh2 = __hmul2(vh2, sc2); vh3 = __hmul2(vh3, sc2);
            const uint4 p0 = *reinterpret_cast<const uint4*>(&sm[sub].spt_dup[c][0]);
            const uint4 p1 = *reinterpret_cast<const uint4*>(&sm[sub].spt_dup[c][4]);
            const __half2* ph0 = reinterpret_cast<const __half2*>(&p0);
            const __half2* ph1 = reinterpret_cast<const __half2*>(&p1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 pa = ph0[j];
                tacc[j][0] = __hfma2(pa, vh0, tacc[j][0]);
                tacc[j][1] = __hfma2(pa, vh1, tacc[j][1]);
                tacc[j][2] = __hfma2(pa, vh2, tacc[j][2]);
                tacc[j][3] = __hfma2(pa, vh3, tacc[j][3]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 pb = ph1[j];
                tacc[4 + j][0] = __hfma2(pb, vh0, tacc[4 + j][0]);
                tacc[4 + j][1] = __hfma2(pb, vh1, tacc[4 + j][1]);
                tacc[4 + j][2] = __hfma2(pb, vh2, tacc[4 + j][2]);
                tacc[4 + j][3] = __hfma2(pb, vh3, tacc[4 + j][3]);
            }
            if constexpr (kG == 12) {
                const uint4 p2 = *reinterpret_cast<const uint4*>(&sm[sub].spt_dup[c][8]);
                const __half2* ph2 = reinterpret_cast<const __half2*>(&p2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 pc = ph2[j];
                    tacc[8 + j][0] = __hfma2(pc, vh0, tacc[8 + j][0]);
                    tacc[8 + j][1] = __hfma2(pc, vh1, tacc[8 + j][1]);
                    tacc[8 + j][2] = __hfma2(pc, vh2, tacc[8 + j][2]);
                    tacc[8 + j][3] = __hfma2(pc, vh3, tacc[8 + j][3]);
                }
            }
        };

        int c = warp;
        for (; c + 12 < n_here; c += 16) {
            const int r0 = srow[sub][c], r1 = srow[sub][c + 4], r2 = srow[sub][c + 8], r3 = srow[sub][c + 12];
            if ((r0 | r1 | r2 | r3) >= 0) {
                const uint2 vr0 = __ldg(v8 + (long long) r0 * 32 + lane);
                const uint2 vr1 = __ldg(v8 + (long long) r1 * 32 + lane);
                const uint2 vr2 = __ldg(v8 + (long long) r2 * 32 + lane);
                const uint2 vr3 = __ldg(v8 + (long long) r3 * 32 + lane);
                const uint16_t s0 = __ldg(p.v_scale + (long long) r0 * 4 + v_grp);
                const uint16_t s1 = __ldg(p.v_scale + (long long) r1 * 4 + v_grp);
                const uint16_t s2 = __ldg(p.v_scale + (long long) r2 * 4 + v_grp);
                const uint16_t s3 = __ldg(p.v_scale + (long long) r3 * 4 + v_grp);
                fold_v8(c,      vr0, s0);
                fold_v8(c + 4,  vr1, s1);
                fold_v8(c + 8,  vr2, s2);
                fold_v8(c + 12, vr3, s3);
            } else {
                if (r0 >= 0) fold_v8(c, __ldg(v8 + (long long) r0 * 32 + lane), __ldg(p.v_scale + (long long) r0 * 4 + v_grp));
                if (r1 >= 0) fold_v8(c + 4, __ldg(v8 + (long long) r1 * 32 + lane), __ldg(p.v_scale + (long long) r1 * 4 + v_grp));
                if (r2 >= 0) fold_v8(c + 8, __ldg(v8 + (long long) r2 * 32 + lane), __ldg(p.v_scale + (long long) r2 * 4 + v_grp));
                if (r3 >= 0) fold_v8(c + 12, __ldg(v8 + (long long) r3 * 32 + lane), __ldg(p.v_scale + (long long) r3 * 4 + v_grp));
            }
        }
        for (; c < n_here; c += 4) {
            const int r0 = srow[sub][c];
            if (r0 >= 0) fold_v8(c, __ldg(v8 + (long long) r0 * 32 + lane), __ldg(p.v_scale + (long long) r0 * 4 + v_grp));
        }

        // Reduce 4 warps into FP32 out_acc[kG], 4 heads at a time
        __syncthreads();
        if (tt < TILE_C) srow[sub][tt] = rnext;   // all reads of this tile's srow/P.V done; reduction barriers publish it
#pragma unroll
        for (int h0 = 0; h0 < kG; h0 += 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h = h0 + j;
                const uint4 pk = make_uint4(*reinterpret_cast<const uint32_t*>(&tacc[h][0]),
                                            *reinterpret_cast<const uint32_t*>(&tacc[h][1]),
                                            *reinterpret_cast<const uint32_t*>(&tacc[h][2]),
                                            *reinterpret_cast<const uint32_t*>(&tacc[h][3]));
                *reinterpret_cast<uint4*>(&sm[sub].s_red_h2[j][warp][lane * 4]) = pk;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int h = h0 + j;
                const float2 f0 = __half22float2(sm[sub].s_red_h2[j][0][tt]);
                const float2 f1 = __half22float2(sm[sub].s_red_h2[j][1][tt]);
                const float2 f2 = __half22float2(sm[sub].s_red_h2[j][2][tt]);
                const float2 f3 = __half22float2(sm[sub].s_red_h2[j][3][tt]);
                const float al = s_alpha[sub][h];
                out_acc[h].x = fmaf(out_acc[h].x, al, (f0.x + f1.x) + (f2.x + f3.x));
                out_acc[h].y = fmaf(out_acc[h].y, al, (f0.y + f1.y) + (f2.y + f3.y));
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (live && attn_q != nullptr) {
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            const float l = s_lrun[sub][h];
            float2 v = out_acc[h];
            if (l > 0.0f) { v.x /= l; v.y /= l; } else { v.x = 0.0f; v.y = 0.0f; }
            *reinterpret_cast<float2*>(&attn_q[((size_t) kvh * kG + h) * kHD + 2 * tt]) = v;
        }
    }
}

inline bool sm60_union_enabled() {
    static const bool v = [] { const char* e = std::getenv("STRATA_ATTN_SM60_UNION"); return e != nullptr && e[0] == '1'; }();
    return v;
}

inline bool launch_sm60_hfma2_union_batch(const float* q, const QsaAttnPools& pools,
                                          const int32_t* ids, const int32_t* steps,
                                          int64_t cap, const QsaShapes& s, float* attn,
                                          int64_t n_q, cudaStream_t st) {
    static uint32_t* d_ids = nullptr;
    static uint8_t* d_mask = nullptr;
    static int32_t* d_n = nullptr;
    static size_t cap_ids = 0, cap_mask = 0, cap_n = 0;
    const int n_pairs = (int) ((n_q + 1) >> 1);
    const int ucap = (int) (cap * 2);
    const size_t need_ids = (size_t) n_pairs * (size_t) ucap;
    if (need_ids > cap_ids) {
        if (d_ids) cudaFree(d_ids);
        if (cudaMalloc((void**) &d_ids, need_ids * sizeof(uint32_t)) != cudaSuccess) { d_ids = nullptr; cap_ids = 0; return false; }
        cap_ids = need_ids;
    }
    if (need_ids > cap_mask) {
        if (d_mask) cudaFree(d_mask);
        if (cudaMalloc((void**) &d_mask, need_ids * sizeof(uint8_t)) != cudaSuccess) { d_mask = nullptr; cap_mask = 0; return false; }
        cap_mask = need_ids;
    }
    if ((size_t) n_pairs > cap_n) {
        if (d_n) cudaFree(d_n);
        if (cudaMalloc((void**) &d_n, (size_t) n_pairs * sizeof(int32_t)) != cudaSuccess) { d_n = nullptr; cap_n = 0; return false; }
        cap_n = (size_t) n_pairs;
    }
    union2_build_kernel<<<(n_pairs + 255) / 256, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, ucap, d_ids, d_mask, d_n);
    const float scale = 1.0f / sqrtf((float) kHD);
    const dim3 grid(1u, (unsigned) s.n_head_kv, (unsigned) n_pairs);
    attn_union2_sm60_kernel<8><<<grid, 256, 0, st>>>(q, pools, d_ids, d_mask, d_n, ucap, (int) n_q,
                                                     (int) s.n_head_kv, (int) s.page_size, scale, attn, (int) s.n_head);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels::sm60_attn
