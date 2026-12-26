#pragma once
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::kernels {

// Ring-aware QSA indexer for the MTP drafter.  The drafter's K/V is a window ring; its
// indexer keeps one pooled row per ring block (absolute block b in row b % ring_blocks)
// and selects only among the last `window_cells` cells of the ring.
void mtp_indexer_append_steps(const float* raw, const int32_t* pos_dev, int pos_stride, int n_steps,
                              int32_t pos_base, const float* gamma, float epsilon,
                              float* tail, float* dead, float* pooled, int64_t ring_blocks,
                              const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream);
void mtp_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base,
                              const float* gamma, float epsilon,
                              float* tail, float* dead, float* pooled, int64_t ring_blocks,
                              const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream);

void mtp_indexer_local_step(const int32_t* global_steps, int64_t nq, int64_t window_cells,
                            const QsaShapes& s, int32_t* local_steps, int32_t* offsets, void* stream);
void mtp_indexer_scores(const float* ring_pooled, const float* dead, const float* q_idx,
                        const int32_t* global_steps, int64_t ring_blocks, int64_t window_blocks,
                        int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
void mtp_indexer_offset_ids(const int32_t* local_ids, const int32_t* local_steps, const int32_t* offsets,
                            int64_t nq, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream);
}  // namespace strata::kernels
