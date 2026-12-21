#pragma once

#include <cstdint>

namespace strata::prefill {

bool p100_moe_hfma2_enabled();
bool p100_moe_hfma2_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
bool p100_moe_hfma2_gu(int gu_type, const void* gate, const void* up, const uint16_t* X, uint16_t* Hh,
                       int64_t T, int64_t K, int64_t n_ff, void* stream);
bool p100_moe_hfma2_down(int d_type, const void* down, const uint16_t* H, uint16_t* Dm,
                         int64_t T, int64_t K, int64_t N, void* stream);

} // namespace strata::prefill
