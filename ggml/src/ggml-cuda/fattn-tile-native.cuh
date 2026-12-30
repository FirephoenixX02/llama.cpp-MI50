#pragma once

#include "fattn-tile.cuh"

#if defined(GGML_USE_HIP)
// Native q8_0-tile launch for a fixed Q-tile width. Returns false when the AMD
// config row is missing or the KV types do not match the native path, so the
// caller can fall through to a wider geometry - the selection and shadow sizing
// in fattn.cu see the same native decision either way.
template <int DKQ, int DV, int ncols2, bool use_logit_softcap, bool use_kv_rows, int cols_per_block>
bool launch_fattn_tile_vega_native(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool native_decode) {
    constexpr uint32_t cfg_hip = ggml_cuda_fattn_tile_get_config_amd_impl(GGML_TYPE_F16, GGML_TYPE_F16, DKQ, DV, cols_per_block);
    if constexpr (cfg_hip == 0) {
        return false;
    } else {
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * V = dst->src[2];

        const int id        = ggml_cuda_get_device();
        const int cc        = ggml_cuda_info().devices[id].cc;
        const int warp_size = 32;
        constexpr size_t nbytes_shared = 0;

        const int nwarps    = ggml_cuda_fattn_tile_get_nthreads (GGML_TYPE_F16, GGML_TYPE_F16, DKQ, DV, cols_per_block, cc) / warp_size;
        const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(GGML_TYPE_F16, GGML_TYPE_F16, DKQ, DV, cols_per_block, cc);

        constexpr int nbatch_K_q8 = (cfg_hip >> 23) & ((1 << 9) - 1);
        constexpr bool q8_ok   = DKQ % 32 == 0 && DV % 32 == 0 && nbatch_K_q8 % 32 == 0 && DKQ % nbatch_K_q8 == 0;
        constexpr bool v_q8_ok = DV % 32 == 0;
        if constexpr (q8_ok) {
            if (ggml_cuda_fattn_use_native_tile(id, dst, native_decode) &&
                    K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
                fattn_kernel_t fattn_kernel = flash_attn_tile<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, false, GGML_TYPE_F16, GGML_TYPE_F16, use_kv_rows, false, true, true>;
                launch_fattn<DV, cols_per_block/ncols2, ncols2, block_q8_0, block_q8_0>
                    (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
                return true;
            }
            // q8_0 K + q4_0 V (ported from milpster/gfx906-llama-cpp 2da432a72)
            if (ggml_cuda_fattn_use_native_tile(id, dst, native_decode) &&
                    K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0) {
                fattn_kernel_t fattn_kernel = flash_attn_tile<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, false, GGML_TYPE_F16, GGML_TYPE_F16, use_kv_rows, false, true, false, true>;
                launch_fattn<DV, cols_per_block/ncols2, ncols2, block_q8_0, block_q4_0>
                    (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
                return true;
            }
        }
        if constexpr (v_q8_ok) {
            if (ggml_cuda_fattn_use_native_tile(id, dst, native_decode) &&
                    K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_Q8_0) {
                fattn_kernel_t fattn_kernel = flash_attn_tile<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, false, GGML_TYPE_F16, GGML_TYPE_F16, use_kv_rows, false, false, true>;
                launch_fattn<DV, cols_per_block/ncols2, ncols2, half2, block_q8_0>
                    (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
                return true;
            }
        }
        return false;
    }
}

#define DECL_FATTN_TILE_VEGA_NATIVE(DKQ, DV, ncols2, softcap, use_kv_rows, cols_per_block) \
    template bool launch_fattn_tile_vega_native                                         \
    <DKQ, DV, ncols2, softcap, use_kv_rows, cols_per_block>(ggml_backend_cuda_context &, ggml_tensor *, const bool);
#endif // defined(GGML_USE_HIP)
