#include "repack-gcn-common.cuh"

template <int MODE>
static __global__ void __launch_bounds__(256) mul_mat_vec_nib_repacked_glu(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne0, const uint32_t ne1, const int glu_op) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint8_t * wb[2] = { wup, wgate };

    float acc[2][ROWS] = {};
    for (uint32_t sb = lane; sb < n_sub; sb += 64) {
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);
        int xqsum = 0;
        if constexpr (MODE == REPACK_NIB_Q4_0) {
#pragma unroll
            for (int g = 0; g < 8; g++) {
                xqsum = ggml_cuda_dp4a(0x01010101, xq32[g], xqsum);
            }
        }
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const uint4   * nib = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint8_t * dp  = wb[w2] + (size_t) ne1 * nsp * 16;
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const int row = row0 + r;
                if (row >= (int) ne1) {
                    continue;
                }
                const size_t   idx = (size_t) row * nsp + sb;
                const uint4    q   = nib[idx];
                const float    dw  = repack_nib_scale<MODE>(dp, idx);
                const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
                int idot = 0;
                if constexpr (MODE == REPACK_NIB_MXFP4) {
                    const int2 a = repack_mxfp4_lut(qa[0]);
                    const int2 b = repack_mxfp4_lut(qa[1]);
                    const int2 c = repack_mxfp4_lut(qa[2]);
                    const int2 d = repack_mxfp4_lut(qa[3]);
                    idot = ggml_cuda_dp4a(a.x, xq32[0], idot);
                    idot = ggml_cuda_dp4a(a.y, xq32[1], idot);
                    idot = ggml_cuda_dp4a(b.x, xq32[2], idot);
                    idot = ggml_cuda_dp4a(b.y, xq32[3], idot);
                    idot = ggml_cuda_dp4a(c.x, xq32[4], idot);
                    idot = ggml_cuda_dp4a(c.y, xq32[5], idot);
                    idot = ggml_cuda_dp4a(d.x, xq32[6], idot);
                    idot = ggml_cuda_dp4a(d.y, xq32[7], idot);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        if constexpr (MODE == REPACK_NIB_Q4_0) {
                            idot = ggml_cuda_dp4a((int)( qa[j]       & 0x0F0F0F0Fu), xq32[j],     idot);
                            idot = ggml_cuda_dp4a((int)((qa[j] >> 4) & 0x0F0F0F0Fu), xq32[j + 4], idot);
                        } else {
                            int lo, hi;
                            repack_nib_decode<MODE>(qa[j], lo, hi);
                            idot = ggml_cuda_dp4a(lo, xq32[j],     idot);
                            idot = ggml_cuda_dp4a(hi, xq32[j + 4], idot);
                        }
                    }
                }
                acc[w2][r] += dw * dx * (float) (idot - 8 * xqsum);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float up_v   = warp_reduce_sum<64>(acc[0][r]);
        const float gate_v = warp_reduce_sum<64>(acc[1][r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            const float g = glu_op == (int) GGML_GLU_OP_SWIGLU ? ggml_cuda_op_silu_single(gate_v) : ggml_cuda_op_gelu_single(gate_v);
            y[row0 + r] = g * up_v;
        }
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne0, ne1, glu_op);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// R4 IQ dense gate+up GLU (ported from ruby-gfx906 kq_r4 with the fork's GLU fusion):
// weights decode through the R4 3-perm LUT, scales from the per-256-weight header plane.
template <int MODE>
static __global__ void __launch_bounds__(256) mul_mat_vec_r4_repacked_glu(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne0, const uint32_t ne1, const int glu_op) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint8_t * wb[2] = { wup, wgate };

    float acc[2][ROWS] = {};
    for (uint32_t sb = lane; sb < n_sub; sb += 64) {
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const uint4   * codes = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint8_t * hdr   = wb[w2] + (size_t) ne1 * nsp * 16;
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const int row = row0 + r;
                if (row >= (int) ne1) {
                    continue;
                }
                const uint4 q = codes[(size_t) row * nsp + sb];
                const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
                float s_lo, s_hi;
                repack_r4_scale<MODE>(hdr, row, ne0, sb, s_lo, s_hi);
                int idot0 = 0, idot1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    idot0 = ggml_cuda_dp4a(repack_r4_lut<MODE>(qa[j]),      xq32[j],     idot0);
                    idot1 = ggml_cuda_dp4a(repack_r4_lut<MODE>(qa[j] >> 4), xq32[j + 4], idot1);
                }
                if constexpr (MODE == REPACK_NIB_R42H) {
                    acc[w2][r] += dx * (s_lo * (float) idot0 + s_hi * (float) idot1);
                } else {
                    acc[w2][r] += dx * s_lo * (float) (idot0 + idot1);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float up_v   = warp_reduce_sum<64>(acc[0][r]);
        const float gate_v = warp_reduce_sum<64>(acc[1][r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            const float g = glu_op == (int) GGML_GLU_OP_SWIGLU ? ggml_cuda_op_silu_single(gate_v) : ggml_cuda_op_gelu_single(gate_v);
            y[row0 + r] = g * up_v;
        }
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne0, ne1, glu_op);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Fused gate+up Q4_K matvec with GLU epilogue. Walks BOTH weight slabs
// in one sub-block loop (one activation read, one launch) and writes
// y[row] = glu(gate_dot) * up_dot — replacing two matvec launches plus
// an elementwise GLU op. This is what canonical mmvq fuses too; without
// it the repacked MoE decode pays ~2x the launches (measured -7% on
// 35B-A3B). Used for both dense MUL_MAT (ids == nullptr) and
// MUL_MAT_ID decode. ID path uses half-sub-block units (small-K expert
// tensors; min term on the even half).
template <bool HAS_IDS, int ROWS = 2, int MIN_BLOCKS = 1, bool FENCE = false, bool HOIST = true>
static __global__ void __launch_bounds__(256, MIN_BLOCKS) mul_mat_vec_q4k_repacked_glu(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne0, const uint32_t ne1, const int glu_op,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t n_expert,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        const uint32_t a = blockIdx.y; // slot index; see direct-map note above
        const uint32_t e = (uint32_t) ids_src1[a];
        wup   += e * expert_stride;
        wgate += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
        GGML_UNUSED_VARS(ids_dst, expert_bounds, n_expert);
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    }
    // ROWS: template parameter (1 row/wave avoids 51-VGPR spill at 2 rows)
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;

    const uint8_t * wb[2] = { wup, wgate };
    float acc[2][ROWS] = {};

    const uint32_t n_unit = HAS_IDS ? n_sub * 2 : n_sub;
    for (uint32_t u = lane; u < n_unit; u += 64) {
        const uint32_t sb   = HAS_IDS ? (u >> 1) : u;
        const uint32_t half = HAS_IDS ? (u & 1)  : 0;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const float sx = __high2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);

        if constexpr (HAS_IDS || !HOIST) {
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const uint4    * nib = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint16_t * smp = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 16);
            const uint32_t * ddp = reinterpret_cast<const uint32_t *>(wb[w2] + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const int row = row0 + r;
                if (row >= (int) ne1) {
                    continue;
                }
                const uint4    q  = nib[(size_t) row * nsp + sb];
                const uint16_t sm = smp[(size_t) row * nsp + sb];
                const uint32_t dd = ddp[(size_t) row * n_super + (sb >> 3)];
                const uint16_t d_bits    = (uint16_t)(dd & 0xFFFF);
                const uint16_t dmin_bits = (uint16_t)(dd >> 16);
                const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits))    * (float)(sm & 0xFFu);
                const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm >> 8);
                const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
                const int j0 = HAS_IDS ? (int)(half * 2) : 0;
            const int j1 = HAS_IDS ? j0 + 2          : 4;
                int idot = 0;
#pragma unroll
                for (int j = j0; j < j1; j++) {
                    idot = ggml_cuda_dp4a((int)( qa[j]       & 0x0F0F0F0Fu), xq32[j],     idot);
                    idot = ggml_cuda_dp4a((int)((qa[j] >> 4) & 0x0F0F0F0Fu), xq32[j + 4], idot);
                }
                acc[w2][r] += dsc * dx * (float) idot - (half == 0 ? deff * sx : 0.0f);
            }
        }
        } else {
        // both slabs' rows loaded before the first dot; rows clamped, store masked (crossport R10)
        // (ported from furnace b8eb8050f)
        uint4    q[2][ROWS];
        uint16_t sm[2][ROWS];
        uint32_t dd[2][ROWS];
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const uint4    * nib = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint16_t * smp = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 16);
            const uint32_t * ddp = reinterpret_cast<const uint32_t *>(wb[w2] + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const uint32_t row = (uint32_t) min(row0 + r, (int) ne1 - 1);
                q[w2][r]  = nib[(size_t) row * nsp + sb];
                sm[w2][r] = smp[(size_t) row * nsp + sb];
                dd[w2][r] = ddp[(size_t) row * n_super + (sb >> 3)];
            }
        }
        if constexpr (FENCE) {
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const uint16_t d_bits    = (uint16_t)(dd[w2][r] & 0xFFFF);
                const uint16_t dmin_bits = (uint16_t)(dd[w2][r] >> 16);
                const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits))    * (float)(sm[w2][r] & 0xFFu);
                const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm[w2][r] >> 8);
                const uint32_t qa[4] = { q[w2][r].x, q[w2][r].y, q[w2][r].z, q[w2][r].w };
                const int j0 = HAS_IDS ? (int)(half * 2) : 0;
                const int j1 = HAS_IDS ? j0 + 2          : 4;
                int idot = 0;
#pragma unroll
                for (int j = j0; j < j1; j++) {
                    idot = ggml_cuda_dp4a((int)( qa[j]       & 0x0F0F0F0Fu), xq32[j],     idot);
                    idot = ggml_cuda_dp4a((int)((qa[j] >> 4) & 0x0F0F0F0Fu), xq32[j + 4], idot);
                }
                acc[w2][r] += dsc * dx * (float) idot - (half == 0 ? deff * sx : 0.0f);
            }
        }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float up_v   = warp_reduce_sum<64>(acc[0][r]);
        const float gate_v = warp_reduce_sum<64>(acc[1][r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            const float g = glu_op == (int) GGML_GLU_OP_SWIGLU
                ? ggml_cuda_op_silu_single(gate_v)
                : ggml_cuda_op_gelu_single(gate_v);
            y[row0 + r] = g * up_v;
        }
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne0, ne1, glu_op, ids_src1, ids_dst,
                     expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// The shared-expert Q8_0 gate+up GLU with one row per wave and both slabs' ITERS half
// sub-blocks per lane loaded before the first dot (R10 pattern). Rows past ne1 are clamped
// and their store masked.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
template <int ITERS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_glu_u(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne0, const uint32_t ne1, const int glu_op) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const uint8_t * wb[2] = { wup, wgate };
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t lane = threadIdx.x & 63;
    const uint32_t row  = blockIdx.x * 4 + wave;
    const bool valid = row < ne1;
    const uint32_t rr = valid ? row : 0u;
    const uint32_t n_half = n_blocks * 2;

    int4     w[2][ITERS];
    uint16_t db[2][ITERS];
    int4     xv[ITERS];
    float    dx[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        const uint32_t hb  = lane + j * 64;
        const bool     ok  = hb < n_half;
        const uint32_t hbc = ok ? hb : 0u;
        const uint32_t sb = hbc >> 1, half = hbc & 1;
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const int      * qs_int  = reinterpret_cast<const int *>(wb[w2]);
            const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 32);
            w[w2][j]  = *reinterpret_cast<const int4 *>(qs_int + ((size_t) rr * nsp + sb) * 8 + half * 4);
            db[w2][j] = d_plane[(size_t) rr * nsp + sb];
        }
        const block_q8_1 * xb = xq + sb;
        xv[j] = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
        dx[j] = ok ? __low2float(xb->ds) : 0.0f;
    }
    float acc[2] = { 0.0f, 0.0f };
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            int idot = 0;
            idot = ggml_cuda_dp4a(w[w2][j].x, xv[j].x, idot);
            idot = ggml_cuda_dp4a(w[w2][j].y, xv[j].y, idot);
            idot = ggml_cuda_dp4a(w[w2][j].z, xv[j].z, idot);
            idot = ggml_cuda_dp4a(w[w2][j].w, xv[j].w, idot);
            acc[w2] += __half2float(*reinterpret_cast<const __half *>(&db[w2][j])) * dx[j] * (float) idot;
        }
    }
    const float up_v   = warp_reduce_sum<64>(acc[0]);
    const float gate_v = warp_reduce_sum<64>(acc[1]);
    if (lane == 0 && valid) {
        const float g = glu_op == (int) GGML_GLU_OP_SWIGLU ? ggml_cuda_op_silu_single(gate_v) : ggml_cuda_op_gelu_single(gate_v);
        y[row] = g * up_v;
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne0, ne1, glu_op);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// MoE decode Q4_K gate+up GLU for K = 16*ITERS sub-blocks: 16 lanes per row (4 rows per wave,
// 16 per workgroup), each lane takes ITERS whole sub-blocks, so every loaded byte is used.
template <int ITERS, int LANES = 16>
static __global__ void __launch_bounds__(256) mul_mat_vec_q4k_repacked_glu16(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne1, const int glu_op, const int32_t * __restrict__ ids,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr uint32_t n_sub   = LANES * ITERS;
    constexpr uint32_t nsp     = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    constexpr uint32_t n_super = n_sub / 8;
    const uint32_t a = blockIdx.y;
    const uint32_t e = (uint32_t) ids[a];
    xq += (size_t) a * xs_id;
    y  += (size_t) a * dst_s1;
    const uint8_t * wb[2] = { wup + e * expert_stride, wgate + e * expert_stride };

    const int l16 = threadIdx.x % LANES;
    const uint32_t row = blockIdx.x * (256 / LANES) + threadIdx.x / LANES;
    const bool valid = row < ne1;
    const uint32_t rr = valid ? row : 0;

    float acc[2] = { 0.0f, 0.0f };
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        const uint32_t sb = l16 + LANES * j;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const float sx = __high2float(xb->ds);
        const int4 xa = *reinterpret_cast<const int4 *>(xb->qs);
        const int4 xc = *reinterpret_cast<const int4 *>(xb->qs + 16);
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const uint4    * nib = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint16_t * smp = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 16);
            const uint32_t * ddp = reinterpret_cast<const uint32_t *>(wb[w2] + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);
            const uint4    q  = nib[(size_t) rr * nsp + sb];
            const uint16_t sm = smp[(size_t) rr * nsp + sb];
            const uint32_t dd = ddp[(size_t) rr * n_super + (sb >> 3)];
            const uint16_t d_bits = (uint16_t)(dd & 0xFFFF), dmin_bits = (uint16_t)(dd >> 16);
            const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits)) * (float)(sm & 0xFFu);
            const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm >> 8);
            int idot = 0;
            idot = ggml_cuda_dp4a((int)( q.x       & 0x0F0F0F0Fu), xa.x, idot);
            idot = ggml_cuda_dp4a((int)( q.y       & 0x0F0F0F0Fu), xa.y, idot);
            idot = ggml_cuda_dp4a((int)( q.z       & 0x0F0F0F0Fu), xa.z, idot);
            idot = ggml_cuda_dp4a((int)( q.w       & 0x0F0F0F0Fu), xa.w, idot);
            idot = ggml_cuda_dp4a((int)((q.x >> 4) & 0x0F0F0F0Fu), xc.x, idot);
            idot = ggml_cuda_dp4a((int)((q.y >> 4) & 0x0F0F0F0Fu), xc.y, idot);
            idot = ggml_cuda_dp4a((int)((q.z >> 4) & 0x0F0F0F0Fu), xc.z, idot);
            idot = ggml_cuda_dp4a((int)((q.w >> 4) & 0x0F0F0F0Fu), xc.w, idot);
            acc[w2] += dsc * dx * (float) idot - deff * sx;
        }
    }
    const float up_v   = warp_reduce_sum<LANES>(acc[0]);
    const float gate_v = warp_reduce_sum<LANES>(acc[1]);
    if (l16 == 0 && valid) {
        const float g = glu_op == (int) GGML_GLU_OP_SWIGLU ? ggml_cuda_op_silu_single(gate_v) : ggml_cuda_op_gelu_single(gate_v);
        y[row] = g * up_v;
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne1, glu_op, ids, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q4_K gate+up GLU for a few tokens with the expert dedup (see moe_dedup_route): the glu16 lane
// mapping, each sub-block's weights and scales loaded once and applied to every routed token.
// The activation is per token (xq + t*xs), shared by all of its slots.
// Ported from furnace gfx906-perf 99e97eafc (sixvolts + Claude Opus 5.5).
template <int ITERS, int NTMAX, int LANES = 16>
static __global__ void __launch_bounds__(256) mul_mat_vec_q4k_repacked_glu16_dedup(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne1, const int glu_op, const int32_t * __restrict__ ids,
        const size_t expert_stride, const uint32_t xs, const uint32_t dst_s1, const int n_used, const int n_tok) {
#if defined(GGML_USE_HIP) && defined(GCN)
    int e, sl[NTMAX];
    if (!moe_dedup_route<NTMAX>(ids, n_used, n_tok, e, sl)) {
        return;
    }
    constexpr uint32_t n_sub   = LANES * ITERS;
    constexpr uint32_t nsp     = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    constexpr uint32_t n_super = n_sub / 8;
    const uint8_t * wb[2] = { wup + (size_t) e * expert_stride, wgate + (size_t) e * expert_stride };

    const int l16 = threadIdx.x % LANES;
    const uint32_t row = blockIdx.x * (256 / LANES) + threadIdx.x / LANES;
    const bool valid = row < ne1;
    const uint32_t rr = valid ? row : 0;

    float acc[NTMAX][2];
#pragma unroll
    for (int t = 0; t < NTMAX; ++t) {
        acc[t][0] = 0.0f;
        acc[t][1] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        const uint32_t sb = l16 + LANES * j;
        uint4 q[2];
        float dsc[2], deff[2];
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const uint4    * nib = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint16_t * smp = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 16);
            const uint32_t * ddp = reinterpret_cast<const uint32_t *>(wb[w2] + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);
            q[w2] = nib[(size_t) rr * nsp + sb];
            const uint16_t sm = smp[(size_t) rr * nsp + sb];
            const uint32_t dd = ddp[(size_t) rr * n_super + (sb >> 3)];
            const uint16_t d_bits = (uint16_t)(dd & 0xFFFF), dmin_bits = (uint16_t)(dd >> 16);
            dsc[w2]  = __half2float(*reinterpret_cast<const __half *>(&d_bits)) * (float)(sm & 0xFFu);
            deff[w2] = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm >> 8);
        }
#pragma unroll
        for (int t = 0; t < NTMAX; ++t) {
            if (sl[t] < 0) {
                continue;
            }
            const block_q8_1 * xb = xq + (size_t) t * xs + sb;
            const float dx = __low2float(xb->ds);
            const float sx = __high2float(xb->ds);
            const int4 xa = *reinterpret_cast<const int4 *>(xb->qs);
            const int4 xc = *reinterpret_cast<const int4 *>(xb->qs + 16);
#pragma unroll
            for (int w2 = 0; w2 < 2; w2++) {
                int idot = 0;
                idot = ggml_cuda_dp4a((int)( q[w2].x       & 0x0F0F0F0Fu), xa.x, idot);
                idot = ggml_cuda_dp4a((int)( q[w2].y       & 0x0F0F0F0Fu), xa.y, idot);
                idot = ggml_cuda_dp4a((int)( q[w2].z       & 0x0F0F0F0Fu), xa.z, idot);
                idot = ggml_cuda_dp4a((int)( q[w2].w       & 0x0F0F0F0Fu), xa.w, idot);
                idot = ggml_cuda_dp4a((int)((q[w2].x >> 4) & 0x0F0F0F0Fu), xc.x, idot);
                idot = ggml_cuda_dp4a((int)((q[w2].y >> 4) & 0x0F0F0F0Fu), xc.y, idot);
                idot = ggml_cuda_dp4a((int)((q[w2].z >> 4) & 0x0F0F0F0Fu), xc.z, idot);
                idot = ggml_cuda_dp4a((int)((q[w2].w >> 4) & 0x0F0F0F0Fu), xc.w, idot);
                acc[t][w2] += dsc[w2] * dx * (float) idot - deff[w2] * sx;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NTMAX; ++t) {
        acc[t][0] = warp_reduce_sum<LANES>(acc[t][0]);
        acc[t][1] = warp_reduce_sum<LANES>(acc[t][1]);
    }
    if (l16 == 0 && valid) {
#pragma unroll
        for (int t = 0; t < NTMAX; ++t) {
            if (sl[t] >= 0) {
                const float g = glu_op == (int) GGML_GLU_OP_SWIGLU ? ggml_cuda_op_silu_single(acc[t][1]) : ggml_cuda_op_gelu_single(acc[t][1]);
                y[(size_t) (t*n_used + sl[t]) * dst_s1 + row] = g * acc[t][0];
            }
        }
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne1, glu_op, ids, expert_stride, xs, dst_s1, n_used, n_tok);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Dense Q8_0 gate+up matvec with GLU epilogue (the shared-expert FFN):
// mul_mat_vec_q8_0_repacked<ROWS, 4> walking both weight slabs per unit.
template <int ROWS>
static __global__ void mul_mat_vec_q8_0_repacked_glu(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne0, const uint32_t ne1, const int glu_op) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;

    const uint8_t * wb[2] = { wup, wgate };

    const int wave = threadIdx.x >> 6;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const int lane = threadIdx.x & 63;

    float acc[2][ROWS] = {};

    const uint32_t n_half = n_blocks * 2;
    for (uint32_t hb = lane; hb < n_half; hb += 64) {
        const uint32_t sb   = hb >> 1;
        const uint32_t half = hb & 1;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs) + half * 4;

#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const int      * qs_int  = reinterpret_cast<const int *>(wb[w2]);
            const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 32);
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const int row = row0 + r;
                if (row >= (int) ne1) {
                    continue;
                }
                const int      * w_int = qs_int + ((size_t) row * nsp + sb) * 8 + half * 4;
                const uint16_t   db    = d_plane[(size_t) row * nsp + sb];
                const float      dw    = __half2float(*reinterpret_cast<const __half *>(&db));

                int idot = 0;
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    idot = ggml_cuda_dp4a(w_int[g], xq32[g], idot);
                }
                acc[w2][r] += dw * dx * (float) idot;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float up_v   = warp_reduce_sum<64>(acc[0][r]);
        const float gate_v = warp_reduce_sum<64>(acc[1][r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            const float g = glu_op == (int) GGML_GLU_OP_SWIGLU
                ? ggml_cuda_op_silu_single(gate_v)
                : ggml_cuda_op_gelu_single(gate_v);
            y[row0 + r] = g * up_v;
        }
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne0, ne1, glu_op);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// glu16 with the down projection's activation quantize folded in: 512 threads = 32 rows = one q8_1
// block of outputs per launch block, written in the [slot][pad(ne1)/32] layout the expert kernels read
// (quantize_q8_1's arithmetic, so the blocks are bit-identical to the separate launch). Also writes y.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
template <int ITERS, int LANES = 16>
static __global__ void __launch_bounds__(512) mul_mat_vec_q4k_repacked_glu16_q8(
        const uint8_t * __restrict__ wup, const uint8_t * __restrict__ wgate,
        const block_q8_1 * __restrict__ xq, float * __restrict__ y,
        const uint32_t ne1, const int glu_op, const int32_t * __restrict__ ids,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1,
        block_q8_1 * __restrict__ yq, const uint32_t yq_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr uint32_t n_sub   = LANES * ITERS;
    constexpr uint32_t nsp     = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    constexpr uint32_t n_super = n_sub / 8;
    constexpr int ROWS = 512 / LANES;
    static_assert(ROWS == QK8_1, "one q8_1 block of outputs per launch block");
    __shared__ float s_y[ROWS];
    const uint32_t a = blockIdx.y;
    const uint32_t e = (uint32_t) ids[a];
    xq += (size_t) a * xs_id;
    y  += (size_t) a * dst_s1;
    yq += (size_t) a * yq_stride;
    const uint8_t * wb[2] = { wup + e * expert_stride, wgate + e * expert_stride };

    const int l16 = threadIdx.x % LANES;
    const uint32_t row = blockIdx.x * ROWS + threadIdx.x / LANES; // ne1 % 32 == 0: always valid

    float acc[2] = { 0.0f, 0.0f };
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        const uint32_t sb = l16 + LANES * j;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const float sx = __high2float(xb->ds);
        const int4 xa = *reinterpret_cast<const int4 *>(xb->qs);
        const int4 xc = *reinterpret_cast<const int4 *>(xb->qs + 16);
#pragma unroll
        for (int w2 = 0; w2 < 2; w2++) {
            const uint4    * nib = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint16_t * smp = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 16);
            const uint32_t * ddp = reinterpret_cast<const uint32_t *>(wb[w2] + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);
            const uint4    q  = nib[(size_t) row * nsp + sb];
            const uint16_t sm = smp[(size_t) row * nsp + sb];
            const uint32_t dd = ddp[(size_t) row * n_super + (sb >> 3)];
            const uint16_t d_bits = (uint16_t)(dd & 0xFFFF), dmin_bits = (uint16_t)(dd >> 16);
            const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits)) * (float)(sm & 0xFFu);
            const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm >> 8);
            int idot = 0;
            idot = ggml_cuda_dp4a((int)( q.x       & 0x0F0F0F0Fu), xa.x, idot);
            idot = ggml_cuda_dp4a((int)( q.y       & 0x0F0F0F0Fu), xa.y, idot);
            idot = ggml_cuda_dp4a((int)( q.z       & 0x0F0F0F0Fu), xa.z, idot);
            idot = ggml_cuda_dp4a((int)( q.w       & 0x0F0F0F0Fu), xa.w, idot);
            idot = ggml_cuda_dp4a((int)((q.x >> 4) & 0x0F0F0F0Fu), xc.x, idot);
            idot = ggml_cuda_dp4a((int)((q.y >> 4) & 0x0F0F0F0Fu), xc.y, idot);
            idot = ggml_cuda_dp4a((int)((q.z >> 4) & 0x0F0F0F0Fu), xc.z, idot);
            idot = ggml_cuda_dp4a((int)((q.w >> 4) & 0x0F0F0F0Fu), xc.w, idot);
            acc[w2] += dsc * dx * (float) idot - deff * sx;
        }
    }
    const float up_v   = warp_reduce_sum<LANES>(acc[0]);
    const float gate_v = warp_reduce_sum<LANES>(acc[1]);
    if (l16 == 0) {
        const float g = glu_op == (int) GGML_GLU_OP_SWIGLU ? ggml_cuda_op_silu_single(gate_v) : ggml_cuda_op_gelu_single(gate_v);
        const float v = g * up_v;
        y[row] = v;
        s_y[threadIdx.x / LANES] = v;
    }
    __syncthreads();
    const int t = threadIdx.x;
    if (t < QK8_1) {
        const float xi = s_y[t];
        float amax = fabsf(xi);
        float sum  = xi;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        block_q8_1 * b = yq + blockIdx.x;
        b->qs[t] = q;
        if (t == 0) {
            b->ds = make_half2(d, sum);
        }
    }
    if (blockIdx.x == 0) {
        // the row padding blocks: quantize_q8_1 writes them as zeros
        const uint32_t n_blk = ne1 / QK8_1;
        uint32_t * pz = reinterpret_cast<uint32_t *>(yq + n_blk);
        for (uint32_t i = t; i < (yq_stride - n_blk) * (uint32_t) (sizeof(block_q8_1) / 4); i += 512) {
            pz[i] = 0;
        }
    }
#else
    GGML_UNUSED_VARS(wup, wgate, xq, y, ne1, glu_op, ids, expert_stride, xs_id, dst_s1, yq, yq_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}
void ggml_cuda_mul_mat_repacked_fused_glu(ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w, const ggml_tensor * gate_w,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const int glu_op) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int64_t ne00 = up_w->ne[0];
    const int64_t ne01 = up_w->ne[1];
    cudaStream_t stream = ctx.stream();
    const uint8_t * wu = (const uint8_t *) up_w->data;
    const uint8_t * wg = (const uint8_t *) gate_w->data;
    float * dst_d = (float *) dst->data;

    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;

    if (ids == nullptr) {
        // dense decode column
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        const block_q8_1 * xq = repack_quantize_x(ctx, src1, ne10_padded, src1_q8_1, stream);
        // nibble planes (ported from furnace gfx906-perf 7f70fff53)
        if (up_w->type == GGML_TYPE_Q4_0 || up_w->type == GGML_TYPE_IQ4_NL || up_w->type == GGML_TYPE_IQ4_XS ||
                up_w->type == GGML_TYPE_MXFP4) {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            switch (up_w->type) {
                case GGML_TYPE_Q4_0:  mul_mat_vec_nib_repacked_glu<REPACK_NIB_Q4_0> <<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                case GGML_TYPE_MXFP4: mul_mat_vec_nib_repacked_glu<REPACK_NIB_MXFP4><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                default:              mul_mat_vec_nib_repacked_glu<REPACK_NIB_IQ4NL><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
            }
            return;
        }
        if (repack_r4_mode_from_type(up_w->type) >= 0) {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            switch (up_w->type) {
                case GGML_TYPE_IQ3_XXS: mul_mat_vec_r4_repacked_glu<REPACK_NIB_R4X> <<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                case GGML_TYPE_IQ3_S:   mul_mat_vec_r4_repacked_glu<REPACK_NIB_R4S> <<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                case GGML_TYPE_IQ2_XXS: mul_mat_vec_r4_repacked_glu<REPACK_NIB_R42> <<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                default:                mul_mat_vec_r4_repacked_glu<REPACK_NIB_R42H><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
            }
            return;
        }
        if (up_w->type == GGML_TYPE_Q8_0) {
            const dim3 grid((ne01 + 3) / 4, 1, 1);
            // loads-first variant (ported from furnace 69db7bf5d): same arithmetic
            static const bool no_glu_unroll = getenv("GGML_CUDA_NO_Q8_GLU_UNROLL") != nullptr;
            const int64_t glu_iters = (ne00 / 16 + 63) / 64;
            if (!no_glu_unroll && glu_iters <= 4) {
                switch (glu_iters) {
                    case 1:  mul_mat_vec_q8_0_repacked_glu_u<1><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                    case 2:  mul_mat_vec_q8_0_repacked_glu_u<2><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                    case 3:  mul_mat_vec_q8_0_repacked_glu_u<3><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                    default: mul_mat_vec_q8_0_repacked_glu_u<4><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                }
                return;
            }
            mul_mat_vec_q8_0_repacked_glu<1><<<grid, 256, 0, stream>>>(
                wu, wg, xq, dst_d,
                (uint32_t) ne00, (uint32_t) ne01, glu_op);
            return;
        }
        const dim3 grid((ne01 + 7) / 8, 1, 1);
        if (!kq_hoist()) {
            mul_mat_vec_q4k_repacked_glu<false, 2, 1, false, false><<<grid, 256, 0, stream>>>(
                wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op, nullptr, nullptr, nullptr, 0, 0, 0, 0);
        } else if (q4k_fence()) {
            mul_mat_vec_q4k_repacked_glu<false, 2, 1, true><<<grid, 256, 0, stream>>>(
                wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op, nullptr, nullptr, nullptr, 0, 0, 0, 0);
        } else {
            mul_mat_vec_q4k_repacked_glu<false><<<grid, 256, 0, stream>>>(
                wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op, nullptr, nullptr, nullptr, 0, 0, 0, 0);
        }
        return;
    }

    // MoE decode: same routing machinery as the unfused ID path
    const int64_t ne02 = up_w->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_assign = n_expert_used * n_tokens;
    const size_t expert_stride = repack_gcn_nbytes(up_w->type, ne00, ne01);
    GGML_ASSERT(dst->nb[1] == (size_t) dst->ne[0] * sizeof(float));
    GGML_ASSERT(dst->nb[2] == dst->nb[1] * dst->ne[1]);
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);

    GGML_ASSERT(src1->ne[2] == n_tokens && src1->ne[3] == 1);
    GGML_ASSERT(n_tokens == 1 || src1->ne[1] == 1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const block_q8_1 * xq_all = repack_quantize_x(ctx, src1, ne10_padded, src1_q8_1, stream);
    const block_q8_1 * xq = xq_all;
    uint32_t xs_eff = src1->ne[1] == 1 ? 0u : (uint32_t) x_stride;
    const int32_t * ids_d = (const int32_t *) ids->data;
    ggml_cuda_pool_alloc<int32_t>    ids_flat(ctx.pool());
    ggml_cuda_pool_alloc<block_q8_1> x_slots(ctx.pool());
    // Ported from furnace gfx906-perf 99e97eafc (sixvolts + Claude Opus 5.5):
    // a few tokens: each expert read once for all tokens routed to it, per-token activations.
    if (n_tokens > 1 && n_tokens <= 6 && n_assign <= 64 && up_w->type == GGML_TYPE_Q4_K && ne00 == 2560 && moe_dedup_enabled()) {
        if (ids->nb[1] != n_expert_used * sizeof(int32_t)) {
            ids_flat.alloc(n_assign);
            CUDA_CHECK(cudaMemcpy2DAsync(ids_flat.get(), n_expert_used * sizeof(int32_t), ids->data, ids->nb[1],
                n_expert_used * sizeof(int32_t), n_tokens, cudaMemcpyDeviceToDevice, stream));
            ids_d = ids_flat.get();
        }
        const dim3 grid16((ne01 + 15) / 16, n_assign, 1);
        if (n_tokens <= 4) {
            mul_mat_vec_q4k_repacked_glu16_dedup<5, 4><<<grid16, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne01, glu_op,
                ids_d, expert_stride, (uint32_t) x_stride, dst_s1, (int) n_expert_used, (int) n_tokens);
        } else {
            mul_mat_vec_q4k_repacked_glu16_dedup<5, 6><<<grid16, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne01, glu_op,
                ids_d, expert_stride, (uint32_t) x_stride, dst_s1, (int) n_expert_used, (int) n_tokens);
        }
        return;
    }
    if (n_tokens > 1) {
        // a few tokens: flat ids, one activation column per (token, expert) slot
        if (ids->nb[1] != n_expert_used * sizeof(int32_t)) {
            ids_flat.alloc(n_assign);
            CUDA_CHECK(cudaMemcpy2DAsync(ids_flat.get(), n_expert_used * sizeof(int32_t), ids->data, ids->nb[1],
                n_expert_used * sizeof(int32_t), n_tokens, cudaMemcpyDeviceToDevice, stream));
            ids_d = ids_flat.get();
        }
        x_slots.alloc(n_assign * x_stride);
        repack_gcn_expand_x_slots(xq, x_slots.get(), (int) x_stride, (int) n_expert_used, (int) n_assign, stream);
        xq = x_slots.get();
        xs_eff = (uint32_t) x_stride;
    }
    static const bool glu16 = getenv("GGML_CUDA_NO_Q4K_GLU16") == nullptr;
    if (glu16 && ne00 == 2560) {
        // the down projection reads this output: emit its q8_1 blocks here, no quantize launch
        // (ported from furnace gfx906-perf 69db7bf5d, sixvolts + Claude Fable 5.1)
        static const bool no_glu16_q8 = getenv("GGML_CUDA_NO_GLU16_Q8") != nullptr;
        if (!no_glu16_q8 && n_tokens == 1 && ne01 % QK8_1 == 0) {
            int64_t yq_stride = 0;
            block_q8_1 * yq = (block_q8_1 *) ggml_cuda_repack_xq_emit_target(ctx, ctx.cur_cgraph, dst, &yq_stride);
            if (yq != nullptr && yq_stride >= ne01 / QK8_1) {
                const dim3 grid32(ne01 / QK8_1, n_assign, 1);
                mul_mat_vec_q4k_repacked_glu16_q8<5><<<grid32, 512, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne01, glu_op,
                    ids_d, expert_stride, xs_eff, dst_s1, yq, (uint32_t) yq_stride);
                return;
            }
        }
        const dim3 grid16((ne01 + 15) / 16, n_assign, 1);
        mul_mat_vec_q4k_repacked_glu16<5><<<grid16, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne01, glu_op,
            ids_d, expert_stride, xs_eff, dst_s1);
        return;
    }
    // one row per wave: the 2-row kernel needs 51 VGPRs (4 waves/SIMD) and is latency-bound
    const dim3 grid((ne01 + 3) / 4, n_assign, 1);
    mul_mat_vec_q4k_repacked_glu<true, 1><<<grid, 256, 0, stream>>>(
        wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op,
        ids_d, nullptr, nullptr, (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
}
