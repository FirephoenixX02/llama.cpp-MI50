#include "repack-gcn-common.cuh"

template <bool HAS_IDS, bool FENCE = false, bool HOIST = true>
static __global__ void __launch_bounds__(256) mul_mat_vec_q4k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t n_expert,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        // decode (one token): slot a maps directly — expert ids_raw[a],
        // activation column a, dst column a. No compaction kernel needed
        // (ids_src1 carries the RAW ids tensor here).
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
        GGML_UNUSED_VARS(ids_dst, expert_bounds, n_expert);
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;

    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16);
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);
    const uint32_t n_super = n_sub >> 3;

    float acc[ROWS] = {0.0f, 0.0f};

    // ID path (experts) uses 16-weight half-sub-block units: expert
    // tensors are small-K (down-proj K=768 -> 24 sub-blocks for 64
    // lanes) and full units leave most of the wave idle. The -deff*sx
    // min term is applied by the even half only.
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
            acc[r] += dsc * dx * (float) idot - (half == 0 ? deff * sx : 0.0f);
        }
        } else {
        // rows clamped (not branched) so both rows' planes are in flight before the first dot;
        // the store below is masked (crossport R10, ported from furnace b8eb8050f)
        uint4    q[ROWS];
        uint16_t sm[ROWS];
        uint32_t dd[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = (uint32_t) min(row0 + r, (int) ne1 - 1);
            q[r]  = nib[(size_t) row * nsp + sb];
            sm[r] = smp[(size_t) row * nsp + sb];
            dd[r] = ddp[(size_t) row * n_super + (sb >> 3)];
        }
        if constexpr (FENCE) {
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint16_t d_bits    = (uint16_t)(dd[r] & 0xFFFF);
            const uint16_t dmin_bits = (uint16_t)(dd[r] >> 16);
            const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits))    * (float)(sm[r] & 0xFFu);
            const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm[r] >> 8);
            const uint32_t qa[4] = { q[r].x, q[r].y, q[r].z, q[r].w };
            const int j0 = HAS_IDS ? (int)(half * 2) : 0;
            const int j1 = HAS_IDS ? j0 + 2          : 4;
            int idot = 0;
#pragma unroll
            for (int j = j0; j < j1; j++) {
                idot = ggml_cuda_dp4a((int)( qa[j]       & 0x0F0F0F0Fu), xq32[j],     idot);
                idot = ggml_cuda_dp4a((int)((qa[j] >> 4) & 0x0F0F0F0Fu), xq32[j + 4], idot);
            }
            acc[r] += dsc * dx * (float) idot - (half == 0 ? deff * sx : 0.0f);
        }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}
// Q5_K repacked matvec — Q4_K's shape plus the qh plane OR-ed onto the
// nibbles before each dp4a.
template <bool HAS_IDS, bool HOIST = true>
static __global__ void __launch_bounds__(256) mul_mat_vec_q5k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t n_expert,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        // decode (one token): slot a maps directly — expert ids_raw[a],
        // activation column a, dst column a. No compaction kernel needed
        // (ids_src1 carries the RAW ids tensor here).
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
        GGML_UNUSED_VARS(ids_dst, expert_bounds, n_expert);
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;

    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * qhp = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 4);
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 4 + (size_t) ne1 * nsp * 2);

    float acc[ROWS] = {0.0f, 0.0f};

    const uint32_t n_unit = HAS_IDS ? n_sub * 2 : n_sub; // see Q4_K note
    for (uint32_t u = lane; u < n_unit; u += 64) {
        const uint32_t sb   = HAS_IDS ? (u >> 1) : u;
        const uint32_t half = HAS_IDS ? (u & 1)  : 0;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const float sx = __high2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);

        if constexpr (HAS_IDS || !HOIST) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const int row = row0 + r;
            if (row >= (int) ne1) {
                continue;
            }
            const size_t   idx = (size_t) row * nsp + sb;
            const uint4    q   = nib[idx];
            const uint32_t qh  = qhp[idx];
            const uint16_t sm  = smp[idx];
            const uint32_t dd  = ddp[(size_t) row * n_super + (sb >> 3)];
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
                const uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j))     & 0xFu);
                const uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j + 4)) & 0xFu);
                idot = ggml_cuda_dp4a((int) lo, xq32[j],     idot);
                idot = ggml_cuda_dp4a((int) hi, xq32[j + 4], idot);
            }
            acc[r] += dsc * dx * (float) idot - (half == 0 ? deff * sx : 0.0f);
        }
        } else {
        // rows clamped, store masked (crossport R10, ported from furnace b8eb8050f)
        uint4    q[ROWS];
        uint32_t qh[ROWS];
        uint16_t sm[ROWS];
        uint32_t dd[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = (uint32_t) min(row0 + r, (int) ne1 - 1);
            const size_t   idx = (size_t) row * nsp + sb;
            q[r]  = nib[idx];
            qh[r] = qhp[idx];
            sm[r] = smp[idx];
            dd[r] = ddp[(size_t) row * n_super + (sb >> 3)];
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint16_t d_bits    = (uint16_t)(dd[r] & 0xFFFF);
            const uint16_t dmin_bits = (uint16_t)(dd[r] >> 16);
            const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits))    * (float)(sm[r] & 0xFFu);
            const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm[r] >> 8);
            const uint32_t qa[4] = { q[r].x, q[r].y, q[r].z, q[r].w };
            const int j0 = HAS_IDS ? (int)(half * 2) : 0;
            const int j1 = HAS_IDS ? j0 + 2          : 4;
            int idot = 0;
#pragma unroll
            for (int j = j0; j < j1; j++) {
                const uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh[r] >> (8 * j))     & 0xFu);
                const uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh[r] >> (8 * j + 4)) & 0xFu);
                idot = ggml_cuda_dp4a((int) lo, xq32[j],     idot);
                idot = ggml_cuda_dp4a((int) hi, xq32[j + 4], idot);
            }
            acc[r] += dsc * dx * (float) idot - (half == 0 ? deff * sx : 0.0f);
        }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template <int MODE>
static __global__ void __launch_bounds__(256) mul_mat_vec_nib_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 16);

    float acc[ROWS] = {0.0f, 0.0f};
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
        for (int r = 0; r < ROWS; r++) {
            const int row = row0 + r;
            if (row >= (int) ne1) {
                continue;
            }
            const size_t   idx = (size_t) row * nsp + sb;
            const uint4    q   = nib[idx];
            const uint16_t db  = dp[idx];
            const float    dw  = __half2float(*reinterpret_cast<const __half *>(&db));
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            int idot = 0;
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
            acc[r] += dw * dx * (float) (idot - 8 * xqsum);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// R4 IQ decode matvec (ported from ruby-gfx906 kq_r4): 4-bit codes decoded through the
// 3-perm LUT, d and integer scales read from the per-256-weight header plane. HAS_IDS uses
// 16-weight half-sub-block units so small-K expert tensors fill the wave.
template <int MODE, bool HAS_IDS>
static __global__ void __launch_bounds__(256) mul_mat_vec_r4_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const size_t expert_stride,
        const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
    } else {
        GGML_UNUSED_VARS(ids_src1, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint4   * codes = reinterpret_cast<const uint4 *>(wbase);
    const uint8_t * hdr   = wbase + (size_t) ne1 * nsp * 16;

    float acc[ROWS] = {0.0f, 0.0f};
    const uint32_t n_unit = HAS_IDS ? n_sub * 2 : n_sub;
    for (uint32_t u = lane; u < n_unit; u += 64) {
        const uint32_t sb   = HAS_IDS ? (u >> 1) : u;
        const uint32_t half = HAS_IDS ? (u & 1)  : 0;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const int row = row0 + r;
            if (row >= (int) ne1) {
                continue;
            }
            const uint4 q = codes[(size_t) row * nsp + sb];
            float s_lo, s_hi;
            repack_r4_scale<MODE>(hdr, row, ne0, sb, s_lo, s_hi);
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            if constexpr (HAS_IDS) {
                int idot = 0;
                if (half == 0) {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot = ggml_cuda_dp4a(repack_r4_lut<MODE>(qa[j]), xq32[j], idot);
                    }
                    acc[r] += s_lo * dx * (float) idot;
                } else {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot = ggml_cuda_dp4a(repack_r4_lut<MODE>(qa[j] >> 4), xq32[j + 4], idot);
                    }
                    acc[r] += s_hi * dx * (float) idot;
                }
            } else {
                int idot0 = 0, idot1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    idot0 = ggml_cuda_dp4a(repack_r4_lut<MODE>(qa[j]),      xq32[j],     idot0);
                    idot1 = ggml_cuda_dp4a(repack_r4_lut<MODE>(qa[j] >> 4), xq32[j + 4], idot1);
                }
                if constexpr (MODE == REPACK_NIB_R42H) {
                    acc[r] += dx * (s_lo * (float) idot0 + s_hi * (float) idot1);
                } else {
                    acc[r] += dx * s_lo * (float) (idot0 + idot1);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// MXFP4 decode matvec: nibble plane decoded through kvalues_mxfp4, 1-byte e8m0 scale plane.
// Same ROWS=2 per wave, 64 lanes per row as the other nibble matvecs.
template <bool HAS_IDS>
static __global__ void __launch_bounds__(256) mul_mat_vec_mxfp4_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const size_t expert_stride,
        const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
    } else {
        GGML_UNUSED_VARS(ids_src1, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint2   * nib2 = reinterpret_cast<const uint2 *>(wbase);
    const uint8_t * dp   = wbase + (size_t) ne1 * nsp * 16;

    float acc[ROWS] = {};
    // 16-weight half-sub-block units: fills the wave on K < 2048 instead of leaving lanes idle
    for (uint32_t u = lane; u < n_sub * 2; u += 64) {
        const uint32_t sb   = u >> 1;
        const uint32_t half = u & 1;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs) + half * 4;
        // rows clamped so both loads are in flight before the first LUT decode
        uint2 q[ROWS];
        float dw[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = (uint32_t) min(row0 + r, (int) ne1 - 1);
            const size_t   idx = (size_t) row * nsp + sb;
            q[r]  = nib2[idx * 2 + half];
            dw[r] = ggml_cuda_e8m0_to_fp32(dp[idx]) * 0.5f;
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const int2 a = repack_mxfp4_lut(q[r].x);
            const int2 b = repack_mxfp4_lut(q[r].y);
            int idot = 0;
            idot = ggml_cuda_dp4a(a.x, xq32[0], idot);
            idot = ggml_cuda_dp4a(a.y, xq32[1], idot);
            idot = ggml_cuda_dp4a(b.x, xq32[2], idot);
            idot = ggml_cuda_dp4a(b.y, xq32[3], idot);
            acc[r] += dw[r] * dx * (float) idot;
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Dense gate+up GLU on the nibble planes (both slabs per sub-block, one xqsum), ROWS=2 per wave.
// Q5_1 repacked matvec: Q5_K's shape with a per-sub-block (d, m); the min term adds (x = d*q + m).
template <bool HAS_IDS>
static __global__ void mul_mat_vec_q5_1_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t n_expert,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
        GGML_UNUSED_VARS(ids_dst, expert_bounds, n_expert);
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;

    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * qhp = reinterpret_cast<const uint32_t *>(wbase + (size_t) ne1 * nsp * 16);
    const half2    * dmp = reinterpret_cast<const half2 *>(wbase + (size_t) ne1 * nsp * 20);

    float acc[ROWS] = {0.0f, 0.0f};

    const uint32_t n_unit = HAS_IDS ? n_sub * 2 : n_sub; // half-sub-block units for the per-slot case, see Q4_K
    for (uint32_t u = lane; u < n_unit; u += 64) {
        const uint32_t sb   = HAS_IDS ? (u >> 1) : u;
        const uint32_t half = HAS_IDS ? (u & 1)  : 0;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const float sx = __high2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);

#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const int row = row0 + r;
            if (row >= (int) ne1) {
                continue;
            }
            const size_t   idx = (size_t) row * nsp + sb;
            const uint4    q   = nib[idx];
            const uint32_t qh  = qhp[idx];
            const float2   dm  = __half22float2(dmp[idx]);

            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            const int j0 = HAS_IDS ? (int)(half * 2) : 0;
            const int j1 = HAS_IDS ? j0 + 2          : 4;
            int idot = 0;
#pragma unroll
            for (int j = j0; j < j1; j++) {
                const uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j))     & 0xFu);
                const uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j + 4)) & 0xFu);
                idot = ggml_cuda_dp4a((int) lo, xq32[j],     idot);
                idot = ggml_cuda_dp4a((int) hi, xq32[j + 4], idot);
            }
            acc[r] += dm.x * dx * (float) idot + (half == 0 ? dm.y * sx : 0.0f);
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Few-token MoE (speculative verify, a few decoding sequences): the per-slot kernels run one block row
// per (token, slot) pair, so an expert that several tokens picked is read once per token. Every such
// block reads the whole routing (one wave-wide load and a ballot); the first pair that picks an expert
// owns it and applies each weight unit to every later token routed there, the others exit. No sort,
// scratch memory or extra kernel, and each token's arithmetic is the per-slot kernel's in the same order.
// (Scheme from the GLM build on rune.) Needs n_used*n_tok <= 64. GGML_CUDA_NO_MOE_DEDUP=1 disables it.
// Used for the Q4_K gate/up GLU only: the K = 640 Q5_1 down projection measured slower deduplicated
// (96 vs 71 us per call at 3 tokens), its per-slot blocks are short and parallel enough already.
// Ported from furnace gfx906-perf 99e97eafc (sixvolts + Claude Opus 5.5).
// Q5_1 repacked matvec for short rows (ne0 <= 1024): one lane per sub-block, SEG lanes per row.
template <int SEG, bool HAS_IDS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q5_1_repacked_seg(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const size_t expert_stride,
        const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
    } else {
        GGML_UNUSED_VARS(ids_src1, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS_PER_BLOCK = 256 / SEG;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;

    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * qhp = reinterpret_cast<const uint32_t *>(wbase + (size_t) ne1 * nsp * 16);
    const half2    * dmp = reinterpret_cast<const half2 *>(wbase + (size_t) ne1 * nsp * 20);

    const uint32_t row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / SEG;
    const uint32_t sb  = threadIdx.x % SEG;

    float acc = 0.0f;
    if (row < ne1 && sb < n_sub) {
        const size_t   idx = (size_t) row * nsp + sb;
        const uint4    q   = nib[idx];
        const uint32_t qh  = qhp[idx];
        const float2   dm  = __half22float2(dmp[idx]);
        const block_q8_1 * xb = xq + sb;
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);
        const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
        int idot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j))     & 0xFu);
            const uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j + 4)) & 0xFu);
            idot = ggml_cuda_dp4a((int) lo, xq32[j],     idot);
            idot = ggml_cuda_dp4a((int) hi, xq32[j + 4], idot);
        }
        acc = dm.x * __low2float(xb->ds) * (float) idot + dm.y * __high2float(xb->ds);
    }
    acc = warp_reduce_sum<SEG>(acc);
    if (sb == 0 && row < ne1) {
        y[row] = acc;
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q5_1 short rows, thread-packed (from reinstinct's MoE down kernel, crossport R4): thread -> (row,
// sub-block) with 256 / n_sub rows per group so no lane idles at K = 640 (the SEG kernel above keeps
// 12 of 32 lanes idle there), DOWN_R row groups per block with every load issued before the first
// dot, and the per-row partials summed through LDS. One activation load serves DOWN_R rows.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
template <int DOWN_R, bool HAS_IDS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q5_1_repacked_pack(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const size_t expert_stride,
        const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ float red[DOWN_R][256];
    if constexpr (HAS_IDS) {
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
    } else {
        GGML_UNUSED_VARS(ids_src1, expert_stride, xs_id, dst_s1);
    }
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t rpb   = 256u / n_sub; // rows per group
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * qhp = reinterpret_cast<const uint32_t *>(wbase + (size_t) ne1 * nsp * 16);
    const half2    * dmp = reinterpret_cast<const half2 *>(wbase + (size_t) ne1 * nsp * 20);

    const uint32_t tid = threadIdx.x;
    const uint32_t r   = tid / n_sub;
    const uint32_t sb  = tid - r * n_sub;
    const bool active  = r < rpb;
    const uint32_t row_base = blockIdx.x * rpb * DOWN_R + r;

    // all loads first (rows clamped, not branched)
    uint4    q[DOWN_R];
    uint32_t qh[DOWN_R];
    half2    dm[DOWN_R];
#pragma unroll
    for (int g = 0; g < DOWN_R; ++g) {
        const uint32_t row = min(row_base + g * rpb, ne1 - 1);
        const size_t   idx = (size_t) row * nsp + (active ? sb : 0);
        q[g]  = nib[idx];
        qh[g] = qhp[idx];
        dm[g] = dmp[idx];
    }
    const block_q8_1 * xb = xq + (active ? sb : 0);
    const int * xq32 = reinterpret_cast<const int *>(xb->qs);
    int x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = xq32[j];
    }
    const float dx = __low2float(xb->ds);
    const float sx = __high2float(xb->ds);

#pragma unroll
    for (int g = 0; g < DOWN_R; ++g) {
        const uint32_t qa[4] = { q[g].x, q[g].y, q[g].z, q[g].w };
        int idot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh[g] >> (8 * j))     & 0xFu);
            const uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh[g] >> (8 * j + 4)) & 0xFu);
            idot = ggml_cuda_dp4a((int) lo, x[j],     idot);
            idot = ggml_cuda_dp4a((int) hi, x[j + 4], idot);
        }
        const float2 d = __half22float2(dm[g]);
        red[g][tid] = active ? d.x * dx * (float) idot + d.y * sx : 0.0f;
    }
    __syncthreads();
    // one thread per (group, row): sum its n_sub partials
    const uint32_t n_rows_blk = rpb * DOWN_R;
    if (tid < n_rows_blk) {
        const uint32_t g  = tid / rpb;
        const uint32_t rr = tid - g * rpb;
        const uint32_t row = blockIdx.x * rpb * DOWN_R + g * rpb + rr;
        if (row < ne1) {
            float acc = 0.0f;
            const float * src = &red[g][rr * n_sub];
            for (uint32_t s = 0; s < n_sub; ++s) {
                acc += src[s];
            }
            y[row] = acc;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// MoE down projection with the router-weighted expert sum folded in (one token): a block owns R
// output rows; thread -> (expert slot, sub-block) so the n_used*n_sub dot pieces of a row run in one
// pass, each scaled by its slot's weight, and the LDS reduction produces the final mixed row. No
// [ne1][n_used] intermediate and no moe_weighted_reduction launch. Summation order differs from the
// two-kernel path (weights applied per piece), so results are reorder-close, not bit-identical.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
template <int R>
static __global__ void __launch_bounds__(256) mul_mat_vec_q5_1_repacked_down_reduce(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        const int32_t * __restrict__ ids, const float * __restrict__ weights,
        const float * __restrict__ scale, float * __restrict__ dst,
        const uint32_t ne0, const uint32_t ne1, const size_t expert_stride,
        const uint32_t x_stride, const int n_used) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ float red[R][256];
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t tid = threadIdx.x;
    const uint32_t e   = tid / n_sub;
    const uint32_t sb  = tid - e * n_sub;
    const bool active  = e < (uint32_t) n_used;
    const uint32_t ea  = active ? e : 0u;
    const uint32_t sba = active ? sb : 0u;
    const uint8_t * wb = wbase + (size_t) ids[ea] * expert_stride;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wb);
    const uint32_t * qhp = reinterpret_cast<const uint32_t *>(wb + (size_t) ne1 * nsp * 16);
    const half2    * dmp = reinterpret_cast<const half2 *>(wb + (size_t) ne1 * nsp * 20);
    const float w_e = active ? weights[ea] * (scale != nullptr ? scale[ea] : 1.0f) : 0.0f;

    const uint32_t row0 = blockIdx.x * R;
    uint4    q[R];
    uint32_t qh[R];
    half2    dm[R];
#pragma unroll
    for (int g = 0; g < R; ++g) {
        const uint32_t row = min(row0 + g, ne1 - 1);
        const size_t   idx = (size_t) row * nsp + sba;
        q[g]  = nib[idx];
        qh[g] = qhp[idx];
        dm[g] = dmp[idx];
    }
    const block_q8_1 * xb = xq + (size_t) ea * x_stride + sba;
    const int * xq32 = reinterpret_cast<const int *>(xb->qs);
    int x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = xq32[j];
    }
    const float dx = __low2float(xb->ds);
    const float sx = __high2float(xb->ds);

#pragma unroll
    for (int g = 0; g < R; ++g) {
        const uint32_t qa[4] = { q[g].x, q[g].y, q[g].z, q[g].w };
        int idot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh[g] >> (8 * j))     & 0xFu);
            const uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh[g] >> (8 * j + 4)) & 0xFu);
            idot = ggml_cuda_dp4a((int) lo, x[j],     idot);
            idot = ggml_cuda_dp4a((int) hi, x[j + 4], idot);
        }
        const float2 d = __half22float2(dm[g]);
        red[g][tid] = w_e * (d.x * dx * (float) idot + d.y * sx);
    }
    __syncthreads();
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    for (uint32_t g = wave; g < (uint32_t) R; g += 4) {
        float acc = red[g][lane] + red[g][lane + 64] + red[g][lane + 128] + red[g][lane + 192];
        acc = warp_reduce_sum<64>(acc);
        if (lane == 0 && row0 + g < ne1) {
            dst[row0 + g] = acc;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, ids, weights, scale, dst, ne0, ne1, expert_stride, x_stride, n_used);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// K-quant short rows, thread-packed, per expert slot (crossport P3/R4, the Q5_1 pack kernel's mapping
// for the 35B-A3B class Q5_K/Q6_K down projections, K = 768 -> 24 sub-blocks): thread -> (row,
// sub-block), 256 / n_sub rows per group, DOWN_R groups per block with every plane loaded before the
// first dot, per-row partials summed through LDS. One activation load serves DOWN_R rows.
// Ported from furnace gfx906-perf 7bac8169e (sixvolts + Claude Fable 5.1).
template <ggml_type type, int DOWN_R>
static __global__ void __launch_bounds__(256) mul_mat_vec_kq_repacked_pack(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const size_t expert_stride,
        const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K, "unsupported type");
    __shared__ float red[DOWN_R][256];
    const uint32_t a = blockIdx.y;
    const uint32_t e = (uint32_t) ids_src1[a];
    wbase += e * expert_stride;
    xq    += (size_t) a * xs_id;
    y     += (size_t) a * dst_s1;

    const uint32_t n_sub   = ne0 >> 5;
    const uint32_t nsp     = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;
    const uint32_t rpb     = 256u / n_sub;
    const size_t   plane   = (size_t) ne1 * nsp;
    const uint4   * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint8_t * p1  = wbase + plane * 16;
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        type == GGML_TYPE_Q4_K ? p1 : type == GGML_TYPE_Q5_K ? p1 + plane * 4 : p1 + plane * 8);
    const uint8_t * pdd = reinterpret_cast<const uint8_t *>(smp) + plane * 2;

    const uint32_t tid = threadIdx.x;
    const uint32_t r   = tid / n_sub;
    const uint32_t sb  = tid - r * n_sub;
    const bool active  = r < rpb;
    const uint32_t sba = active ? sb : 0u;
    const uint32_t row_base = blockIdx.x * rpb * DOWN_R + r;

    // all plane loads first (rows clamped, not branched)
    uint4    q[DOWN_R];
    uint16_t sm[DOWN_R];
    uint32_t qh[DOWN_R];
    uint2    h2[DOWN_R];
    uint32_t dd[DOWN_R];
#pragma unroll
    for (int g = 0; g < DOWN_R; ++g) {
        const uint32_t row = min(row_base + g * rpb, ne1 - 1);
        const size_t   idx = (size_t) row * nsp + sba;
        q[g]  = nib[idx];
        sm[g] = smp[idx];
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh[g] = reinterpret_cast<const uint32_t *>(p1)[idx];
        } else if constexpr (type == GGML_TYPE_Q6_K) {
            h2[g] = reinterpret_cast<const uint2 *>(p1)[idx];
        }
        if constexpr (type == GGML_TYPE_Q6_K) {
            dd[g] = reinterpret_cast<const uint16_t *>(pdd)[(size_t) row * n_super + (sba >> 3)];
        } else {
            dd[g] = reinterpret_cast<const uint32_t *>(pdd)[(size_t) row * n_super + (sba >> 3)];
        }
    }
    const block_q8_1 * xb = xq + sba;
    const int * xq32 = reinterpret_cast<const int *>(xb->qs);
    int x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = xq32[j];
    }
    const float dx = __low2float(xb->ds);
    const float sx = __high2float(xb->ds);
    int xis0 = 0, xis1 = 0;
    if constexpr (type == GGML_TYPE_Q6_K) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            xis0 = ggml_cuda_dp4a(x[j],     0x01010101, xis0);
            xis1 = ggml_cuda_dp4a(x[j + 4], 0x01010101, xis1);
        }
    }

#pragma unroll
    for (int g = 0; g < DOWN_R; ++g) {
        const uint32_t qa[4] = { q[g].x, q[g].y, q[g].z, q[g].w };
        float part;
        if constexpr (type == GGML_TYPE_Q6_K) {
            const uint16_t d_bits = (uint16_t) dd[g];
            const float d  = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            const float s0 = d * (float)(int)(int8_t)(sm[g] & 0xFFu);
            const float s1 = d * (float)(int)(int8_t)(sm[g] >> 8);
            int idot0 = 0, idot1 = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t ge = 2 * j, go = 2 * j + 1;
                const uint32_t he = ((ge < 4 ? h2[g].x : h2[g].y) >> (8 * (ge & 3))) & 0xFFu;
                const uint32_t ho = ((go < 4 ? h2[g].x : h2[g].y) >> (8 * (go & 3))) & 0xFFu;
                idot0 = ggml_cuda_dp4a((int)(( qa[j]       & 0x0F0F0F0Fu) | repack_spread2(he)), x[j],     idot0);
                idot1 = ggml_cuda_dp4a((int)(((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread2(ho)), x[j + 4], idot1);
            }
            part = s0 * dx * (float)(idot0 - 32 * xis0) + s1 * dx * (float)(idot1 - 32 * xis1);
        } else {
            const uint16_t d_bits    = (uint16_t)(dd[g] & 0xFFFF);
            const uint16_t dmin_bits = (uint16_t)(dd[g] >> 16);
            const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits))    * (float)(sm[g] & 0xFFu);
            const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm[g] >> 8);
            int idot = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu);
                uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu);
                if constexpr (type == GGML_TYPE_Q5_K) {
                    lo |= repack_spread4((qh[g] >> (8 * j))     & 0xFu);
                    hi |= repack_spread4((qh[g] >> (8 * j + 4)) & 0xFu);
                }
                idot = ggml_cuda_dp4a((int) lo, x[j],     idot);
                idot = ggml_cuda_dp4a((int) hi, x[j + 4], idot);
            }
            part = dsc * dx * (float) idot - deff * sx;
        }
        red[g][tid] = active ? part : 0.0f;
    }
    __syncthreads();
    const uint32_t n_rows_blk = rpb * DOWN_R;
    if (tid < n_rows_blk) {
        const uint32_t g   = tid / rpb;
        const uint32_t rr  = tid - g * rpb;
        const uint32_t row = blockIdx.x * rpb * DOWN_R + g * rpb + rr;
        if (row < ne1) {
            float acc = 0.0f;
            const float * src = &red[g][rr * n_sub];
            for (uint32_t k = 0; k < n_sub; ++k) {
                acc += src[k];
            }
            y[row] = acc;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// per-slot K-quant expert matvec with short rows: the thread-packed kernel (GGML_CUDA_KQ_DOWN_R rows
// groups per block, default 4; 0 = the per-slot 2-row kernels). false: not applicable.
template <ggml_type type>
static bool launch_mul_mat_vec_kq_repacked_pack(const uint8_t * w, const block_q8_1 * xq, float * y,
        const int64_t ne00, const int64_t ne01, const int64_t n_slots, const int32_t * ids,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1, cudaStream_t stream) {
    static const int down_r = getenv("GGML_CUDA_KQ_DOWN_R") ? atoi(getenv("GGML_CUDA_KQ_DOWN_R")) : 4;
    const int64_t n_sub = ne00 / 32;
    if (down_r <= 0 || n_sub < 4 || n_sub > 64) {
        return false;
    }
    const int64_t rpb = 256 / n_sub;
    auto launch = [&](auto r_c) {
        constexpr int R = decltype(r_c)::value;
        const dim3 grid((ne01 + rpb * R - 1) / (rpb * R), n_slots, 1);
        mul_mat_vec_kq_repacked_pack<type, R><<<grid, 256, 0, stream>>>(
            w, xq, y, (uint32_t) ne00, (uint32_t) ne01, ids, expert_stride, xs_id, dst_s1);
    };
    switch (down_r) {
        case 1:  launch(std::integral_constant<int, 1>{}); break;
        case 2:  launch(std::integral_constant<int, 2>{}); break;
        case 8:  launch(std::integral_constant<int, 8>{}); break;
        default: launch(std::integral_constant<int, 4>{}); break;
    }
    return true;
}

template <bool HAS_IDS>
static void launch_mul_mat_vec_q5_1_repacked_seg(
        const uint8_t * w, const block_q8_1 * xq, float * y, const int64_t ne00, const int64_t ne01,
        const int64_t n_slots, const int32_t * ids, const size_t expert_stride, const uint32_t xs_id,
        const uint32_t dst_s1, cudaStream_t stream) {
    const int64_t n_sub = ne00 / 32;
    // GGML_CUDA_Q5_1_DOWN_R: row groups per block for the thread-packed kernel (default 4; 0 = SEG kernel)
    // (ported from furnace gfx906-perf 69db7bf5d, sixvolts + Claude Fable 5.1)
    static const int down_r = getenv("GGML_CUDA_Q5_1_DOWN_R") ? atoi(getenv("GGML_CUDA_Q5_1_DOWN_R")) : 4;
    if (down_r > 0 && n_sub >= 4 && n_sub <= 64) {
        const int64_t rpb = 256 / n_sub;
        auto launchp = [&](auto r_c) {
            constexpr int R = decltype(r_c)::value;
            const dim3 grid((ne01 + rpb * R - 1) / (rpb * R), n_slots, 1);
            mul_mat_vec_q5_1_repacked_pack<R, HAS_IDS><<<grid, 256, 0, stream>>>(
                w, xq, y, (uint32_t) ne00, (uint32_t) ne01, ids, expert_stride, xs_id, dst_s1);
        };
        switch (down_r) {
            case 1:  launchp(std::integral_constant<int, 1>{}); break;
            case 2:  launchp(std::integral_constant<int, 2>{}); break;
            case 8:  launchp(std::integral_constant<int, 8>{}); break;
            default: launchp(std::integral_constant<int, 4>{}); break;
        }
        return;
    }
    auto launch = [&](auto seg_c) {
        constexpr int SEG = decltype(seg_c)::value;
        const dim3 grid((ne01 + 256 / SEG - 1) / (256 / SEG), n_slots, 1);
        mul_mat_vec_q5_1_repacked_seg<SEG, HAS_IDS><<<grid, 256, 0, stream>>>(
            w, xq, y, (uint32_t) ne00, (uint32_t) ne01, ids, expert_stride, xs_id, dst_s1);
    };
    if (n_sub <= 8) {
        launch(std::integral_constant<int, 8>{});
    } else if (n_sub <= 16) {
        launch(std::integral_constant<int, 16>{});
    } else {
        launch(std::integral_constant<int, 32>{});
    }
}

// Q6_K repacked matvec. Symmetric quant (value = q-32); the offset is
// folded out via activation half-sums: sum (q-32)x = sum qx - 32 sum x.
// Two signed scales per sub-block, one per 16 weights.
template <bool HAS_IDS, bool HOIST = true>
static __global__ void __launch_bounds__(256) mul_mat_vec_q6k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t n_expert,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        // decode (one token): slot a maps directly — expert ids_raw[a],
        // activation column a, dst column a. No compaction kernel needed
        // (ids_src1 carries the RAW ids tensor here).
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
        GGML_UNUSED_VARS(ids_dst, expert_bounds, n_expert);
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;

    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * h2p = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 8);
    const uint16_t * ddp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 8 + (size_t) ne1 * nsp * 2);

    float acc[ROWS] = {0.0f, 0.0f};

    const uint32_t n_unit = HAS_IDS ? n_sub * 2 : n_sub; // see Q4_K note
    for (uint32_t u = lane; u < n_unit; u += 64) {
        const uint32_t sb   = HAS_IDS ? (u >> 1) : u;
        const uint32_t half = HAS_IDS ? (u & 1)  : 0;
        const int hj0 = HAS_IDS ? (int)(half * 2) : 0;
        const int hj1 = HAS_IDS ? hj0 + 2         : 4;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);

        // per-half activation sums: the -32 fold splits with them
        int xis0 = 0, xis1 = 0;
#pragma unroll
        for (int j = hj0; j < hj1; j++) {
            xis0 = ggml_cuda_dp4a(xq32[j],     0x01010101, xis0);
            xis1 = ggml_cuda_dp4a(xq32[j + 4], 0x01010101, xis1);
        }

        if constexpr (HAS_IDS || !HOIST) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const int row = row0 + r;
            if (row >= (int) ne1) {
                continue;
            }
            const size_t   idx  = (size_t) row * nsp + sb;
            const uint4    q    = nib[idx];
            const uint32_t h2lo = h2p[idx * 2];
            const uint32_t h2hi = h2p[idx * 2 + 1];
            const uint16_t sm     = smp[idx];
            const uint16_t d_bits = ddp[(size_t) row * n_super + (sb >> 3)];
            const float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            const float dsc_lo = d * (float)(int)(int8_t)(sm & 0xFFu);
            const float dsc_hi = d * (float)(int)(int8_t)(sm >> 8);
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            int idot0 = 0, idot1 = 0;
#pragma unroll
            for (int j = hj0; j < hj1; j++) {
                const uint32_t ge = 2 * j;
                const uint32_t go = 2 * j + 1;
                const uint32_t he = ((ge < 4 ? h2lo : h2hi) >> (8 * (ge & 3))) & 0xFFu;
                const uint32_t ho = ((go < 4 ? h2lo : h2hi) >> (8 * (go & 3))) & 0xFFu;
                const uint32_t q6lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread2(he);
                const uint32_t q6hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread2(ho);
                idot0 = ggml_cuda_dp4a((int) q6lo, xq32[j],     idot0);
                idot1 = ggml_cuda_dp4a((int) q6hi, xq32[j + 4], idot1);
            }
            acc[r] += dsc_lo * dx * (float)(idot0 - 32 * xis0)
                    + dsc_hi * dx * (float)(idot1 - 32 * xis1);
        }
        } else {
        // rows clamped, store masked (crossport R10, ported from furnace b8eb8050f)
        uint4    q[ROWS];
        uint2    h2[ROWS];
        uint16_t sm[ROWS];
        uint16_t db[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = (uint32_t) min(row0 + r, (int) ne1 - 1);
            const size_t   idx = (size_t) row * nsp + sb;
            q[r]  = nib[idx];
            h2[r] = reinterpret_cast<const uint2 *>(h2p)[idx];
            sm[r] = smp[idx];
            db[r] = ddp[(size_t) row * n_super + (sb >> 3)];
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t h2lo = h2[r].x;
            const uint32_t h2hi = h2[r].y;
            const float d = __half2float(*reinterpret_cast<const __half *>(&db[r]));
            const float dsc_lo = d * (float)(int)(int8_t)(sm[r] & 0xFFu);
            const float dsc_hi = d * (float)(int)(int8_t)(sm[r] >> 8);

            const uint32_t qa[4] = { q[r].x, q[r].y, q[r].z, q[r].w };
            int idot0 = 0, idot1 = 0;
#pragma unroll
            for (int j = hj0; j < hj1; j++) {
                const uint32_t ge = 2 * j;
                const uint32_t go = 2 * j + 1;
                const uint32_t he = ((ge < 4 ? h2lo : h2hi) >> (8 * (ge & 3))) & 0xFFu;
                const uint32_t ho = ((go < 4 ? h2lo : h2hi) >> (8 * (go & 3))) & 0xFFu;
                const uint32_t q6lo = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread2(he);
                const uint32_t q6hi = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread2(ho);
                idot0 = ggml_cuda_dp4a((int) q6lo, xq32[j],     idot0);
                idot1 = ggml_cuda_dp4a((int) q6hi, xq32[j + 4], idot1);
            }
            acc[r] += dsc_lo * dx * (float)(idot0 - 32 * xis0)
                    + dsc_hi * dx * (float)(idot1 - 32 * xis1);
        }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q6_K repacked matvec, batched over NCOLS columns (dense, register-lean).
// ROWS=1 (one output row per wave) + no cached per-column arrays: unpack each
// weight tile once per sub-block and dot it against every column inline, so
// only acc[NCOLS] and the 8-reg weight unpack stay live. Low VGPR pressure
// keeps occupancy up on gfx906 while still amortizing the weight bandwidth.
template <int NCOLS>
static __global__ void mul_mat_vec_q6k_repacked_ncols(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t x_col_stride, const uint32_t y_col_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row  = blockIdx.x * 4 + wave;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;

    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * h2p = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 8);
    const uint16_t * ddp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 8 + (size_t) ne1 * nsp * 2);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    if (row < (int) ne1) {
        for (uint32_t sb = lane; sb < n_sub; sb += 64) {
            const size_t   idx  = (size_t) row * nsp + sb;
            const uint4    q    = nib[idx];
            const uint32_t h2lo = h2p[idx * 2];
            const uint32_t h2hi = h2p[idx * 2 + 1];
            const uint16_t sm     = smp[idx];
            const uint16_t d_bits = ddp[(size_t) row * n_super + (sb >> 3)];
            const float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            const float dsc_lo = d * (float)(int)(int8_t)(sm & 0xFFu);
            const float dsc_hi = d * (float)(int)(int8_t)(sm >> 8);
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            uint32_t q6lo[4], q6hi[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t ge = 2 * j;
                const uint32_t go = 2 * j + 1;
                const uint32_t he = ((ge < 4 ? h2lo : h2hi) >> (8 * (ge & 3))) & 0xFFu;
                const uint32_t ho = ((go < 4 ? h2lo : h2hi) >> (8 * (go & 3))) & 0xFFu;
                q6lo[j] = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread2(he);
                q6hi[j] = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread2(ho);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; c++) {
                const block_q8_1 * xb = xq + (size_t) c * x_col_stride + sb;
                const float dx = __low2float(xb->ds);
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                int xis0 = 0, xis1 = 0, idot0 = 0, idot1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    xis0  = ggml_cuda_dp4a(xq32[j],       0x01010101, xis0);
                    xis1  = ggml_cuda_dp4a(xq32[j + 4],   0x01010101, xis1);
                    idot0 = ggml_cuda_dp4a((int) q6lo[j], xq32[j],     idot0);
                    idot1 = ggml_cuda_dp4a((int) q6hi[j], xq32[j + 4], idot1);
                }
                acc[c] += dsc_lo * dx * (float)(idot0 - 32 * xis0)
                        + dsc_hi * dx * (float)(idot1 - 32 * xis1);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; c++) {
        const float a = warp_reduce_sum<64>(acc[c]);
        if (lane == 0 && row < (int) ne1) {
            y[(size_t) c * y_col_stride + row] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_col_stride, y_col_stride);
    NO_DEVICE_CODE;
#endif
}

// Q5_K repacked matvec, batched over NCOLS columns (dense, register-lean).
// Same structure as the Q6_K ncols kernel: ROWS=1, unpack each weight tile
// once per sub-block and dot it against every column inline (only acc[NCOLS]
// and the unpacked nibble/high-bit stay live). Q5_K is asymmetric — 4-bit
// nibble + 1 high bit (repack_spread4), scale dsc and min deff per sub-block,
// with the min folded via the activation sum sx: acc += dsc*dx*idot - deff*sx.
template <int NCOLS>
static __global__ void mul_mat_vec_q5k_repacked_ncols(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t x_col_stride, const uint32_t y_col_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row  = blockIdx.x * 4 + wave;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;

    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * qhp = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 4);
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 4 + (size_t) ne1 * nsp * 2);

    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    if (row < (int) ne1) {
        for (uint32_t sb = lane; sb < n_sub; sb += 64) {
            const size_t   idx = (size_t) row * nsp + sb;
            const uint4    q   = nib[idx];
            const uint32_t qh  = qhp[idx];
            const uint16_t sm  = smp[idx];
            const uint32_t dd  = ddp[(size_t) row * n_super + (sb >> 3)];
            const uint16_t d_bits    = (uint16_t)(dd & 0xFFFF);
            const uint16_t dmin_bits = (uint16_t)(dd >> 16);
            const float dsc  = __half2float(*reinterpret_cast<const __half *>(&d_bits))
                               * (float)(sm & 0xFFu);
            const float deff = __half2float(*reinterpret_cast<const __half *>(&dmin_bits))
                               * (float)(sm >> 8);
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                lo[j] = ( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j))     & 0xFu);
                hi[j] = ((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j + 4)) & 0xFu);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; c++) {
                const block_q8_1 * xb = xq + (size_t) c * x_col_stride + sb;
                const float dx = __low2float(xb->ds);
                const float sx = __high2float(xb->ds);
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                int idot = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    idot = ggml_cuda_dp4a((int) lo[j], xq32[j],     idot);
                    idot = ggml_cuda_dp4a((int) hi[j], xq32[j + 4], idot);
                }
                acc[c] += dsc * dx * (float) idot - deff * sx;
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; c++) {
        const float a = warp_reduce_sum<64>(acc[c]);
        if (lane == 0 && row < (int) ne1) {
            y[(size_t) c * y_col_stride + row] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_col_stride, y_col_stride);
    NO_DEVICE_CODE;
#endif
}

// Q3_K repacked matvec. Like Q6_K but the quant is 2-bit lo + 1-bit hi
// (no 4-bit nibble plane); reconstruct q3 = lo2 | (hbit << 2) per group.
// Symmetric with bias 4.
template <bool HAS_IDS>
static __global__ void mul_mat_vec_q3k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t n_expert,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    if constexpr (HAS_IDS) {
        const uint32_t a = blockIdx.y;
        const uint32_t e = (uint32_t) ids_src1[a];
        wbase += e * expert_stride;
        xq    += (size_t) a * xs_id;
        y     += (size_t) a * dst_s1;
        GGML_UNUSED_VARS(ids_dst, expert_bounds, n_expert);
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    }
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;

    const uint2    * lo2p = reinterpret_cast<const uint2 *>(wbase);
    const uint32_t * hi1p = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 8);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 8 + (size_t) ne1 * nsp * 4);
    const uint16_t * ddp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 8 + (size_t) ne1 * nsp * 4 + (size_t) ne1 * nsp * 2);

    float acc[ROWS] = {0.0f, 0.0f};

    const uint32_t n_unit = HAS_IDS ? n_sub * 2 : n_sub; // see Q4_K note
    for (uint32_t u = lane; u < n_unit; u += 64) {
        const uint32_t sb   = HAS_IDS ? (u >> 1) : u;
        const uint32_t half = HAS_IDS ? (u & 1)  : 0;
        const int hj0 = HAS_IDS ? (int)(half * 2) : 0;
        const int hj1 = HAS_IDS ? hj0 + 2         : 4;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs);

        int xis0 = 0, xis1 = 0;
#pragma unroll
        for (int j = hj0; j < hj1; j++) {
            xis0 = ggml_cuda_dp4a(xq32[j],     0x01010101, xis0);
            xis1 = ggml_cuda_dp4a(xq32[j + 4], 0x01010101, xis1);
        }

#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const int row = row0 + r;
            if (row >= (int) ne1) {
                continue;
            }
            const size_t   idx    = (size_t) row * nsp + sb;
            const uint2    lo2v   = lo2p[idx];
            const uint32_t qh     = hi1p[idx];
            const uint16_t sm     = smp[idx];
            const uint16_t d_bits = ddp[(size_t) row * n_super + (sb >> 3)];
            const float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            const float dsc_lo = d * (float)(int)(int8_t)(sm & 0xFFu);
            const float dsc_hi = d * (float)(int)(int8_t)(sm >> 8);

            const uint32_t lo2lo = lo2v.x, lo2hi = lo2v.y;
            int idot0 = 0, idot1 = 0;
#pragma unroll
            for (int j = hj0; j < hj1; j++) {
                const uint32_t ge = 2 * j;
                const uint32_t go = 2 * j + 1;
                const uint32_t lb = ((ge < 4 ? lo2lo : lo2hi) >> (8 * (ge & 3))) & 0xFFu;
                const uint32_t hb = ((go < 4 ? lo2lo : lo2hi) >> (8 * (go & 3))) & 0xFFu;
                const uint32_t q3lo = repack_spread2_lo(lb) | repack_spread1_hi((qh >> (8 * j))     & 0xFu);
                const uint32_t q3hi = repack_spread2_lo(hb) | repack_spread1_hi((qh >> (8 * j + 4)) & 0xFu);
                idot0 = ggml_cuda_dp4a((int) q3lo, xq32[j],     idot0);
                idot1 = ggml_cuda_dp4a((int) q3hi, xq32[j + 4], idot1);
            }
            acc[r] += dsc_lo * dx * (float)(idot0 - 4 * xis0)
                    + dsc_hi * dx * (float)(idot1 - 4 * xis1);
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<64>(acc[r]);
        if (lane == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// MUL_MAT_ID (repacked Q5_1 experts, one token) with the router-weighted expert sum folded in.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
bool ggml_cuda_mul_mat_id_repacked_down_reduce(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * weights, const ggml_tensor * expert_scale, ggml_tensor * dst, const bool copy_ids) {
    // GGML_CUDA_DOWN_REDUCE_R: rows per block for the fused down+reduce kernel (default 4; 0 = off)
    static const int down_r = getenv("GGML_CUDA_DOWN_REDUCE_R") ? atoi(getenv("GGML_CUDA_DOWN_REDUCE_R")) : 4;
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_sub = ne00 / 32;
    if (down_r <= 0 || (src0->type != GGML_TYPE_Q5_1 && src0->type != GGML_TYPE_Q5_0) || ne00 % 32 != 0 || n_sub > 64 || n_expert_used * n_sub > 256 ||
            ids->ne[1] != 1 || ids->nb[0] != sizeof(int32_t) || src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 ||
            src1->ne[3] != 1 || src1->nb[0] != sizeof(float) || (src1->ne[1] != 1 && src1->ne[1] != n_expert_used) ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || ggml_nelements(dst) != ne01 ||
            weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) || ggml_nelements(weights) != n_expert_used ||
            (expert_scale != nullptr && (expert_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(expert_scale) ||
                ggml_nelements(expert_scale) != n_expert_used))) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const block_q8_1 * xq = repack_quantize_x(ctx, src1, ne10_padded, src1_q8_1, stream);
    const size_t expert_stride = repack_gcn_nbytes(src0->type, ne00, ne01);
    const uint32_t xs = src1->ne[1] == 1 ? 0u : (uint32_t) x_stride;
    const int32_t * ids_d = (const int32_t *) ids->data;
    ggml_cuda_pool_alloc<int32_t> ids_copy(ctx.pool());
    if (copy_ids) {
        ids_copy.alloc(n_expert_used);
        CUDA_CHECK(cudaMemcpyAsync(ids_copy.get(), ids->data, n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        ids_d = ids_copy.get();
    }
    auto launch = [&](auto r_c) {
        constexpr int R = decltype(r_c)::value;
        const dim3 grid((ne01 + R - 1) / R, 1, 1);
        mul_mat_vec_q5_1_repacked_down_reduce<R><<<grid, 256, 0, stream>>>(
            (const uint8_t *) src0->data, xq, ids_d, (const float *) weights->data,
            expert_scale != nullptr ? (const float *) expert_scale->data : nullptr, (float *) dst->data,
            (uint32_t) ne00, (uint32_t) ne01, expert_stride, xs, (int) n_expert_used);
    };
    switch (down_r) {
        case 1:  launch(std::integral_constant<int, 1>{}); break;
        case 2:  launch(std::integral_constant<int, 2>{}); break;
        case 8:  launch(std::integral_constant<int, 8>{}); break;
        default: launch(std::integral_constant<int, 4>{}); break;
    }
    return true;
}


bool repack_gcn_launch_kq_ncols(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream) {
    const dim3 grid((ne01 + 3) / 4, 1, 1);
    const uint32_t xcs = (uint32_t) x_stride;
    const uint32_t ycs = (uint32_t) ne01;
    if (eff == GGML_TYPE_Q6_K) {
        switch (ne11) {
            case 2: mul_mat_vec_q6k_repacked_ncols<2><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 3: mul_mat_vec_q6k_repacked_ncols<3><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 4: mul_mat_vec_q6k_repacked_ncols<4><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 5: mul_mat_vec_q6k_repacked_ncols<5><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 6: mul_mat_vec_q6k_repacked_ncols<6><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 7: mul_mat_vec_q6k_repacked_ncols<7><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 8: mul_mat_vec_q6k_repacked_ncols<8><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
        }
        return true;
    }
    if (eff == GGML_TYPE_Q5_K) {
        switch (ne11) {
            case 2: mul_mat_vec_q5k_repacked_ncols<2><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 3: mul_mat_vec_q5k_repacked_ncols<3><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 4: mul_mat_vec_q5k_repacked_ncols<4><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 5: mul_mat_vec_q5k_repacked_ncols<5><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 6: mul_mat_vec_q5k_repacked_ncols<6><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 7: mul_mat_vec_q5k_repacked_ncols<7><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            case 8: mul_mat_vec_q5k_repacked_ncols<8><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
        }
        return true;
    }
    return false;
}

void repack_gcn_launch_col(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, cudaStream_t stream) {
    switch (eff) {
        case GGML_TYPE_Q3_K: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            mul_mat_vec_q3k_repacked<false><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                nullptr, nullptr, nullptr, 0, 0, 0, 0);
        } break;
        case GGML_TYPE_Q4_K: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            if (!kq_hoist()) {
                mul_mat_vec_q4k_repacked<false, false, false><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            } else if (q4k_fence()) {
                mul_mat_vec_q4k_repacked<false, true><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            } else {
                mul_mat_vec_q4k_repacked<false, false><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            }
        } break;
        case GGML_TYPE_Q5_K: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            if (kq_hoist()) {
                mul_mat_vec_q5k_repacked<false><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            } else {
                mul_mat_vec_q5k_repacked<false, false><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            }
        } break;
        case GGML_TYPE_Q6_K: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            if (kq_hoist()) {
                mul_mat_vec_q6k_repacked<false><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            } else {
                mul_mat_vec_q6k_repacked<false, false><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            }
        } break;
        case GGML_TYPE_Q5_1: {
            if (ne00 <= 1024) {
                launch_mul_mat_vec_q5_1_repacked_seg<false>(w, xq, dst_d, ne00, ne01, 1, nullptr, 0, 0, 0, stream);
                break;
            }
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            mul_mat_vec_q5_1_repacked<false><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                nullptr, nullptr, nullptr, 0, 0, 0, 0);
        } break;
        case GGML_TYPE_Q4_0: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            mul_mat_vec_nib_repacked<REPACK_NIB_Q4_0><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01);
        } break;
        case GGML_TYPE_MXFP4: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            mul_mat_vec_mxfp4_repacked<false><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, 0, 0, 0);
        } break;
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            mul_mat_vec_nib_repacked<REPACK_NIB_IQ4NL><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01);
        } break;
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S: {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            switch (eff) {
                case GGML_TYPE_IQ3_XXS: mul_mat_vec_r4_repacked<REPACK_NIB_R4X, false><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, 0, 0, 0); break;
                case GGML_TYPE_IQ3_S:   mul_mat_vec_r4_repacked<REPACK_NIB_R4S, false><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, 0, 0, 0); break;
                case GGML_TYPE_IQ2_XXS: mul_mat_vec_r4_repacked<REPACK_NIB_R42, false><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, 0, 0, 0); break;
                default:                mul_mat_vec_r4_repacked<REPACK_NIB_R42H, false><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, nullptr, 0, 0, 0); break;
            }
        } break;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q2_0:
            repack_gcn_launch_q2_col(eff, w, xq, dst_d, ne00, ne01, stream);
            break;
        case GGML_TYPE_Q8_0:
            repack_gcn_q8_col(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, stream);
            break;
        default: GGML_ABORT("unsupported repack type");
    }
}

void repack_gcn_launch_id_cols(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t n_assign,
        const int32_t * ids_d, size_t expert_stride, uint32_t xs_eff, uint32_t dst_s1, cudaStream_t stream) {
    switch (eff) {
        case GGML_TYPE_Q3_K: {
            const dim3 grid((ne01 + 7) / 8, n_assign, 1);
            mul_mat_vec_q3k_repacked<true><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                ids_d, nullptr, nullptr,
                (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
        } break;
        case GGML_TYPE_Q4_K: {
            if (ne00 <= 2048 && launch_mul_mat_vec_kq_repacked_pack<GGML_TYPE_Q4_K>(w, xq, dst_d, ne00, ne01, n_assign,
                    ids_d, expert_stride, xs_eff, dst_s1, stream)) {
                break;
            }
            const dim3 grid((ne01 + 7) / 8, n_assign, 1);
            mul_mat_vec_q4k_repacked<true><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                ids_d, nullptr, nullptr,
                (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
        } break;
        case GGML_TYPE_Q5_K: {
            if (ne00 <= 2048 && launch_mul_mat_vec_kq_repacked_pack<GGML_TYPE_Q5_K>(w, xq, dst_d, ne00, ne01, n_assign,
                    ids_d, expert_stride, xs_eff, dst_s1, stream)) {
                break;
            }
            const dim3 grid((ne01 + 7) / 8, n_assign, 1);
            mul_mat_vec_q5k_repacked<true><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                ids_d, nullptr, nullptr,
                (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
        } break;
        case GGML_TYPE_Q6_K: {
            if (ne00 <= 2048 && launch_mul_mat_vec_kq_repacked_pack<GGML_TYPE_Q6_K>(w, xq, dst_d, ne00, ne01, n_assign,
                    ids_d, expert_stride, xs_eff, dst_s1, stream)) {
                break;
            }
            const dim3 grid((ne01 + 7) / 8, n_assign, 1);
            mul_mat_vec_q6k_repacked<true><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                ids_d, nullptr, nullptr,
                (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
        } break;
        case GGML_TYPE_Q5_1: {
            if (ne00 <= 1024) {
                launch_mul_mat_vec_q5_1_repacked_seg<true>(w, xq, dst_d, ne00, ne01, n_assign,
                    ids_d, expert_stride, xs_eff, dst_s1, stream);
                break;
            }
            const dim3 grid((ne01 + 7) / 8, n_assign, 1);
            mul_mat_vec_q5_1_repacked<true><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                ids_d, nullptr, nullptr,
                (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
        } break;
        case GGML_TYPE_MXFP4: {
            const dim3 grid((ne01 + 7) / 8, n_assign, 1);
            mul_mat_vec_mxfp4_repacked<true><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                ids_d, expert_stride, xs_eff, dst_s1);
        } break;
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S: {
            const dim3 grid((ne01 + 7) / 8, n_assign, 1);
            switch (eff) {
                case GGML_TYPE_IQ3_XXS: mul_mat_vec_r4_repacked<REPACK_NIB_R4X, true><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, ids_d, expert_stride, xs_eff, dst_s1); break;
                case GGML_TYPE_IQ3_S:   mul_mat_vec_r4_repacked<REPACK_NIB_R4S, true><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, ids_d, expert_stride, xs_eff, dst_s1); break;
                case GGML_TYPE_IQ2_XXS: mul_mat_vec_r4_repacked<REPACK_NIB_R42, true><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, ids_d, expert_stride, xs_eff, dst_s1); break;
                default:                mul_mat_vec_r4_repacked<REPACK_NIB_R42H, true><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, ids_d, expert_stride, xs_eff, dst_s1); break;
            }
        } break;
        case GGML_TYPE_Q8_0:
            repack_gcn_q8_id_col(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne02,
                (uint32_t) n_assign, ids_d, expert_stride, xs_eff, dst_s1, stream);
            break;
        default: GGML_ABORT("unsupported repack type");
    }
}
