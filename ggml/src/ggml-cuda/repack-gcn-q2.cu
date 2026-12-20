#include "repack-gcn-common.cuh"

// Q2_0 / Q2_K decode matvec. A lane owns a 64-weight unit (4 x 16-weight chunks): chunk
// word m holds weights 16m..16m+15 with byte j, field k = weight 16m+4k+j, so
// (w >> 2k) & 0x03030303 is the dp4a operand for q8_1 word k.
//
// A wave is GROUPS row groups of LPR lanes: one row's K is split over LPR lanes and the
// group reduces at the end, so a wave covers 64/LPR rows. LPR = 64 leaves a lane 1-2 units
// of work and the groups cannot share the activation read (a K = 4096..5120 ffn row
// measured 389 GB/s); LPR = 16 gives 4 rows per wave, 4-17 units per lane, and its 4 groups
// read the same units, so the activation request is shared, not duplicated.
//
// The activation is 72 B per 64-weight unit against 16 B of weights, so a lane also holds
// ROWS rows and reuses one xq read for all of them (ROWS = 2 is the model-level best).
// Rows are clamped, not branched, so every row's plane is in flight before the first dot;
// the store below is masked.
//
// Q2_K needs the sum of each 16-weight half (the -dmin*m term): 4 dp4a against
// 0x01010101, shared by the rows. Q2_0's value is d*(q-1), so its offset is the sum of a
// whole 32-weight q8_1 block, which the activation already stores in ds.y: no dp4a at all.
template <ggml_type type, int LPR, int ROWS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q2_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const uint32_t n_expert,
        const size_t expert_stride, const uint32_t xs_id, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr bool IS_K = type == GGML_TYPE_Q2_K;
    static_assert(IS_K || type == GGML_TYPE_Q2_0, "unsupported type");
    GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);

    constexpr int GROUPS = 64 / LPR;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int grp  = lane / LPR; // row group of this lane
    const int li   = lane % LPR; // lane within the row's K split
    const int row0 = blockIdx.x * (4 * GROUPS * ROWS) + wave * (GROUPS * ROWS) + grp * ROWS;

    const uint32_t qrow = (uint32_t) repack_q2_qrow(ne0); // quant-plane bytes per row
    const uint32_t nu   = ne0 >> 4;                      // 16-weight chunks per row
    const uint32_t n64  = nu >> 2;                       // 64-weight units per row

    const uint8_t  * smp = wbase + (size_t) ne1 * qrow;
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(smp + (size_t) ne1 * nu);
    const uint16_t * d2p = reinterpret_cast<const uint16_t *>(smp);

    float acc[ROWS] = {};

    for (uint32_t u = li; u < n64; u += LPR) {
        const block_q8_1 * xb = xq + 2 * u; // 64 weights = 2 q8_1 blocks
        const float dx0 = __low2float(xb[0].ds);
        const float dx1 = __low2float(xb[1].ds);

        int   s16[4] = {0, 0, 0, 0};
        float s32[2] = {0.0f, 0.0f};
        if constexpr (IS_K) {
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const int * xq32 = reinterpret_cast<const int *>(xb[m >> 1].qs) + 4 * (m & 1);
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    sumi = ggml_cuda_dp4a(0x01010101, xq32[j], sumi);
                }
                s16[m] = sumi;
            }
        } else {
            s32[0] = __high2float(xb[0].ds);
            s32[1] = __high2float(xb[1].ds);
        }

        uint4    wq[ROWS];
        uint32_t smv[ROWS] = {};
        uint32_t ddv[ROWS] = {};
        uint32_t d2v[ROWS] = {};
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = min(row0 + r, (int) ne1 - 1);
            wq[r] = reinterpret_cast<const uint4 *>(wbase + (size_t) row * qrow)[u];
            if constexpr (IS_K) {
                smv[r] = *reinterpret_cast<const uint32_t *>(smp + (size_t) row * nu + 4 * u);
                ddv[r] = ddp[(size_t) row * (ne0 >> 8) + (u >> 2)];
            } else {
                d2v[r] = d2p[(size_t) row * (ne0 >> 6) + u];
            }
        }

#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t qa[4] = { wq[r].x, wq[r].y, wq[r].z, wq[r].w };
            float dsc[4];
            float deff[4];
            if constexpr (IS_K) {
                const uint16_t d_bits    = (uint16_t)(ddv[r] & 0xFFFF);
                const uint16_t dmin_bits = (uint16_t)(ddv[r] >> 16);
                const float d    = __half2float(*reinterpret_cast<const __half *>(&d_bits));
                const float dmin = __half2float(*reinterpret_cast<const __half *>(&dmin_bits));
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const uint32_t sc = (smv[r] >> (8 * m)) & 0xFFu;
                    dsc[m]  = d    * float(sc & 0x0Fu);
                    deff[m] = dmin * float(sc >> 4);
                }
            } else {
                const float d = __half2float(*reinterpret_cast<const __half *>(&d2v[r]));
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    dsc[m] = d; // Q2_0: x = d*(q - 1), so the scale and the offset are both d
                }
            }

#pragma unroll
            for (int m = 0; m < 4; m++) {
                const uint32_t q = qa[m];
                const int * xq32 = reinterpret_cast<const int *>(xb[m >> 1].qs) + 4 * (m & 1);
                int idot = 0;
                idot = ggml_cuda_dp4a((int)( q        & 0x03030303u), xq32[0], idot);
                idot = ggml_cuda_dp4a((int)((q >>  2) & 0x03030303u), xq32[1], idot);
                idot = ggml_cuda_dp4a((int)((q >>  4) & 0x03030303u), xq32[2], idot);
                idot = ggml_cuda_dp4a((int)((q >>  6) & 0x03030303u), xq32[3], idot);
                const float dx = (m >> 1) == 0 ? dx0 : dx1;
                if constexpr (IS_K) {
                    acc[r] += dx * (dsc[m] * float(idot) - deff[m] * float(s16[m]));
                } else { // the -1 offset is one 32-weight sum per q8_1 block, taken on the even half
                    acc[r] += dsc[m] * (dx * float(idot) - ((m & 1) == 0 ? s32[m >> 1] : 0.0f));
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        const float a = warp_reduce_sum<LPR>(acc[r]);
        if (li == 0 && (row0 + r) < (int) ne1) {
            y[row0 + r] = a;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, ids_src1, ids_dst, expert_bounds, n_expert, expert_stride, xs_id, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Lanes per row: 32 once a row has that many units, else 16, else the whole wave on one
// row. Model-level A/B (Ternary-Bonsai Q2_0, tg128): 32 52.82, 16 52.01, 64 47.62 t/s.
// GGML_CUDA_Q2_LPR / GGML_CUDA_Q2_ROWS force one for the A/B.
template <ggml_type type>
static void launch_mul_mat_vec_q2_repacked(const uint8_t * w, const block_q8_1 * xq, float * y,
        const int64_t ne0, const int64_t ne1, cudaStream_t stream) {
    static const int rows    = getenv("GGML_CUDA_Q2_ROWS") ? atoi(getenv("GGML_CUDA_Q2_ROWS")) : 2;
    static const int lpr_env = getenv("GGML_CUDA_Q2_LPR")  ? atoi(getenv("GGML_CUDA_Q2_LPR"))  : 0;
    const int64_t n64 = ne0 / 64;
    const int lpr = lpr_env ? lpr_env : (n64 >= 32 ? 32 : (n64 >= 16 ? 16 : 64));

    auto go = [&](auto l_c, auto r_c) {
        constexpr int L  = decltype(l_c)::value;
        constexpr int R  = decltype(r_c)::value;
        constexpr int RB = 4 * (64 / L) * R; // rows per 256-thread block
        const dim3 grid((ne1 + RB - 1) / RB, 1, 1);
        mul_mat_vec_q2_repacked<type, L, R><<<grid, 256, 0, stream>>>(
            w, xq, y, (uint32_t) ne0, (uint32_t) ne1, nullptr, nullptr, nullptr, 0, 0, 0, 0);
    };
    if (rows >= 4) {
        if (lpr <= 16)      { go(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}); }
        else if (lpr <= 32) { go(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{}); }
        else                { go(std::integral_constant<int, 64>{}, std::integral_constant<int, 4>{}); }
    } else {
        if (lpr <= 16)      { go(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}); }
        else if (lpr <= 32) { go(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{}); }
        else                { go(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{}); }
    }
}


// Batched variant of the Q2 matvec: the 16 B of weight planes per 64-weight unit are read
// once for NC activation columns instead of once per column. The activation side (72 B per
// unit per column) and the dot products do not change, so the win is the plane re-read plus
// one launch set per tensor instead of one per column. Row scales are column independent
// and hoisted out of the column loop.
template <ggml_type type, int LPR, int NC>
static __global__ void __launch_bounds__(256) mul_mat_vec_q2_repacked_ncols(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr bool IS_K = type == GGML_TYPE_Q2_K;
    static_assert(IS_K || type == GGML_TYPE_Q2_0, "unsupported type");

    constexpr int GROUPS = 64 / LPR;
    constexpr int ROWS   = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int grp  = lane / LPR;
    const int li   = lane % LPR;
    const int row0 = blockIdx.x * (4 * GROUPS * ROWS) + wave * (GROUPS * ROWS) + grp * ROWS;

    const uint32_t qrow = (uint32_t) repack_q2_qrow(ne0);
    const uint32_t nu   = ne0 >> 4;
    const uint32_t n64  = nu >> 2;

    const uint8_t  * smp = wbase + (size_t) ne1 * qrow;
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(smp + (size_t) ne1 * nu);
    const uint16_t * d2p = reinterpret_cast<const uint16_t *>(smp);

    float acc[NC][ROWS];
#pragma unroll
    for (int j = 0; j < NC; j++) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            acc[j][r] = 0.0f;
        }
    }

    for (uint32_t u = li; u < n64; u += LPR) {
        uint4    wq[ROWS];
        uint32_t smv[ROWS] = {};
        uint32_t ddv[ROWS] = {};
        uint32_t d2v[ROWS] = {};
        float    dsc[ROWS][4];
        float    deff[ROWS][4];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = min(row0 + r, (int) ne1 - 1);
            wq[r] = reinterpret_cast<const uint4 *>(wbase + (size_t) row * qrow)[u];
            if constexpr (IS_K) {
                smv[r] = *reinterpret_cast<const uint32_t *>(smp + (size_t) row * nu + 4 * u);
                ddv[r] = ddp[(size_t) row * (ne0 >> 8) + (u >> 2)];
            } else {
                d2v[r] = d2p[(size_t) row * (ne0 >> 6) + u];
            }
        }

#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if constexpr (IS_K) {
                const uint16_t d_bits    = (uint16_t)(ddv[r] & 0xFFFF);
                const uint16_t dmin_bits = (uint16_t)(ddv[r] >> 16);
                const float d    = __half2float(*reinterpret_cast<const __half *>(&d_bits));
                const float dmin = __half2float(*reinterpret_cast<const __half *>(&dmin_bits));
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const uint32_t sc = (smv[r] >> (8 * m)) & 0xFFu;
                    dsc[r][m]  = d    * float(sc & 0x0Fu);
                    deff[r][m] = dmin * float(sc >> 4);
                }
            } else {
                const float d = __half2float(*reinterpret_cast<const __half *>(&d2v[r]));
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    dsc[r][m]  = d;
                    deff[r][m] = 0.0f;
                }
            }
        }

#pragma unroll
        for (int j = 0; j < NC; j++) {
            const block_q8_1 * xb = xq + (size_t) j * x_stride + 2 * u;
            const float dx0 = __low2float(xb[0].ds);
            const float dx1 = __low2float(xb[1].ds);

            int   s16[4] = {0, 0, 0, 0};
            float s32[2] = {0.0f, 0.0f};
            if constexpr (IS_K) {
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const int * xq32 = reinterpret_cast<const int *>(xb[m >> 1].qs) + 4 * (m & 1);
                    int sumi = 0;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        sumi = ggml_cuda_dp4a(0x01010101, xq32[k], sumi);
                    }
                    s16[m] = sumi;
                }
            } else {
                s32[0] = __high2float(xb[0].ds);
                s32[1] = __high2float(xb[1].ds);
            }

#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const uint32_t qa[4] = { wq[r].x, wq[r].y, wq[r].z, wq[r].w };
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const uint32_t q = qa[m];
                    const int * xq32 = reinterpret_cast<const int *>(xb[m >> 1].qs) + 4 * (m & 1);
                    int idot = 0;
                    idot = ggml_cuda_dp4a((int)( q        & 0x03030303u), xq32[0], idot);
                    idot = ggml_cuda_dp4a((int)((q >>  2) & 0x03030303u), xq32[1], idot);
                    idot = ggml_cuda_dp4a((int)((q >>  4) & 0x03030303u), xq32[2], idot);
                    idot = ggml_cuda_dp4a((int)((q >>  6) & 0x03030303u), xq32[3], idot);
                    const float dx = (m >> 1) == 0 ? dx0 : dx1;
                    if constexpr (IS_K) {
                        acc[j][r] += dx * (dsc[r][m] * float(idot) - deff[r][m] * float(s16[m]));
                    } else {
                        acc[j][r] += dsc[r][m] * (dx * float(idot) - ((m & 1) == 0 ? s32[m >> 1] : 0.0f));
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NC; j++) {
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const float a = warp_reduce_sum<LPR>(acc[j][r]);
            if (li == 0 && (row0 + r) < (int) ne1) {
                y[(size_t) j * ne1 + row0 + r] = a;
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// 2+ columns through the batched kernel, in chunks of 8 (a leftover single column goes to the
// plain matvec). False keeps the per-column loop for shapes the kernel does not cover.
template <ggml_type type>
static bool launch_mul_mat_vec_q2_repacked_ncols(const uint8_t * w, const block_q8_1 * xq, float * y,
        const int64_t ne0, const int64_t ne1, const int64_t ncols, const int64_t x_stride, cudaStream_t stream) {
    const int64_t n64 = ne0 / 64;
    if (ncols < 2 || n64 < 16) {
        return false;
    }
    const bool lpr32 = n64 >= 32;

    auto go = [&](auto l_c, auto n_c, const block_q8_1 * xp, float * yp) {
        constexpr int L  = decltype(l_c)::value;
        constexpr int NC = decltype(n_c)::value;
        constexpr int RB = 4 * (64 / L) * 2; // rows per 256-thread block
        const dim3 grid((ne1 + RB - 1) / RB, 1, 1);
        mul_mat_vec_q2_repacked_ncols<type, L, NC><<<grid, 256, 0, stream>>>(
            w, xp, yp, (uint32_t) ne0, (uint32_t) ne1, (uint32_t) x_stride);
    };
    auto chunk = [&](int64_t n, const block_q8_1 * xp, float * yp) {
        auto nc = [&](auto n_c) {
            if (lpr32) { go(std::integral_constant<int, 32>{}, n_c, xp, yp); }
            else       { go(std::integral_constant<int, 16>{}, n_c, xp, yp); }
        };
        switch (n) {
            case 2: nc(std::integral_constant<int, 2>{}); break;
            case 3: nc(std::integral_constant<int, 3>{}); break;
            case 4: nc(std::integral_constant<int, 4>{}); break;
            case 5: nc(std::integral_constant<int, 5>{}); break;
            case 6: nc(std::integral_constant<int, 6>{}); break;
            case 7: nc(std::integral_constant<int, 7>{}); break;
            default: nc(std::integral_constant<int, 8>{}); break;
        }
    };

    const block_q8_1 * xp = xq;
    float            * yp = y;
    for (int64_t rem = ncols; rem > 0; ) {
        const int64_t n = rem > 8 ? 8 : rem;
        if (n == 1) {
            launch_mul_mat_vec_q2_repacked<type>(w, xp, yp, ne0, ne1, stream);
        } else {
            chunk(n, xp, yp);
        }
        xp  += n * x_stride;
        yp  += n * ne1;
        rem -= n;
    }
    return true;
}

void repack_gcn_launch_q2_col(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * y,
        int64_t ne00, int64_t ne01, cudaStream_t stream) {
    if (eff == GGML_TYPE_Q2_K) {
        launch_mul_mat_vec_q2_repacked<GGML_TYPE_Q2_K>(w, xq, y, ne00, ne01, stream);
    } else {
        launch_mul_mat_vec_q2_repacked<GGML_TYPE_Q2_0>(w, xq, y, ne00, ne01, stream);
    }
}

bool repack_gcn_launch_q2_ncols(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * y,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream) {
    return eff == GGML_TYPE_Q2_K
        ? launch_mul_mat_vec_q2_repacked_ncols<GGML_TYPE_Q2_K>(w, xq, y, ne00, ne01, ne11, x_stride, stream)
        : launch_mul_mat_vec_q2_repacked_ncols<GGML_TYPE_Q2_0>(w, xq, y, ne00, ne01, ne11, x_stride, stream);
}
