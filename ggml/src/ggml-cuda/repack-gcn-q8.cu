#include "repack-gcn-common.cuh"

// Q8_0 repacked matvec — NWAVES wave64s per block, ROWS output rows
// per wave. The original reinstinct tuning used single-wave blocks
// (NWAVES=1) for its MoE-expert shapes; small dense models want the
// 4-wave shape the K-quant matvecs use (NWAVES=4). ROWS=1 doubles the
// wavefront count and wins at out_dim >= 4096 where ROWS=2 leaves too
// few wavefront generations in flight to sustain HBM bandwidth.
// Repacked Q8_0 matvec for short rows (ne0 <= 1024): one lane per 32-weight sub-block and SEG lanes
// per row, so a wave covers 64/SEG rows.
template <int SEG, bool HAS_IDS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_seg(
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
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;

    const int4     * qs4     = reinterpret_cast<const int4 *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);

    const uint32_t row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / SEG;
    const uint32_t sb  = threadIdx.x % SEG;

    float acc = 0.0f;
    if (row < ne1 && sb < n_blocks) {
        const block_q8_1 * xb = xq + sb;
        const int4 * x4 = reinterpret_cast<const int4 *>(xb->qs);
        const int4 w0 = qs4[((size_t) row * nsp + sb) * 2 + 0];
        const int4 w1 = qs4[((size_t) row * nsp + sb) * 2 + 1];
        const int4 a0 = x4[0];
        const int4 a1 = x4[1];
        int idot = 0;
        idot = ggml_cuda_dp4a(w0.x, a0.x, idot);
        idot = ggml_cuda_dp4a(w0.y, a0.y, idot);
        idot = ggml_cuda_dp4a(w0.z, a0.z, idot);
        idot = ggml_cuda_dp4a(w0.w, a0.w, idot);
        idot = ggml_cuda_dp4a(w1.x, a1.x, idot);
        idot = ggml_cuda_dp4a(w1.y, a1.y, idot);
        idot = ggml_cuda_dp4a(w1.z, a1.z, idot);
        idot = ggml_cuda_dp4a(w1.w, a1.w, idot);
        const uint16_t db = d_plane[(size_t) row * nsp + sb];
        acc = __half2float(*reinterpret_cast<const __half *>(&db)) * __low2float(xb->ds) * (float) idot;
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

// Repacked Q8_0 matvec for few long rows (non-ID): one 256-thread workgroup per row splits K over
// all four waves and reduces through LDS.
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_splitk(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);

    const uint32_t row = blockIdx.x;
    float acc = 0.0f;
    // work unit: a 16-weight half sub-block, as in the row-per-wave kernel
    for (uint32_t hb = threadIdx.x; hb < n_blocks * 2; hb += 256) {
        const uint32_t sb   = hb >> 1;
        const uint32_t half = hb & 1;
        const block_q8_1 * xb = xq + sb;
        const int * xq32  = reinterpret_cast<const int *>(xb->qs) + half * 4;
        const int * w_int = qs_int + ((size_t) row * nsp + sb) * 8 + half * 4;
        int idot = 0;
#pragma unroll
        for (int g = 0; g < 4; g++) {
            idot = ggml_cuda_dp4a(w_int[g], xq32[g], idot);
        }
        const uint16_t db = d_plane[(size_t) row * nsp + sb];
        acc += __half2float(*reinterpret_cast<const __half *>(&db)) * __low2float(xb->ds) * (float) idot;
    }
    acc = warp_reduce_sum<64>(acc);
    __shared__ float part[4];
    if ((threadIdx.x & 63) == 0) {
        part[threadIdx.x >> 6] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        y[row] = part[0] + part[1] + part[2] + part[3];
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template <bool HAS_IDS>
static void launch_mul_mat_vec_q8_0_repacked_seg(
        const uint8_t * w, const block_q8_1 * xq, float * y, const int64_t ne00, const int64_t ne01,
        const int64_t n_slots, const int32_t * ids, const size_t expert_stride, const uint32_t xs_id,
        const uint32_t dst_s1, cudaStream_t stream) {
    const int64_t n_blocks = ne00 / 32;
    auto launch = [&](auto seg_c) {
        constexpr int SEG = decltype(seg_c)::value;
        const dim3 grid((ne01 + 256 / SEG - 1) / (256 / SEG), n_slots, 1);
        mul_mat_vec_q8_0_repacked_seg<SEG, HAS_IDS><<<grid, 256, 0, stream>>>(
            w, xq, y, (uint32_t) ne00, (uint32_t) ne01, ids, expert_stride, xs_id, dst_s1);
    };
    if (n_blocks <= 8) {
        launch(std::integral_constant<int, 8>{});
    } else if (n_blocks <= 16) {
        launch(std::integral_constant<int, 16>{});
    } else {
        launch(std::integral_constant<int, 32>{});
    }
}

// Short rows (NB sub-blocks, NB not a power of two so rows are contiguous): thread t takes
// sub-block t % NB of row t / NB, so every lane loads useful bytes; rows sum through LDS.
template <int NB>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_flat(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    static_assert((NB & (NB - 1)) != 0, "power-of-two NB has padded rows");
    constexpr int R = 256 / NB;
    const int4     * qs4     = reinterpret_cast<const int4 *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * NB * 32);
    __shared__ float part[R * NB];
    const int t   = threadIdx.x;
    const uint32_t row0 = blockIdx.x * R;
    if (t < R * NB) {
        const uint32_t row = row0 + t / NB;
        const int      sb  = t % NB;
        float acc = 0.0f;
        if (row < ne1) {
            const block_q8_1 * xb = xq + sb;
            const int4 * x4 = reinterpret_cast<const int4 *>(xb->qs);
            const size_t u = (size_t) row * NB + sb;
            const int4 w0 = qs4[u * 2 + 0];
            const int4 w1 = qs4[u * 2 + 1];
            const int4 a0 = x4[0];
            const int4 a1 = x4[1];
            int idot = 0;
            idot = ggml_cuda_dp4a(w0.x, a0.x, idot); idot = ggml_cuda_dp4a(w0.y, a0.y, idot);
            idot = ggml_cuda_dp4a(w0.z, a0.z, idot); idot = ggml_cuda_dp4a(w0.w, a0.w, idot);
            idot = ggml_cuda_dp4a(w1.x, a1.x, idot); idot = ggml_cuda_dp4a(w1.y, a1.y, idot);
            idot = ggml_cuda_dp4a(w1.z, a1.z, idot); idot = ggml_cuda_dp4a(w1.w, a1.w, idot);
            const uint16_t db = d_plane[u];
            acc = __half2float(*reinterpret_cast<const __half *>(&db)) * __low2float(xb->ds) * (float) idot;
        }
        part[t] = acc;
    }
    __syncthreads();
    if (t < R && row0 + t < ne1) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < NB; j++) {
            sum += part[t * NB + j];
        }
        y[row0 + t] = sum;
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Dense Q8_0 decode with a compile-time trip count: LANES lanes per row (64/LANES rows per
// wave), each lane owns ITERS half-sub-block units and issues all loads before the dots.
template <int ITERS, int LANES>
static __global__ void __launch_bounds__(64) mul_mat_vec_q8_0_repacked_rowu(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);
    const int lane = threadIdx.x % LANES;
    const uint32_t row = blockIdx.x * (64 / LANES) + threadIdx.x / LANES;
    const bool valid = row < ne1;
    const uint32_t rr = valid ? row : 0;

    int4     w[ITERS];
    int4     xv[ITERS];
    uint16_t db[ITERS];
    float    dx[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        const uint32_t hb = lane + j * LANES;
        const uint32_t sb = hb >> 1, half = hb & 1;
        w[j]  = *reinterpret_cast<const int4 *>(qs_int + ((size_t) rr * nsp + sb) * 8 + half * 4);
        db[j] = d_plane[(size_t) rr * nsp + sb];
        const block_q8_1 * xb = xq + sb;
        xv[j] = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
        dx[j] = __low2float(xb->ds);
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        int idot = 0;
        idot = ggml_cuda_dp4a(w[j].x, xv[j].x, idot);
        idot = ggml_cuda_dp4a(w[j].y, xv[j].y, idot);
        idot = ggml_cuda_dp4a(w[j].z, xv[j].z, idot);
        idot = ggml_cuda_dp4a(w[j].w, xv[j].w, idot);
        acc += __half2float(*reinterpret_cast<const __half *>(&db[j])) * dx[j] * (float) idot;
    }
    acc = warp_reduce_sum<LANES>(acc);
    if (lane == 0 && valid) {
        y[row] = acc;
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Up to three dense Q8_0 matvecs that read the same activation (GDN qkv + z, attention
// q/k/v) in one launch over their concatenated rows; per row identical to
// mul_mat_vec_q8_0_repacked<1, 1, false>. Saves a launch and its ramp/tail per extra matrix.
static __global__ void __launch_bounds__(64) mul_mat_vec_q8_0_repacked_multi(
        const q8_multi_args args, const block_q8_1 * __restrict__ xq, const uint32_t ne0) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t = blockIdx.x >= args.start[2] ? 2 : (blockIdx.x >= args.start[1] ? 1 : 0);
    const uint8_t * wbase = args.w[t];
    const uint32_t  ne1   = args.ne1[t];
    const uint32_t  row   = blockIdx.x - args.start[t];

    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);
    const int lane = threadIdx.x;

    float acc = 0.0f;
    const uint32_t n_half = n_blocks * 2;
    for (uint32_t hb = lane; hb < n_half; hb += 64) {
        const uint32_t sb   = hb >> 1;
        const uint32_t half = hb & 1;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs) + half * 4;
        const int      * w_int = qs_int + ((size_t) row * nsp + sb) * 8 + half * 4;
        const uint16_t   db    = d_plane[(size_t) row * nsp + sb];
        const float      dw    = __half2float(*reinterpret_cast<const __half *>(&db));
        int idot = 0;
#pragma unroll
        for (int g = 0; g < 4; g++) {
            idot = ggml_cuda_dp4a(w_int[g], xq32[g], idot);
        }
        acc += dw * dx * (float) idot;
    }
    acc = warp_reduce_sum<64>(acc);
    if (lane == 0) {
        args.y[t][row] = acc;
    }
#else
    GGML_UNUSED_VARS(args, xq, ne0);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// The multi kernel with every load issued before the first dot (crossport R10: the runtime-bounded
// loop above keeps ~one half-sub-block of weights in flight per lane). ITERS half sub-blocks per lane,
// lanes past the row's end re-read its first half with a zero activation scale.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
template <int ITERS>
static __global__ void __launch_bounds__(64) mul_mat_vec_q8_0_repacked_multi_u(
        const q8_multi_args args, const block_q8_1 * __restrict__ xq, const uint32_t ne0) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t = blockIdx.x >= args.start[2] ? 2 : (blockIdx.x >= args.start[1] ? 1 : 0);
    const uint8_t * wbase = args.w[t];
    const uint32_t  ne1   = args.ne1[t];
    const uint32_t  row   = blockIdx.x - args.start[t];

    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);
    const uint32_t lane   = threadIdx.x;
    const uint32_t n_half = n_blocks * 2;

    int4     w[ITERS];
    int4     xv[ITERS];
    uint16_t db[ITERS];
    float    dx[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        const uint32_t hb  = lane + j * 64;
        const bool     ok  = hb < n_half;
        const uint32_t hbc = ok ? hb : 0u;
        const uint32_t sb = hbc >> 1, half = hbc & 1;
        w[j]  = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
        db[j] = d_plane[(size_t) row * nsp + sb];
        const block_q8_1 * xb = xq + sb;
        xv[j] = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
        dx[j] = ok ? __low2float(xb->ds) : 0.0f;
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        int idot = 0;
        idot = ggml_cuda_dp4a(w[j].x, xv[j].x, idot);
        idot = ggml_cuda_dp4a(w[j].y, xv[j].y, idot);
        idot = ggml_cuda_dp4a(w[j].z, xv[j].z, idot);
        idot = ggml_cuda_dp4a(w[j].w, xv[j].w, idot);
        acc += __half2float(*reinterpret_cast<const __half *>(&db[j])) * dx[j] * (float) idot;
    }
    acc = warp_reduce_sum<64>(acc);
    if (lane == 0) {
        args.y[t][row] = acc;
    }
#else
    GGML_UNUSED_VARS(args, xq, ne0);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template <int ROWS, int NWAVES, bool HAS_IDS, bool HOIST = true>
static __global__ void mul_mat_vec_q8_0_repacked(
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
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;

    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 32);

    const int wave = threadIdx.x >> 6;
    const int row0 = blockIdx.x * (ROWS * NWAVES) + wave * ROWS;
    const int lane = threadIdx.x & 63;

    float acc[ROWS] = {};

    // Work unit: a 16-weight half sub-block (4 sdot4s). At small ne0 a
    // full-sub-block unit leaves lanes idle (ne0=1024 -> 32 sub-blocks
    // for 64 lanes); halves keep the wave full down to ne0=1024.
    // (8-weight quarters were tried and regress: 4x the d-plane traffic
    // outweighs the extra balance.)
    const uint32_t n_half = n_blocks * 2;
    for (uint32_t hb = lane; hb < n_half; hb += 64) {
        const uint32_t sb   = hb >> 1;
        const uint32_t half = hb & 1;
        const block_q8_1 * xb = xq + sb;
        const float dx = __low2float(xb->ds);
        const int * xq32 = reinterpret_cast<const int *>(xb->qs) + half * 4;

        if constexpr (HAS_IDS || !HOIST) {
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
            acc[r] += dw * dx * (float) idot;
        }
        } else {
        // rows clamped, store masked (crossport R10, ported from furnace b8eb8050f)
        int4     w[ROWS];
        uint16_t db[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = (uint32_t) min(row0 + r, (int) ne1 - 1);
            w[r]  = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
            db[r] = d_plane[(size_t) row * nsp + sb];
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const float dw = __half2float(*reinterpret_cast<const __half *>(&db[r]));
            int idot = 0;
            idot = ggml_cuda_dp4a(w[r].x, xq32[0], idot);
            idot = ggml_cuda_dp4a(w[r].y, xq32[1], idot);
            idot = ggml_cuda_dp4a(w[r].z, xq32[2], idot);
            idot = ggml_cuda_dp4a(w[r].w, xq32[3], idot);
            acc[r] += dw * dx * (float) idot;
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


template <int NC>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_splitk_nc(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);

    const uint32_t row = blockIdx.x;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
    for (uint32_t hb = threadIdx.x; hb < n_blocks * 2; hb += 256) {
        const uint32_t sb   = hb >> 1;
        const uint32_t half = hb & 1;
        const int4 w = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
        const uint16_t db = d_plane[(size_t) row * nsp + sb];
        const float    dw = __half2float(*reinterpret_cast<const __half *>(&db));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
            const int4 a = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
            int idot = 0;
            idot = ggml_cuda_dp4a(w.x, a.x, idot); idot = ggml_cuda_dp4a(w.y, a.y, idot);
            idot = ggml_cuda_dp4a(w.z, a.z, idot); idot = ggml_cuda_dp4a(w.w, a.w, idot);
            acc[c] += dw * __low2float(xb->ds) * (float) idot;
        }
    }
    __shared__ float part[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<64>(acc[c]);
        if ((threadIdx.x & 63) == 0) {
            part[c][threadIdx.x >> 6] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < NC) {
        const int c = threadIdx.x;
        y[(size_t) c * ne1 + row] = part[c][0] + part[c][1] + part[c][2] + part[c][3];
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Short rows (up to 32 sub-blocks: hc up K = 320, shared-expert down K = 640) with NC columns: thread
// t of a workgroup takes whole sub-block t % nb of row t / nb, so no lane idles on a short row; the
// per-row sums go through LDS
template <int NC>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_flat_nc(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t nb  = ne0 >> 5;
    const uint32_t nsp = ((nb & (nb - 1u)) == 0u) ? (nb + 1u) : nb;
    const int4     * qs4     = reinterpret_cast<const int4 *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);
    const uint32_t R    = 256 / nb;
    const uint32_t t    = threadIdx.x;
    const uint32_t row0 = blockIdx.x * R;
    __shared__ float part[NC][256];

    if (t < R * nb) {
        const uint32_t row = row0 + t / nb;
        const uint32_t sb  = t % nb;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[c] = 0.0f;
        }
        if (row < ne1) {
            const size_t u = (size_t) row * nsp + sb;
            const int4 w0 = qs4[u * 2 + 0];
            const int4 w1 = qs4[u * 2 + 1];
            const uint16_t db = d_plane[u];
            const float    dw = __half2float(*reinterpret_cast<const __half *>(&db));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
                const int4 * x4 = reinterpret_cast<const int4 *>(xb->qs);
                const int4 a0 = x4[0];
                const int4 a1 = x4[1];
                int idot = 0;
                idot = ggml_cuda_dp4a(w0.x, a0.x, idot); idot = ggml_cuda_dp4a(w0.y, a0.y, idot);
                idot = ggml_cuda_dp4a(w0.z, a0.z, idot); idot = ggml_cuda_dp4a(w0.w, a0.w, idot);
                idot = ggml_cuda_dp4a(w1.x, a1.x, idot); idot = ggml_cuda_dp4a(w1.y, a1.y, idot);
                idot = ggml_cuda_dp4a(w1.z, a1.z, idot); idot = ggml_cuda_dp4a(w1.w, a1.w, idot);
                acc[c] = dw * __low2float(xb->ds) * (float) idot;
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            part[c][t] = acc[c];
        }
    }
    __syncthreads();
    for (uint32_t i = t; i < R * NC; i += blockDim.x) {
        const uint32_t r = i % R;
        const uint32_t c = i / R;
        if (row0 + r < ne1) {
            float sum = 0.0f;
            for (uint32_t j = 0; j < nb; j++) {
                sum += part[c][r * nb + j];
            }
            y[(size_t) c * ne1 + row0 + r] = sum;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Dense Q8_0 with a few activation columns (speculative verify, 2-8 tokens): one wave per row, each
// weight half-sub-block is loaded once and dotted with every column. The tiled MMQ GEMM costs
// ~135 us per call at N = 2 against ~30 us here.
// ITERS > 0: compile-time trip count (n_half <= ITERS*64); every weight load of a lane is
// issued before the dot products, as in mul_mat_vec_q8_0_repacked_rowu
template <int NC, int ITERS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_nc(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);
    const int lane = threadIdx.x % 64;
    const uint32_t row = blockIdx.x * 4 + threadIdx.x / 64;
    if (row >= ne1) {
        return;
    }

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
    const uint32_t n_half = n_blocks * 2;
    if constexpr (ITERS > 0) {
        int4     w[ITERS];
        uint16_t db[ITERS];
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const uint32_t hb = lane + j * 64;
            const uint32_t sb = (hb < n_half ? hb : 0) >> 1, half = hb & 1;
            w[j]  = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
            db[j] = d_plane[(size_t) row * nsp + sb];
        }
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const uint32_t hb = lane + j * 64;
            if (hb >= n_half) {
                break;
            }
            const uint32_t sb = hb >> 1, half = hb & 1;
            const float    dw = __half2float(*reinterpret_cast<const __half *>(&db[j]));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
                const int4 a = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
                int idot = 0;
                idot = ggml_cuda_dp4a(w[j].x, a.x, idot); idot = ggml_cuda_dp4a(w[j].y, a.y, idot);
                idot = ggml_cuda_dp4a(w[j].z, a.z, idot); idot = ggml_cuda_dp4a(w[j].w, a.w, idot);
                acc[c] += dw * __low2float(xb->ds) * (float) idot;
            }
        }
    } else
    for (uint32_t hb = lane; hb < n_half; hb += 64) {
        const uint32_t sb   = hb >> 1;
        const uint32_t half = hb & 1;
        const int4 w = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
        const uint16_t db = d_plane[(size_t) row * nsp + sb];
        const float    dw = __half2float(*reinterpret_cast<const __half *>(&db));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
            const int4 a = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
            int idot = 0;
            idot = ggml_cuda_dp4a(w.x, a.x, idot); idot = ggml_cuda_dp4a(w.y, a.y, idot);
            idot = ggml_cuda_dp4a(w.z, a.z, idot); idot = ggml_cuda_dp4a(w.w, a.w, idot);
            acc[c] += dw * __low2float(xb->ds) * (float) idot;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<64>(acc[c]);
        if (lane == 0) {
            y[(size_t) c * ne1 + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// The grouped launch (q8_multi_args) with several activation columns: mul_mat_vec_q8_0_repacked_nc per row,
// the matrix chosen per wave
template <int NC, int ITERS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_multi_nc(
        const q8_multi_args args, const block_q8_1 * __restrict__ xq, const uint32_t ne0, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    // the rows of the grouped matrices sit back to back; each wave resolves its own matrix
    const uint32_t grow = blockIdx.x * 4 + threadIdx.x / 64;
    const int      t    = grow >= args.start[2] ? 2 : (grow >= args.start[1] ? 1 : 0);
    const uint32_t row  = grow - args.start[t];
    const uint32_t ne1  = args.ne1[t];
    if (row >= ne1) {
        return;
    }
    const uint8_t * __restrict__ wbase = args.w[t];
    float * __restrict__ y = args.y[t];
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(wbase);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 32);
    const int lane = threadIdx.x % 64;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
    const uint32_t n_half = n_blocks * 2;
    if constexpr (ITERS > 0) {
        int4     w[ITERS];
        uint16_t db[ITERS];
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const uint32_t hb = lane + j * 64;
            const uint32_t sb = (hb < n_half ? hb : 0) >> 1, half = hb & 1;
            w[j]  = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
            db[j] = d_plane[(size_t) row * nsp + sb];
        }
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const uint32_t hb = lane + j * 64;
            if (hb >= n_half) {
                break;
            }
            const uint32_t sb = hb >> 1, half = hb & 1;
            const float    dw = __half2float(*reinterpret_cast<const __half *>(&db[j]));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
                const int4 a = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
                int idot = 0;
                idot = ggml_cuda_dp4a(w[j].x, a.x, idot); idot = ggml_cuda_dp4a(w[j].y, a.y, idot);
                idot = ggml_cuda_dp4a(w[j].z, a.z, idot); idot = ggml_cuda_dp4a(w[j].w, a.w, idot);
                acc[c] += dw * __low2float(xb->ds) * (float) idot;
            }
        }
    } else
    for (uint32_t hb = lane; hb < n_half; hb += 64) {
        const uint32_t sb   = hb >> 1;
        const uint32_t half = hb & 1;
        const int4 w = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
        const uint16_t db = d_plane[(size_t) row * nsp + sb];
        const float    dw = __half2float(*reinterpret_cast<const __half *>(&db));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
            const int4 a = *reinterpret_cast<const int4 *>(reinterpret_cast<const int *>(xb->qs) + half * 4);
            int idot = 0;
            idot = ggml_cuda_dp4a(w.x, a.x, idot); idot = ggml_cuda_dp4a(w.y, a.y, idot);
            idot = ggml_cuda_dp4a(w.z, a.z, idot); idot = ggml_cuda_dp4a(w.w, a.w, idot);
            acc[c] += dw * __low2float(xb->ds) * (float) idot;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<64>(acc[c]);
        if (lane == 0) {
            y[(size_t) c * ne1 + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(args, xq, ne0, x_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Dense Q8_0 with NC = 2..8 activation columns, LDS-staged (from reinstinct's small-batch matvec,
// crossport R2): the activation chunk of 32 sub-blocks is staged in LDS once per 256-thread block and
// each lane holds ROWS rows' weight halves, so an activation half is read from L2 once per 4*ROWS
// rows instead of once per row (the _nc kernels above re-read it NC times per weight half through
// L1). Rows of the grouped matrices sit back to back (q8_multi_args); a wave's ROWS rows never
// straddle a matrix (the launcher requires ne1 % ROWS == 0). Per (row, column) the lane sums run in
// the same order as mul_mat_vec_q8_0_repacked_nc, so results are identical.
// NC > 4 is processed in column groups of 4: each group stages and reduces on its own, capping the
// live accumulator count and the LDS footprint (the extra passes re-read the weight halves, mostly
// as L2 hits); the per (row, column) K-chunk order is unchanged, so results stay identical.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
template <int NC, int ROWS, int GC = (NC <= 5 ? NC : 4)>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_lds_nc(
        const q8_multi_args args, const block_q8_1 * __restrict__ xq, const uint32_t ne0, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    __shared__ int4  sxq[GC][32][2];
    __shared__ float sxd[GC][32];
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const uint32_t grow0 = blockIdx.x * (4 * ROWS) + wave * ROWS;
    const int      t     = grow0 >= args.start[2] ? 2 : (grow0 >= args.start[1] ? 1 : 0);
    const uint32_t row0  = grow0 - args.start[t];
    const uint32_t ne1   = args.ne1[t];
    const bool wave_ok   = row0 + ROWS <= ne1; // an idle wave still joins the barriers
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t nsp = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      * qs_int  = reinterpret_cast<const int *>(args.w[t]);
    const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(args.w[t] + (size_t) ne1 * nsp * 32);
    const uint32_t n_half = n_blocks * 2;

    for (int c0 = 0; c0 < NC; c0 += GC) {
        float acc[ROWS][GC];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int lc = 0; lc < GC; ++lc) {
                acc[r][lc] = 0.0f;
            }
        }

        for (uint32_t h0 = 0; h0 < n_half; h0 += 64) {
            const uint32_t sb0 = h0 >> 1;
            __syncthreads();
            for (int e = threadIdx.x; e < GC * 32; e += 256) {
                const int lc = e / 32, l = e % 32;
                const int c = c0 + lc;
                const uint32_t sb = sb0 + l;
                if (c < NC && sb < n_blocks) {
                    const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
                    const int4 * q = reinterpret_cast<const int4 *>(xb->qs);
                    sxq[lc][l][0] = q[0];
                    sxq[lc][l][1] = q[1];
                    sxd[lc][l]    = __low2float(xb->ds);
                }
            }
            __syncthreads();
            const uint32_t hb = h0 + lane;
            if (wave_ok && hb < n_half) {
                const uint32_t sb = hb >> 1, half = hb & 1;
                const int l = lane >> 1;
                int4  w[ROWS];
                float dw[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint32_t row = row0 + r;
                    w[r] = *reinterpret_cast<const int4 *>(qs_int + ((size_t) row * nsp + sb) * 8 + half * 4);
                    const uint16_t db = d_plane[(size_t) row * nsp + sb];
                    dw[r] = __half2float(*reinterpret_cast<const __half *>(&db));
                }
#pragma unroll
                for (int lc = 0; lc < GC; ++lc) {
                    if (c0 + lc < NC) {
                        const int4  a  = sxq[lc][l][half];
                        const float dx = sxd[lc][l];
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            int idot = 0;
                            idot = ggml_cuda_dp4a(w[r].x, a.x, idot); idot = ggml_cuda_dp4a(w[r].y, a.y, idot);
                            idot = ggml_cuda_dp4a(w[r].z, a.z, idot); idot = ggml_cuda_dp4a(w[r].w, a.w, idot);
                            acc[r][lc] += dw[r] * dx * (float) idot;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int lc = 0; lc < GC; ++lc) {
                if (c0 + lc < NC) {
                    const float v = warp_reduce_sum<64>(acc[r][lc]);
                    if (wave_ok && lane == 0) {
                        args.y[t][(size_t) (c0 + lc) * ne1 + row0 + r] = v;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(args, xq, ne0, x_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template <int NC>
static void launch_q8_lds_nc(const q8_multi_args & args, const uint32_t rows, const block_q8_1 * xq,
        const uint32_t ne0, const uint32_t x_stride, cudaStream_t stream) {
    const dim3 grid((rows + 15) / 16);
    mul_mat_vec_q8_0_repacked_lds_nc<NC, 4><<<grid, 256, 0, stream>>>(args, xq, ne0, x_stride);
}

// Wide Q8_0 batch (dense or grouped): keep 5-16 columns in one weight pass (one column group).
template <int NC>
static void launch_q8_lds_nc_wide(const q8_multi_args & args, const uint32_t rows, const block_q8_1 * xq,
        const uint32_t ne0, const uint32_t x_stride, cudaStream_t stream) {
    const dim3 grid((rows + 7) / 8);
    mul_mat_vec_q8_0_repacked_lds_nc<NC, 2, NC><<<grid, 256, 0, stream>>>(args, xq, ne0, x_stride);
}

static bool q8_lds_nc_wide_dispatch(const q8_multi_args & args, const uint32_t rows, const block_q8_1 * xq,
        const int64_t ne11, const uint32_t ne0, const uint32_t x_stride, cudaStream_t stream) {
    static const bool disabled = getenv("GGML_CUDA_NO_Q8_NC_CHUNK") != nullptr;
    if (disabled) {
        return false;
    }
    for (int i = 0; i < 3; i++) {
        if (args.start[i] != UINT32_MAX && (args.ne1[i] % 2 != 0 || args.start[i] % 2 != 0)) {
            return false;
        }
    }
    switch (ne11) {
        case  5: launch_q8_lds_nc_wide< 5>(args, rows, xq, ne0, x_stride, stream); break;
        case  6: launch_q8_lds_nc_wide< 6>(args, rows, xq, ne0, x_stride, stream); break;
        case  7: launch_q8_lds_nc_wide< 7>(args, rows, xq, ne0, x_stride, stream); break;
        case  8: launch_q8_lds_nc_wide< 8>(args, rows, xq, ne0, x_stride, stream); break;
        case  9: launch_q8_lds_nc_wide< 9>(args, rows, xq, ne0, x_stride, stream); break;
        case 10: launch_q8_lds_nc_wide<10>(args, rows, xq, ne0, x_stride, stream); break;
        case 11: launch_q8_lds_nc_wide<11>(args, rows, xq, ne0, x_stride, stream); break;
        case 12: launch_q8_lds_nc_wide<12>(args, rows, xq, ne0, x_stride, stream); break;
        case 13: launch_q8_lds_nc_wide<13>(args, rows, xq, ne0, x_stride, stream); break;
        case 14: launch_q8_lds_nc_wide<14>(args, rows, xq, ne0, x_stride, stream); break;
        case 15: launch_q8_lds_nc_wide<15>(args, rows, xq, ne0, x_stride, stream); break;
        case 16: launch_q8_lds_nc_wide<16>(args, rows, xq, ne0, x_stride, stream); break;
        default: return false;
    }
    return true;
}

static bool q8_lds_nc_dispatch(const q8_multi_args & args, const uint32_t rows, const block_q8_1 * xq,
        const int64_t ne11, const uint32_t ne0, const uint32_t x_stride, cudaStream_t stream) {
    static const bool disabled = getenv("GGML_CUDA_NO_Q8_LDS_NC") != nullptr;
    // at 2-3 columns the per-row _nc kernels are already near weight-once (and have 4x the blocks);
    // the staged kernel wins from 4 columns up (Flash-Next pp6: 13.5 -> 10.7 ms of Q8_0 per step)
    if (disabled || ne11 < 4 || ne11 > 8) {
        return false;
    }
    for (int i = 0; i < 3; i++) {
        if (args.start[i] != UINT32_MAX && args.ne1[i] % 4 != 0) {
            return false;
        }
    }
    switch (ne11) {
        case 2: launch_q8_lds_nc<2>(args, rows, xq, ne0, x_stride, stream); break;
        case 3: launch_q8_lds_nc<3>(args, rows, xq, ne0, x_stride, stream); break;
        case 4: launch_q8_lds_nc<4>(args, rows, xq, ne0, x_stride, stream); break;
        case 5: launch_q8_lds_nc<5>(args, rows, xq, ne0, x_stride, stream); break;
        case 6: launch_q8_lds_nc<6>(args, rows, xq, ne0, x_stride, stream); break;
        case 7: launch_q8_lds_nc<7>(args, rows, xq, ne0, x_stride, stream); break;
        default: launch_q8_lds_nc<8>(args, rows, xq, ne0, x_stride, stream); break;
    }
    return true;
}

// Dense Q8_0 with NC = 2..4 columns: the whole activation sits in LDS, loaded once per block,
// and the blocks loop over the rows. A wave issues all weight loads of its row before the dots; PF also
// keeps the next row's loads in flight during the dots. The _nc kernels read the activation through L1,
// where the weight stream evicts it, so each column cost one more L2 read of it per row. Per (row, column)
// the sums run in the order of mul_mat_vec_q8_0_repacked_nc, so the results are the same.
// Ported from furnace gfx906-perf 01f700b37 + 013ad9e02 (sixvolts + Claude Opus 5.5).
template <int NC, int ITERS, int WAVES, bool PF>
static __global__ void __launch_bounds__(64 * WAVES) mul_mat_vec_q8_0_repacked_lds_rows(
        const q8_multi_args args, const block_q8_1 * __restrict__ xq, const uint32_t ne0, const uint32_t x_stride,
        const uint32_t rows) {
#if defined(GGML_USE_HIP) && defined(GCN)
    extern __shared__ int4 lds_rows_smem[];
    const uint32_t n_blocks = ne0 >> 5;
    const uint32_t n_half   = n_blocks * 2;
    int4  * sx = lds_rows_smem;                                     // [NC][n_half]
    float * sd = reinterpret_cast<float *>(lds_rows_smem + NC * n_half); // [NC][n_blocks]
    for (uint32_t e = threadIdx.x; e < NC * n_half; e += 64 * WAVES) {
        const uint32_t c = e / n_half, hb = e % n_half;
        const block_q8_1 * xb = xq + (size_t) c * x_stride + (hb >> 1);
        sx[e] = reinterpret_cast<const int4 *>(xb->qs)[hb & 1];
        if ((hb & 1) == 0) {
            sd[c * n_blocks + (hb >> 1)] = __low2float(xb->ds);
        }
    }
    __syncthreads();
    const uint32_t nsp  = ((n_blocks & (n_blocks - 1u)) == 0u) ? (n_blocks + 1u) : n_blocks;
    const int      lane = threadIdx.x % 64;
    const uint32_t step = gridDim.x * WAVES;

    int4     w[ITERS];
    uint16_t db[ITERS];
    auto load = [&](const uint32_t grow) {
        const uint32_t g = grow < rows ? grow : 0;
        const int      t = g >= args.start[2] ? 2 : (g >= args.start[1] ? 1 : 0);
        const uint32_t r = g - args.start[t];
        const int      * qs_int  = reinterpret_cast<const int *>(args.w[t]);
        const uint16_t * d_plane = reinterpret_cast<const uint16_t *>(args.w[t] + (size_t) args.ne1[t] * nsp * 32);
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const uint32_t hb = lane + j * 64;
            const uint32_t sb = (hb < n_half ? hb : 0) >> 1, half = hb & 1;
            w[j]  = *reinterpret_cast<const int4 *>(qs_int + ((size_t) r * nsp + sb) * 8 + half * 4);
            db[j] = d_plane[(size_t) r * nsp + sb];
        }
    };
    uint32_t grow = blockIdx.x * WAVES + threadIdx.x / 64;
    if constexpr (PF) {
        load(grow);
    }
    for (; grow < rows; grow += step) {
        if constexpr (!PF) {
            load(grow);
        }
        int4     wc[ITERS];
        uint16_t dc[ITERS];
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            wc[j] = w[j];
            dc[j] = db[j];
        }
        if constexpr (PF) {
            if (grow + step < rows) {
                load(grow + step);
            }
        }
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[c] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            const uint32_t hb = lane + j * 64;
            if (hb >= n_half) {
                break;
            }
            const uint32_t sb = hb >> 1;
            const float    dw = __half2float(*reinterpret_cast<const __half *>(&dc[j]));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 a = sx[c * n_half + hb];
                int idot = 0;
                idot = ggml_cuda_dp4a(wc[j].x, a.x, idot); idot = ggml_cuda_dp4a(wc[j].y, a.y, idot);
                idot = ggml_cuda_dp4a(wc[j].z, a.z, idot); idot = ggml_cuda_dp4a(wc[j].w, a.w, idot);
                acc[c] += dw * sd[c * n_blocks + sb] * (float) idot;
            }
        }
        const int      t = grow >= args.start[2] ? 2 : (grow >= args.start[1] ? 1 : 0);
        const uint32_t r = grow - args.start[t];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_reduce_sum<64>(acc[c]);
            if (lane == 0) {
                args.y[t][(size_t) c * args.ne1[t] + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(args, xq, ne0, x_stride, rows);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template <int NC, int ITERS>
static void launch_q8_lds_rows(const q8_multi_args & args, const uint32_t rows, const block_q8_1 * xq,
        const uint32_t ne0, const uint32_t x_stride, const size_t lds, const int nsm, cudaStream_t stream) {
    // tuned on 4x MI50 (standalone A/B): 4 waves per block up to K = 4096, 8 above (LDS per CU); prefetch
    // at 2..3 columns on 4-wave blocks and at 4 columns on 8-wave blocks (K = 6144: 48 vs 54 us, although
    // it leaves 2 waves per SIMD)
    constexpr int  WAVES = ITERS > 4 ? 8 : 4;
    constexpr bool PF    = WAVES == 4 ? NC <= 3 : NC >= 4;
    auto kernel = mul_mat_vec_q8_0_repacked_lds_rows<NC, ITERS, WAVES, PF>;
    // whole rounds of resident blocks (registers and LDS limit residency to 1..6 blocks per CU): one round, two from
    // 64K rows (2560 x 10240 at 2-4 columns: 91 -> 72 us with one round; the LM head, 248320 rows: 1140 vs 1351 us
    // with two). GGML_CUDA_Q8_LDS_ROWS_ROUNDS=n forces n
    static const int rounds_env = getenv("GGML_CUDA_Q8_LDS_ROWS_ROUNDS") ? atoi(getenv("GGML_CUDA_Q8_LDS_ROWS_ROUNDS")) : 0;
    const int rounds = rounds_env > 0 ? rounds_env : (rows >= 65536 ? 2 : 1);
    static int per_cu[GGML_CUDA_MAX_DEVICES][64] = {};
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    const int lds_kb = (int) std::min<size_t>(63, lds / 1024);
    if (per_cu[device][lds_kb] == 0) {
        int n = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, 64 * WAVES, (lds_kb + 1) * 1024));
        per_cu[device][lds_kb] = std::max(n, 1);
    }
    const uint32_t grid = std::min<uint32_t>((rows + WAVES - 1) / WAVES, (uint32_t) (nsm * per_cu[device][lds_kb] * rounds));
    kernel<<<grid, 64 * WAVES, lds, stream>>>(args, xq, ne0, x_stride, rows);
}

static bool q8_lds_rows_dispatch(const q8_multi_args & args, const uint32_t rows, const block_q8_1 * xq,
        const int64_t ne11, const uint32_t ne0, const uint32_t x_stride, cudaStream_t stream) {
    static const bool disabled = getenv("GGML_CUDA_NO_Q8_LDS_ROWS") != nullptr;
    const uint32_t n_blocks = ne0 / 32;
    const int      iters    = (int) ((2 * n_blocks + 63) / 64);
    const size_t   lds      = (size_t) ne11 * n_blocks * (2 * sizeof(int4) + sizeof(float));
    if (disabled || ne11 < 2 || ne11 > 4 || iters < 2 || iters > 6 || lds > 32768 || rows < 2048) {
        return false;
    }
    // 3 columns on 4-wave blocks: the _nc kernel is level or faster below ~6K rows (K = 2048..4096 at 2-4K rows)
    if (ne11 == 3 && iters <= 4 && rows < 6144) {
        return false;
    }
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    const int nsm = ggml_cuda_info().devices[device].nsm;
    auto launch = [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        switch (iters) {
            case 2:  launch_q8_lds_rows<NC, 2>(args, rows, xq, ne0, x_stride, lds, nsm, stream); break;
            case 3:  launch_q8_lds_rows<NC, 3>(args, rows, xq, ne0, x_stride, lds, nsm, stream); break;
            case 4:  launch_q8_lds_rows<NC, 4>(args, rows, xq, ne0, x_stride, lds, nsm, stream); break;
            case 5:  launch_q8_lds_rows<NC, 5>(args, rows, xq, ne0, x_stride, lds, nsm, stream); break;
            default: launch_q8_lds_rows<NC, 6>(args, rows, xq, ne0, x_stride, lds, nsm, stream); break;
        }
    };
    switch (ne11) {
        case 2:  launch(std::integral_constant<int, 2>{}); break;
        case 3:  launch(std::integral_constant<int, 3>{}); break;
        default: launch(std::integral_constant<int, 4>{}); break;
    }
    return true;
}

// Dense repacked K-quant matvec for NC = 2..8 activation columns (spec-decode verify,
// short prompt chunks). Before this, ne11 >= 2 went to the int8 MMQ tile GEMM, whose
// 64-wide N tile made a 2-token batch cost about as much as a 64-token one (~6x a decode
// step on dense Q4_K/Q5_K/Q6_K models). Each wave decodes its ROWS weight sub-blocks once
// and dots them against every column; per (row, column) the lane sums run in the same
// order as the ne11 == 1 kernels, so each column matches a single-column launch exactly.
// Ported from furnace gfx906-perf 0934af928 (sixvolts + Claude Opus 5.5).

void repack_gcn_q8_col(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        uint32_t ne00, uint32_t ne01, cudaStream_t stream) {
    if (ne00 == 320) {
        mul_mat_vec_q8_0_repacked_flat<10><<<(ne01 + 24) / 25, 256, 0, stream>>>(w, xq, dst_d, ne01);
        return;
    }
    if (ne00 <= 1024) {
        launch_mul_mat_vec_q8_0_repacked_seg<false>(w, xq, dst_d, ne00, ne01, 1, nullptr, 0, 0, 0, stream);
        return;
    }
    if (ne01 <= 1024 && ne00 >= 4096) {
        mul_mat_vec_q8_0_repacked_splitk<<<ne01, 256, 0, stream>>>(w, xq, dst_d, ne00, ne01);
        return;
    }
    if (ne01 >= 512 && ne00 % 2048 == 0 && ne00 <= 8192) {
        static const char q8_rowu_mode = getenv("GGML_CUDA_Q8_ROWU") ? getenv("GGML_CUDA_Q8_ROWU")[0] : 'd';
        if (q8_rowu_mode == 'r' || (q8_rowu_mode == 'd' && ne00 == 4096)) {
            mul_mat_vec_q8_0_repacked<2, 1, false, false><<<(ne01 + 1) / 2, 64, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            return;
        }
        if (q8_rowu_mode == 'a' || (q8_rowu_mode == 'd' && ne00 == 6144)) {
            switch (ne00 / 1024) {
                case 2:  mul_mat_vec_q8_0_repacked_rowu<2, 64><<<ne01, 64, 0, stream>>>(w, xq, dst_d, ne00, ne01); break;
                case 4:  mul_mat_vec_q8_0_repacked_rowu<4, 64><<<ne01, 64, 0, stream>>>(w, xq, dst_d, ne00, ne01); break;
                case 6:  mul_mat_vec_q8_0_repacked_rowu<6, 64><<<ne01, 64, 0, stream>>>(w, xq, dst_d, ne00, ne01); break;
                default: mul_mat_vec_q8_0_repacked_rowu<8, 64><<<ne01, 64, 0, stream>>>(w, xq, dst_d, ne00, ne01); break;
            }
            return;
        }
    }
    if (ne01 >= 512) {
        const dim3 grid(ne01, 1, 1);
        static const bool q8_hoist = getenv("GGML_CUDA_Q8_HOIST") != nullptr;
        if (!q8_hoist || ne00 > 3072) {
            mul_mat_vec_q8_0_repacked<1, 1, false, false><<<grid, 64, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
            return;
        }
        mul_mat_vec_q8_0_repacked<1, 1, false><<<grid, 64, 0, stream>>>(
            w, xq, dst_d, ne00, ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
        return;
    }
    const dim3 grid((ne01 + 7) / 8, 1, 1);
    static const bool q8_hoist2 = getenv("GGML_CUDA_Q8_HOIST") != nullptr;
    if (!q8_hoist2 || ne00 > 3072) {
        mul_mat_vec_q8_0_repacked<2, 4, false, false><<<grid, 256, 0, stream>>>(
            w, xq, dst_d, ne00, ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
        return;
    }
    mul_mat_vec_q8_0_repacked<2, 4, false><<<grid, 256, 0, stream>>>(
        w, xq, dst_d, ne00, ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
}

void repack_gcn_q8_id_col(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        uint32_t ne00, uint32_t ne01, uint32_t ne02, uint32_t n_assign,
        const int32_t * ids_d, size_t expert_stride, uint32_t xs_eff, uint32_t dst_s1, cudaStream_t stream) {
    if (ne00 <= 1024) {
        launch_mul_mat_vec_q8_0_repacked_seg<true>(w, xq, dst_d, ne00, ne01, n_assign,
            ids_d, expert_stride, xs_eff, dst_s1, stream);
        return;
    }
    if (ne01 >= 4096) {
        const dim3 grid(ne01, n_assign, 1);
        mul_mat_vec_q8_0_repacked<1, 1, true><<<grid, 64, 0, stream>>>(
            w, xq, dst_d, ne00, ne01, ids_d, nullptr, nullptr, ne02, expert_stride, xs_eff, dst_s1);
    } else {
        const dim3 grid((ne01 + 7) / 8, n_assign, 1);
        mul_mat_vec_q8_0_repacked<2, 4, true><<<grid, 256, 0, stream>>>(
            w, xq, dst_d, ne00, ne01, ids_d, nullptr, nullptr, ne02, expert_stride, xs_eff, dst_s1);
    }
}

bool repack_gcn_q8_dense_slice(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream) {
    static const bool no_nc = getenv("GGML_CUDA_NO_Q8_NC") != nullptr;
    static const bool no_chunk = getenv("GGML_CUDA_NO_Q8_NC_CHUNK") != nullptr;
    if (!no_chunk && !no_nc && ne11 > 8 && ne11 <= 32 && ne00 * ne01 <= (int64_t) 64 << 20 &&
            ne01 % 4 == 0 && ne00 / 32 > 32) {
        if (ne11 <= 16) {
            q8_multi_args one = {};
            one.w[0] = w; one.y[0] = dst_d; one.ne1[0] = (uint32_t) ne01;
            one.start[0] = 0; one.start[1] = UINT32_MAX; one.start[2] = UINT32_MAX;
            if (q8_lds_nc_wide_dispatch(one, (uint32_t) ne01, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
                return true;
            }
        }
        for (int64_t c0 = 0; c0 < ne11; c0 += 8) {
            const int64_t nc = ne11 - c0 >= 8 ? 8 : ne11 - c0;
            if (nc >= 4) {
                q8_multi_args one = {};
                one.w[0] = w; one.y[0] = dst_d + c0 * ne01; one.ne1[0] = (uint32_t) ne01;
                one.start[0] = 0; one.start[1] = UINT32_MAX; one.start[2] = UINT32_MAX;
                if (q8_lds_nc_dispatch(one, (uint32_t) ne01, xq + c0 * x_stride, nc, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
                    continue;
                }
            }
            if (!repack_gcn_q8_dense_slice(w, xq + c0 * x_stride, dst_d + c0 * ne01, ne00, ne01, nc, x_stride, stream)) {
                for (int64_t j = 0; j < nc; j++) {
                    repack_gcn_q8_col(w, xq + (c0 + j) * x_stride, dst_d + (c0 + j) * ne01,
                        (uint32_t) ne00, (uint32_t) ne01, stream);
                }
            }
        }
        return true;
    }
    if (!no_nc && ne11 >= 2 && ne11 <= 16) {
        const int64_t nb = ne00 / 32;
        auto launch = [&](auto nc) {
            constexpr int NC = decltype(nc)::value;
            if (ne01 <= 1024 && ne00 >= 4096) {
                mul_mat_vec_q8_0_repacked_splitk_nc<NC><<<ne01, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride);
            } else if (nb <= 32) {
                const int64_t R = 256 / nb;
                mul_mat_vec_q8_0_repacked_flat_nc<NC><<<(ne01 + R - 1) / R, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride);
            } else {
                q8_multi_args one = {};
                one.w[0] = w; one.y[0] = dst_d; one.ne1[0] = (uint32_t) ne01;
                one.start[0] = 0; one.start[1] = UINT32_MAX; one.start[2] = UINT32_MAX;
                if (q8_lds_nc_wide_dispatch(one, (uint32_t) ne01, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
                    return;
                }
                if (q8_lds_rows_dispatch(one, (uint32_t) ne01, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
                    return;
                }
                if (q8_lds_nc_dispatch(one, (uint32_t) ne01, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
                    return;
                }
                static const bool no_ncu = getenv("GGML_CUDA_NO_Q8_NCU") != nullptr;
                const int64_t n_it = no_ncu ? 0 : (2*nb + 63) / 64;
                const dim3 grid((ne01 + 3) / 4);
                switch (n_it) {
                    case 3:  mul_mat_vec_q8_0_repacked_nc<NC, 3><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
                    case 4:  mul_mat_vec_q8_0_repacked_nc<NC, 4><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
                    case 6:  mul_mat_vec_q8_0_repacked_nc<NC, 6><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
                    default: mul_mat_vec_q8_0_repacked_nc<NC, 0><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
                }
            }
        };
        switch (ne11) {
            case 2:  launch(std::integral_constant<int, 2>{}); break;
            case 3:  launch(std::integral_constant<int, 3>{}); break;
            case 4:  launch(std::integral_constant<int, 4>{}); break;
            case 5:  launch(std::integral_constant<int, 5>{}); break;
            case 6:  launch(std::integral_constant<int, 6>{}); break;
            case 7:  launch(std::integral_constant<int, 7>{}); break;
            case 8:  launch(std::integral_constant<int, 8>{}); break;
            case 9:  launch(std::integral_constant<int, 9>{}); break;
            case 10: launch(std::integral_constant<int, 10>{}); break;
            case 11: launch(std::integral_constant<int, 11>{}); break;
            case 12: launch(std::integral_constant<int, 12>{}); break;
            case 13: launch(std::integral_constant<int, 13>{}); break;
            case 14: launch(std::integral_constant<int, 14>{}); break;
            case 15: launch(std::integral_constant<int, 15>{}); break;
            default: launch(std::integral_constant<int, 16>{}); break;
        }
        return true;
    }
    if (ne11 == 1) {
        repack_gcn_q8_col(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, stream);
        return true;
    }
    return false;
}
void ggml_cuda_mul_mat_repacked_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n) {
    GGML_ASSERT(n >= 2 && n <= 3);
    const ggml_tensor * src1 = mms[0]->src[1];
    const int64_t ne00 = mms[0]->src[0]->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const block_q8_1 * xq = repack_quantize_x(ctx, src1, ne10_padded, src1_q8_1, stream);
    q8_multi_args args = {};
    uint32_t rows = 0;
    for (int i = 0; i < 3; i++) {
        args.start[i] = rows;
        if (i < n) {
            args.w[i]   = (const uint8_t *) mms[i]->src[0]->data;
            args.y[i]   = (float *) mms[i]->data;
            args.ne1[i] = (uint32_t) mms[i]->src[0]->ne[1];
            rows += args.ne1[i];
        } else {
            args.start[i] = UINT32_MAX;
        }
    }
    const int64_t ne11 = src1->ne[1];
    if (ne11 == 1) {
        // loads-first variant (ported from furnace 69db7bf5d): same arithmetic
        static const bool no_unroll = getenv("GGML_CUDA_NO_Q8_MULTI_UNROLL") != nullptr;
        const int64_t iters = (ne00 / 16 + 63) / 64; // half sub-blocks per lane
        if (!no_unroll && iters >= 1 && iters <= 4) {
            switch (iters) {
                case 1:  mul_mat_vec_q8_0_repacked_multi_u<1><<<rows, 64, 0, stream>>>(args, xq, (uint32_t) ne00); break;
                case 2:  mul_mat_vec_q8_0_repacked_multi_u<2><<<rows, 64, 0, stream>>>(args, xq, (uint32_t) ne00); break;
                case 3:  mul_mat_vec_q8_0_repacked_multi_u<3><<<rows, 64, 0, stream>>>(args, xq, (uint32_t) ne00); break;
                default: mul_mat_vec_q8_0_repacked_multi_u<4><<<rows, 64, 0, stream>>>(args, xq, (uint32_t) ne00); break;
            }
        } else {
            mul_mat_vec_q8_0_repacked_multi<<<rows, 64, 0, stream>>>(args, xq, (uint32_t) ne00);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // several columns (speculative verify, several sequences): the nc kernel over the grouped rows
    const int64_t x_stride = ne10_padded / QK8_1;
    if (q8_lds_rows_dispatch(args, rows, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (ne11 >= 5 && ne11 <= 16 && ne00 / 32 > 32 &&
            q8_lds_nc_wide_dispatch(args, rows, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (q8_lds_nc_dispatch(args, rows, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int64_t n_it     = (2*(ne00/32) + 63) / 64;
    const dim3 grid((rows + 3) / 4);
    auto launch = [&](auto nc) {
        constexpr int NC = decltype(nc)::value;
        if (n_it == 3) {
            mul_mat_vec_q8_0_repacked_multi_nc<NC, 3><<<grid, 256, 0, stream>>>(args, xq, (uint32_t) ne00, (uint32_t) x_stride);
        } else {
            mul_mat_vec_q8_0_repacked_multi_nc<NC, 0><<<grid, 256, 0, stream>>>(args, xq, (uint32_t) ne00, (uint32_t) x_stride);
        }
    };
    switch (ne11) {
        case 2:  launch(std::integral_constant<int, 2>{}); break;
        case 3:  launch(std::integral_constant<int, 3>{}); break;
        case 4:  launch(std::integral_constant<int, 4>{}); break;
        case 5:  launch(std::integral_constant<int, 5>{}); break;
        case 6:  launch(std::integral_constant<int, 6>{}); break;
        case 7:  launch(std::integral_constant<int, 7>{}); break;
        case 8:  launch(std::integral_constant<int, 8>{}); break;
        case 9:  launch(std::integral_constant<int, 9>{}); break;
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 11: launch(std::integral_constant<int, 11>{}); break;
        case 12: launch(std::integral_constant<int, 12>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 14: launch(std::integral_constant<int, 14>{}); break;
        case 15: launch(std::integral_constant<int, 15>{}); break;
        default: launch(std::integral_constant<int, 16>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
}
