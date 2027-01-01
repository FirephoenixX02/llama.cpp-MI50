#include "repack-gcn-common.cuh"

// MMQ activation block as staged in LDS: 40 B with qs 8 B-aligned (crossport finding: the 36 B
// block_q8_1 leaves qs 4 B-aligned, so every activation word read split into b32 pairs; with 5
// blocks per token row the 200 B row stride also keeps b64 reads conflict-free) and the scales
// already widened, one conversion per block at staging instead of per inner-loop iteration.
// Ported from furnace gfx906-perf ae7fdb2d7 (sixvolts + Claude Fable 5.1).
struct __align__(8) mmq_x8 {
    float  d;
    float  s;
    int8_t qs[32];
};
static_assert(sizeof(mmq_x8) == 40, "mmq_x8 is 40 bytes");
static __device__ __forceinline__ void mmq_x8_stage(mmq_x8 & dst, const block_q8_1 & src) {
    dst.d = __low2float(src.ds);
    dst.s = __high2float(src.ds);
    const int * q = reinterpret_cast<const int *>(src.qs);
    int * o = reinterpret_cast<int *>(dst.qs);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        o[j] = q[j];
    }
}

// int8 MMQ tile GEMM straight from the repacked planes (prefill path).
// Y[tok, row] = Xq8[tok, :] . W[row, :] without dequantizing W.
//
// A workgroup (256 threads as a 16x16 grid) computes a BM x BN output
// tile (BM = 64 weight rows, BN = 64 tokens), walking the contraction
// in BK = 4 sub-block chunks staged through LDS. Thread (tx,ty) owns a
// strided 4x4 register micro-tile (rows ty, ty+16, ..., tokens tx,
// tx+16, ...) so a wavefront's 16 token reads land on 16 distinct LDS
// banks (block_q8_1 stride is 36 B = 9 words; gcd(9,32)=1).
//
// Tile shape carried from the production kernel in reinstinct, where a
// sweep (BK in {4,8}, TM/TN in {4,8}, occupancy 1/2) found 4x4 at
// occupancy 2 flat-optimal on gfx906.
#define MMQ_RP_BK 4
#define MMQ_RP_TM 4
#define MMQ_RP_TN 4
#define MMQ_RP_BM (16 * MMQ_RP_TM)
#define MMQ_RP_BN (16 * MMQ_RP_TN)
// MUL_MAT_ID instantiations (TN=1) are light enough for 4 waves/SIMD (64 VGPR cap)
#define MMQ_RP_OCC_ID 4

template <bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, HAS_IDS ? MMQ_RP_OCC_ID : 2) mmq_gemm_q4k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16);
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);

    __shared__ uint4      sW [MMQ_RP_BM][MMQ_RP_BK + 1];     // packed nibbles
    __shared__ float2     sWs[MMQ_RP_BM][MMQ_RP_BK + 1];     // (dsc, deff)
    __shared__ mmq_x8 sX [(16 * TN_)][MMQ_RP_BK + 1]; // int8 activations

    float acc[MMQ_RP_TM][TN_] = {};

    constexpr int LDW = MMQ_RP_BM * MMQ_RP_BK / 256; // tile elems per thread

    // activation row for this thread's sX slot, resolved once
    static_assert((16 * TN_) * MMQ_RP_BK <= 256, "sX staging assumes one slot per thread");
    const int xlr = t / MMQ_RP_BK, xlk = t % MMQ_RP_BK;
    const bool xstage = t < (16 * TN_) * MMQ_RP_BK;
    bool xval;
    uint32_t xoff; // block offset of the row in xq (32-bit: one VGPR)
    if constexpr (HAS_IDS) {
        const uint32_t a = a_base + xlr;
        xval = xstage && a < a_end;
        xoff = (xval ? (uint32_t) ids_src1[a] : 0u) * x_stride;
    } else {
        xval = xstage;
        xoff = 0; // dense: resolved per iteration (hoisting it costs VGPRs)
    }

    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
#pragma unroll
        for (int i = 0; i < LDW; i++) {
            const int e  = t + i * 256;
            const int lr = e / MMQ_RP_BK, lk = e % MMQ_RP_BK;
            const uint32_t wrow = row0 + lr;
            const uint32_t sb   = sb0 + lk;
            if (wrow < ne1 && sb < n_sub) {
                sW[lr][lk] = nib[(size_t) wrow * nsp + sb];
                const uint16_t sm = smp[(size_t) wrow * nsp + sb];
                const uint32_t dd = ddp[(size_t) wrow * n_super + (sb >> 3)];
                const uint16_t d_bits    = (uint16_t)(dd & 0xFFFF);
                const uint16_t dmin_bits = (uint16_t)(dd >> 16);
                sWs[lr][lk] = make_float2(
                    __half2float(*reinterpret_cast<const __half *>(&d_bits))
                        * (float)(sm & 0xFFu),
                    __half2float(*reinterpret_cast<const __half *>(&dmin_bits))
                        * (float)(sm >> 8));
            } else {
                sWs[lr][lk] = make_float2(0.0f, 0.0f);
            }
        }
        if (xstage) {
            if constexpr (!HAS_IDS) {
                xval = tok0 + xlr < n_tok;
            }
            if (xval && sb0 + xlk < n_sub) {
                if constexpr (HAS_IDS) {
                    mmq_x8_stage(sX[xlr][xlk], xq[xoff + sb0 + xlk]);
                } else {
                    mmq_x8_stage(sX[xlr][xlk], xq[(size_t) (tok0 + xlr) * x_stride + sb0 + xlk]);
                }
            } else {
                sX[xlr][xlk].d = 0.0f; sX[xlr][xlk].s = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
            uint4 wq[MMQ_RP_TM];
            float dsc[MMQ_RP_TM], deff[MMQ_RP_TM];
#pragma unroll
            for (int r = 0; r < MMQ_RP_TM; r++) {
                wq[r] = sW[ty + r * 16][kk];
                const float2 s = sWs[ty + r * 16][kk];
                dsc[r]  = s.x;
                deff[r] = s.y;
            }
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const mmq_x8 * xb = &sX[tx + n * 16][kk];
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                const float dx = xb->d;
                const float sx = xb->s;
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const uint32_t qa[4] = { wq[r].x, wq[r].y, wq[r].z, wq[r].w };
                    int idot = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot = ggml_cuda_dp4a((int)( qa[j]       & 0x0F0F0F0Fu), xq32[j],     idot);
                        idot = ggml_cuda_dp4a((int)((qa[j] >> 4) & 0x0F0F0F0Fu), xq32[j + 4], idot);
                    }
                    acc[r][n] += dsc[r] * dx * (float) idot - deff[r] * sx;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            } else {
                const uint32_t tok = tok0 + tx + n * 16;
                if (tok < n_tok) {
                    y[(size_t) tok * dst_s1 + row] = acc[r][n];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// MUL_MAT_ID variant of the Q4_K tile GEMM: one wave per workgroup,
// 64 rows x 16 assignments per tile. Lane l owns rows (l&15)+16i and
// assignments (l>>4)+4j, a 4x4 register tile, so each unpacked weight
// sub-block feeds 4 tokens and each token read feeds 4 rows. The next
// K chunk is prefetched into registers while the current one runs.
// Nibbles are split to int8 once at LDS staging instead of per dp4a.
template <int BK>
static __global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2, 2))) mmq_gemm_q4k_repacked_id_w1(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    static_assert(BK == 1 || BK == 2 || BK == 4, "BK must be a power of two <= 4");
    const int l  = threadIdx.x;
    const int rg = l & 15;
    const int tg = l >> 4;
    const uint32_t row0 = blockIdx.x * 64;
    if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
        return;
    }
    const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
    const uint32_t a_base = (uint32_t) expert_bounds[e] + (blockIdx.y - (uint32_t) tile_off[e]) * 16;
    const uint32_t a_end  = (uint32_t) expert_bounds[e + 1];
    wbase += e * expert_stride;

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 16);
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 2);

    constexpr int NW = BK; // weight (row, kk) items per lane
    __shared__ uint4  sW [64][2 * BK + 1]; // unpacked nibbles (lo, hi) per kk, padded rows
    __shared__ float2 sWs[64][BK];         // (dsc, deff)
    __shared__ uint4  sXq[16][2 * BK + 1]; // int8 activations, padded rows
    __shared__ float2 sXd[16][BK];         // (dx, sx)

    // token staging: lane l < 16*BK owns slot (l/BK, l%BK), row resolved once
    // (upper lanes and out-of-range slots alias a valid row: no extra traffic)
    const int xl = (l / BK) & 15;
    const int xk = l % BK;
    const uint32_t xa = min(a_base + xl, a_end - 1);
    const block_q8_1 * xrow = xq + (size_t) (uint32_t) ids_src1[xa] * x_stride;

    float acc[4][4] = {};

    // Prefetch loads are unconditional (indices clamped) so the compiler
    // keeps them in flight across the compute; out-of-range weight slots
    // get zero scales at staging. Out-of-range assignments stage a valid
    // row's (finite) data and are never written back.
    uint4 pw[NW]; uint16_t psm[NW]; uint32_t pdd[NW]; int px[9];
    auto gload = [&](uint32_t sb0) {
#pragma unroll
        for (int i = 0; i < NW; i++) {
            const int it = l + 64 * i;
            const uint32_t wrow = min(row0 + it / BK, ne1 - 1);
            const uint32_t sb   = min(sb0 + it % BK, n_sub - 1);
            pw[i]  = nib[(size_t) wrow * nsp + sb];
            psm[i] = smp[(size_t) wrow * nsp + sb];
            pdd[i] = ddp[(size_t) wrow * n_super + (sb >> 3)];
        }
        const int * src = reinterpret_cast<const int *>(xrow + min(sb0 + xk, n_sub - 1));
#pragma unroll
        for (int j = 0; j < 9; j++) {
            px[j] = src[j];
        }
    };
    auto lstore = [&](uint32_t sb0) {
#pragma unroll
        for (int i = 0; i < NW; i++) {
            const int it = l + 64 * i;
            const int lr = it / BK, lk = it % BK;
            sW[lr][2 * lk]     = make_uint4( pw[i].x       & 0x0F0F0F0Fu,  pw[i].y       & 0x0F0F0F0Fu,
                                              pw[i].z       & 0x0F0F0F0Fu,  pw[i].w       & 0x0F0F0F0Fu);
            sW[lr][2 * lk + 1] = make_uint4((pw[i].x >> 4) & 0x0F0F0F0Fu, (pw[i].y >> 4) & 0x0F0F0F0Fu,
                                             (pw[i].z >> 4) & 0x0F0F0F0Fu, (pw[i].w >> 4) & 0x0F0F0F0Fu);
            const uint16_t d_bits = (uint16_t)(pdd[i] & 0xFFFF), m_bits = (uint16_t)(pdd[i] >> 16);
            const bool ok = row0 + lr < ne1 && sb0 + lk < n_sub;
            sWs[lr][lk] = ok ? make_float2(
                __half2float(*reinterpret_cast<const __half *>(&d_bits)) * (float)(psm[i] & 0xFFu),
                __half2float(*reinterpret_cast<const __half *>(&m_bits)) * (float)(psm[i] >> 8))
                : make_float2(0.0f, 0.0f);
        }
        if (l < 16 * BK) {
            sXq[xl][2 * xk]     = make_uint4(px[1], px[2], px[3], px[4]);
            sXq[xl][2 * xk + 1] = make_uint4(px[5], px[6], px[7], px[8]);
            sXd[xl][xk] = __half22float2(*reinterpret_cast<const half2 *>(&px[0]));
        }
    };

    gload(0);
    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += BK) {
        __syncthreads();
        lstore(sb0);
        __syncthreads();
        gload(sb0 + BK); // clamped on the last step
#pragma unroll 1
        for (int kk = 0; kk < BK; kk++) {
            int   xv[4][8];
            float dx[4], sx[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint4 a = sXq[tg + 4 * j][2 * kk], b = sXq[tg + 4 * j][2 * kk + 1];
                xv[j][0] = a.x; xv[j][1] = a.y; xv[j][2] = a.z; xv[j][3] = a.w;
                xv[j][4] = b.x; xv[j][5] = b.y; xv[j][6] = b.z; xv[j][7] = b.w;
                const float2 d = sXd[tg + 4 * j][kk];
                dx[j] = d.x; sx[j] = d.y;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int lr = rg + 16 * i;
                const uint4  qa = sW[lr][2 * kk], qb = sW[lr][2 * kk + 1];
                const float2 s  = sWs[lr][kk];
                const int w8[8] = { (int) qa.x, (int) qa.y, (int) qa.z, (int) qa.w,
                                    (int) qb.x, (int) qb.y, (int) qb.z, (int) qb.w };
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int idot = 0;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        idot = ggml_cuda_dp4a(w8[k],     xv[j][k],     idot);
                        idot = ggml_cuda_dp4a(w8[k + 4], xv[j][k + 4], idot);
                    }
                    acc[i][j] += s.x * dx[j] * (float) idot - s.y * sx[j];
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t row = row0 + rg + 16 * i;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t a = a_base + tg + 4 * j;
            if (a < a_end) {
                y[(size_t) ids_dst[a] * dst_s1 + row] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q5_K MMQ - Q4_K's tiles; the qh plane is folded into int8 at LDS staging, as in the Q5_1 kernel.
template <bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, HAS_IDS ? MMQ_RP_OCC_ID : 2) mmq_gemm_q5k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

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

    // int8 weights per (row, sub-block), 5th bit folded in at staging (see the Q5_1 kernel)
    __shared__ __align__(16) int sW8[MMQ_RP_BM][MMQ_RP_BK * 8 + 4]; // 144 B rows: 2-way instead of 16-way bank conflicts (scale rows stay 16 B-aligned, unpadded)
    __shared__ float2     sWs [MMQ_RP_BM][MMQ_RP_BK + 1];
    __shared__ mmq_x8 sX  [(16 * TN_)][MMQ_RP_BK + 1];

    float acc[MMQ_RP_TM][TN_] = {};

    const int lr = t >> 2;
    const int lk = t & 3;

    // activation row for this thread's sX slot, resolved once
    const bool xstage = lr < (16 * TN_);
    bool xval;
    uint32_t xoff; // block offset of the row in xq (32-bit: one VGPR)
    if constexpr (HAS_IDS) {
        const uint32_t a = a_base + lr;
        xval = xstage && a < a_end;
        xoff = (xval ? (uint32_t) ids_src1[a] : 0u) * x_stride;
    } else {
        xval = xstage;
        xoff = 0; // dense: resolved per iteration (hoisting it costs VGPRs)
    }

    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
        const uint32_t sb   = sb0 + lk;
        const uint32_t wrow = row0 + lr;
        if (wrow < ne1 && sb < n_sub) {
            const uint4    q  = nib[(size_t) wrow * nsp + sb];
            const uint32_t qh = qhp[(size_t) wrow * nsp + sb];
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
            for (int j = 0; j < 4; j++) {
                sW8[lr][lk * 8 + j]     = (int) (( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j))     & 0xFu));
                sW8[lr][lk * 8 + 4 + j] = (int) (((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j + 4)) & 0xFu));
            }
            const uint16_t sm = smp[(size_t) wrow * nsp + sb];
            const uint32_t dd = ddp[(size_t) wrow * n_super + (sb >> 3)];
            const uint16_t d_bits    = (uint16_t)(dd & 0xFFFF);
            const uint16_t dmin_bits = (uint16_t)(dd >> 16);
            sWs[lr][lk] = make_float2(
                __half2float(*reinterpret_cast<const __half *>(&d_bits))    * (float)(sm & 0xFFu),
                __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm >> 8));
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                sW8[lr][lk * 8 + j] = 0;
            }
            sWs[lr][lk] = make_float2(0.0f, 0.0f);
        }
        if (xstage) {
            if constexpr (!HAS_IDS) {
                xval = tok0 + lr < n_tok;
            }
            if (xval && sb < n_sub) {
                if constexpr (HAS_IDS) {
                    mmq_x8_stage(sX[lr][lk], xq[xoff + sb]);
                } else {
                    mmq_x8_stage(sX[lr][lk], xq[(size_t) (tok0 + lr) * x_stride + sb]);
                }
            } else {
                sX[lr][lk].d = 0.0f; sX[lr][lk].s = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const mmq_x8 * xb = &sX[tx + n * 16][kk];
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                const float dx = xb->d;
                const float sx = xb->s;
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const int * w8 = &sW8[ty + r * 16][kk * 8];
                    int idot = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        idot = ggml_cuda_dp4a(w8[j], xq32[j], idot);
                    }
                    const float2 s = sWs[ty + r * 16][kk];
                    acc[r][n] += s.x * dx * (float) idot - s.y * sx;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            } else {
                const uint32_t tok = tok0 + tx + n * 16;
                if (tok < n_tok) {
                    y[(size_t) tok * dst_s1 + row] = acc[r][n];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q5_1 MMQ. The 5th bit is folded into int8 once while staging the weight tile in LDS: doing it
// per dp4a in the inner loop repeats the unpack for every token column and made the kernel
// ALU-bound, 1.5x slower than the canonical MMQ. x = d*q + m, so the min adds.
template <bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, HAS_IDS ? MMQ_RP_OCC_ID : 2) mmq_gemm_q5_1_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint32_t * qhp = reinterpret_cast<const uint32_t *>(wbase + (size_t) ne1 * nsp * 16);
    const half2    * dmp = reinterpret_cast<const half2 *>(wbase + (size_t) ne1 * nsp * 20);

    // int8 weights per (row, sub-block): [j] = weights 4j..4j+3, [4+j] = weights 16+4j..16+4j+3
    __shared__ __align__(16) int sW8[MMQ_RP_BM][MMQ_RP_BK * 8 + 4]; // 144 B rows: 2-way instead of 16-way bank conflicts
    __shared__ float2     sWs[MMQ_RP_BM][MMQ_RP_BK + 1];
    __shared__ mmq_x8 sX [(16 * TN_)][MMQ_RP_BK + 1];

    float acc[MMQ_RP_TM][TN_] = {};

    const int lr = t >> 2;
    const int lk = t & 3;

    // activation row for this thread's sX slot, resolved once
    const bool xstage = lr < (16 * TN_);
    bool xval;
    uint32_t xoff; // block offset of the row in xq (32-bit: one VGPR)
    if constexpr (HAS_IDS) {
        const uint32_t a = a_base + lr;
        xval = xstage && a < a_end;
        xoff = (xval ? (uint32_t) ids_src1[a] : 0u) * x_stride;
    } else {
        xval = xstage;
        xoff = 0; // dense: resolved per iteration (hoisting it costs VGPRs)
    }

    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
        const uint32_t sb   = sb0 + lk;
        const uint32_t wrow = row0 + lr;
        if (wrow < ne1 && sb < n_sub) {
            const size_t   idx = (size_t) wrow * nsp + sb;
            const uint4    q   = nib[idx];
            const uint32_t qh  = qhp[idx];
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
            for (int j = 0; j < 4; j++) {
                sW8[lr][lk * 8 + j]     = (int) (( qa[j]       & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j))     & 0xFu));
                sW8[lr][lk * 8 + 4 + j] = (int) (((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread4((qh >> (8 * j + 4)) & 0xFu));
            }
            sWs[lr][lk] = __half22float2(dmp[idx]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                sW8[lr][lk * 8 + j] = 0;
            }
            sWs[lr][lk] = make_float2(0.0f, 0.0f);
        }
        if (xstage) {
            if constexpr (!HAS_IDS) {
                xval = tok0 + lr < n_tok;
            }
            if (xval && sb < n_sub) {
                if constexpr (HAS_IDS) {
                    mmq_x8_stage(sX[lr][lk], xq[xoff + sb]);
                } else {
                    mmq_x8_stage(sX[lr][lk], xq[(size_t) (tok0 + lr) * x_stride + sb]);
                }
            } else {
                sX[lr][lk].d = 0.0f; sX[lr][lk].s = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const mmq_x8 * xb = &sX[tx + n * 16][kk];
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                const float dx = xb->d;
                const float sx = xb->s;
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const int * w8 = &sW8[ty + r * 16][kk * 8];
                    int idot = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        idot = ggml_cuda_dp4a(w8[j], xq32[j], idot);
                    }
                    const float2 dm = sWs[ty + r * 16][kk];
                    acc[r][n] += dm.x * dx * (float) idot + dm.y * sx;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            } else {
                const uint32_t tok = tok0 + tx + n * 16;
                if (tok < n_tok) {
                    y[(size_t) tok * dst_s1 + row] = acc[r][n];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// MMQ on the nibble + scale planes (Q4_0, the IQ4 family and MXFP4): the Q5_1 tile with the
// weights decoded to signed int8 once at LDS staging (sub8 or the codebook) and one float
// scale per (row, sub-block). Dense and MoE.
// Ported from furnace gfx906-perf 7f70fff53 (sixvolts + Claude Fable 5.1).
template <int MODE, bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, HAS_IDS ? MMQ_RP_OCC_ID : 2) mmq_gemm_nib_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint8_t  * dp  = wbase + (size_t) ne1 * nsp * 16;

    __shared__ __align__(16) int sW8[MMQ_RP_BM][MMQ_RP_BK * 8 + 4]; // 144 B rows: 2-way instead of 16-way bank conflicts
    __shared__ float      sWs[MMQ_RP_BM][MMQ_RP_BK];
    __shared__ mmq_x8 sX [(16 * TN_)][MMQ_RP_BK + 1];

    float acc[MMQ_RP_TM][TN_] = {};
    const int lr = t >> 2;
    const int lk = t & 3;
    const bool xstage = lr < (16 * TN_);

    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
        const uint32_t sb   = sb0 + lk;
        const uint32_t wrow = row0 + lr;
        if (wrow < ne1 && sb < n_sub) {
            const size_t   idx = (size_t) wrow * nsp + sb;
            const uint4    q   = nib[idx];
            if constexpr (MODE == REPACK_NIB_MXFP4) {
                const int2 a = repack_mxfp4_lut(q.x);
                const int2 b = repack_mxfp4_lut(q.y);
                const int2 c = repack_mxfp4_lut(q.z);
                const int2 d = repack_mxfp4_lut(q.w);
                sW8[lr][lk * 8 + 0] = a.x;
                sW8[lr][lk * 8 + 1] = a.y;
                sW8[lr][lk * 8 + 2] = b.x;
                sW8[lr][lk * 8 + 3] = b.y;
                sW8[lr][lk * 8 + 4] = c.x;
                sW8[lr][lk * 8 + 5] = c.y;
                sW8[lr][lk * 8 + 6] = d.x;
                sW8[lr][lk * 8 + 7] = d.y;
            } else {
                const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    repack_nib_decode<MODE>(qa[j], sW8[lr][lk * 8 + j], sW8[lr][lk * 8 + 4 + j]);
                }
            }
            sWs[lr][lk] = repack_nib_scale<MODE>(dp, idx);
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                sW8[lr][lk * 8 + j] = 0;
            }
            sWs[lr][lk] = 0.0f;
        }
        if (xstage) {
            bool   valid = sb < n_sub;
            size_t xrow  = 0;
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + lr;
                valid = valid && a < a_end;
                xrow  = valid ? (size_t) ids_src1[a] : 0;
            } else {
                valid = valid && tok0 + lr < n_tok;
                xrow  = tok0 + lr;
            }
            if (valid) {
                mmq_x8_stage(sX[lr][lk], xq[xrow * x_stride + sb]);
            } else {
                sX[lr][lk].d = 0.0f; sX[lr][lk].s = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const mmq_x8 * xb = &sX[tx + n * 16][kk];
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                const float dx = xb->d;
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const int * w8 = &sW8[ty + r * 16][kk * 8];
                    if constexpr (MODE == REPACK_NIB_MXFP4) {
                        // Stock MXFP4 MMQ scales each 16-value half separately; keep the same
                        // split so the rounding matches.
                        int idot0 = 0, idot1 = 0;
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            idot0 = ggml_cuda_dp4a(w8[j],     xq32[j],     idot0);
                            idot1 = ggml_cuda_dp4a(w8[j + 4], xq32[j + 4], idot1);
                        }
                        const float dw = sWs[ty + r * 16][kk] * dx;
                        acc[r][n] += dw * (float) idot0 + dw * (float) idot1;
                    } else {
                        int idot = 0;
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            idot = ggml_cuda_dp4a(w8[j], xq32[j], idot);
                        }
                        acc[r][n] += sWs[ty + r * 16][kk] * dx * (float) idot;
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            } else {
                const uint32_t tok = tok0 + tx + n * 16;
                if (tok < n_tok) {
                    y[(size_t) tok * dst_s1 + row] = acc[r][n];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds,
                     tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q6_K MMQ — weights expanded to int8 (q6 - 32) at LDS staging (two uint4 per
// sub-block, in the activation's dp4a group order), so the inner loop is a plain
// int8 dot like Q8_0's. Unpacking the 6-bit planes there instead cost
// TM*TN*8 unpacks per tile step per thread plus the activation half-sums for
// the -32 fold. The integer dots equal the old (dot - 32*sum), so results match.
// Ported from furnace gfx906-perf 15d76b19d (sixvolts + Claude Opus 5.5).
template <bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, 2) mmq_gemm_q6k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint2    * h2p = reinterpret_cast<const uint2 *>(
        wbase + (size_t) ne1 * nsp * 16);
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 8);
    const uint16_t * ddp = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 16 + (size_t) ne1 * nsp * 8 + (size_t) ne1 * nsp * 2);

    __shared__ uint4      sWlo[MMQ_RP_BM][MMQ_RP_BK + 1]; // int8 (q6 - 32), weights 0-15
    __shared__ uint4      sWhi[MMQ_RP_BM][MMQ_RP_BK + 1]; // int8 (q6 - 32), weights 16-31
    __shared__ float2     sWs [MMQ_RP_BM][MMQ_RP_BK + 1];
    __shared__ mmq_x8 sX  [(16 * TN_)][MMQ_RP_BK + 1];

    float acc[MMQ_RP_TM][TN_] = {};

    const int lr = t >> 2;
    const int lk = t & 3;

    // activation row for this thread's sX slot, resolved once
    const bool xstage = lr < (16 * TN_);
    bool xval;
    uint32_t xoff; // block offset of the row in xq (32-bit: one VGPR)
    if constexpr (HAS_IDS) {
        const uint32_t a = a_base + lr;
        xval = xstage && a < a_end;
        xoff = (xval ? (uint32_t) ids_src1[a] : 0u) * x_stride;
    } else {
        xval = xstage;
        xoff = 0; // dense: resolved per iteration (hoisting it costs VGPRs)
    }

    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
        const uint32_t sb   = sb0 + lk;
        const uint32_t wrow = row0 + lr;
        if (wrow < ne1 && sb < n_sub) {
            const uint4 q  = nib[(size_t) wrow * nsp + sb];
            const uint2 h2 = h2p[(size_t) wrow * nsp + sb];
            // nibble word j: low nibbles = dp4a group 2j (activation int j), high = group 2j+1
            // (activation int j+4); h2 byte g holds group g's four 2-bit high fields
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t ge = 2 * j;
                const uint32_t go = 2 * j + 1;
                const uint32_t he = ((ge < 4 ? h2.x : h2.y) >> (8 * (ge & 3))) & 0xFFu;
                const uint32_t ho = ((go < 4 ? h2.x : h2.y) >> (8 * (go & 3))) & 0xFFu;
                lo[j] = repack_sub32(( qa[j]       & 0x0F0F0F0Fu) | repack_spread2(he));
                hi[j] = repack_sub32(((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread2(ho));
            }
            sWlo[lr][lk] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            sWhi[lr][lk] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            const uint16_t sm     = smp[(size_t) wrow * nsp + sb];
            const uint16_t d_bits = ddp[(size_t) wrow * n_super + (sb >> 3)];
            const float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            sWs[lr][lk] = make_float2(d * (float)(int)(int8_t)(sm & 0xFFu),
                                      d * (float)(int)(int8_t)(sm >> 8));
        } else {
            sWs[lr][lk] = make_float2(0.0f, 0.0f);
        }
        if (xstage) {
            if constexpr (!HAS_IDS) {
                xval = tok0 + lr < n_tok;
            }
            if (xval && sb < n_sub) {
                if constexpr (HAS_IDS) {
                    mmq_x8_stage(sX[lr][lk], xq[xoff + sb]);
                } else {
                    mmq_x8_stage(sX[lr][lk], xq[(size_t) (tok0 + lr) * x_stride + sb]);
                }
            } else {
                sX[lr][lk].d = 0.0f; sX[lr][lk].s = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
            uint4 wlo[MMQ_RP_TM], whi[MMQ_RP_TM];
            float dlo[MMQ_RP_TM], dhi[MMQ_RP_TM];
#pragma unroll
            for (int r = 0; r < MMQ_RP_TM; r++) {
                wlo[r] = sWlo[ty + r * 16][kk];
                whi[r] = sWhi[ty + r * 16][kk];
                const float2 s = sWs[ty + r * 16][kk];
                dlo[r] = s.x;
                dhi[r] = s.y;
            }
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const mmq_x8 * xb = &sX[tx + n * 16][kk];
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                const float dx = xb->d;
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const int lo[4] = { (int) wlo[r].x, (int) wlo[r].y, (int) wlo[r].z, (int) wlo[r].w };
                    const int hi[4] = { (int) whi[r].x, (int) whi[r].y, (int) whi[r].z, (int) whi[r].w };
                    int idot0 = 0, idot1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot0 = ggml_cuda_dp4a(lo[j], xq32[j],     idot0);
                        idot1 = ggml_cuda_dp4a(hi[j], xq32[j + 4], idot1);
                    }
                    acc[r][n] += dlo[r] * dx * (float) idot0
                               + dhi[r] * dx * (float) idot1;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            } else {
                const uint32_t tok = tok0 + tx + n * 16;
                if (tok < n_tok) {
                    y[(size_t) tok * dst_s1 + row] = acc[r][n];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q3_K MMQ — Q6_K's tiles but the quant is 2-bit lo + 1-bit hi (no 4-bit
// nibble plane); reconstruct q3 = lo2 | (hbit << 2). Symmetric, bias 4.
template <bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, 2) mmq_gemm_q3k_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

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

    __shared__ uint2      sWl[MMQ_RP_BM][MMQ_RP_BK + 1];
    __shared__ uint32_t   sWh[MMQ_RP_BM][MMQ_RP_BK + 1];
    __shared__ float2     sWs[MMQ_RP_BM][MMQ_RP_BK + 1];
    __shared__ mmq_x8 sX [(16 * TN_)][MMQ_RP_BK + 1];

    float acc[MMQ_RP_TM][TN_] = {};

    const int lr = t >> 2;
    const int lk = t & 3;

    // activation row for this thread's sX slot, resolved once
    const bool xstage = lr < (16 * TN_);
    bool xval;
    uint32_t xoff; // block offset of the row in xq (32-bit: one VGPR)
    if constexpr (HAS_IDS) {
        const uint32_t a = a_base + lr;
        xval = xstage && a < a_end;
        xoff = (xval ? (uint32_t) ids_src1[a] : 0u) * x_stride;
    } else {
        xval = xstage;
        xoff = 0; // dense: resolved per iteration (hoisting it costs VGPRs)
    }

    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
        const uint32_t sb   = sb0 + lk;
        const uint32_t wrow = row0 + lr;
        if (wrow < ne1 && sb < n_sub) {
            sWl[lr][lk] = lo2p[(size_t) wrow * nsp + sb];
            sWh[lr][lk] = hi1p[(size_t) wrow * nsp + sb];
            const uint16_t sm     = smp[(size_t) wrow * nsp + sb];
            const uint16_t d_bits = ddp[(size_t) wrow * n_super + (sb >> 3)];
            const float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
            sWs[lr][lk] = make_float2(d * (float)(int)(int8_t)(sm & 0xFFu),
                                      d * (float)(int)(int8_t)(sm >> 8));
        } else {
            sWs[lr][lk] = make_float2(0.0f, 0.0f);
        }
        if (xstage) {
            if constexpr (!HAS_IDS) {
                xval = tok0 + lr < n_tok;
            }
            if (xval && sb < n_sub) {
                if constexpr (HAS_IDS) {
                    mmq_x8_stage(sX[lr][lk], xq[xoff + sb]);
                } else {
                    mmq_x8_stage(sX[lr][lk], xq[(size_t) (tok0 + lr) * x_stride + sb]);
                }
            } else {
                sX[lr][lk].d = 0.0f; sX[lr][lk].s = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
            uint2 wl[MMQ_RP_TM]; uint32_t wh[MMQ_RP_TM];
            float dlo[MMQ_RP_TM], dhi[MMQ_RP_TM];
#pragma unroll
            for (int r = 0; r < MMQ_RP_TM; r++) {
                wl[r] = sWl[ty + r * 16][kk];
                wh[r] = sWh[ty + r * 16][kk];
                const float2 s = sWs[ty + r * 16][kk];
                dlo[r] = s.x;
                dhi[r] = s.y;
            }
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const mmq_x8 * xb = &sX[tx + n * 16][kk];
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                const float dx = xb->d;
                int xis0 = 0, xis1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    xis0 = ggml_cuda_dp4a(xq32[j],     0x01010101, xis0);
                    xis1 = ggml_cuda_dp4a(xq32[j + 4], 0x01010101, xis1);
                }
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const uint32_t lo2lo = wl[r].x, lo2hi = wl[r].y, qh = wh[r];
                    int idot0 = 0, idot1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint32_t ge = 2 * j;
                        const uint32_t go = 2 * j + 1;
                        const uint32_t lb = ((ge < 4 ? lo2lo : lo2hi) >> (8 * (ge & 3))) & 0xFFu;
                        const uint32_t hb = ((go < 4 ? lo2lo : lo2hi) >> (8 * (go & 3))) & 0xFFu;
                        const uint32_t q3lo = repack_spread2_lo(lb) | repack_spread1_hi((qh >> (8 * j))     & 0xFu);
                        const uint32_t q3hi = repack_spread2_lo(hb) | repack_spread1_hi((qh >> (8 * j + 4)) & 0xFu);
                        idot0 = ggml_cuda_dp4a((int) q3lo, xq32[j],     idot0);
                        idot1 = ggml_cuda_dp4a((int) q3hi, xq32[j + 4], idot1);
                    }
                    acc[r][n] += dlo[r] * dx * (float)(idot0 - 4 * xis0)
                               + dhi[r] * dx * (float)(idot1 - 4 * xis1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            } else {
                const uint32_t tok = tok0 + tx + n * 16;
                if (tok < n_tok) {
                    y[(size_t) tok * dst_s1 + row] = acc[r][n];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// Q8_0 MMQ — 32 qs bytes per sub-block staged as two uint4s; no offset
// term, so the accumulate is just dsc * dx * idot.
// The dense instantiation runs 3 blocks/CU (84 VGPR cap, 3 x 20 KB LDS):
// the next W step is prefetched into registers during the compute, and
// the kk step is split into 16-byte halves to cut live operands.
template <bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, HAS_IDS ? 2 : 3) mmq_gemm_q8_0_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint4    * qsp = reinterpret_cast<const uint4 *>(wbase);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(
        wbase + (size_t) ne1 * nsp * 32);

    // One raw LDS buffer with typed views. Rows of the qs planes are
    // 2*BK+1 uint4 (144 B) so b128 reads with tx-distinct rows are
    // conflict-free; slot 2*kk is qs[0..15], 2*kk+1 is qs[16..31].
    // After the K loop the buffer is reused as the output tile.
    constexpr int QS_LD  = 2 * MMQ_RP_BK + 1;
    constexpr int XR     = 16 * TN_;
    constexpr int Y_LD   = MMQ_RP_BM + 2; // 2tx+ty banks: conflict-free per half-wave
    constexpr int OFF_XQ = MMQ_RP_BM * QS_LD * 16;
    constexpr int OFF_WD = OFF_XQ + XR * QS_LD * 16;
    constexpr int OFF_XD = OFF_WD + MMQ_RP_BM * MMQ_RP_BK * 4;
    constexpr int SZ_K   = OFF_XD + XR * MMQ_RP_BK * 4;
    constexpr int SZ_Y   = HAS_IDS ? 0 : XR * Y_LD * 4;
    constexpr int SZ     = SZ_K > SZ_Y ? SZ_K : SZ_Y;
    __shared__ uint4 smem[SZ / 16];
    uint4 (*sW )[QS_LD]        = reinterpret_cast<uint4 (*)[QS_LD]>(smem);
    uint4 (*sXq)[QS_LD]        = reinterpret_cast<uint4 (*)[QS_LD]>((char *) smem + OFF_XQ);
    float (*sWd)[MMQ_RP_BK]    = reinterpret_cast<float (*)[MMQ_RP_BK]>((char *) smem + OFF_WD);
    float (*sXd)[MMQ_RP_BK]    = reinterpret_cast<float (*)[MMQ_RP_BK]>((char *) smem + OFF_XD);

    float acc[MMQ_RP_TM][TN_] = {};

    const int lr = t >> 2;
    const int lk = t & 3;

    // Staging slot of this thread: weight row lr and activation row lr,
    // sub-block lk of each BK step. Out-of-range rows and sub-blocks are
    // clamped to valid addresses so the loads issue unmasked; no zeroing
    // is needed: a clamped row only feeds outputs that are never stored,
    // and a clamped sub-block is skipped by the K-tail check. Selecting
    // on the loaded values would force an early vmcnt wait.
    const bool     xstage = XR >= 64 || lr < XR; // lr < 64 always
    // 32-bit element offsets against uniform bases keep one VGPR each
    const uint32_t w_off = min(row0 + lr, ne1 - 1) * nsp;
    uint32_t x_off;
    if constexpr (HAS_IDS) {
        const uint32_t a = a_base + lr;
        x_off = (xstage && a < a_end ? (uint32_t) ids_src1[a] : 0u) * x_stride;
    } else {
        x_off = min(tok0 + lr, n_tok - 1) * x_stride;
    }

    // W of the next BK step is prefetched into registers; X is loaded at
    // the top of its own step (prefetching it too spills at 84 VGPRs).
    // Native vectors: HIP uint4 locals here would stay in scratch.
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4    pw_lo, pw_hi, px_a, px_b;
    uint32_t pd, px_c;
    auto gload_w = [&](const uint32_t sb0) {
        const uint32_t wi = w_off + min(sb0 + lk, n_sub - 1);
        pw_lo = reinterpret_cast<const u32x4 *>(qsp)[wi * 2];
        pw_hi = reinterpret_cast<const u32x4 *>(qsp)[wi * 2 + 1];
        pd    = dp[wi];
    };
    // X kept as loaded (d, qs[0..31] = 9 dwords), shuffled at the store
    auto gload_x = [&](const uint32_t sb0) {
        if (xstage) {
            const uint32_t * xi = reinterpret_cast<const uint32_t *>(xq + (x_off + min(sb0 + lk, n_sub - 1)));
            px_a = u32x4{xi[0], xi[1], xi[2], xi[3]};
            px_b = u32x4{xi[4], xi[5], xi[6], xi[7]};
            px_c = xi[8];
        }
    };
    auto lstore = [&]() {
        reinterpret_cast<u32x4 *>(sW[lr])[2 * lk]     = pw_lo;
        reinterpret_cast<u32x4 *>(sW[lr])[2 * lk + 1] = pw_hi;
        const uint16_t d_bits = (uint16_t) pd;
        sWd[lr][lk] = __half2float(*reinterpret_cast<const __half *>(&d_bits));
        if (xstage) {
            reinterpret_cast<u32x4 *>(sXq[lr])[2 * lk]     = u32x4{px_a.y, px_a.z, px_a.w, px_b.x};
            reinterpret_cast<u32x4 *>(sXq[lr])[2 * lk + 1] = u32x4{px_b.y, px_b.z, px_b.w, px_c};
            const uint16_t xd_bits = (uint16_t) px_a.x;
            sXd[lr][lk] = __half2float(*reinterpret_cast<const __half *>(&xd_bits));
        }
    };

    gload_w(0);
    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
        gload_x(sb0);
        __syncthreads();
        lstore();
        __syncthreads();
        // unconditional: the last step reloads a clamped block, but a
        // branch here makes the compiler wait on the loads at the join
        gload_w(sb0 + MMQ_RP_BK);

        // K tail: skipped terms would add exactly +0.0f (scale 0)
        const int kk_end = min((int) MMQ_RP_BK, (int) (n_sub - sb0));
        if constexpr (!HAS_IDS) {
            // lo then hi 16-byte half; integer sums are order-free. The
            // sched barriers stop the halves' LDS reads from being hoisted
            // together, which spills at the 84 VGPR cap.
#pragma unroll 1
            for (int kk = 0; kk < kk_end; kk++) {
                int idot[MMQ_RP_TM][TN_];
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    u32x4 wq[MMQ_RP_TM];
#pragma unroll
                    for (int r = 0; r < MMQ_RP_TM; r++) {
                        wq[r] = reinterpret_cast<const u32x4 *>(sW[ty + r * 16])[2 * kk + h];
                    }
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int n = 0; n < TN_; n++) {
                        const u32x4 xv = reinterpret_cast<const u32x4 *>(sXq[tx + n * 16])[2 * kk + h];
#pragma unroll
                        for (int r = 0; r < MMQ_RP_TM; r++) {
                            int d = h ? idot[r][n] : 0;
                            d = ggml_cuda_dp4a((int) wq[r].x, (int) xv.x, d);
                            d = ggml_cuda_dp4a((int) wq[r].y, (int) xv.y, d);
                            d = ggml_cuda_dp4a((int) wq[r].z, (int) xv.z, d);
                            d = ggml_cuda_dp4a((int) wq[r].w, (int) xv.w, d);
                            idot[r][n] = d;
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int n = 0; n < TN_; n++) {
                    const float dx = sXd[tx + n * 16][kk];
#pragma unroll
                    for (int r = 0; r < MMQ_RP_TM; r++) {
                        acc[r][n] += sWd[ty + r * 16][kk] * dx * (float) idot[r][n];
                    }
                }
            }
            continue;
        }
#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
            if (kk >= kk_end) {
                break;
            }
            uint4 wq_lo[MMQ_RP_TM], wq_hi[MMQ_RP_TM];
            float dsc[MMQ_RP_TM];
#pragma unroll
            for (int r = 0; r < MMQ_RP_TM; r++) {
                wq_lo[r] = sW [ty + r * 16][2 * kk];
                wq_hi[r] = sW [ty + r * 16][2 * kk + 1];
                dsc[r]   = sWd[ty + r * 16][kk];
            }
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const uint4 xa = sXq[tx + n * 16][2 * kk];
                const uint4 xb = sXq[tx + n * 16][2 * kk + 1];
                const float dx = sXd[tx + n * 16][kk];
                const int xq32[8] = { (int) xa.x, (int) xa.y, (int) xa.z, (int) xa.w,
                                      (int) xb.x, (int) xb.y, (int) xb.z, (int) xb.w };
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const uint32_t lo[4] = { wq_lo[r].x, wq_lo[r].y, wq_lo[r].z, wq_lo[r].w };
                    const uint32_t hi[4] = { wq_hi[r].x, wq_hi[r].y, wq_hi[r].z, wq_hi[r].w };
                    int idot = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot = ggml_cuda_dp4a((int) lo[j], xq32[j],     idot);
                        idot = ggml_cuda_dp4a((int) hi[j], xq32[j + 4], idot);
                    }
                    acc[r][n] += dsc[r] * dx * (float) idot;
                }
            }
        }
    }
    __syncthreads();

    if constexpr (HAS_IDS) {
#pragma unroll
        for (int r = 0; r < MMQ_RP_TM; r++) {
            const uint32_t row = row0 + ty + r * 16;
            if (row >= ne1) {
                continue;
            }
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            }
        }
    } else {
        // transpose through LDS so each token row is stored contiguously
        float (*tileY)[Y_LD] = reinterpret_cast<float (*)[Y_LD]>(smem);
#pragma unroll
        for (int r = 0; r < MMQ_RP_TM; r++) {
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                tileY[tx + n * 16][ty + r * 16] = acc[r][n];
            }
        }
        __syncthreads();
#pragma unroll
        for (int idx = t; idx < MMQ_RP_BM * XR; idx += 256) {
            const int tok = idx / MMQ_RP_BM;
            const int row = idx % MMQ_RP_BM;
            if (tok0 + tok < n_tok && row0 + row < ne1) {
                y[(size_t) (tok0 + tok) * dst_s1 + row0 + row] = tileY[tok][row];
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// int8 MMQ tile GEMM for the Q2 planes (prefill, and 9..16 columns which have no
// batched matvec). Geometry as mmq_gemm_q4k_repacked: 256 threads as a 16x16 grid, a
// BM = 64 row x BN = 16*TN token tile, BK = 4 chunks of 32 weights through LDS. The
// 2-bit chunks are split into int8 once at the LDS staging step, so the inner loop is
// the same 8 dp4a per 32 weights as the Q4_K kernel from half the HBM bytes.
struct __align__(4) mmq_x8_q2 {
    float   d;  // q8_1 block scale
    float   s0; // d * sum of the first 16 int8 values
    float   s1; // d * sum of the last 16 int8 values
    int32_t qs[8];
};

template <ggml_type type, int TN_>
static __global__ void __launch_bounds__(256, 2) mmq_gemm_q2_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    constexpr bool IS_K = type == GGML_TYPE_Q2_K;
    static_assert(IS_K || type == GGML_TYPE_Q2_0, "unsupported type");
    // rows of the micro-tile whose operands are live at once: Q2_0 is faster with two (the scheduler
    // then has registers to interleave the dot chains), Q2_K keeps the whole 4-row tile
    constexpr int RG = IS_K ? MMQ_RP_TM : 2;

    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    const uint32_t tok0 = blockIdx.y * (16 * TN_);

    const uint32_t qrow = (uint32_t) repack_q2_qrow(ne0);
    const uint32_t nu   = ne0 >> 4; // 16-weight chunks per row
    const uint32_t nsub = ne0 >> 5; // 32-weight chunks per row
    const uint32_t nsp  = ne0 >> 8; // superblocks per row (Q2_K)

    const uint8_t  * smp = wbase + (size_t) ne1 * qrow;
    const uint32_t * ddp = reinterpret_cast<const uint32_t *>(smp + (size_t) ne1 * nu);
    const uint16_t * d2p = reinterpret_cast<const uint16_t *>(smp);

    // kk first, row last: a wave's 4 ty values then read 16 B slots that are adjacent, which spreads
    // them over the 32 LDS banks instead of aliasing on a 128 B row stride
    __shared__ int4       sW [MMQ_RP_BK][2][MMQ_RP_BM]; // 32 int8 weights per chunk
    __shared__ float4     sWs[MMQ_RP_BK][MMQ_RP_BM];    // (dsc, deff) per 16 weights, both halves
    __shared__ mmq_x8_q2  sX [MMQ_RP_BK][(16 * TN_)];

    float acc[MMQ_RP_TM][TN_] = {};

    constexpr int LDW = MMQ_RP_BM * MMQ_RP_BK / 256; // tile elems per thread

    static_assert((16 * TN_) * MMQ_RP_BK <= 256, "sX staging assumes one slot per thread");
    const int xlr = t / MMQ_RP_BK, xlk = t % MMQ_RP_BK;
    const bool xstage = t < (16 * TN_) * MMQ_RP_BK;

    for (uint32_t sb0 = 0; sb0 < nsub; sb0 += MMQ_RP_BK) {
#pragma unroll
        for (int i = 0; i < LDW; i++) {
            const int e  = t + i * 256;
            const int lr = e / MMQ_RP_BK, lk = e % MMQ_RP_BK;
            const uint32_t wrow = row0 + lr;
            const uint32_t sb   = sb0 + lk;
            if (wrow < ne1 && sb < nsub) {
                const uint2 w2 = *reinterpret_cast<const uint2 *>(wbase + (size_t) wrow * qrow + (size_t) sb * 8);
                const uint32_t q[2] = { w2.x, w2.y };
                float4 s;
                if constexpr (IS_K) {
                    const uint32_t smv = *reinterpret_cast<const uint16_t *>(smp + (size_t) wrow * nu + 2 * sb);
                    const uint32_t dd  = ddp[(size_t) wrow * nsp + (sb >> 3)];
                    const uint16_t d_bits    = (uint16_t)(dd & 0xFFFF);
                    const uint16_t dmin_bits = (uint16_t)(dd >> 16);
                    const float d    = __half2float(*reinterpret_cast<const __half *>(&d_bits));
                    const float dmin = __half2float(*reinterpret_cast<const __half *>(&dmin_bits));
                    s.x = d    * (float)( smv        & 0x0Fu);
                    s.y = dmin * (float)((smv >> 4)  & 0x0Fu);
                    s.z = d    * (float)((smv >> 8)  & 0x0Fu);
                    s.w = dmin * (float)((smv >> 12) & 0x0Fu);
                } else {
                    const float d = __half2float(*reinterpret_cast<const __half *>(&d2p[(size_t) wrow * (ne0 >> 6) + (sb >> 1)]));
                    s = make_float4(d, d, d, d);
                }
                sWs[lk][lr] = s;
                int4 & lo = sW[lk][0][lr];
                int4 & hi = sW[lk][1][lr];
                lo.x = (int)( q[0]        & 0x03030303u);
                lo.y = (int)((q[0] >>  2) & 0x03030303u);
                lo.z = (int)((q[0] >>  4) & 0x03030303u);
                lo.w = (int)((q[0] >>  6) & 0x03030303u);
                hi.x = (int)( q[1]        & 0x03030303u);
                hi.y = (int)((q[1] >>  2) & 0x03030303u);
                hi.z = (int)((q[1] >>  4) & 0x03030303u);
                hi.w = (int)((q[1] >>  6) & 0x03030303u);
            } else {
                sWs[lk][lr] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (xstage) {
            const bool xval = tok0 + xlr < n_tok && sb0 + xlk < nsub;
            mmq_x8_q2 & o = sX[xlk][xlr];
            if (xval) {
                const block_q8_1 & xb = xq[(size_t) (tok0 + xlr) * x_stride + sb0 + xlk];
                const int * q32 = reinterpret_cast<const int *>(xb.qs);
                o.d = __low2float(xb.ds);
                int a0 = 0, a1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    a0 = ggml_cuda_dp4a(0x01010101, q32[j],     a0);
                    a1 = ggml_cuda_dp4a(0x01010101, q32[j + 4], a1);
                }
                o.s0 = o.d * (float) a0;
                o.s1 = o.d * (float) a1;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    o.qs[j] = q32[j];
                }
            } else {
                o.d = 0.0f; o.s0 = 0.0f; o.s1 = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
#pragma unroll
            for (int rg = 0; rg < MMQ_RP_TM / RG; rg++) {
                int4   wq[RG][2];
                float4 ws[RG];
#pragma unroll
                for (int r = 0; r < RG; r++) {
                    wq[r][0] = sW[kk][0][ty + (RG * rg + r) * 16];
                    wq[r][1] = sW[kk][1][ty + (RG * rg + r) * 16];
                    ws[r]    = sWs[kk][ty + (RG * rg + r) * 16];
                }
#pragma unroll
                for (int n = 0; n < TN_; n++) {
                    const mmq_x8_q2 * xb = &sX[kk][tx + n * 16];
                    const float dx = xb->d;
#pragma unroll
                    for (int r = 0; r < RG; r++) {
                        int d0 = 0;
                        int d1 = 0;
                        d0 = ggml_cuda_dp4a(wq[r][0].x, xb->qs[0], d0);
                        d0 = ggml_cuda_dp4a(wq[r][0].y, xb->qs[1], d0);
                        d0 = ggml_cuda_dp4a(wq[r][0].z, xb->qs[2], d0);
                        d0 = ggml_cuda_dp4a(wq[r][0].w, xb->qs[3], d0);
                        d1 = ggml_cuda_dp4a(wq[r][1].x, xb->qs[4], d1);
                        d1 = ggml_cuda_dp4a(wq[r][1].y, xb->qs[5], d1);
                        d1 = ggml_cuda_dp4a(wq[r][1].z, xb->qs[6], d1);
                        d1 = ggml_cuda_dp4a(wq[r][1].w, xb->qs[7], d1);
                        if constexpr (IS_K) {
                            acc[RG * rg + r][n] += dx * (ws[r].x * (float) d0 + ws[r].z * (float) d1)
                                       - (ws[r].y * xb->s0 + ws[r].w * xb->s1);
                        } else {
                            // Q2_0 holds d in all four scale slots, so the epilogue factors the way the
                            // matvec writes it: d * (dx * sum(dot) - sum(activation))
                            acc[RG * rg + r][n] += ws[r].x * (dx * (float) (d0 + d1) - (xb->s0 + xb->s1));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            const uint32_t tok = tok0 + tx + n * 16;
            if (tok < n_tok) {
                y[(size_t) tok * dst_s1 + row] = acc[r][n];
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

// R4 IQ MMQ tile GEMM (ported from ruby-gfx906 kq_r4): codes decode to int8 in LDS once,
// d and integer scales come from the per-256-weight header plane.
template <int MODE, bool HAS_IDS, int TN_>
static __global__ void __launch_bounds__(256, HAS_IDS ? MMQ_RP_OCC_ID : 2) mmq_gemm_r4_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_off,
        const int32_t * __restrict__ tile_expert,
        const uint32_t n_expert, const size_t expert_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    uint32_t tok0 = blockIdx.y * (16 * TN_);
    uint32_t a_base = 0, a_end = 0;
    if constexpr (HAS_IDS) {
        if (blockIdx.y >= (uint32_t) tile_off[n_expert]) {
            return;
        }
        const uint32_t e = (uint32_t) tile_expert[blockIdx.y];
        const uint32_t local_tile = blockIdx.y - (uint32_t) tile_off[e];
        a_base = (uint32_t) expert_bounds[e] + local_tile * (16 * TN_);
        a_end  = (uint32_t) expert_bounds[e + 1];
        wbase += e * expert_stride;
        tok0   = 0;
    } else {
        GGML_UNUSED_VARS(ids_src1, ids_dst, expert_bounds, tile_off, tile_expert, n_expert, expert_stride);
    }

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint4   * codes = reinterpret_cast<const uint4 *>(wbase);
    const uint8_t * hdr   = wbase + (size_t) ne1 * nsp * 16;

    __shared__ __align__(16) int sW8[MMQ_RP_BM][MMQ_RP_BK * 8 + 4];
    __shared__ float2          sWs[MMQ_RP_BM][MMQ_RP_BK];
    __shared__ mmq_x8 sX[(16 * TN_)][MMQ_RP_BK + 1];

    float acc[MMQ_RP_TM][TN_] = {};
    const int lr = t >> 2;
    const int lk = t & 3;
    const bool xstage = lr < (16 * TN_);

    for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
        const uint32_t sb   = sb0 + lk;
        const uint32_t wrow = row0 + lr;
        if (wrow < ne1 && sb < n_sub) {
            const uint4 q = codes[(size_t) wrow * nsp + sb];
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
            for (int j = 0; j < 4; j++) {
                sW8[lr][lk * 8 + j]     = repack_r4_lut<MODE>(qa[j]);
                sW8[lr][lk * 8 + 4 + j] = repack_r4_lut<MODE>(qa[j] >> 4);
            }
            float s0, s1;
            repack_r4_scale<MODE>(hdr, wrow, ne0, sb, s0, s1);
            sWs[lr][lk] = make_float2(s0, s1);
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                sW8[lr][lk * 8 + j] = 0;
            }
            sWs[lr][lk] = make_float2(0.0f, 0.0f);
        }
        if (xstage) {
            bool   valid = sb < n_sub;
            size_t xrow  = 0;
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + lr;
                valid = valid && a < a_end;
                xrow  = valid ? (size_t) ids_src1[a] : 0;
            } else {
                valid = valid && tok0 + lr < n_tok;
                xrow  = tok0 + lr;
            }
            if (valid) {
                mmq_x8_stage(sX[lr][lk], xq[xrow * x_stride + sb]);
            } else {
                sX[lr][lk].d = 0.0f; sX[lr][lk].s = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
#pragma unroll
            for (int n = 0; n < TN_; n++) {
                const mmq_x8 * xb = &sX[tx + n * 16][kk];
                const int * xq32 = reinterpret_cast<const int *>(xb->qs);
                const float dx = xb->d;
#pragma unroll
                for (int r = 0; r < MMQ_RP_TM; r++) {
                    const int * w8 = &sW8[ty + r * 16][kk * 8];
                    int idot0 = 0, idot1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot0 = ggml_cuda_dp4a(w8[j],     xq32[j],     idot0);
                        idot1 = ggml_cuda_dp4a(w8[j + 4], xq32[j + 4], idot1);
                    }
                    const float2 s = sWs[ty + r * 16][kk];
                    if constexpr (MODE == REPACK_NIB_R42H) {
                        acc[r][n] += dx * (s.x * (float) idot0 + s.y * (float) idot1);
                    } else {
                        acc[r][n] += dx * s.x * (float) (idot0 + idot1);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MMQ_RP_TM; r++) {
        const uint32_t row = row0 + ty + r * 16;
        if (row >= ne1) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < TN_; n++) {
            if constexpr (HAS_IDS) {
                const uint32_t a = a_base + tx + n * 16;
                if (a < a_end) {
                    y[(size_t) ids_dst[a] * dst_s1 + row] = acc[r][n];
                }
            } else {
                const uint32_t tok = tok0 + tx + n * 16;
                if (tok < n_tok) {
                    y[(size_t) tok * dst_s1 + row] = acc[r][n];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, n_tok, x_stride, ids_src1, ids_dst, expert_bounds,
                     tile_off, tile_expert, n_expert, expert_stride, dst_s1);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template <int TN>
static void repack_gcn_launch_mmq_dense_tn(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        uint32_t ne00, uint32_t ne01, uint32_t ne11, uint32_t x_stride, cudaStream_t stream) {
    const dim3 grid((ne01 + MMQ_RP_BM - 1) / MMQ_RP_BM, (ne11 + 16 * TN - 1) / (16 * TN), 1);
    switch (eff) {
        case GGML_TYPE_Q3_K:
            mmq_gemm_q3k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_Q4_K:
            mmq_gemm_q4k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_Q5_K:
            mmq_gemm_q5k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_Q6_K:
            mmq_gemm_q6k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_Q5_1:
            mmq_gemm_q5_1_repacked<false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_Q8_0:
            mmq_gemm_q8_0_repacked<false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_Q4_0:
            mmq_gemm_nib_repacked<REPACK_NIB_Q4_0, false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_MXFP4:
            mmq_gemm_nib_repacked<REPACK_NIB_MXFP4, false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_Q2_K:
            mmq_gemm_q2_repacked<GGML_TYPE_Q2_K, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride, ne01);
            break;
        case GGML_TYPE_Q2_0:
            mmq_gemm_q2_repacked<GGML_TYPE_Q2_0, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride, ne01);
            break;
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            mmq_gemm_nib_repacked<REPACK_NIB_IQ4NL, false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_IQ3_XXS:
            mmq_gemm_r4_repacked<REPACK_NIB_R4X, false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_IQ3_S:
            mmq_gemm_r4_repacked<REPACK_NIB_R4S, false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_IQ2_XXS:
            mmq_gemm_r4_repacked<REPACK_NIB_R42, false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
            mmq_gemm_r4_repacked<REPACK_NIB_R42H, false, TN><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, ne11, x_stride,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, ne01);
            break;
        default: GGML_ABORT("unsupported repack type");
    }
}

void repack_gcn_launch_mmq_dense(int tn, ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream) {
    switch (tn) {
        case 1: repack_gcn_launch_mmq_dense_tn<1>(eff, w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, stream); break;
        case 2: repack_gcn_launch_mmq_dense_tn<2>(eff, w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, stream); break;
        case 3: repack_gcn_launch_mmq_dense_tn<3>(eff, w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, stream); break;
        default: repack_gcn_launch_mmq_dense_tn<MMQ_RP_TN>(eff, w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, stream); break;
    }
}

void repack_gcn_launch_mmq_id(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        uint32_t ne00, uint32_t ne01, uint32_t x_stride,
        const int32_t * ids_src1, const int32_t * ids_dst, const int32_t * expert_bounds,
        const int32_t * tile_off, const int32_t * tile_expert,
        uint32_t n_expert, size_t expert_stride, uint32_t dst_s1, int64_t max_tiles, cudaStream_t stream) {
    constexpr int TN_ID = 1;
    const dim3 grid((ne01 + MMQ_RP_BM - 1) / MMQ_RP_BM, max_tiles, 1);
    switch (eff) {
        case GGML_TYPE_Q3_K:
            mmq_gemm_q3k_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q4_K:
            static_assert(TN_ID == 1, "w1 kernel tiles 16 assignments");
            mmq_gemm_q4k_repacked_id_w1<2><<<dim3((ne01 + 63) / 64, max_tiles, 1), 64, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q5_K:
            mmq_gemm_q5k_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q6_K:
            mmq_gemm_q6k_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q5_1:
            mmq_gemm_q5_1_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q8_0:
            mmq_gemm_q8_0_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_MXFP4:
            mmq_gemm_nib_repacked<REPACK_NIB_MXFP4, true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_IQ3_XXS:
            mmq_gemm_r4_repacked<REPACK_NIB_R4X, true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_IQ3_S:
            mmq_gemm_r4_repacked<REPACK_NIB_R4S, true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_IQ2_XXS:
            mmq_gemm_r4_repacked<REPACK_NIB_R42, true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
            mmq_gemm_r4_repacked<REPACK_NIB_R42H, true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, ne00, ne01, 0, x_stride,
                ids_src1, ids_dst, expert_bounds, tile_off, tile_expert,
                n_expert, expert_stride, dst_s1);
            break;
        default: GGML_ABORT("unsupported repack type");
    }
}
