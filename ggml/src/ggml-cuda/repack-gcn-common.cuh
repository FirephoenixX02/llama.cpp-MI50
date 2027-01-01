#pragma once

#include "repack-gcn.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "quantize.cuh"

#include "ggml-backend-impl.h"
#include "mmid.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "ggml-quants.h"
#include <algorithm>
#include <mutex>
#include <vector>
#include <cctype>
#include <cmath>

#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

// ---------------------------------------------------------------------
// layout helpers
// ---------------------------------------------------------------------

// Sub-blocks (32 weights) per repacked row, padded by one when the
// natural count is a power of two (a power-of-two row stride aliases
// every row onto the same HBM channel: ~3x matvec penalty). Shared by
// all repacked types.
static __host__ __device__ inline int64_t repack_q4k_nsp(const int64_t ne0) {
    const int64_t n_sub = ne0 / 32;
    return (n_sub & (n_sub - 1)) == 0 ? n_sub + 1 : n_sub;
}

// Q2 payload: one 16-weight chunk is a single u32 whose byte j, 2-bit field k holds
// weight 4k+j, so (w >> 2k) & 0x03030303 is the dp4a operand for the four weights that
// q8_1 word k covers. Keeping the payload at 2 bits (instead of spreading it to a byte
// or a nibble per weight) is the whole point: 84 B per 256 weights, same as the file.
//
// Row stride of the quant plane (ne0/4 bytes, 16 B per 64-weight unit) is padded by 16 B
// when it is a power of two, for the same alias reason as repack_q4k_nsp.
static __host__ __device__ inline int64_t repack_q2_pad(const int64_t ne0) {
    const int64_t qrow = ne0 / 4;
    return (qrow & (qrow - 1)) == 0 ? 16 : 0;
}

// Bytes per row of the Q2 quant plane (4 B per 16-weight chunk).
static __host__ __device__ inline int64_t repack_q2_qrow(const int64_t ne0) {
    return ne0 / 4 + repack_q2_pad(ne0);
}

// Q2_0: quant plane, then fp16 d per 64 weights.
// Q2_K: quant plane, then sc|m u8 per 16 weights, then fp16 d|dmin per 256 weights.
static size_t repack_q2_nbytes(const ggml_type type, const int64_t ne0, const int64_t ne1) {
    const size_t q = (size_t) ne1 * repack_q2_qrow(ne0);
    if (type == GGML_TYPE_Q2_K) {
        return q + (size_t) ne1 * (ne0 / 16) + (size_t) ne1 * (ne0 / 256) * 4;
    }
    return q + (size_t) ne1 * (ne0 / 64) * 2;
}

// Plane bytes per type:
//   Q3_K: 8 lo2 + 4 hi1 + 2 signed-scale-pair per sub-block, 2 (d) per superblock
//   Q4_K: 16 nib + 2 sc|m per sub-block, 4 (d|dmin fp16) per superblock
//   Q5_K: 16 nib + 4 qh + 2 sc|m per sub-block, 4 per superblock
//   Q6_K: 16 nib + 8 h2 + 2 signed-scale-pair per sub-block, 2 (d) per superblock
//   Q8_0: 32 qs + 2 (d fp16) per sub-block
//   Q5_1: 16 nib + 4 qh + 4 (d, m fp16) per sub-block (Q5_0 uses this layout with m = -16*d)
//   Q4_0: 16 nib + 2 (d fp16) per sub-block (crossport R11; the IQ4 family shares this layout)
// Q3_K is stored and computed as Q6_K planes (crossport R12, exact: q6 = q3 + 28 with the same
// signed per-16 scales), so it runs the Q6_K kernels; its own 3-bit kernels stay behind
// GGML_CUDA_Q3K_RELABEL=0. Every dispatch switch and the size table go through this.
// Ported from furnace gfx906-perf 7f70fff53 (sixvolts + Claude Fable 5.1).
static inline ggml_type repack_eff_type(const ggml_type type) {
    static const bool relabel = [] {
        const char * e = getenv("GGML_CUDA_Q3K_RELABEL");
        return e == nullptr || e[0] != '0';
    }();
    if (type == GGML_TYPE_Q5_0) {
        return GGML_TYPE_Q5_1;
    }
    return (type == GGML_TYPE_Q3_K && relabel) ? GGML_TYPE_Q6_K : type;
}

static inline int repack_r4_mode_from_type(ggml_type type);
static inline size_t repack_r4_nbytes(ggml_type type, int64_t ne0, int64_t ne1);

static inline size_t repack_gcn_nbytes(const ggml_type type_in, const int64_t ne0, const int64_t ne1) {
    const ggml_type type    = repack_eff_type(type_in);
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const int64_t n_blocks = ne0 / 256;
    switch (type) {
        case GGML_TYPE_Q3_K: return (size_t) ne1 * (nsp * 14 + n_blocks * 2);
        case GGML_TYPE_Q4_K: return (size_t) ne1 * (nsp * 18 + n_blocks * 4);
        case GGML_TYPE_Q5_K: return (size_t) ne1 * (nsp * 22 + n_blocks * 4);
        case GGML_TYPE_Q6_K: return (size_t) ne1 * (nsp * 26 + n_blocks * 2);
        case GGML_TYPE_Q8_0: return (size_t) ne1 * nsp * 34;
        case GGML_TYPE_Q5_1: return (size_t) ne1 * nsp * 24;
        // MXFP4: 16 B packed nibbles + 1 B e8m0 scale per 32-weight sub-block, VRAM-neutral (17 B/block).
        case GGML_TYPE_MXFP4: return (size_t) ne1 * nsp * 17;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: return (size_t) ne1 * nsp * 18;
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:  return repack_r4_nbytes(type, ne0, ne1);
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q2_0:   return repack_q2_nbytes(type, ne0, ne1);
        case GGML_TYPE_BF16:   return (size_t) ne1 * ne0 * sizeof(ggml_fp16_t); // stored as f16, canonical row-major
        default:             GGML_ABORT("unsupported repack type");
    }
}

// GGML_CUDA_REPACK and the per-type GGML_CUDA_REPACK_<type> switches: unset -> `def`;
// a value starting with '0', or "off" / "false" / "no" (any case) -> off; any other value -> on.
static bool repack_env_enabled(const char * name, bool def) {
    const char * e = getenv(name);
    if (e == nullptr) {
        return def;
    }
    if (e[0] == '0') {
        return false;
    }
    for (const char * off : { "off", "false", "no" }) {
        size_t i = 0;
        while (off[i] != '\0' && tolower((unsigned char) e[i]) == off[i]) {
            i++;
        }
        if (off[i] == '\0' && e[i] == '\0') {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------
// shared device helpers
// ---------------------------------------------------------------------
static inline bool q4k_fence() {
    static const bool f = getenv("GGML_CUDA_NO_Q4K_FENCE") == nullptr;
    return f;
}

// Repacked Q4_K matvec. Block = 256 threads = 4 wave64s; each wave
// computes ROWS=2 output rows; lane l streams sub-block l, l+64, ... —
// consecutive lanes read consecutive 16-byte chunks, a fully-coalesced
// sweep of the nibble plane.
//
//   dot = sum_sub [ (d*sc) * dx * <nibbles . q8> - (dmin*m) * sx ]
//
// with (dx, sx) = block_q8_1.ds — sx is dx * sum(q8), which is exactly
// the dequantized sub-block sum the min-term needs (same contract as
// vec_dot_q4_K_q8_1).
// GGML_CUDA_NO_KQ_HOIST=1: dense Q4_K/Q5_K/Q6_K matvecs and the dense Q4_K GLU run the pre-R10a
// guarded per-row loop (A/B switch for the clamp + hoisted-load change).
// Ported from furnace gfx906-perf ae7fdb2d7 (sixvolts + Claude Fable 5.1).
static inline bool kq_hoist() {
    static const bool h = getenv("GGML_CUDA_NO_KQ_HOIST") == nullptr;
    return h;
}

// Spread 4 bits (b0..b3) to bit 4 of bytes 0..3 - positions the Q5_K
// high bit above the dp4a nibble lanes.
static __device__ __forceinline__ uint32_t repack_spread4(const uint32_t h) {
    return ((h & 1u) << 4) | ((h & 2u) << 11) | ((h & 4u) << 18) | ((h & 8u) << 25);
}

// Spread four 2-bit fields (weight b at bits 2b..2b+1) to bits 4..5 of
// bytes 0..3 — the Q6_K quant's high pair.
static __device__ __forceinline__ uint32_t repack_spread2(const uint32_t h) {
    return ((h & 0x03u) << 4) | ((h & 0x0Cu) << 10)
         | ((h & 0x30u) << 16) | ((h & 0xC0u) << 22);
}

// Bytewise v - 32 on four 6-bit values with no borrow between bytes: setting bit 7
// first keeps every byte >= 128 > 32; clearing it after leaves (v - 32) mod 256, the
// two's-complement int8 that dp4a expects (from reinstinct's Q6_K tile).
// Ported from furnace gfx906-perf 15d76b19d (sixvolts + Claude Opus 5.5).
static __device__ __forceinline__ uint32_t repack_sub32(const uint32_t v) {
    return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

// Q3_K reconstruction: four 2-bit fields to bits 0..1 of bytes 0..3 (the
// low pair) and four 1-bit fields to bit 2 of bytes 0..3 (the high bit).
static __device__ __forceinline__ uint32_t repack_spread2_lo(const uint32_t h) {
    return (h & 0x03u) | ((h & 0x0Cu) << 6)
         | ((h & 0x30u) << 12) | ((h & 0xC0u) << 18);
}
static __device__ __forceinline__ uint32_t repack_spread1_hi(const uint32_t h) {
    return ((h & 1u) << 2) | ((h & 2u) << 9) | ((h & 4u) << 16) | ((h & 8u) << 23);
}

// Q5_K repacked matvec — Q4_K's shape plus the qh plane OR-ed onto the
// --- nibble plane formats: Q4_0 / IQ4_NL / IQ4_XS share 16 nibble bytes + one fp16 scale per
// 32-weight sub-block (crossport R11/R12). The R4 modes (ported from ruby-gfx906 repack.cpp / mv_row.inc)
// store a lossless 4-bit code per IQ2/IQ3 weight in the same 16-byte sub-block chunks, with the original
// super-block d and integer scales in a separate per-256-weight header plane.
// Ported from furnace gfx906-perf 7f70fff53 (sixvolts + Claude Fable 5.1) and ruby-gfx906 (G0ldd1).
enum {
    REPACK_NIB_Q4_0 = 0,
    REPACK_NIB_IQ4NL = 1,
    REPACK_NIB_MXFP4 = 2,
    REPACK_NIB_R4X = 3,   // IQ3_XXS
    REPACK_NIB_R4S = 4,   // IQ3_S
    REPACK_NIB_R42 = 5,   // IQ2_XXS
    REPACK_NIB_R42H = 6,  // IQ2_XS / IQ2_S (a scale per 16 weights)
};

static __host__ __device__ constexpr bool repack_nib_is_r4(const int mode) {
    return mode >= REPACK_NIB_R4X;
}

static __host__ __device__ constexpr bool repack_r4_is_h(const int mode) {
    return mode == REPACK_NIB_R42H;
}

static __host__ __device__ constexpr int repack_r4_hdr_bytes(const int mode) {
    return repack_r4_is_h(mode) ? 16 : 8;
}

static __host__ __device__ inline int64_t repack_r4_nh(const int64_t ne0) {
    const int64_t nb = ne0 / 256;
    return (nb & (nb - 1)) == 0 ? nb + 1 : nb;
}

static inline int repack_r4_mode_from_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: return REPACK_NIB_R4X;
        case GGML_TYPE_IQ3_S:   return REPACK_NIB_R4S;
        case GGML_TYPE_IQ2_XXS: return REPACK_NIB_R42;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return REPACK_NIB_R42H;
        default:                return -1;
    }
}

static inline size_t repack_r4_nbytes(const ggml_type type, const int64_t ne0, const int64_t ne1) {
    const int mode = repack_r4_mode_from_type(type);
    if (mode < 0) {
        GGML_ABORT("unsupported R4 repack type");
    }
    const int64_t nsp = repack_q4k_nsp(ne0);
    const int64_t nh  = repack_r4_nh(ne0);
    return (size_t) ne1 * ((size_t) nsp * 16 + (size_t) nh * repack_r4_hdr_bytes(mode));
}

// bytewise v - 8 on four nibbles without inter-byte borrow: the signed int8 Q4_0 weight dp4a wants
static __device__ __forceinline__ uint32_t repack_sub8(const uint32_t v) {
    return ((v | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

// MXFP4 nibble expand on GCN: 2 v_perm (8-entry magnitude LUT) instead of the 6
// get_int_from_table_16 uses. Host repack canonicalizes code 8 (-0) to 0, so the
// two's-complement sign step never has to handle a negative zero.
static __device__ __forceinline__ int2 repack_mxfp4_lut(const uint32_t q) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t * mags32 = (const uint32_t *) ggml_gcn_mxfp4_magnitudes;
    const uint32_t q_even = q;
    const uint32_t q_odd  = q >> 4;
    const uint32_t sign_even = (q_even >> 3) & 0x01010101u;
    const uint32_t sign_odd  = (q_odd  >> 3) & 0x01010101u;
    const uint32_t mag_even = __builtin_amdgcn_perm(mags32[1], mags32[0], q_even & 0x07070707u);
    const uint32_t mag_odd  = __builtin_amdgcn_perm(mags32[1], mags32[0], q_odd  & 0x07070707u);
    const uint32_t res_x = (mag_even ^ ((sign_even << 8) - sign_even)) + sign_even;
    const uint32_t res_y = (mag_odd  ^ ((sign_odd  << 8) - sign_odd))  + sign_odd;
    return make_int2((int) res_x, (int) res_y);
#else
    return get_int_from_table_16((int) q, kvalues_mxfp4);
#endif
}

// R4 4-bit code -> four signed int8 magnitudes, ported from ruby-gfx906 kq_r4::lut_s.
// Code bit 3 is the sign, bits 0..2 pick the magnitude (3-perm LUT on gfx906).
template <int MODE>
static __device__ __forceinline__ int repack_r4_lut(const uint32_t q) {
    constexpr int V = MODE == REPACK_NIB_R4X ? 0 : MODE == REPACK_NIB_R4S ? 1 : 2;
    const uint32_t t0 = V == 0 ? 0x1C140C04u : V == 1 ? 0x07050301u : 0x002B1908u;
    const uint32_t t1 = V == 0 ? 0x3E342C24u : V == 1 ? 0x0F0D0B09u : 0u;
    const uint32_t t2 = V == 0 ? 0xE4ECF4FCu : V == 1 ? 0xF9FBFDFFu : 0x00D5E7F8u;
    const uint32_t t3 = V == 0 ? 0xC2CCD4DCu : V == 1 ? 0xF1F3F5F7u : 0u;
#if defined(GGML_USE_HIP) && defined(GCN)
    const uint32_t sel = q & 0x07070707u;
    if constexpr (V == 2) {
        const uint32_t fs = (q & 0x03030303u) | ((q >> 1) & 0x04040404u);
        return (int) __builtin_amdgcn_perm(t2, t0, fs);
    }
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t fs = ((q >> 1) & 0x04040404u) | 0x03020100u;
    return (int) __builtin_amdgcn_perm(hi, lo, fs);
#else
    uint32_t r = 0;
    for (int b = 0; b < 4; ++b) {
        const int i = (q >> (8 * b)) & 15;
        const uint32_t t = i < 4 ? t0 : i < 8 ? t1 : i < 12 ? t2 : t3;
        r |= ((t >> (8 * (i & 3))) & 255u) << (8 * b);
    }
    return (int) r;
#endif
}

// one nibble word (weights 4j..4j+3 low, 16+4j..16+4j+3 high) to two signed int8 dp4a words
template <int MODE>
static __device__ __forceinline__ void repack_nib_decode(const uint32_t q, int & lo, int & hi) {
    if constexpr (MODE == REPACK_NIB_Q4_0) {
        lo = (int) repack_sub8( q       & 0x0F0F0F0Fu);
        hi = (int) repack_sub8((q >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (MODE == REPACK_NIB_MXFP4) {
        const int2 v = repack_mxfp4_lut(q);
        lo = v.x;
        hi = v.y;
    } else if constexpr (repack_nib_is_r4(MODE)) {
        lo = repack_r4_lut<MODE>(q);
        hi = repack_r4_lut<MODE>(q >> 4);
    } else {
        const int2 v = get_int_from_table_16((int) q, kvalues_iq4nl);
        lo = v.x;
        hi = v.y;
    }
}

// Scale-plane entry for the nibble formats: MXFP4 has a 1-byte e8m0 scale (the stock 0.5
// fold matches vec_dot_mxfp4_q8_1), the others a 2-byte fp16 scale per sub-block.
template <int MODE>
static __device__ __forceinline__ float repack_nib_scale(const uint8_t * scales, const size_t idx) {
    if constexpr (MODE == REPACK_NIB_MXFP4) {
        return ggml_cuda_e8m0_to_fp32(scales[idx]) * 0.5f;
    } else {
        const uint16_t db = reinterpret_cast<const uint16_t *>(scales)[idx];
        return __half2float(*reinterpret_cast<const __half *>(&db));
    }
}

// R4 scale for one 32-weight sub-block: d comes from the 256-weight block header, the integer
// scale nibble from its packed scales. H modes (IQ2_XS / IQ2_S) have one scale per 16 weights.
template <int MODE>
static __device__ __forceinline__ void repack_r4_scale(const uint8_t * hdr_plane, const int64_t row,
        const int64_t ne0, const uint32_t sb, float & s_lo, float & s_hi) {
    const int hdrb = repack_r4_hdr_bytes(MODE);
    const int64_t nh = repack_r4_nh(ne0);
    const uint8_t * h = hdr_plane + ((size_t) row * nh + (sb >> 3)) * hdrb;
    const float d = __half2float(*reinterpret_cast<const __half *>(h));
    const float f = d * (MODE == REPACK_NIB_R4X ? 0.25f : MODE == REPACK_NIB_R4S ? 1.0f : 0.125f);
    const int c = (int) (sb & 7);
    if constexpr (MODE == REPACK_NIB_R42H) {
        const uint8_t sc = h[4 + c];
        s_lo = f * (float) (1 + 2 * (int) (sc & 15u));
        s_hi = f * (float) (1 + 2 * (int) (sc >> 4));
    } else {
        const uint32_t scw = *reinterpret_cast<const uint32_t *>(h + 4);
        s_lo = s_hi = f * (float) (1 + 2 * (int) ((scw >> (4 * c)) & 15u));
    }
}

// Decode matvec on the nibble + scale planes, ROWS=2 per wave (reinstinct's matvec_q4_0_repacked).
// Q4_0 folds the constant -8 into the integer domain against the quantized activation sum
// (xqsum = sum dp4a(1, xq)), one hoisted per sub-block; dw*dx*(idot - 8*xqsum) is then the exact
// integer dot the sub8 form computes, so this, the nc kernel and the MMQ tile agree exactly. The
// codebook modes decode the nibbles (two perm lookups per word) and dot directly.
template <int NTMAX>
static __device__ __forceinline__ bool moe_dedup_route(
        const int32_t * __restrict__ ids, const int n_used, const int n_tok, int & e, int (&sl)[NTMAX]) {
    const int lane = threadIdx.x % 64;
    const int a    = blockIdx.y;
    const int tok  = a / n_used;
    const int idv  = lane < n_used*n_tok ? ids[lane] : -1;
    e = __builtin_amdgcn_readlane(idv, a);
    const uint64_t m = __ballot(idv == e);
    if (m & ((uint64_t{1} << (tok*n_used)) - 1)) {
        return false; // an earlier token owns e
    }
#pragma unroll
    for (int t = 0; t < NTMAX; ++t) {
        const uint64_t mt = t < n_tok ? (m >> (t*n_used)) & ((uint64_t{1} << n_used) - 1) : 0;
        sl[t] = (t >= tok && mt) ? __builtin_ctzll(mt) : -1;
    }
    return true;
}

static inline bool moe_dedup_enabled() {
    static const bool disabled = getenv("GGML_CUDA_NO_MOE_DEDUP") != nullptr;
    return !disabled;
}

struct q8_multi_args {
    const uint8_t * w[3];
    float *         y[3];
    uint32_t        ne1[3];
    uint32_t        start[3];
};

// internal host helpers shared between translation units
const block_q8_1 * repack_quantize_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
        int64_t ne10_padded, ggml_cuda_pool_alloc<char> & fallback, cudaStream_t stream);
void repack_gcn_expand_x_slots(const block_q8_1 * xq, block_q8_1 * xe,
        int x_stride, int n_used, int n_assign, cudaStream_t stream);

// kernel launch wrappers implemented in the per-family translation units
void repack_gcn_launch_col(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, cudaStream_t stream);
bool repack_gcn_launch_kq_ncols(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream);
bool repack_gcn_launch_q2_ncols(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream);
void repack_gcn_launch_q2_col(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, cudaStream_t stream);
void repack_gcn_launch_kq_nc(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream);
void repack_gcn_launch_mmq_dense(int tn, ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream);
void repack_gcn_launch_mmq_id(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        uint32_t ne00, uint32_t ne01, uint32_t x_stride,
        const int32_t * ids_src1, const int32_t * ids_dst, const int32_t * expert_bounds,
        const int32_t * tile_off, const int32_t * tile_expert,
        uint32_t n_expert, size_t expert_stride, uint32_t dst_s1, int64_t max_tiles, cudaStream_t stream);
void repack_gcn_launch_id_cols(ggml_type eff, const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne02, int64_t n_assign,
        const int32_t * ids_d, size_t expert_stride, uint32_t xs_eff, uint32_t dst_s1, cudaStream_t stream);

// Q8_0 paths
void repack_gcn_q8_col(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        uint32_t ne00, uint32_t ne01, cudaStream_t stream);
bool repack_gcn_q8_dense_slice(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        int64_t ne00, int64_t ne01, int64_t ne11, int64_t x_stride, cudaStream_t stream);
void repack_gcn_q8_id_col(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        uint32_t ne00, uint32_t ne01, uint32_t ne02, uint32_t n_assign,
        const int32_t * ids_d, size_t expert_stride, uint32_t xs_eff, uint32_t dst_s1, cudaStream_t stream);
