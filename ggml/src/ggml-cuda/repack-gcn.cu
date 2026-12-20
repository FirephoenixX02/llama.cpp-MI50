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
#include <vector>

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
//   Q5_1: 16 nib + 4 qh + 4 (d, m fp16) per sub-block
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
    return (type == GGML_TYPE_Q3_K && relabel) ? GGML_TYPE_Q6_K : type;
}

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
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:  return (size_t) ne1 * nsp * 18;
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

bool ggml_cuda_repack_tensor_supported(const ggml_tensor * t) {
    // 2D weights (MUL_MAT) or 3D per-expert stacks (MUL_MAT_ID)
    if ((ggml_n_dims(t) != 2 && ggml_n_dims(t) != 3) || !ggml_is_contiguous(t)) {
        return false;
    }
    switch (t->type) {
        // K-quants: on by default, one switch per tensor type (GGML_CUDA_REPACK_Q3_K / _Q4_K / _Q5_K / _Q6_K).
        // Q3_K is stored and run as Q6_K planes (repack_eff_type), but the switch follows the tensor type:
        // _Q6_K=0 leaves Q3_K tensors repacked on the Q6_K kernels, and _Q3_K=0 does not touch Q6_K tensors.
        // A tensor that is not repacked runs the stock MMQ / mmvq path. The fused gate/up GLU decode kernel
        // exists only for repacked weights, so _Q4_K=0 also gives up that fusion for Q4_K gate/up pairs.
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K: {
            static const bool q3k = repack_env_enabled("GGML_CUDA_REPACK_Q3_K", true);
            static const bool q4k = repack_env_enabled("GGML_CUDA_REPACK_Q4_K", true);
            static const bool q5k = repack_env_enabled("GGML_CUDA_REPACK_Q5_K", true);
            static const bool q6k = repack_env_enabled("GGML_CUDA_REPACK_Q6_K", true);
            const bool on = t->type == GGML_TYPE_Q3_K ? q3k :
                            t->type == GGML_TYPE_Q4_K ? q4k :
                            t->type == GGML_TYPE_Q5_K ? q5k : q6k;
            return on && t->ne[0] % 256 == 0;
        }
        case GGML_TYPE_Q8_0: {
            // Default-on since 2026-11-05: the retuned repacked matvec (short-row seg, splitk,
            // flat/rowu, LDS nc and LDS rows) now wins decode too - Spark-X2.6-4B-Q8_0 pp512
            // +57% and tg128 +6% vs the stock path. GGML_CUDA_REPACK_Q8_0=off opts out.
            static const bool q8 = repack_env_enabled("GGML_CUDA_REPACK_Q8_0", true);
            return q8 && t->ne[0] % 32 == 0;
        }
        case GGML_TYPE_Q5_1: {
            // K only needs to be a multiple of 32 (qwen4exp ffn_down_exps has K=640);
            // GGML_CUDA_REPACK_Q5_1=off opts out.
            static const bool q51 = repack_env_enabled("GGML_CUDA_REPACK_Q5_1", true);
            return q51 && t->ne[0] % 32 == 0;
        }
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q2_0: {
            // 2-bit planes (6.4 in ARCHITECTURE.md): dense 2D weights only, no expert kernels yet.
            // One switch per type, GGML_CUDA_REPACK_Q2_K / _Q2_0=0 opts out.
            static const bool q2k = repack_env_enabled("GGML_CUDA_REPACK_Q2_K", true);
            static const bool q20 = repack_env_enabled("GGML_CUDA_REPACK_Q2_0", true);
            const bool on  = t->type == GGML_TYPE_Q2_K ? q2k : q20;
            const int64_t qk = t->type == GGML_TYPE_Q2_K ? 256 : 64;
            return on && ggml_n_dims(t) == 2 && t->ne[0] % qk == 0;
        }
        case GGML_TYPE_BF16: {
            // gfx906 has no bf16 compute: the stock path dequantizes to f32 and runs Sgemm,
            // at half the packed-f16 Hgemm rate. Store 2D MUL_MAT weights as f16 instead
            // (2 bytes either way; 0.8B pp512 +33% on MI50, PPL measured unchanged). GGML_CUDA_REPACK_BF16=off
            // opts out; GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16 would read the f16 bits as bf16, so it opts out too.
            static const bool bf16 = repack_env_enabled("GGML_CUDA_REPACK_BF16", true);
            static const bool compute_ok = [] {
                const char * e = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
                return !(e != nullptr && tolower((unsigned char) e[0]) == 'b' && tolower((unsigned char) e[1]) == 'f');
            }();
            return bf16 && compute_ok && ggml_n_dims(t) == 2;
        }
        case GGML_TYPE_Q4_0: {
            // 2D weights only (no expert kernels yet); GGML_CUDA_REPACK_Q4_0=0 opts out
            // (ported from furnace gfx906-perf 7f70fff53, sixvolts + Claude Fable 5.1)
            static const bool q40 = repack_env_enabled("GGML_CUDA_REPACK_Q4_0", true);
            return q40 && ggml_n_dims(t) == 2 && t->ne[0] % 32 == 0;
        }
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S: {
            // the IQ family relabels onto the Q4_0 planes (IQ4_NL exactly; IQ4_XS / IQ3_S with the
            // sub-block scale folded to fp16, and IQ3_S at 4.5 instead of 3.44 bpw on device);
            // 2D weights only. GGML_CUDA_REPACK_IQ=0 opts out.
            static const bool iq = repack_env_enabled("GGML_CUDA_REPACK_IQ", true);
            return iq && ggml_n_dims(t) == 2 && t->ne[0] % (t->type == GGML_TYPE_IQ4_NL ? 32 : 256) == 0;
        }
        default:             return false;
    }
}

// ---------------------------------------------------------------------
// host-side repack (one-shot at weight upload)
// ---------------------------------------------------------------------

// ggml-quants.c's get_scale_min_k4: unpack sub-block j's 6-bit (sc, m)
// from the 12-byte packed scales array.
static inline void repack_get_scale_min_k4(const int j, const uint8_t * q, uint8_t * sc, uint8_t * m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >>   4) | ((q[j    ] >> 6) << 4);
    }
}

static void repack_q4k_host(const block_q4_K * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    const size_t  sm_len   = (size_t) ne1 * nsp * 2;

    // The padding sub-block (when nsp != ne0/32) must read as zero
    // weights with zero scales so the kernel can include it harmlessly.
    memset(dst, 0, nib_len + sm_len + (size_t) ne1 * n_blocks * 4);

    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q4_K * b = &blocks[row * n_blocks + blk];

            // superblock plane: raw fp16 d, dmin per 256 weights
            // (block_q4_K starts with d at byte 0, dmin at byte 2 —
            // guaranteed by the ggml-common.h size/layout asserts)
            uint8_t * dd = dst + nib_len + sm_len + (size_t)(row * n_blocks + blk) * 4;
            memcpy(dd, b, 4);

            for (int s = 0; s < 8; s++) {
                const int64_t gsb = blk * 8 + s; // sub-block index within the row

                // this sub-block's 32 nibble weights: qs bytes (s/2)*32..+32,
                // even sub-blocks take low nibbles, odd take high
                const uint8_t * qs = b->qs + (s >> 1) * 32;
                uint8_t w[32];
                if ((s & 1) == 0) {
                    for (int k = 0; k < 32; k++) { w[k] = qs[k] & 0x0F; }
                } else {
                    for (int k = 0; k < 32; k++) { w[k] = qs[k] >> 4; }
                }

                // nibble plane: byte 4j+b = w[4j+b] | (w[16+4j+b] << 4),
                // so uint32 j feeds dp4a with weights 4j..4j+3 / 16+4j..+3
                uint8_t * nib = dst + (size_t)(row * nsp + gsb) * 16;
                for (int j = 0; j < 4; j++) {
                    for (int bb = 0; bb < 4; bb++) {
                        nib[j * 4 + bb] = w[4 * j + bb] | (w[16 + 4 * j + bb] << 4);
                    }
                }

                // scale plane: 6-bit sc then m as two u8
                uint8_t sc, m;
                repack_get_scale_min_k4(s, b->scales, &sc, &m);
                uint8_t * sm = dst + nib_len + (size_t)(row * nsp + gsb) * 2;
                sm[0] = sc;
                sm[1] = m;
            }
        }
    }
}

// Q5_K: like Q4_K plus a qh plane — per sub-block one u32 whose bit
// 4g+b is the 5th bit of weight b of dp4a group g.
static void repack_q5k_host(const block_q5_K * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    const size_t  qh_len   = (size_t) ne1 * nsp * 4;
    const size_t  sm_len   = (size_t) ne1 * nsp * 2;

    memset(dst, 0, nib_len + qh_len + sm_len + (size_t) ne1 * n_blocks * 4);

    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q5_K * b = &blocks[row * n_blocks + blk];

            uint8_t * dd = dst + nib_len + qh_len + sm_len + (size_t)(row * n_blocks + blk) * 4;
            memcpy(dd, b, 4); // fp16 d, dmin lead the block

            for (int s = 0; s < 8; s++) {
                const int64_t gsb = blk * 8 + s;
                const uint8_t * qs = b->qs + (s >> 1) * 32;

                uint8_t w[32], hb[32];
                for (int k = 0; k < 32; k++) {
                    w[k]  = ((s & 1) == 0) ? (qs[k] & 0x0F) : (qs[k] >> 4);
                    hb[k] = (b->qh[k] >> s) & 1;
                }

                uint8_t * nib = dst + (size_t)(row * nsp + gsb) * 16;
                uint32_t qh_packed = 0;
                for (int j = 0; j < 4; j++) {
                    for (int bb = 0; bb < 4; bb++) {
                        nib[j * 4 + bb] = w[4 * j + bb] | (w[16 + 4 * j + bb] << 4);
                        // dp4a group 2j holds weights 4j+bb, group 2j+1 holds 16+4j+bb
                        qh_packed |= (uint32_t) hb[4 * j + bb]      << (4 * (2 * j)     + bb);
                        qh_packed |= (uint32_t) hb[16 + 4 * j + bb] << (4 * (2 * j + 1) + bb);
                    }
                }
                memcpy(dst + nib_len + (size_t)(row * nsp + gsb) * 4, &qh_packed, 4);

                uint8_t sc, m;
                repack_get_scale_min_k4(s, b->scales, &sc, &m);
                uint8_t * sm = dst + nib_len + qh_len + (size_t)(row * nsp + gsb) * 2;
                sm[0] = sc;
                sm[1] = m;
            }
        }
    }
}

// Q6_K: nibble plane + 8-byte h2 plane (the 6-bit quant's high pair per
// weight, 2 bits at position 2b of byte g) + signed per-16-weight scale
// pairs + d-only superblock plane.
static void repack_q6k_host(const block_q6_K * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    const size_t  h2_len   = (size_t) ne1 * nsp * 8;
    const size_t  sm_len   = (size_t) ne1 * nsp * 2;

    memset(dst, 0, nib_len + h2_len + sm_len + (size_t) ne1 * n_blocks * 2);

    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q6_K * b = &blocks[row * n_blocks + blk];

            memcpy(dst + nib_len + h2_len + sm_len + (size_t)(row * n_blocks + blk) * 2, &b->d, 2);

            for (int s = 0; s < 8; s++) {
                const int64_t gsb  = blk * 8 + s;
                const int     chunk = s / 4;
                const int     quad  = s % 4;
                const int     ql_off = chunk * 64;
                const int     qh_off = chunk * 32;

                uint8_t lo[32], hi[32];
                for (int k = 0; k < 32; k++) {
                    const uint8_t qh = b->qh[qh_off + k];
                    switch (quad) {
                        case 0:  lo[k] = b->ql[ql_off + k]      & 0x0F; hi[k] =  qh       & 3; break;
                        case 1:  lo[k] = b->ql[ql_off + k + 32] & 0x0F; hi[k] = (qh >> 2) & 3; break;
                        case 2:  lo[k] = b->ql[ql_off + k]      >> 4;   hi[k] = (qh >> 4) & 3; break;
                        default: lo[k] = b->ql[ql_off + k + 32] >> 4;   hi[k] = (qh >> 6) & 3; break;
                    }
                }

                uint8_t * nib = dst + (size_t)(row * nsp + gsb) * 16;
                uint8_t h2p[8] = {};
                for (int j = 0; j < 4; j++) {
                    for (int bb = 0; bb < 4; bb++) {
                        nib[j * 4 + bb] = lo[4 * j + bb] | (lo[16 + 4 * j + bb] << 4);
                        h2p[2 * j]     |= hi[4 * j + bb]      << (2 * bb);
                        h2p[2 * j + 1] |= hi[16 + 4 * j + bb] << (2 * bb);
                    }
                }
                memcpy(dst + nib_len + (size_t)(row * nsp + gsb) * 8, h2p, 8);

                uint8_t * sm = dst + nib_len + h2_len + (size_t)(row * nsp + gsb) * 2;
                sm[0] = (uint8_t) b->scales[chunk * 8 + quad * 2];
                sm[1] = (uint8_t) b->scales[chunk * 8 + quad * 2 + 1];
            }
        }
    }
}

// Q3_K: the 3-bit quant stays sub-nibble to fit VRAM. A lo2 plane (low 2
// bits, packed like Q6_K's h2) and a hi1 plane (high bit, packed like
// Q5_K's qh) reconstruct q3 = lo2 | (hbit << 2) at compute. Symmetric
// like Q6_K (bias 4) with a signed per-16-weight scale pair (unpacked
// 6-bit scale minus 32) and a d-only superblock plane.
static void repack_q3k_host(const block_q3_K * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  lo2_len  = (size_t) ne1 * nsp * 8;
    const size_t  hi1_len  = (size_t) ne1 * nsp * 4;
    const size_t  sm_len   = (size_t) ne1 * nsp * 2;

    memset(dst, 0, lo2_len + hi1_len + sm_len + (size_t) ne1 * n_blocks * 2);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q3_K * b = &blocks[row * n_blocks + blk];

            memcpy(dst + lo2_len + hi1_len + sm_len + (size_t)(row * n_blocks + blk) * 2, &b->d, 2);

            // ggml-quants.c dequantize_row_q3_K: unpack the 16 6-bit scales
            uint32_t aux[4];
            memcpy(aux, b->scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const uint8_t * sc6 = (const uint8_t *) aux;

            for (int s = 0; s < 8; s++) {
                const int64_t gsb   = blk * 8 + s;
                const int     n     = s >> 2;
                const int     shift = 2 * (s & 3);
                const uint8_t * qs  = b->qs + n * 32;

                uint8_t  lo2[32], hb[32];
                for (int k = 0; k < 32; k++) {
                    lo2[k] = (qs[k] >> shift) & 3;
                    hb[k]  = (b->hmask[k] >> s) & 1;
                }

                // lo2 plane: byte 2j holds the low-half group j (weights
                // 4j..), byte 2j+1 the high-half (weights 16+4j..), weight
                // b at bits 2b..2b+1 -- the Q6_K h2 packing.
                uint8_t lo2p[8] = {};
                uint32_t hi1p = 0;
                for (int j = 0; j < 4; j++) {
                    for (int bb = 0; bb < 4; bb++) {
                        lo2p[2 * j]     |= lo2[4 * j + bb]      << (2 * bb);
                        lo2p[2 * j + 1] |= lo2[16 + 4 * j + bb] << (2 * bb);
                        hi1p |= (uint32_t) hb[4 * j + bb]      << (8 * j + bb);
                        hi1p |= (uint32_t) hb[16 + 4 * j + bb] << (8 * j + 4 + bb);
                    }
                }
                memcpy(dst + (size_t)(row * nsp + gsb) * 8, lo2p, 8);
                memcpy(dst + lo2_len + (size_t)(row * nsp + gsb) * 4, &hi1p, 4);

                uint8_t * sm = dst + lo2_len + hi1_len + (size_t)(row * nsp + gsb) * 2;
                sm[0] = (uint8_t) (int8_t) ((int) sc6[2 * s]     - 32);
                sm[1] = (uint8_t) (int8_t) ((int) sc6[2 * s + 1] - 32);
            }
        }
    }
}

// Q3_K relabelled to Q6_K planes (exact): w = d*(sc-32)*(q3-4) = d*(sc-32)*((q3+28)-32), so q6 = q3+28
// and the signed per-16-weight scales carry over unchanged. Same plane layout as repack_q6k_host.
// Ported from furnace gfx906-perf 7f70fff53 (sixvolts + Claude Fable 5.1).
static void repack_q3k_as_q6k_host(const block_q3_K * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    const size_t  h2_len   = (size_t) ne1 * nsp * 8;
    const size_t  sm_len   = (size_t) ne1 * nsp * 2;
    memset(dst, 0, nib_len + h2_len + sm_len + (size_t) ne1 * n_blocks * 2);
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q3_K * b = &blocks[row * n_blocks + blk];
            memcpy(dst + nib_len + h2_len + sm_len + (size_t)(row * n_blocks + blk) * 2, &b->d, 2);
            uint32_t aux[4];
            memcpy(aux, b->scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const uint8_t * sc6 = (const uint8_t *) aux;
            for (int s = 0; s < 8; s++) {
                const int64_t gsb   = blk * 8 + s;
                const int     n     = s >> 2;
                const int     shift = 2 * (s & 3);
                const uint8_t * qs  = b->qs + n * 32;
                uint8_t lo[32], hi[32];
                for (int k = 0; k < 32; k++) {
                    const int q6 = (((qs[k] >> shift) & 3) | (((b->hmask[k] >> s) & 1) << 2)) + 28;
                    lo[k] = (uint8_t) (q6 & 0x0F);
                    hi[k] = (uint8_t) (q6 >> 4);
                }
                uint8_t * nib = dst + (size_t)(row * nsp + gsb) * 16;
                uint8_t h2p[8] = {};
                for (int j = 0; j < 4; j++) {
                    for (int bb = 0; bb < 4; bb++) {
                        nib[j * 4 + bb] = lo[4 * j + bb] | (lo[16 + 4 * j + bb] << 4);
                        h2p[2 * j]     |= hi[4 * j + bb]      << (2 * bb);
                        h2p[2 * j + 1] |= hi[16 + 4 * j + bb] << (2 * bb);
                    }
                }
                memcpy(dst + nib_len + (size_t)(row * nsp + gsb) * 8, h2p, 8);
                uint8_t * sm = dst + nib_len + h2_len + (size_t)(row * nsp + gsb) * 2;
                sm[0] = (uint8_t) (int8_t) ((int) sc6[2 * s]     - 32);
                sm[1] = (uint8_t) (int8_t) ((int) sc6[2 * s + 1] - 32);
            }
        }
    }
}

// ggml_half is a device half type in this TU: read the superblock scale by its bits
static inline float repack_half_bits_to_f32(const void * p) {
    uint16_t b;
    memcpy(&b, p, 2);
    return ggml_fp16_to_fp32(b);
}

// IQ4_NL onto the Q4_0 planes: same 32-weight blocks (fp16 d, 16 nibble bytes), exact.
static void repack_iq4_nl_host(const block_iq4_nl * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 32;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    memset(dst, 0, nib_len + (size_t) ne1 * nsp * 2);
    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_iq4_nl * b = &blocks[row * n_blocks + blk];
            const size_t idx = (size_t)(row * nsp + blk);
            memcpy(dst + idx * 16, b->qs, 16);
            memcpy(dst + nib_len + idx * 2, &b->d, 2);
        }
    }
}

// IQ4_XS onto the Q4_0 planes: the 8 sub-blocks' nibbles copied, d*(ls-32) folded to one fp16 per
// sub-block (<= 2^-11 relative rounding; not bit-exact against ggml's dequant).
static void repack_iq4_xs_host(const block_iq4_xs * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    memset(dst, 0, nib_len + (size_t) ne1 * nsp * 2);
    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_iq4_xs * b = &blocks[row * n_blocks + blk];
            const float d = repack_half_bits_to_f32(&b->d);
            for (int ib = 0; ib < 8; ib++) {
                const size_t idx = (size_t)(row * nsp + blk * 8 + ib);
                memcpy(dst + idx * 16, b->qs + 16 * ib, 16);
                const int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4);
                const ggml_fp16_t dl = ggml_fp32_to_fp16(d * (float) (ls - 32));
                memcpy(dst + nib_len + idx * 2, &dl, 2);
            }
        }
    }
}

// IQ3_S onto the nibble planes: ggml's own dequantizer recovers each weight as db * v with v an odd
// integer in -15..15, stored as the nibble (v + 15) / 2 (the device codebook is 2n - 15), and
// db = d * (1 + 2*s) folded to fp16 per sub-block. 4.5 bpw on device for 3.44 on disk.
static void repack_iq3_s_host(const block_iq3_s * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    memset(dst, 0, nib_len + (size_t) ne1 * nsp * 2);
    std::vector<float> yf(256);
    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_iq3_s * b = &blocks[row * n_blocks + blk];
            dequantize_row_iq3_s(b, yf.data(), 256);
            const float d = repack_half_bits_to_f32(&b->d);
            for (int ib = 0; ib < 8; ib++) {
                const size_t idx = (size_t)(row * nsp + blk * 8 + ib);
                const float db = d * (float) (1 + 2 * ((b->scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
                uint8_t * nib = dst + idx * 16;
                for (int k = 0; k < 16; k++) {
                    const int v0 = (int) lroundf(yf[32 * ib + k]      / db); // odd, -15..15
                    const int v1 = (int) lroundf(yf[32 * ib + k + 16] / db);
                    nib[k] = (uint8_t) (((v0 + 15) >> 1) | (((v1 + 15) >> 1) << 4));
                }
                const ggml_fp16_t dl = ggml_fp32_to_fp16(db);
                memcpy(dst + nib_len + idx * 2, &dl, 2);
            }
        }
    }
}

// Q8_0: two planes — 32 aligned qs bytes per sub-block, then the fp16
// d-scales as their own stream. Same bytes as on-disk modulo padding;
// the win is alignment (one i32 load per sdot4 instead of two
// uint16 loads OR-shifted around the on-disk 2-byte offset).
static void repack_q8_0_host(const block_q8_0 * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 32;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  qs_len   = (size_t) ne1 * nsp * 32;

    memset(dst, 0, qs_len + (size_t) ne1 * nsp * 2);

    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q8_0 * b = &blocks[row * n_blocks + blk];
            memcpy(dst + (size_t)(row * nsp + blk) * 32, b->qs, 32);
            memcpy(dst + qs_len + (size_t)(row * nsp + blk) * 2, &b->d, 2);
        }
    }
}

// Q5_1: nibble plane (qs as-is), qh plane in the Q5_K dp4a-group bit order, (d, m) plane.
static void repack_q5_1_host(const block_q5_1 * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 32;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    const size_t  qh_len   = (size_t) ne1 * nsp * 4;

    memset(dst, 0, nib_len + qh_len + (size_t) ne1 * nsp * 4);

    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q5_1 * b = &blocks[row * n_blocks + blk];
            const size_t idx = (size_t)(row * nsp + blk);

            memcpy(dst + idx * 16, b->qs, 16);

            uint32_t qh_raw;
            memcpy(&qh_raw, b->qh, 4);
            uint32_t qh_packed = 0;
            for (int j = 0; j < 4; j++) {
                for (int bb = 0; bb < 4; bb++) {
                    // dp4a group 2j holds weights 4j+bb, group 2j+1 holds 16+4j+bb
                    qh_packed |= ((qh_raw >> (4 * j + bb))      & 1u) << (4 * (2 * j)     + bb);
                    qh_packed |= ((qh_raw >> (16 + 4 * j + bb)) & 1u) << (4 * (2 * j + 1) + bb);
                }
            }
            memcpy(dst + nib_len + idx * 4, &qh_packed, 4);
            memcpy(dst + nib_len + qh_len + idx * 4, &b->dm, 4);
        }
    }
}

// Q4_0: nibble plane (qs as-is: byte k = weight k low / k+16 high, the dp4a group order) and an
// fp16 d plane. The pad sub-block reads as zero weights with a zero scale.
// Ported from furnace gfx906-perf 7f70fff53 (sixvolts + Claude Fable 5.1).
static void repack_q4_0_host(const block_q4_0 * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 32;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    memset(dst, 0, nib_len + (size_t) ne1 * nsp * 2);
    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q4_0 * b = &blocks[row * n_blocks + blk];
            const size_t idx = (size_t)(row * nsp + blk);
            memcpy(dst + idx * 16, b->qs, 16);
            memcpy(dst + nib_len + idx * 2, &b->d, 2);
        }
    }
}

// Q2_K: 16-weight chunks in the dp4a-ready transposed packing (see repack_q2_pad), the
// sc|m bytes in sub-block order, then raw fp16 d, dmin per 256 weights. Same 84 B per
// superblock as block_q2_K, so the buffer is the size of the file tensor.
static void repack_q2k_host(const block_q2_K * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 256;
    const int64_t qrow     = repack_q2_qrow(ne0);
    uint8_t * qp = dst;
    uint8_t * sp = dst + (size_t) ne1 * qrow;
    uint8_t * dp = sp + (size_t) ne1 * (ne0 / 16);

    // zero the 16 B quant-plane pad so a padded row reads as zero weights
    for (int64_t row = 0; row < ne1; row++) {
        memset(qp + (size_t) row * qrow + ne0 / 4, 0, qrow - ne0 / 4);
    }

    for (int64_t row = 0; row < ne1; row++) {
        const block_q2_K * b = &blocks[row * n_blocks];
        uint32_t * qd = (uint32_t *)(qp + (size_t) row * qrow);
        uint8_t  * sd = sp + (size_t) row * (ne0 / 16);
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const uint8_t * qs = b[blk].qs;
            for (int u = 0; u < 16; u++) {
                // chunk u covers weights 16u..16u+15: 128-weight group g, shift j, half h
                const int     g   = u >> 3;
                const int     m   = u & 7;
                const int     j   = m >> 1;
                const int     h   = m & 1;
                const uint8_t * s = qs + 32 * g + 16 * h;
                uint32_t w = 0;
                for (int jj = 0; jj < 4; jj++) {      // byte = weight 4k+jj lane
                    for (int k = 0; k < 4; k++) {    // field = q8_1 word
                        w |= (uint32_t)((s[4 * k + jj] >> (2 * j)) & 3) << (2 * k + 8 * jj);
                    }
                }
                qd[blk * 16 + u] = w;
                sd[blk * 16 + u] = b[blk].scales[u];
            }
            memcpy(dp + (size_t) row * n_blocks * 4 + blk * 4, &b[blk].dm, 4);
        }
    }
}

// Q2_0: same 16-weight chunks (source: byte 4u+k holds weights 16u+4k..+4k+3), then the
// block's fp16 d per 64 weights. 18 B per 64 weights, as in the file.
static void repack_q2_0_host(const block_q2_0 * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 64;
    const int64_t qrow     = repack_q2_qrow(ne0);
    uint8_t  * qp = dst;
    uint16_t * dp = (uint16_t *)(dst + (size_t) ne1 * qrow);

    for (int64_t row = 0; row < ne1; row++) {
        memset(qp + (size_t) row * qrow + ne0 / 4, 0, qrow - ne0 / 4);
    }

    for (int64_t row = 0; row < ne1; row++) {
        const block_q2_0 * b = &blocks[row * n_blocks];
        uint32_t * qd = (uint32_t *)(qp + (size_t) row * qrow);
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const uint8_t * qs = b[blk].qs;
            for (int u = 0; u < 4; u++) {
                uint32_t w = 0;
                for (int jj = 0; jj < 4; jj++) {
                    for (int k = 0; k < 4; k++) {
                        w |= (uint32_t)((qs[4 * u + k] >> (2 * jj)) & 3) << (2 * k + 8 * jj);
                    }
                }
                qd[blk * 4 + u] = w;
            }
            memcpy(&dp[row * n_blocks + blk], &b[blk].d, 2);
        }
    }
}

// ---------------------------------------------------------------------
// kernels (GCN only — guarded so non-HIP / non-GCN builds still compile)
// ---------------------------------------------------------------------

// --- MUL_MAT_ID support -----------------------------------------------
// Expert routing comes compacted from ggml_cuda_launch_mm_ids_helper:
// assignment index a in [0, n_assign) is expert-sorted; expert_bounds
// gives each expert's [start, end) range; ids_src1[a] is the flat
// column index into the naturally-ordered activation buffer; ids_dst[a]
// is the flat destination column. Weights for expert e live at
// wbase + e * expert_stride (per-expert repacked slabs, identical
// layout to the 2D case).

// tile_off[e] = exclusive prefix sum of per-expert token-tile counts
// (BN-sized tiles), tile_off[n_expert] = total; tile_expert[tile] = the
// expert owning that tile. One 1024-thread block, Hillis-Steele scan
// over chunks of 1024 experts with a running carry.
template <int BN>
static __global__ void __launch_bounds__(1024, 1) repack_tile_map(
        const int32_t * __restrict__ expert_bounds, int32_t * __restrict__ tile_off,
        int32_t * __restrict__ tile_expert, const int n_expert) {
    __shared__ int s[1024];
    const int t = threadIdx.x;
    int carry = 0;
    for (int e0 = 0; e0 < n_expert; e0 += 1024) {
        const int e   = e0 + t;
        const int cnt = e < n_expert ? (expert_bounds[e + 1] - expert_bounds[e] + BN - 1) / BN : 0;
        s[t] = cnt;
        __syncthreads();
        for (int off = 1; off < 1024; off <<= 1) {
            const int v = t >= off ? s[t - off] : 0;
            __syncthreads();
            s[t] += v;
            __syncthreads();
        }
        const int excl = carry + s[t] - cnt;
        if (e < n_expert) {
            tile_off[e] = excl;
            for (int k = 0; k < cnt; k++) {
                tile_expert[excl + k] = e;
            }
        }
        carry += s[1023];
        __syncthreads();
    }
    if (t == 0) {
        tile_off[n_expert] = carry;
    }
}

// mm_ids_helper no longer emits expert_bounds. Rebuild it from the compact
// routing: count each assignment's expert, then turn the counts into the
// exclusive prefix sum the tile map expects.
static __global__ void repack_expert_histogram(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ ids_dst,
        int32_t * __restrict__ expert_bounds, const int si1, const int n_expert_used,
        const int n_assign, const int n_expert) {
    for (int a = blockIdx.x * blockDim.x + threadIdx.x; a < n_assign; a += gridDim.x * blockDim.x) {
        const int d   = ids_dst[a];
        const int it  = d / n_expert_used;
        const int iex = d - it * n_expert_used;
        const int e   = ids[it * si1 + iex];
        if (e >= 0 && e < n_expert) {
            atomicAdd(&expert_bounds[e + 1], 1);
        }
    }
}

static __global__ void repack_expert_bounds_scan(int32_t * __restrict__ expert_bounds, const int n_expert) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int e = 1; e <= n_expert; ++e) {
            expert_bounds[e] += expert_bounds[e - 1];
        }
    }
}

// GGML_CUDA_NO_Q4K_FENCE=1: drop the scheduling barrier after the hoisted loads in the dense Q4_K
// matvec / GLU (crossport P1b: without it the scheduler splits each trip into load / wait / dot;
// 78 -> 70 us on 17408x5120). Only Q4_K: it did nothing on Q8_0 and hurt Q6_K / Q4_0.
// Ported from furnace gfx906-perf b8eb8050f (sixvolts + Claude Fable 5.1).
static bool q4k_fence() {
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
static bool kq_hoist() {
    static const bool h = getenv("GGML_CUDA_NO_KQ_HOIST") == nullptr;
    return h;
}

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

// --- nibble + fp16 scale plane formats (Q4_0 now; IQ4_NL / IQ4_XS / IQ3_S relabel onto the same
// planes with a 16-entry codebook instead of q - 8, crossport R11/R12) ------------------------------
// Ported from furnace gfx906-perf 7f70fff53 (sixvolts + Claude Fable 5.1).
enum { REPACK_NIB_Q4_0 = 0, REPACK_NIB_IQ4NL = 1, REPACK_NIB_IQ3S = 2 };

// bytewise v - 8 on four nibbles without inter-byte borrow: the signed int8 Q4_0 weight dp4a wants
static __device__ __forceinline__ uint32_t repack_sub8(const uint32_t v) {
    return ((v | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

// IQ3_S values are the odd numbers -15..15: nibble n <-> 2n - 15
static const __device__ int8_t repack_kvalues_iq3s[16] = { -15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15 };

// one nibble word (weights 4j..4j+3 low, 16+4j..16+4j+3 high) to two signed int8 dp4a words
template <int MODE>
static __device__ __forceinline__ void repack_nib_decode(const uint32_t q, int & lo, int & hi) {
    if constexpr (MODE == REPACK_NIB_Q4_0) {
        lo = (int) repack_sub8( q       & 0x0F0F0F0Fu);
        hi = (int) repack_sub8((q >> 4) & 0x0F0F0F0Fu);
    } else {
        const int2 v = get_int_from_table_16((int) q, MODE == REPACK_NIB_IQ4NL ? kvalues_iq4nl : repack_kvalues_iq3s);
        lo = v.x;
        hi = v.y;
    }
}

// Decode matvec on the nibble + scale planes, ROWS=2 per wave (reinstinct's matvec_q4_0_repacked).
// Q4_0 folds the constant -8 into the integer domain against the quantized activation sum
// (xqsum = sum dp4a(1, xq)), one hoisted per sub-block; dw*dx*(idot - 8*xqsum) is then the exact
// integer dot the sub8 form computes, so this, the nc kernel and the MMQ tile agree exactly. The
// codebook modes decode the nibbles (two perm lookups per word) and dot directly.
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

// Dense gate+up GLU on the nibble planes (both slabs per sub-block, one xqsum), ROWS=2 per wave.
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
            const uint4    * nib = reinterpret_cast<const uint4 *>(wb[w2]);
            const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wb[w2] + (size_t) ne1 * nsp * 16);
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

static bool moe_dedup_enabled() {
    static const bool disabled = getenv("GGML_CUDA_NO_MOE_DEDUP") != nullptr;
    return !disabled;
}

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
struct q8_multi_args {
    const uint8_t * w[3];
    float *         y[3];
    uint32_t        ne1[3];
    uint32_t        start[3];
};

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

// MMQ on the nibble + fp16 scale planes (Q4_0 and the IQ4 family): the Q5_1 tile with the weights
// decoded to signed int8 once at LDS staging (sub8 or the codebook) and one float scale per
// (row, sub-block). Dense only.
// Ported from furnace gfx906-perf 7f70fff53 (sixvolts + Claude Fable 5.1).
template <int MODE, int TN_>
static __global__ void __launch_bounds__(256, 2) mmq_gemm_nib_repacked(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1,
        const uint32_t n_tok, const uint32_t x_stride, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t  = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;
    const uint32_t row0 = blockIdx.x * MMQ_RP_BM;
    const uint32_t tok0 = blockIdx.y * (16 * TN_);

    const uint32_t n_sub = ne0 >> 5;
    const uint32_t nsp   = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint4    * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wbase + (size_t) ne1 * nsp * 16);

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
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
            for (int j = 0; j < 4; j++) {
                repack_nib_decode<MODE>(qa[j], sW8[lr][lk * 8 + j], sW8[lr][lk * 8 + 4 + j]);
            }
            const uint16_t db = dp[idx];
            sWs[lr][lk] = __half2float(*reinterpret_cast<const __half *>(&db));
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                sW8[lr][lk * 8 + j] = 0;
            }
            sWs[lr][lk] = 0.0f;
        }
        if (xstage) {
            if (tok0 + lr < n_tok && sb < n_sub) {
                mmq_x8_stage(sX[lr][lk], xq[(size_t) (tok0 + lr) * x_stride + sb]);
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
                    int idot = 0;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        idot = ggml_cuda_dp4a(w8[j], xq32[j], idot);
                    }
                    acc[r][n] += sWs[ty + r * 16][kk] * dx * (float) idot;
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

// ---------------------------------------------------------------------
// MUL_MAT dispatch
// ---------------------------------------------------------------------

static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, int64_t ne00, int64_t ne01, int64_t ne11,
        int64_t x_stride, cudaStream_t stream);

static const block_q8_1 * repack_quantize_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
        int64_t ne10_padded, ggml_cuda_pool_alloc<char> & fallback, cudaStream_t stream);

void ggml_cuda_mul_mat_repacked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float)); // rows may be strided; dim0 must be dense
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));

    const int64_t ne00 = src0->ne[0]; // K
    const int64_t ne01 = src0->ne[1]; // M
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1]; // N
    const int64_t ne12 = src1->ne[2]; // broadcast slices (2D weight repeats)
    const int64_t ne13 = src1->ne[3];
    GGML_ASSERT(ne10 == ne00);

    cudaStream_t stream = ctx.stream();
    const uint8_t * w = (const uint8_t *) src0->data;

    // Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
    static const bool trace = getenv("GGML_CUDA_REPACK_TRACE") != nullptr;
    if (trace) {
        fprintf(stderr, "repack-mm %s %s ne00=%ld ne01=%ld ne11=%ld ne12=%ld ne13=%ld\n", src0->name,
            ggml_type_name(src0->type), (long) ne00, (long) ne01, (long) ne11, (long) ne12, (long) ne13);
    }

    // Quantize the whole (possibly 3D/4D) activation once; blocks land
    // contiguously as [ne13][ne12][ne11][ne10_padded/QK8_1].
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1; // q8_1 blocks per column
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const block_q8_1 * xq_all = repack_quantize_x(ctx, src1, ne10_padded, src1_q8_1, stream);

    // the weight is shared by every slice, and xq_all holds the slices as adjacent columns: when dst
    // is contiguous too, run all of them as one matmul (GDN output with several sequences
    // [K, 1, n_seq]; MTP eh_proj [K, n_hc, n_tokens] would otherwise launch once per token)
    static const bool no_flat = getenv("GGML_CUDA_NO_REPACK_FLATTEN") != nullptr;
    if (!no_flat && ne12 * ne13 > 1 &&
        dst->nb[2] == (size_t) ne11 * dst->nb[1] && dst->nb[3] == (size_t) ne12 * dst->nb[2]) {
        ggml_cuda_mul_mat_repacked_slice(ctx, src0, w, xq_all, (float *) dst->data,
            ne00, ne01, ne11 * ne12 * ne13, x_stride, stream);
        return;
    }

    for (int64_t i3 = 0; i3 < ne13; i3++) {
    for (int64_t i2 = 0; i2 < ne12; i2++) {
        const block_q8_1 * xq = xq_all + (i3 * ne12 + i2) * ne11 * x_stride;
        float * dst_d = (float *)((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2]);
        ggml_cuda_mul_mat_repacked_slice(ctx, src0, w, xq, dst_d,
            ne00, ne01, ne11, x_stride, stream);
    }
    }
}
// Few long rows (qwen4exp hc down, 320 x 10240) with NC columns: a 256-thread workgroup per row, K split
// over the threads as in mul_mat_vec_q8_0_repacked_splitk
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
template <int NC, int ROWS>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_repacked_lds_nc(
        const q8_multi_args args, const block_q8_1 * __restrict__ xq, const uint32_t ne0, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    // column groups keep the live accumulator count low on wave64; only NC = 6..8 needs
    // the split (ceil(NC/4) passes, second pass re-reads the weight halves as L2 hits),
    // NC <= 5 was already at 10 waves and keeps the single pass
    constexpr int GC = NC <= 5 ? NC : 4;
    __shared__ int4  sxq[GC][32][2];
    __shared__ float sxd[GC][32];
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const uint32_t grow0 = blockIdx.x * (4 * ROWS) + wave * ROWS;
    const int      t     = grow0 >= args.start[2] ? 2 : (grow0 >= args.start[1] ? 1 : 0);
    const uint32_t row0  = grow0 - args.start[t];
    const uint32_t ne1   = args.ne1[t];
    const bool wave_ok   = row0 < ne1; // an idle wave still joins the barriers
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
template <ggml_type type, int NC>
static __global__ void __launch_bounds__(256) mul_mat_vec_kq_repacked_nc(
        const uint8_t * __restrict__ wbase, const block_q8_1 * __restrict__ xq,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1, const uint32_t x_stride) {
#if defined(GGML_USE_HIP) && defined(GCN)
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
                  type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ3_S,
                  "unsupported type");
    constexpr bool NIB  = type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ3_S;
    constexpr int  MODE = type == GGML_TYPE_Q4_0 ? REPACK_NIB_Q4_0 : type == GGML_TYPE_IQ3_S ? REPACK_NIB_IQ3S : REPACK_NIB_IQ4NL;
    constexpr int ROWS = 2;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row0 = blockIdx.x * (ROWS * 4) + wave * ROWS;
    const uint32_t n_sub   = ne0 >> 5;
    const uint32_t nsp     = ((n_sub & (n_sub - 1u)) == 0u) ? (n_sub + 1u) : n_sub;
    const uint32_t n_super = n_sub >> 3;
    const size_t   plane   = (size_t) ne1 * nsp;

    // plane layout (see the per-type repack): nibbles, then
    //   Q4_K: sm u16, dd u32/super      Q5_K: qh u32, sm u16, dd u32/super
    //   Q6_K: h2 2xu32, sm u16, d u16/super
    const uint4 * nib = reinterpret_cast<const uint4 *>(wbase);
    const uint8_t * p1 = wbase + plane * 16;
    const uint16_t * smp = reinterpret_cast<const uint16_t *>(
        type == GGML_TYPE_Q4_K ? p1 : type == GGML_TYPE_Q5_K ? p1 + plane * 4 : p1 + plane * 8);
    const uint8_t * pdd = reinterpret_cast<const uint8_t *>(smp) + plane * 2;

    float acc[ROWS][NC];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            acc[r][c] = 0.0f;
        }
    }

    for (uint32_t sb = lane; sb < n_sub; sb += 64) {
        int   wl[ROWS][4], wh[ROWS][4];
        float s0[ROWS], s1[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint32_t row = (uint32_t) min(row0 + r, (int) ne1 - 1); // clamped; not stored
            const size_t   idx = (size_t) row * nsp + sb;
            const uint4    q   = nib[idx];
            const uint32_t qa[4] = { q.x, q.y, q.z, q.w };
            if constexpr (NIB) {
                // nibble + fp16 scale planes: decode to signed int8 once per row, no min term
                const uint16_t db = reinterpret_cast<const uint16_t *>(p1)[idx];
                s0[r] = __half2float(*reinterpret_cast<const __half *>(&db));
                s1[r] = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    repack_nib_decode<MODE>(qa[j], wl[r][j], wh[r][j]);
                }
                continue;
            }
            const uint16_t sm  = smp[idx];
            if constexpr (type == GGML_TYPE_Q6_K) {
                const uint32_t * h2p = reinterpret_cast<const uint32_t *>(p1);
                const uint32_t h2lo = h2p[idx * 2];
                const uint32_t h2hi = h2p[idx * 2 + 1];
                const uint16_t d_bits = reinterpret_cast<const uint16_t *>(pdd)[(size_t) row * n_super + (sb >> 3)];
                const float d = __half2float(*reinterpret_cast<const __half *>(&d_bits));
                s0[r] = d * (float)(int)(int8_t)(sm & 0xFFu);
                s1[r] = d * (float)(int)(int8_t)(sm >> 8);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t ge = 2 * j, go = 2 * j + 1;
                    const uint32_t he = ((ge < 4 ? h2lo : h2hi) >> (8 * (ge & 3))) & 0xFFu;
                    const uint32_t ho = ((go < 4 ? h2lo : h2hi) >> (8 * (go & 3))) & 0xFFu;
                    wl[r][j] = (int)(( qa[j]       & 0x0F0F0F0Fu) | repack_spread2(he));
                    wh[r][j] = (int)(((qa[j] >> 4) & 0x0F0F0F0Fu) | repack_spread2(ho));
                }
            } else {
                const uint32_t dd = reinterpret_cast<const uint32_t *>(pdd)[(size_t) row * n_super + (sb >> 3)];
                const uint16_t d_bits    = (uint16_t)(dd & 0xFFFF);
                const uint16_t dmin_bits = (uint16_t)(dd >> 16);
                s0[r] = __half2float(*reinterpret_cast<const __half *>(&d_bits))    * (float)(sm & 0xFFu);
                s1[r] = __half2float(*reinterpret_cast<const __half *>(&dmin_bits)) * (float)(sm >> 8);
                uint32_t qh = 0;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    qh = reinterpret_cast<const uint32_t *>(p1)[idx];
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    uint32_t lo = ( qa[j]       & 0x0F0F0F0Fu);
                    uint32_t hi = ((qa[j] >> 4) & 0x0F0F0F0Fu);
                    if constexpr (type == GGML_TYPE_Q5_K) {
                        lo |= repack_spread4((qh >> (8 * j))     & 0xFu);
                        hi |= repack_spread4((qh >> (8 * j + 4)) & 0xFu);
                    }
                    wl[r][j] = (int) lo;
                    wh[r][j] = (int) hi;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const block_q8_1 * xb = xq + (size_t) c * x_stride + sb;
            const float dx = __low2float(xb->ds);
            const int * xq32 = reinterpret_cast<const int *>(xb->qs);
            int x[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                x[j] = xq32[j];
            }
            if constexpr (type == GGML_TYPE_Q6_K) {
                int xis0 = 0, xis1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    xis0 = ggml_cuda_dp4a(x[j],     0x01010101, xis0);
                    xis1 = ggml_cuda_dp4a(x[j + 4], 0x01010101, xis1);
                }
#pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    int idot0 = 0, idot1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot0 = ggml_cuda_dp4a(wl[r][j], x[j],     idot0);
                        idot1 = ggml_cuda_dp4a(wh[r][j], x[j + 4], idot1);
                    }
                    acc[r][c] += s0[r] * dx * (float)(idot0 - 32 * xis0)
                               + s1[r] * dx * (float)(idot1 - 32 * xis1);
                }
            } else {
                const float sx = __high2float(xb->ds);
#pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    int idot = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        idot = ggml_cuda_dp4a(wl[r][j], x[j],     idot);
                        idot = ggml_cuda_dp4a(wh[r][j], x[j + 4], idot);
                    }
                    acc[r][c] += s0[r] * dx * (float) idot - s1[r] * sx;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_reduce_sum<64>(acc[r][c]);
            if (lane == 0 && (row0 + r) < (int) ne1) {
                y[(size_t) c * ne1 + row0 + r] = a;
            }
        }
    }
#else
    GGML_UNUSED_VARS(wbase, xq, y, ne0, ne1, x_stride);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template <ggml_type type>
static void launch_mul_mat_vec_kq_repacked_nc(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne11, const int64_t x_stride, cudaStream_t stream) {
    const dim3 grid((ne01 + 7) / 8, 1, 1);
    // columns in chunks of up to 8: the weights are read once per chunk
    for (int64_t c0 = 0; c0 < ne11; c0 += 8) {
        const int nc = (int)(ne11 - c0 >= 8 ? 8 : ne11 - c0);
        const block_q8_1 * x = xq + c0 * x_stride;
        float * y = dst_d + c0 * ne01;
        switch (nc) {
            case 1: mul_mat_vec_kq_repacked_nc<type, 1><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
            case 2: mul_mat_vec_kq_repacked_nc<type, 2><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
            case 3: mul_mat_vec_kq_repacked_nc<type, 3><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
            case 4: mul_mat_vec_kq_repacked_nc<type, 4><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
            case 5: mul_mat_vec_kq_repacked_nc<type, 5><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
            case 6: mul_mat_vec_kq_repacked_nc<type, 6><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
            case 7: mul_mat_vec_kq_repacked_nc<type, 7><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
            default: mul_mat_vec_kq_repacked_nc<type, 8><<<grid, 256, 0, stream>>>(w, x, y, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride); break;
        }
    }
}

static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, const int64_t ne00, const int64_t ne01, const int64_t ne11,
        const int64_t x_stride, cudaStream_t stream) {
    static const bool no_nc = getenv("GGML_CUDA_NO_Q8_NC") != nullptr;
    // 9..32 columns on a small matrix (MTP eh_proj flattened over n_hc x tokens: 16-24 columns on
    // 13 MB): the staged kernel over column chunks of <= 8 re-reads the weight per chunk but stays
    // far below the tile GEMM (417 us) or the generic 16-column kernel (303 us) at this size.
    // Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
    static const bool no_chunk = getenv("GGML_CUDA_NO_Q8_NC_CHUNK") != nullptr;
    if (!no_chunk && !no_nc && src0->type == GGML_TYPE_Q8_0 && ne11 > 8 && ne11 <= 32 && ne00 * ne01 <= (int64_t) 64 << 20 &&
            ne01 % 4 == 0 && ne00 / 32 > 32) {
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
            ggml_cuda_mul_mat_repacked_slice(ctx, src0, w, xq + c0 * x_stride, dst_d + c0 * ne01, ne00, ne01, nc, x_stride, stream);
        }
        return;
    }
    if (!no_nc && src0->type == GGML_TYPE_Q8_0 && ne11 >= 2 && ne11 <= 16) {
        const int64_t nb = ne00 / 32;
        auto launch = [&](auto nc) {
            constexpr int NC = decltype(nc)::value;
            if (ne01 <= 1024 && ne00 >= 4096) {
                mul_mat_vec_q8_0_repacked_splitk_nc<NC><<<ne01, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride);
            } else if (nb <= 32) {
                const int64_t R = 256 / nb;
                mul_mat_vec_q8_0_repacked_flat_nc<NC><<<(ne01 + R - 1) / R, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride);
            } else {
                // LDS-staged kernels: the whole activation in LDS for 2..4 columns, 4..8 columns otherwise
                {
                    q8_multi_args one = {};
                    one.w[0] = w; one.y[0] = dst_d; one.ne1[0] = (uint32_t) ne01;
                    one.start[0] = 0; one.start[1] = UINT32_MAX; one.start[2] = UINT32_MAX;
                    if (q8_lds_rows_dispatch(one, (uint32_t) ne01, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
                        return;
                    }
                    if (q8_lds_nc_dispatch(one, (uint32_t) ne01, xq, ne11, (uint32_t) ne00, (uint32_t) x_stride, stream)) {
                        return;
                    }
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
        return;
    }
    // Dense K-quants, 2..16 columns: weight-once matvec instead of the 64-wide MMQ tile
    // (ported from furnace gfx906-perf 0934af928, sixvolts + Claude Opus 5.5;
    // nibble/Q3_K-relabel coverage from furnace 7f70fff53, sixvolts + Claude Fable 5.1).
    // Q4_K (and Q3_K relabelled to Q6_K planes) has no other batched path so it uses this for
    // 2..16; Q5_K/Q6_K keep the LEVER ncols kernels for <= 8 and use this for 9..16
    // (previously the MMQ tile). Nibble formats use this for 2..16.
    static const bool no_kq_nc = getenv("GGML_CUDA_NO_KQ_NC") != nullptr;
    const ggml_type eff = repack_eff_type(src0->type);
    const bool eff_nib = eff == GGML_TYPE_Q4_0 || eff == GGML_TYPE_IQ4_NL || eff == GGML_TYPE_IQ4_XS || eff == GGML_TYPE_IQ3_S;
    if (!no_kq_nc &&
        (((eff == GGML_TYPE_Q4_K || (src0->type == GGML_TYPE_Q3_K && eff == GGML_TYPE_Q6_K) || eff_nib) && ne11 >= 2 && ne11 <= 16) ||
         ((eff == GGML_TYPE_Q5_K || (eff == GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q3_K)) && ne11 >= 9 && ne11 <= 16))) {
        switch (eff) {
            case GGML_TYPE_Q4_K:   launch_mul_mat_vec_kq_repacked_nc<GGML_TYPE_Q4_K>  (w, xq, dst_d, ne00, ne01, ne11, x_stride, stream); break;
            case GGML_TYPE_Q5_K:   launch_mul_mat_vec_kq_repacked_nc<GGML_TYPE_Q5_K>  (w, xq, dst_d, ne00, ne01, ne11, x_stride, stream); break;
            case GGML_TYPE_Q4_0:   launch_mul_mat_vec_kq_repacked_nc<GGML_TYPE_Q4_0>  (w, xq, dst_d, ne00, ne01, ne11, x_stride, stream); break;
            case GGML_TYPE_IQ4_NL: launch_mul_mat_vec_kq_repacked_nc<GGML_TYPE_IQ4_NL>(w, xq, dst_d, ne00, ne01, ne11, x_stride, stream); break;
            case GGML_TYPE_IQ4_XS: launch_mul_mat_vec_kq_repacked_nc<GGML_TYPE_IQ4_XS>(w, xq, dst_d, ne00, ne01, ne11, x_stride, stream); break;
            case GGML_TYPE_IQ3_S:  launch_mul_mat_vec_kq_repacked_nc<GGML_TYPE_IQ3_S> (w, xq, dst_d, ne00, ne01, ne11, x_stride, stream); break;
            default:               launch_mul_mat_vec_kq_repacked_nc<GGML_TYPE_Q6_K>  (w, xq, dst_d, ne00, ne01, ne11, x_stride, stream); break;
        }
        return;
    }
    // REPACK_TRACE=1: log dense repacked matmul shapes in the decode range so
    // we can see which tensors run at ne11=1 vs batched. No-op unless env set.
    static const int repack_trace = getenv("REPACK_TRACE") ? atoi(getenv("REPACK_TRACE")) : 0;
    if (repack_trace && ne11 <= 8) {
        fprintf(stderr, "[repack-trace] MM   name=%-28s type=%-6s ne00=%5ld ne01=%6ld ne11=%ld\n",
            src0->name, ggml_type_name(src0->type), (long) ne00, (long) ne01, (long) ne11);
    }
    if (ne11 <= 8) {
        // LEVER 1b: batched matvec for the dominant Q6_K dense case. One
        // weight-tile load feeds all ne11 columns (amortizes weight bandwidth);
        // other types fall through to the per-column loop below.
        // (eff: a Q3_K relabelled to Q6_K planes runs the Q6_K kernels.)
        if (ne11 >= 2 && eff == GGML_TYPE_Q6_K) {
            const dim3 grid((ne01 + 3) / 4, 1, 1);
            const uint32_t xcs = (uint32_t) x_stride;
            const uint32_t ycs = (uint32_t) ne01;
            switch (ne11) {
                case 2: mul_mat_vec_q6k_repacked_ncols<2><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 3: mul_mat_vec_q6k_repacked_ncols<3><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 4: mul_mat_vec_q6k_repacked_ncols<4><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 5: mul_mat_vec_q6k_repacked_ncols<5><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 6: mul_mat_vec_q6k_repacked_ncols<6><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 7: mul_mat_vec_q6k_repacked_ncols<7><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 8: mul_mat_vec_q6k_repacked_ncols<8><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            }
            return;
        }
        // LEVER 3: same batched-matvec treatment for dense Q5_K (this model's
        // fused attn_qkv on the GDN layers is the one non-Q6_K dense matmul;
        // ~12% of decode was reloading its weights per column via the loop).
        if (ne11 >= 2 && eff == GGML_TYPE_Q5_K) {
            const dim3 grid((ne01 + 3) / 4, 1, 1);
            const uint32_t xcs = (uint32_t) x_stride;
            const uint32_t ycs = (uint32_t) ne01;
            switch (ne11) {
                case 2: mul_mat_vec_q5k_repacked_ncols<2><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 3: mul_mat_vec_q5k_repacked_ncols<3><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 4: mul_mat_vec_q5k_repacked_ncols<4><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 5: mul_mat_vec_q5k_repacked_ncols<5><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 6: mul_mat_vec_q5k_repacked_ncols<6><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 7: mul_mat_vec_q5k_repacked_ncols<7><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
                case 8: mul_mat_vec_q5k_repacked_ncols<8><<<grid, 256, 0, stream>>>(w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xcs, ycs); break;
            }
            return;
        }
        // Q2_0/Q2_K: 2..8 columns through the batched kernel, one plane read per unit for all
        // of them (the per-column loop below re-reads the planes and launches once per column).
        if (ne11 >= 2 && (eff == GGML_TYPE_Q2_K || eff == GGML_TYPE_Q2_0)) {
            static const bool no_q2_nc = getenv("GGML_CUDA_NO_Q2_NC") != nullptr;
            const bool done = !no_q2_nc &&
                (eff == GGML_TYPE_Q2_K
                    ? launch_mul_mat_vec_q2_repacked_ncols<GGML_TYPE_Q2_K>(w, xq, dst_d, ne00, ne01, ne11, x_stride, stream)
                    : launch_mul_mat_vec_q2_repacked_ncols<GGML_TYPE_Q2_0>(w, xq, dst_d, ne00, ne01, ne11, x_stride, stream));
            if (done) {
                return;
            }
        }
        // LEVER 1: small-batch decode loops the tuned single-column dp4a
        // matvec per column instead of dropping to the prefill GEMM (which
        // is ~4x slower at ne11=2..8 on gfx906). Each column keeps the fast
        // repacked matvec; weights reload per column but still beat the GEMM.
        for (int64_t j = 0; j < ne11; j++) {
            const block_q8_1 * xq_j = xq + j * x_stride;
            float * dst_j = dst_d + j * ne01;
            switch (eff) {
                case GGML_TYPE_Q3_K: {
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    mul_mat_vec_q3k_repacked<false><<<grid, 256, 0, stream>>>(
                        w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01,
                        nullptr, nullptr, nullptr, 0, 0, 0, 0);
                } break;
                case GGML_TYPE_Q4_K: {
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    if (!kq_hoist()) {
                        mul_mat_vec_q4k_repacked<false, false, false><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    } else if (q4k_fence()) {
                        mul_mat_vec_q4k_repacked<false, true><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    } else {
                        mul_mat_vec_q4k_repacked<false, false><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    }
                } break;
                case GGML_TYPE_Q5_K: {
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    if (kq_hoist()) {
                        mul_mat_vec_q5k_repacked<false><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    } else {
                        mul_mat_vec_q5k_repacked<false, false><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    }
                } break;
                case GGML_TYPE_Q6_K: {
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    if (kq_hoist()) {
                        mul_mat_vec_q6k_repacked<false><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    } else {
                        mul_mat_vec_q6k_repacked<false, false><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    }
                } break;
                case GGML_TYPE_Q5_1: {
                    if (ne00 <= 1024) {
                        launch_mul_mat_vec_q5_1_repacked_seg<false>(w, xq_j, dst_j, ne00, ne01, 1, nullptr, 0, 0, 0, stream);
                        break;
                    }
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    mul_mat_vec_q5_1_repacked<false><<<grid, 256, 0, stream>>>(
                        w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01,
                        nullptr, nullptr, nullptr, 0, 0, 0, 0);
                } break;
                case GGML_TYPE_Q4_0: {
                    // nibble planes (ported from furnace 7f70fff53)
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    mul_mat_vec_nib_repacked<REPACK_NIB_Q4_0><<<grid, 256, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01);
                } break;
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS: {
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    mul_mat_vec_nib_repacked<REPACK_NIB_IQ4NL><<<grid, 256, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01);
                } break;
                case GGML_TYPE_IQ3_S: {
                    const dim3 grid((ne01 + 7) / 8, 1, 1);
                    mul_mat_vec_nib_repacked<REPACK_NIB_IQ3S><<<grid, 256, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01);
                } break;
                case GGML_TYPE_Q2_K: launch_mul_mat_vec_q2_repacked<GGML_TYPE_Q2_K>(w, xq_j, dst_j, ne00, ne01, stream); break;
                case GGML_TYPE_Q2_0: launch_mul_mat_vec_q2_repacked<GGML_TYPE_Q2_0>(w, xq_j, dst_j, ne00, ne01, stream); break;
                case GGML_TYPE_Q8_0: {
                    // K=320 flat: every lane loads useful bytes (seg leaves 6/16 idle)
                    if (ne00 == 320) {
                        mul_mat_vec_q8_0_repacked_flat<10><<<(ne01 + 24) / 25, 256, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne01);
                        break;
                    }
                    // short rows: several rows per wave (see mul_mat_vec_q8_0_repacked_seg)
                    if (ne00 <= 1024) {
                        launch_mul_mat_vec_q8_0_repacked_seg<false>(w, xq_j, dst_j, ne00, ne01, 1, nullptr, 0, 0, 0, stream);
                        break;
                    }
                    // few long rows: split K across a whole workgroup per row
                    if (ne01 <= 1024 && ne00 >= 4096) {
                        mul_mat_vec_q8_0_repacked_splitk<<<ne01, 256, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01);
                        break;
                    }
                    // K=6144 with 512+ rows: loads issued up front (ssm_out/attn_output)
                    // (ported from furnace 7bac8169e: Q8 dispatch by K with GGML_CUDA_Q8_ROWU A/B)
                    if (ne01 >= 512 && ne00 % 2048 == 0 && ne00 <= 8192) {
                        // K = 6144 (Flash-Next ssm_out / attn_output) takes the row-unrolled kernel (every half
                        // sub-block of the row in flight: 29.6 -> 28.2 us). For the 35B-A3B / 26B K = 4096
                        // shapes the one-wave loop is latency-bound (48.6 us per call vs 11.4 for reinstinct's
                        // 2-rows-per-wave kernel), but rowu<4> measured worse at 2048 rows (52 vs 38 us), so
                        // GGML_CUDA_Q8_ROWU selects the mapping for the A/B: "all" = rowu for every K here,
                        // "r2" = 2 rows per 64-thread block, "old" = the one-wave loop; default: rowu at 6144 only.
                        static const char q8_rowu_mode = getenv("GGML_CUDA_Q8_ROWU") ? getenv("GGML_CUDA_Q8_ROWU")[0] : 'd';
                        // measured (1x MI50, us per call): K=4096 at 2048 rows one-wave 67 / rowu<4> 53 / 2-rows-per-wave
                        // 29.7 (canonical 30); at 2816 rows 41 / 42 / 35. K=6144 at 2560 rows rowu<6> 43.7 vs 2-rows 46.7.
                        if (q8_rowu_mode == 'r' || (q8_rowu_mode == 'd' && ne00 == 4096)) {
                            mul_mat_vec_q8_0_repacked<2, 1, false, false><<<(ne01 + 1) / 2, 64, 0, stream>>>(
                                w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                            break;
                        }
                        if (q8_rowu_mode == 'a' || (q8_rowu_mode == 'd' && ne00 == 6144)) {
                            switch (ne00 / 1024) {
                                case 2:  mul_mat_vec_q8_0_repacked_rowu<2, 64><<<ne01, 64, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01); break;
                                case 4:  mul_mat_vec_q8_0_repacked_rowu<4, 64><<<ne01, 64, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01); break;
                                case 6:  mul_mat_vec_q8_0_repacked_rowu<6, 64><<<ne01, 64, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01); break;
                                default: mul_mat_vec_q8_0_repacked_rowu<8, 64><<<ne01, 64, 0, stream>>>(w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01); break;
                            }
                            break;
                        }
                    }
                    // 512+ rows: single-wave ROWS=1 maximizes wavefront count
                    if (ne01 >= 512) {
                        const dim3 grid(ne01, 1, 1);
                        // the hoisted loop wins at K <= 3072 (2560x10240: 74 -> 57 us) and loses at K = 4096
                        // (2816 rows: +4% here, +30% on a second MI50), so it is K-gated; GGML_CUDA_NO_Q8_HOIST=1 off
                        // (ported from furnace ae7fdb2d7)
                        // opt-in (GGML_CUDA_Q8_HOIST=1): standalone the hoisted loop wins at K <= 3072 but
                        // in-model it cost Gemma 26B-A4B 0.7 ms/token with no measured win elsewhere, so the
                        // pre-R10 loop is the default (ported from furnace 7bac8169e).
                        static const bool q8_hoist = getenv("GGML_CUDA_Q8_HOIST") != nullptr;
                        if (!q8_hoist || ne00 > 3072) {
                            mul_mat_vec_q8_0_repacked<1, 1, false, false><<<grid, 64, 0, stream>>>(
                                w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                            break;
                        }
                        mul_mat_vec_q8_0_repacked<1, 1, false><<<grid, 64, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01,
                            nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    } else {
                        const dim3 grid((ne01 + 7) / 8, 1, 1);
                        // K-gated like the ROWS=1 path above (ported from furnace ae7fdb2d7;
                        // opt-in via GGML_CUDA_Q8_HOIST=1, ported from furnace 7bac8169e)
                        static const bool q8_hoist2 = getenv("GGML_CUDA_Q8_HOIST") != nullptr;
                        if (!q8_hoist2 || ne00 > 3072) {
                            mul_mat_vec_q8_0_repacked<2, 4, false, false><<<grid, 256, 0, stream>>>(
                                w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01, nullptr, nullptr, nullptr, 0, 0, 0, 0);
                            break;
                        }
                        mul_mat_vec_q8_0_repacked<2, 4, false><<<grid, 256, 0, stream>>>(
                            w, xq_j, dst_j, (uint32_t) ne00, (uint32_t) ne01,
                            nullptr, nullptr, nullptr, 0, 0, 0, 0);
                    }
                } break;
                default: GGML_ABORT("unsupported repack type");
            }
        }
        return;
    }

    // prefill: int8 MMQ tile GEMM straight from the repacked planes. The token tile is 16*TN wide;
    // 17..48 columns (short prompts, MTP eh_proj) take the 32/48-wide instantiations instead of
    // paying for a 64-wide tile (Q4_0 5120x17408 at 24 columns: 786 -> ~400 us).
    // (ported from furnace gfx906-perf 7f70fff53, sixvolts + Claude Fable 5.1)
    auto launch_tn = [&](auto tn_c) {
        constexpr int TN = decltype(tn_c)::value;
        const dim3 grid((ne01 + MMQ_RP_BM - 1) / MMQ_RP_BM, (ne11 + 16 * TN - 1) / (16 * TN), 1);
        switch (repack_eff_type(src0->type)) {
            case GGML_TYPE_Q3_K:
                mmq_gemm_q3k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q4_K:
                mmq_gemm_q4k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_K:
                mmq_gemm_q5k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q6_K:
                mmq_gemm_q6k_repacked<false, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_1:
                mmq_gemm_q5_1_repacked<false, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q8_0:
                mmq_gemm_q8_0_repacked<false, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q4_0:
                mmq_gemm_nib_repacked<REPACK_NIB_Q4_0, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q2_K:
                mmq_gemm_q2_repacked<GGML_TYPE_Q2_K, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q2_0:
                mmq_gemm_q2_repacked<GGML_TYPE_Q2_0, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, (uint32_t) ne01);
                break;
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ4_XS:
                mmq_gemm_nib_repacked<REPACK_NIB_IQ4NL, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, (uint32_t) ne01);
                break;
            case GGML_TYPE_IQ3_S:
                mmq_gemm_nib_repacked<REPACK_NIB_IQ3S, TN><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, (uint32_t) x_stride, (uint32_t) ne01);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
    };
    static const bool no_narrow = getenv("GGML_CUDA_NO_MMQ_NARROW") != nullptr;
    if (no_narrow || ne11 > 48) {
        launch_tn(std::integral_constant<int, MMQ_RP_TN>{});
    } else if (ne11 <= 16) {
        launch_tn(std::integral_constant<int, 1>{});
    } else if (ne11 <= 32) {
        launch_tn(std::integral_constant<int, 2>{});
    } else {
        launch_tn(std::integral_constant<int, 3>{});
    }
    GGML_UNUSED(ctx);
}

// Routing cache use: bypassed on side streams and with
// GGML_CUDA_REPACK_NO_ROUTE_CACHE set. Under graph capture the hit/miss
// sequence is baked into the graph, which is fine: each replay reruns the
// misses in the same stream order, and cache buffers are never freed while
// the context lives. Growing (cudaMalloc) is not done while capturing;
// *capturing tells the caller to fall back to pool buffers instead.
static bool repack_route_cache_usable(ggml_backend_cuda_context & ctx, cudaStream_t stream, bool * capturing) {
    static const bool disabled = getenv("GGML_CUDA_REPACK_NO_ROUTE_CACHE") != nullptr;
    if (disabled || ctx.curr_stream_no != 0) {
        return false;
    }
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus st;
    CUDA_CHECK(hipStreamIsCapturing(stream, &st));
    *capturing = st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus st;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
    *capturing = st != cudaStreamCaptureStatusNone;
#endif
    return true;
}

// grow-only buffer; the old one is kept, a captured graph still holds its pointer
static void repack_grow(ggml_cuda_repack_route_cache & rc, void ** buf, size_t * cap, size_t need) {
    if (*buf != nullptr) {
        rc.retired.push_back(*buf);
    }
    CUDA_CHECK(cudaMalloc(buf, need));
    *cap = need;
}

// grow-only cache buffer; false if it would have to grow during capture
static bool repack_rc_reserve(ggml_cuda_repack_route_cache & rc, void ** buf, size_t * cap, size_t need, bool capturing) {
    if (need <= *cap) {
        return true;
    }
    if (capturing) {
        return false;
    }
    repack_grow(rc, buf, cap, need);
    return true;
}

// A capture pass misses every entry of the pass before it, so it fills the xq slots in a
// different order and a slot can be asked for more bytes than it holds. Keep all slots at the
// size of the largest request seen; cudaMalloc is not permitted while capturing.
static bool repack_xq_reserve(ggml_cuda_repack_route_cache & rc, ggml_cuda_repack_route_cache::xq_entry & e,
        size_t need, bool capturing) {
    if (need <= e.cap) {
        return true;
    }
    if (capturing) {
        return false;
    }
    size_t want = need;
    for (const auto & c : rc.xqc) {
        want = std::max(want, c.cap);
    }
    for (auto & c : rc.xqc) {
        if (c.cap < want) {
            repack_grow(rc, (void **) &c.buf, &c.cap, want);
        }
    }
    return e.cap >= need;
}

void ggml_cuda_repack_xq_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node,
        const ggml_tensor * keep) {
    if (node->data == nullptr) {
        return;
    }
    const char * lo = (const char *) node->data;
    const char * hi = lo + ggml_nbytes(node);
    for (auto & e : ctx.repack_rc.xqc) {
        if (e.gen == ctx.graph_gen && (keep == nullptr || e.producer != keep) && lo < e.hi && e.lo < hi) {
            e.gen = 0;
        }
    }
}

static const ggml_tensor * repack_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

void * ggml_cuda_repack_xq_emit_target(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_tensor * t,
        int64_t * id_blocks_per_row) {
    static const bool disabled = getenv("GGML_CUDA_NO_Q8_EMIT") != nullptr;
    if (id_blocks_per_row != nullptr) {
        *id_blocks_per_row = 0;
    }
    if (disabled || cgraph == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            ggml_nelements(t) % QK8_1 != 0) {
        return nullptr;
    }
    bool consumer = false;
    const ggml_tensor * id_x = nullptr; // MUL_MAT_ID consumer: entry in its padded [ne2][ne1][pad(ne0)/32] layout
    for (int i = 0; i < cgraph->n_nodes && !consumer; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if ((n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) || !n->src[0]->buffer ||
                !ggml_backend_buft_is_cuda_repack(n->src[0]->buffer->buft)) {
            continue;
        }
        const ggml_tensor * x = n->src[1];
        if (n->op == GGML_OP_MUL_MAT_ID) {
            // the expert kernels read src1 as padded rows; only when the producer can write that layout
            // (ported from furnace gfx906-perf 69db7bf5d, sixvolts + Claude Fable 5.1)
            if (id_blocks_per_row != nullptr && x == t && ggml_is_contiguous(x) && x->type == GGML_TYPE_F32 &&
                    x->ne[3] == 1 && x->ne[0] % QK8_1 == 0) {
                consumer = true;
                id_x     = x;
            }
            continue;
        }
        // several columns read the flat blocks as [ne1][ne0/32], which is the consumer's layout only when
        // ne0 needs no row padding
        consumer = repack_view_root(x) == repack_view_root(t) && x->data == t->data && ggml_is_contiguous(x) &&
            x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1 &&
            (x->ne[1] == 1 || x->ne[0] % MATRIX_ROW_PADDING == 0) && x->ne[0]*x->ne[1] <= ggml_nelements(t);
    }
    bool capturing = false;
    if (!consumer || !repack_route_cache_usable(ctx, ctx.stream(), &capturing)) {
        return nullptr;
    }
    ggml_cuda_repack_route_cache & rc = ctx.repack_rc;
    auto & e = rc.xqc[rc.xqc_next];
    rc.xqc_next = (rc.xqc_next + 1) % ggml_cuda_repack_route_cache::N_XQ;
    e.gen = 0;
    const int64_t id_stride = id_x != nullptr ? GGML_PAD(id_x->ne[0], MATRIX_ROW_PADDING) / QK8_1 : 0;
    const size_t bytes = id_x != nullptr ? (size_t) id_x->ne[2] * id_x->ne[1] * id_stride * sizeof(block_q8_1)
                                         : ggml_nelements(t) / QK8_1 * sizeof(block_q8_1);
    if (!repack_xq_reserve(rc, e, bytes, capturing)) {
        return nullptr;
    }
    e.gen      = ctx.graph_gen;
    e.data     = t->data;
    if (id_x != nullptr) {
        // served through the exact-shape match in repack_quantize_x, like a quantized entry
        memcpy(e.ne, id_x->ne, sizeof(e.ne));
        memcpy(e.nb, id_x->nb, sizeof(e.nb));
        *id_blocks_per_row = id_stride;
    } else {
        memset(e.ne, 0, sizeof(e.ne));
        memset(e.nb, 0, sizeof(e.nb));
    }
    e.lo       = (const char *) t->data;
    e.hi       = e.lo + ggml_nbytes(t);
    e.producer = t;
    e.flat_n   = id_x != nullptr ? 0 : ggml_nelements(t);
    return e.buf;
}

// Quantize src1 (F32, dim0 dense) to q8_1 as [ne3][ne2][ne1][ne10_padded/QK8_1]
// blocks. On the main stream the result is cached per graph: gate/up and the
// shared expert (or q/k/v) quantize the same activation. Entries die when any
// node writes their range (the graph loop calls ggml_cuda_repack_xq_invalidate),
// so reused allocator memory never serves stale data.
static const block_q8_1 * repack_quantize_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
        const int64_t ne10_padded, ggml_cuda_pool_alloc<char> & fallback, cudaStream_t stream) {
    const size_t bytes = src1->ne[3] * src1->ne[2] * src1->ne[1] * ne10_padded * sizeof(block_q8_1) / QK8_1;
    auto quantize = [&](char * out) {
        quantize_row_q8_1_cuda(src1->data, src1->type, out, src1->ne[0],
            src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
            ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    };
    bool capturing = false;
    if (!repack_route_cache_usable(ctx, stream, &capturing)) {
        char * p = fallback.alloc(bytes);
        quantize(p);
        return (const block_q8_1 *) p;
    }
    ggml_cuda_repack_route_cache & rc = ctx.repack_rc;
    // an emitted (flat) entry serves one column, or several when ne0 needs no row padding (then the flat
    // blocks are exactly [ne1][ne10_padded/32])
    const bool flat_ok = src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1) &&
        (src1->ne[1] == 1 || ne10_padded == src1->ne[0]);
    for (auto & e : rc.xqc) {
        if (e.gen != ctx.graph_gen || e.data != src1->data) {
            continue;
        }
        if (e.flat_n > 0 ? (flat_ok && src1->ne[0]*src1->ne[1] <= e.flat_n) :
                (memcmp(e.ne, src1->ne, sizeof(e.ne)) == 0 && memcmp(e.nb, src1->nb, sizeof(e.nb)) == 0)) {
            return (const block_q8_1 *) e.buf;
        }
    }
    auto & e = rc.xqc[rc.xqc_next];
    rc.xqc_next = (rc.xqc_next + 1) % ggml_cuda_repack_route_cache::N_XQ;
    e.gen = 0;
    if (!repack_xq_reserve(rc, e, bytes, capturing)) {
        char * p = fallback.alloc(bytes);
        quantize(p);
        return (const block_q8_1 *) p;
    }
    quantize(e.buf);
    e.gen  = ctx.graph_gen;
    e.data = src1->data;
    memcpy(e.ne, src1->ne, sizeof(e.ne));
    memcpy(e.nb, src1->nb, sizeof(e.nb));
    e.lo = (const char *) src1->data;
    e.hi = e.lo + ggml_nbytes(src1);
    return (const block_q8_1 *) e.buf;
}

// MUL_MAT_ID with src0 in the repack buffer type. The mm_ids_helper
// compacts routing into expert-sorted assignment order; activations are
// quantized once in natural column order and gathered per assignment
// via ids_src1 inside the kernels; outputs scatter via ids_dst.
// small-batch MoE: give every (token, expert) slot its own copy of the token's q8_1 activation column
static __global__ void repack_expand_x_slots(const block_q8_1 * __restrict__ xq, block_q8_1 * __restrict__ xe,
        const int x_stride, const int n_used) {
    const int a = blockIdx.x;
    const int * src = (const int *) (xq + (int64_t) (a / n_used) * x_stride);
    int       * dst = (int       *) (xe + (int64_t) a * x_stride);
    const int n = x_stride * (int) (sizeof(block_q8_1) / sizeof(int));
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void ggml_cuda_mul_mat_id_repacked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(ids->nb[0]  == sizeof(int32_t));
    GGML_ASSERT(src1->ne[3] == 1 && dst->ne[3] == 1);
    // column-contiguity: ids_src1/ids_dst are flat column indices
    GGML_ASSERT(src1->nb[2] == src1->nb[1] * src1->ne[1]);
    GGML_ASSERT(dst->nb[2]  == dst->nb[1]  * dst->ne[1]);
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));

    const int64_t ne00 = src0->ne[0]; // K
    const int64_t ne01 = src0->ne[1]; // rows per expert
    const int64_t ne02 = src0->ne[2]; // experts
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 == ne00);
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];

    static const int repack_trace = getenv("REPACK_TRACE") ? atoi(getenv("REPACK_TRACE")) : 0;
    if (repack_trace && n_tokens <= 8) {
        fprintf(stderr, "[repack-trace] MMID name=%-28s type=%-6s ne00=%5ld ne01=%6ld n_tokens=%ld\n",
            src0->name, ggml_type_name(src0->type), (long) ne00, (long) ne01, (long) n_tokens);
    }
    const int64_t n_assign      = n_expert_used * n_tokens;

    cudaStream_t stream = ctx.stream();
    const uint8_t * w = (const uint8_t *) src0->data;
    float * dst_d = (float *) dst->data;
    const size_t expert_stride = repack_gcn_nbytes(src0->type, ne00, ne01);
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);

    // routing compaction + activation quantize, reused across the gate/up/down
    // calls of one MoE layer within a graph via the per-context route cache
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;
    const size_t  xq_bytes    = src1->ne[2] * src1->ne[1] * ne10_padded * sizeof(block_q8_1) / QK8_1;
    const int     si1         = ids->nb[1] / sizeof(int32_t);
    const int     sis1        = src1->nb[2] / src1->nb[1];

    // a few tokens (speculative verify): run the per-slot decode kernels over all n_tokens*n_used slots
    // instead of the routed tile GEMM, whose fixed cost dominates at this size
    static const bool no_small = getenv("GGML_CUDA_NO_MOE_SMALL") != nullptr;
    const bool small = !no_small && n_tokens > 1 && n_tokens <= 16 &&
        (src1->ne[1] == 1 || (src1->ne[1] == n_expert_used && sis1 == n_expert_used));

    // batch: grouped tile GEMM, thin 16-token tiles (MoE routing spreads
    // tokens across experts; a 64-wide tile would be mostly empty)
    constexpr int TN_ID = 1;
    // over-launch upper bound: every expert can add one partial tile
    const int64_t max_tiles = n_assign / (16 * TN_ID) + ne02;
    GGML_ASSERT(ne02 <= 4096);

    int32_t * p_ids_src1    = nullptr;
    int32_t * p_ids_dst     = nullptr;
    int32_t * p_bounds      = nullptr;
    int32_t * p_tile_off    = nullptr;
    int32_t * p_tile_expert = nullptr;
    char    * p_xq          = nullptr;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst (ctx.pool());
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> tile_off(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> tile_expert(ctx.pool());
    ggml_cuda_pool_alloc<char>    src1_q8_1(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool());
    ggml_cuda_mm_id_tile_spec * p_tile_spec = nullptr;

    auto route = [&](int32_t * s1, int32_t * d, int32_t * b, int32_t * to, int32_t * te) {
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, s1, d, p_tile_spec,
            ne02, n_tokens, n_expert_used, src1->ne[1], 16 * TN_ID, si1, sis1, /*write_inverse =*/ false,
            /*dst =*/ nullptr, /*nrows =*/ 0, /*stride_channel_dst =*/ 0, /*stride_col_dst =*/ 0, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemsetAsync(b, 0, (ne02 + 1) * sizeof(int32_t), stream));
        const int hist_blocks = (int) std::min<int64_t>((n_assign + 255) / 256, 1024);
        repack_expert_histogram<<<hist_blocks, 256, 0, stream>>>(
            (const int32_t *) ids->data, d, b, si1, (int) n_expert_used, (int) n_assign, (int) ne02);
        repack_expert_bounds_scan<<<1, 1, 0, stream>>>(b, ne02);
        repack_tile_map<16 * TN_ID><<<1, 1024, 0, stream>>>(b, to, te, ne02);
    };

    bool capturing = false;
    const bool use_rc = n_tokens > 1 && !small && repack_route_cache_usable(ctx, stream, &capturing);
    ggml_cuda_repack_route_cache & rc = ctx.repack_rc;

    if (n_tokens > 1 && use_rc) {
        // gate/up/down of one layer share ids: reuse the routing
        const bool route_hit = rc.gen == ctx.graph_gen && rc.ids == ids && rc.ids_data == ids->data &&
            rc.n_tokens == n_tokens && rc.n_used == n_expert_used && rc.ne02 == ne02 && rc.si1 == si1;
        // ids_src1[a] = it*sis1 + slot % ne11 (contiguous src1: sis1 == ne11),
        // ids_dst[a] = it*n_used + slot, so ne11 == n_used reuses ids_dst
        const bool src1_is_dst = src1->ne[1] == n_expert_used && sis1 == n_expert_used;
        if (route_hit && (rc.ne11 == src1->ne[1] || src1_is_dst)) {
            p_ids_src1    = rc.ne11 == src1->ne[1] ? rc.ids_src1 : rc.ids_dst;
            p_ids_dst     = rc.ids_dst;
            p_bounds      = rc.bounds;
            p_tile_off    = rc.tile_off;
            p_tile_expert = rc.tile_expert;
        } else {
            rc.gen = 0; // invalid until rewritten below
            const size_t need = (2 * n_assign + 2 * (ne02 + 1) + max_tiles) * sizeof(int32_t);
            if (repack_rc_reserve(rc, &rc.route_buf, &rc.cap, need, capturing)) {
                rc.ids_src1    = (int32_t *) rc.route_buf;
                rc.ids_dst     = rc.ids_src1 + n_assign;
                rc.bounds      = rc.ids_dst + n_assign;
                rc.tile_off    = rc.bounds + ne02 + 1;
                rc.tile_expert = rc.tile_off + ne02 + 1;
                rc.gen      = ctx.graph_gen;
                rc.ids      = ids;
                rc.ids_data = ids->data;
                rc.n_tokens = n_tokens;
                rc.n_used   = n_expert_used;
                rc.ne02     = ne02;
                rc.si1      = si1;
                rc.ne11     = src1->ne[1];
                p_ids_src1    = rc.ids_src1;
                p_ids_dst     = rc.ids_dst;
                p_bounds      = rc.bounds;
                p_tile_off    = rc.tile_off;
                p_tile_expert = rc.tile_expert;
            } else {
                p_ids_src1    = ids_src1.alloc(n_assign);
                p_ids_dst     = ids_dst.alloc(n_assign);
                p_bounds      = expert_bounds.alloc(ne02 + 1);
                p_tile_off    = tile_off.alloc(ne02 + 1);
                p_tile_expert = tile_expert.alloc(max_tiles);
            }
            p_tile_spec = tile_spec.alloc(max_tiles + 1);
            route(p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert);
        }

        // gate/up share src1: reuse the quantized activations (per-graph cache)
        p_xq = (char *) repack_quantize_x(ctx, src1, ne10_padded, src1_q8_1, stream);
    } else {
        if (n_tokens > 1 && !small) {
            p_ids_src1    = ids_src1.alloc(n_assign);
            p_ids_dst     = ids_dst.alloc(n_assign);
            p_bounds      = expert_bounds.alloc(ne02 + 1);
            p_tile_off    = tile_off.alloc(ne02 + 1);
            p_tile_expert = tile_expert.alloc(max_tiles);
            p_tile_spec   = tile_spec.alloc(max_tiles + 1);
            route(p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert);
        }
        // quantize all activation columns once, natural order
        p_xq = (char *) repack_quantize_x(ctx, src1, ne10_padded, src1_q8_1, stream);
    }
    // the slot kernels read ids as one flat row of n_tokens*n_used; ids is usually a view of the
    // full per-token expert ranking, so compact it
    const int32_t * ids_d = (const int32_t *) ids->data;
    ggml_cuda_pool_alloc<int32_t> ids_flat(ctx.pool());
    if (small && si1 != n_expert_used) {
        ids_flat.alloc(n_assign);
        CUDA_CHECK(cudaMemcpy2DAsync(ids_flat.get(), n_expert_used * sizeof(int32_t), ids->data, ids->nb[1],
            n_expert_used * sizeof(int32_t), n_tokens, cudaMemcpyDeviceToDevice, stream));
        ids_d = ids_flat.get();
    }
    ggml_cuda_pool_alloc<block_q8_1> x_slots(ctx.pool());
    if (small && src1->ne[1] == 1) {
        x_slots.alloc(n_assign * x_stride);
        repack_expand_x_slots<<<n_assign, 256, 0, stream>>>((const block_q8_1 *) p_xq, x_slots.get(), (int) x_stride, (int) n_expert_used);
        p_xq = (char *) x_slots.get();
    }
    const block_q8_1 * xq = (const block_q8_1 *) p_xq;

    if (n_tokens == 1 || small) {
        // decode: one matvec per slot; experts read directly from the
        // raw ids tensor in-kernel (no compaction kernels — launch
        // parity with canonical mmvq-id). Broadcast src1 (ne[1]==1, one
        // shared activation column for all slots) uses x-stride 0; a few
        // tokens have one expanded column per slot.
        const uint32_t xs_eff = src1->ne[1] == 1 && !small ? 0u : (uint32_t) x_stride;
        switch (repack_eff_type(src0->type)) {
            case GGML_TYPE_Q3_K: {
                const dim3 grid((ne01 + 7) / 8, n_assign, 1);
                mul_mat_vec_q3k_repacked<true><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_d, nullptr, nullptr,
                    (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
            } break;
            case GGML_TYPE_Q4_K: {
                // thread-packed short-row experts (ported from furnace 7bac8169e)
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
            case GGML_TYPE_Q8_0: {
                if (ne00 <= 1024) {
                    launch_mul_mat_vec_q8_0_repacked_seg<true>(w, xq, dst_d, ne00, ne01, n_assign,
                        ids_d, expert_stride, xs_eff, dst_s1, stream);
                    break;
                }
                if (ne01 >= 4096) {
                    const dim3 grid(ne01, n_assign, 1);
                    mul_mat_vec_q8_0_repacked<1, 1, true><<<grid, 64, 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                        ids_d, nullptr, nullptr,
                        (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
                } else {
                    const dim3 grid((ne01 + 7) / 8, n_assign, 1);
                    mul_mat_vec_q8_0_repacked<2, 4, true><<<grid, 256, 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                        ids_d, nullptr, nullptr,
                        (uint32_t) ne02, expert_stride, xs_eff, dst_s1);
                } break;
                default: GGML_ABORT("unsupported repack type");
            }
        }
        return;
    }

    // batch: grouped tile GEMM, thin 16-token tiles (MoE routing spreads
    // tokens across experts; a 64-wide tile would be mostly empty).
    // routing was done above (cached or pool); LEVER-2 returned for n_tokens <= 8
    const dim3 grid((ne01 + MMQ_RP_BM - 1) / MMQ_RP_BM, max_tiles, 1);

    switch (repack_eff_type(src0->type)) {
        case GGML_TYPE_Q3_K:
            mmq_gemm_q3k_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, 0, (uint32_t) x_stride,
                p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert,
                (uint32_t) ne02, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q4_K:
            static_assert(TN_ID == 1, "w1 kernel tiles 16 assignments");
            mmq_gemm_q4k_repacked_id_w1<2><<<dim3((ne01 + 63) / 64, max_tiles, 1), 64, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) x_stride,
                p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert,
                (uint32_t) ne02, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q5_K:
            mmq_gemm_q5k_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, 0, (uint32_t) x_stride,
                p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert,
                (uint32_t) ne02, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q6_K:
            mmq_gemm_q6k_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, 0, (uint32_t) x_stride,
                p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert,
                (uint32_t) ne02, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q5_1:
            mmq_gemm_q5_1_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, 0, (uint32_t) x_stride,
                p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert,
                (uint32_t) ne02, expert_stride, dst_s1);
            break;
        case GGML_TYPE_Q8_0:
            mmq_gemm_q8_0_repacked<true, TN_ID><<<grid, 256, 0, stream>>>(
                w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, 0, (uint32_t) x_stride,
                p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert,
                (uint32_t) ne02, expert_stride, dst_s1);
            break;
        default: GGML_ABORT("unsupported repack type");
    }
}

// Eligibility for the fused gate+up GLU path: both weights in the
// repack buffer type, Q4_K, identical shape; decode only (one output
// column per expert slot); SWIGLU or GEGLU.
bool ggml_cuda_repack_should_fuse_glu(const ggml_tensor * up, const ggml_tensor * gate,
        const ggml_tensor * glu) {
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * wg = gate->src[0];
    if (wu->buffer == nullptr || wg->buffer == nullptr ||
        !ggml_backend_buft_is_cuda_repack(wu->buffer->buft) ||
        !ggml_backend_buft_is_cuda_repack(wg->buffer->buft)) {
        return false;
    }
    if (wu->type != wg->type || !ggml_are_same_shape(wu, wg)) {
        return false;
    }
    // Q8_0 / Q4_0 / IQ family: dense decode only
    // (ported from furnace gfx906-perf 7f70fff53, sixvolts + Claude Fable 5.1)
    const bool dense_only = wu->type == GGML_TYPE_Q8_0 || wu->type == GGML_TYPE_Q4_0 || wu->type == GGML_TYPE_IQ4_NL ||
                            wu->type == GGML_TYPE_IQ4_XS || wu->type == GGML_TYPE_IQ3_S;
    if (wu->type != GGML_TYPE_Q4_K && !(dense_only && up->src[2] == nullptr)) {
        return false;
    }
    const ggml_glu_op op = ggml_get_glu_op(glu);
    if (op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (up->src[2] != nullptr) { // MUL_MAT_ID: one token, or a few with one shared column per token
        static const bool no_small = getenv("GGML_CUDA_NO_MOE_SMALL") != nullptr;
        const int64_t n_tokens = up->src[1]->ne[2];
        return glu->ne[2] == n_tokens && (n_tokens == 1 || (!no_small && n_tokens <= 16 && up->src[1]->ne[1] == 1));
    }
    return up->src[1]->ne[1] == 1; // dense: one column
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
    if (down_r <= 0 || src0->type != GGML_TYPE_Q5_1 || ne00 % 32 != 0 || n_sub > 64 || n_expert_used * n_sub > 256 ||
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
                up_w->type == GGML_TYPE_IQ3_S) {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            switch (up_w->type) {
                case GGML_TYPE_Q4_0:  mul_mat_vec_nib_repacked_glu<REPACK_NIB_Q4_0> <<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                case GGML_TYPE_IQ3_S: mul_mat_vec_nib_repacked_glu<REPACK_NIB_IQ3S> <<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
                default:              mul_mat_vec_nib_repacked_glu<REPACK_NIB_IQ4NL><<<grid, 256, 0, stream>>>(wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, glu_op); break;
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
        repack_expand_x_slots<<<n_assign, 256, 0, stream>>>(xq, x_slots.get(), (int) x_stride, (int) n_expert_used);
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

// ---------------------------------------------------------------------
// buffer type
// ---------------------------------------------------------------------

struct ggml_backend_cuda_repack_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_repack_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buft->context;
    return ctx->name.c_str();
}

bool ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_repack_buffer_type_get_name;
}

// bf16 bits are the top half of an f32: an f32 -> f16 round gives the stored f16 weight.
static void repack_bf16_as_f16_host(const ggml_bf16_t * src, ggml_fp16_t * dst, const int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        dst[i] = ggml_fp32_to_fp16(ggml_compute_bf16_to_fp32(src[i]));
    }
}

static void ggml_backend_cuda_repack_buffer_set_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor,
        const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_ASSERT(ggml_cuda_repack_tensor_supported(tensor));

    const int64_t ne0 = tensor->ne[0];
    const int64_t ne1 = tensor->ne[1];
    const int64_t ne2 = tensor->ne[2]; // experts (1 for plain 2D weights)

    const size_t src_stride = ggml_nbytes(tensor) / ne2;
    const size_t dst_stride = repack_gcn_nbytes(tensor->type, ne0, ne1);
    std::vector<uint8_t> staged(dst_stride * ne2);
    for (int64_t e = 0; e < ne2; e++) {
        const uint8_t * src_e = (const uint8_t *) data + e * src_stride;
        uint8_t       * dst_e = staged.data() + e * dst_stride;
        switch (tensor->type) {
            case GGML_TYPE_Q3_K:
                if (repack_eff_type(GGML_TYPE_Q3_K) == GGML_TYPE_Q6_K) {
                    repack_q3k_as_q6k_host((const block_q3_K *) src_e, dst_e, ne0, ne1);
                } else {
                    repack_q3k_host((const block_q3_K *) src_e, dst_e, ne0, ne1);
                }
                break;
            case GGML_TYPE_IQ4_NL: repack_iq4_nl_host((const block_iq4_nl *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_IQ4_XS: repack_iq4_xs_host((const block_iq4_xs *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_IQ3_S:  repack_iq3_s_host ((const block_iq3_s  *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q4_K: repack_q4k_host ((const block_q4_K *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q5_K: repack_q5k_host ((const block_q5_K *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q6_K: repack_q6k_host ((const block_q6_K *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q5_1: repack_q5_1_host((const block_q5_1 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q8_0: repack_q8_0_host((const block_q8_0 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q4_0: repack_q4_0_host((const block_q4_0 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q2_K: repack_q2k_host((const block_q2_K *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q2_0: repack_q2_0_host((const block_q2_0 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_BF16: repack_bf16_as_f16_host((const ggml_bf16_t *) src_e, (ggml_fp16_t *) dst_e, ne0 * ne1); break;
            default:             GGML_ABORT("unsupported repack type");
        }
    }

    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buffer->buft->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(tensor->data, staged.data(), staged.size(),
        cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_repack_buffer_get_tensor(
        ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
        void * data, size_t offset, size_t size) {
    GGML_ABORT("repacked tensors cannot be read back (GGML_CUDA_REPACK)");
    GGML_UNUSED_VARS(buffer, tensor, data, offset, size);
}

static ggml_backend_buffer_t ggml_backend_cuda_repack_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buft->context;

    ggml_backend_buffer_t buffer =
        ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(ctx->device), size);
    if (buffer == nullptr) {
        return nullptr;
    }

    buffer->buft              = buft;
    buffer->iface.set_tensor  = ggml_backend_cuda_repack_buffer_set_tensor;
    buffer->iface.get_tensor  = ggml_backend_cuda_repack_buffer_get_tensor;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}

static size_t ggml_backend_cuda_repack_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;
    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_repack_buffer_type_get_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    if (ggml_cuda_repack_tensor_supported(tensor)) {
        return repack_gcn_nbytes(tensor->type, tensor->ne[0], tensor->ne[1]) * tensor->ne[2];
    }
    return ggml_nbytes(tensor);
    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_repack_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_repack_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_repack_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_cuda_repack_buffer_type_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_cuda_repack_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    // Default-on for GCN; GGML_CUDA_REPACK=0 (or off/false/no) opts out. (Repacked
    // weights cannot be read back: llama-quantize/save from a loaded
    // model needs the opt-out.)
    if (!repack_env_enabled("GGML_CUDA_REPACK", true)) {
        return nullptr;
    }
    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }
    if (!GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[device].cc)) {
        return nullptr;
    }

    static ggml_backend_buffer_type buft_storage[GGML_CUDA_MAX_DEVICES];
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {};

    if (!initialized[device]) {
        buft_storage[device] = {
            /* .iface   = */ ggml_backend_cuda_repack_buffer_type_interface,
            /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
            /* .context = */ new ggml_backend_cuda_repack_buffer_type_context{
                                 device, GGML_CUDA_NAME + std::to_string(device) + "_Repacked"},
        };
        initialized[device] = true;
    }
    return &buft_storage[device];
}

// structural part only: graph_optimize groups on it, so the node order does not depend on the
// token count (a count-dependent order differs between ubatches and forces a re-reserve)
bool ggml_cuda_repack_q8_multi_group(const ggml_tensor * mm) {
    static const bool disabled = getenv("GGML_CUDA_NO_Q8_MULTI") != nullptr;
    if (disabled || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    return w->buffer && ggml_backend_buft_is_cuda_repack(w->buffer->buft) && w->type == GGML_TYPE_Q8_0 &&
        w->ne[0] == 2560 && w->ne[1] >= 512 && w->ne[2] == 1 && w->ne[3] == 1 &&
        mm->src[1]->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32;
}

bool ggml_cuda_repack_q8_multi_ok(const ggml_tensor * mm) {
    const ggml_tensor * x = mm->src[1];
    return ggml_cuda_repack_q8_multi_group(mm) &&
        x->ne[1] >= 1 && x->ne[1] <= 16 && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
        (x->ne[1] == 1 || ggml_is_contiguous(x)) && ggml_is_contiguous(mm);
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
