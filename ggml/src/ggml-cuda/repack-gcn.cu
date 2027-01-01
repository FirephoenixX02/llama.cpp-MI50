#include "repack-gcn-common.cuh"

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
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0: {
            // K only needs to be a multiple of 32 (qwen4exp ffn_down_exps has K=640);
            // Q5_0 is stored in the Q5_1 layout with m = -16*d, so it runs the Q5_1 kernels.
            // GGML_CUDA_REPACK_Q5_1=off / GGML_CUDA_REPACK_Q5_0=off opt out.
            static const bool q51 = repack_env_enabled("GGML_CUDA_REPACK_Q5_1", true);
            static const bool q50 = repack_env_enabled("GGML_CUDA_REPACK_Q5_0", true);
            const bool on = t->type == GGML_TYPE_Q5_0 ? q50 : q51;
            return on && t->ne[0] % 32 == 0;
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
        case GGML_TYPE_MXFP4: {
            // Nibble plane + 1-byte e8m0 scale plane (17 B/block, VRAM-neutral). Dense and MoE.
            // GGML_CUDA_REPACK_MXFP4=off opts out.
            static const bool mxfp4 = repack_env_enabled("GGML_CUDA_REPACK_MXFP4", true);
            return mxfp4 && t->ne[0] % 32 == 0;
        }
        case GGML_TYPE_Q4_0: {
            // 2D weights only (no expert kernels yet); GGML_CUDA_REPACK_Q4_0=0 opts out
            // (ported from furnace gfx906-perf 7f70fff53, sixvolts + Claude Fable 5.1)
            static const bool q40 = repack_env_enabled("GGML_CUDA_REPACK_Q4_0", true);
            return q40 && ggml_n_dims(t) == 2 && t->ne[0] % 32 == 0;
        }
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: {
            // the IQ4 family relabels onto the Q4_0 planes (IQ4_NL exactly; IQ4_XS with the
            // sub-block scale folded to fp16); 2D weights only. GGML_CUDA_REPACK_IQ=0 opts out.
            static const bool iq = repack_env_enabled("GGML_CUDA_REPACK_IQ", true);
            return iq && ggml_n_dims(t) == 2 && t->ne[0] % (t->type == GGML_TYPE_IQ4_NL ? 32 : 256) == 0;
        }
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S: {
            // R4 lossless 4-bit repack (ported from ruby-gfx906): dense and 3D expert stacks.
            // GGML_CUDA_REPACK_IQ=0 opts out.
            static const bool iq = repack_env_enabled("GGML_CUDA_REPACK_IQ", true);
            return iq && (ggml_n_dims(t) == 2 || ggml_n_dims(t) == 3) && t->ne[0] % 256 == 0;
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

// R4 IQ repack (ported from ruby-gfx906 repack.cpp r4_block / repack.h row4_layout):
// each 256-weight super-block keeps d and its integer scales in a header plane, and stores
// a lossless 4-bit code per weight (sign << 3 | magnitude index) in the nibble chunks.
static void repack_r4_block(const int mode, const ggml_type type, const uint8_t * b,
        uint8_t * hdr, uint8_t * code, const ggml_type_traits * tr) {
    static const int MX[8] = {4, 12, 20, 28, 36, 44, 52, 62};
    static const int MS[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    static const int M2[8] = {8, 25, 43, -1, -1, -1, -1, -1};
    const bool H = repack_r4_is_h(mode);
    const int * M = mode == REPACK_NIB_R4X ? MX : mode == REPACK_NIB_R4S ? MS : M2;
    const int hdrb = repack_r4_hdr_bytes(mode);
    float y[256];
    tr->to_float(b, y, 256);
    uint16_t dh;
    memcpy(&dh, b, 2);
    const float d = ggml_fp16_to_fp32(dh);
    uint64_t sc = 0;
    memset(hdr, 0, hdrb);
    memcpy(hdr, &dh, 2);
    for (int c = 0; c < 8; ++c) {
        int s[2];
        if (mode == REPACK_NIB_R4X) {
            uint32_t a;
            memcpy(&a, b + 2 + 64 + 4 * c, 4);
            s[0] = s[1] = (int) (a >> 28);
        } else if (mode == REPACK_NIB_R4S) {
            s[0] = s[1] = ((int) b[106 + c / 2] >> (4 * (c & 1))) & 15;
        } else if (mode == REPACK_NIB_R42) {
            uint32_t a;
            memcpy(&a, b + 2 + 8 * c + 4, 4);
            s[0] = s[1] = (int) (a >> 28);
        } else {
            const uint8_t sb = b[(type == GGML_TYPE_IQ2_XS ? 66 : 74) + c];
            s[0] = sb & 15;
            s[1] = sb >> 4;
        }
        if (H) {
            sc |= (uint64_t) s[0] << (8 * c) | (uint64_t) s[1] << (8 * c + 4);
        } else {
            sc |= (uint64_t) s[0] << (4 * c);
        }
        for (int j = 0; j < 32; ++j) {
            const int sh = s[j >> 4];
            const float db = mode == REPACK_NIB_R4X ? d * (0.5f + (float) sh) * 0.5f
                           : mode == REPACK_NIB_R4S ? d * (float) (1 + 2 * sh)
                           :                          d * (0.5f + (float) sh) * 0.25f;
            const float v = y[32 * c + j];
            int ccode = 0;
            if (db != 0.0f) {
                const int q = (int) lrintf(v / db), a = q < 0 ? -q : q;
                int mi = -1;
                for (int k = 0; k < 8; ++k) {
                    if (M[k] == a) {
                        mi = k;
                    }
                }
                if (mi < 0 || db * (float) q != v) {
                    GGML_ABORT("R4 repack: value off the grid");
                }
                ccode = (q < 0 ? 8 : 0) | mi;
            } else if (v != 0.0f) {
                GGML_ABORT("R4 repack: zero scale with a non-zero value");
            }
            code[16 * c + (j & 15)] |= (uint8_t) (ccode << (j < 16 ? 0 : 4));
        }
    }
    memcpy(hdr + 4, &sc, H ? 8 : 4);
}

static void repack_r4_host(const ggml_type type, const uint8_t * src, uint8_t * dst,
        const int64_t ne0, const int64_t ne1) {
    const int mode = repack_r4_mode_from_type(type);
    const int hdrb = repack_r4_hdr_bytes(mode);
    const int64_t n_blocks = ne0 / 256;
    const int64_t nsp = repack_q4k_nsp(ne0);
    const int64_t nh = repack_r4_nh(ne0);
    const size_t code_row = (size_t) nsp * 16;
    const size_t hdr_row  = (size_t) nh * hdrb;
    const size_t bs = ggml_type_size(type);
    const ggml_type_traits * tr = ggml_get_type_traits(type);
    memset(dst, 0, (size_t) ne1 * (code_row + hdr_row));
    uint8_t * hdr_plane = dst + (size_t) ne1 * code_row;
    for (int64_t row = 0; row < ne1; row++) {
        const uint8_t * src_row = src + (size_t) row * n_blocks * bs;
        uint8_t * code_row_dst = dst + (size_t) row * code_row;
        uint8_t * hdr_row_dst = hdr_plane + (size_t) row * hdr_row;
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            repack_r4_block(mode, type, src_row + blk * bs,
                hdr_row_dst + blk * hdrb, code_row_dst + blk * 8 * 16, tr);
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

// Q5_0 in the Q5_1 layout: same qs/qh planes, d unchanged, m = -16*d (exact fp16 exponent shift).
static void repack_q5_0_as_q5_1_host(const block_q5_0 * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 32;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    const size_t  qh_len   = (size_t) ne1 * nsp * 4;

    memset(dst, 0, nib_len + qh_len + (size_t) ne1 * nsp * 4);

    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_q5_0 * b = &blocks[row * n_blocks + blk];
            const size_t idx = (size_t)(row * nsp + blk);

            memcpy(dst + idx * 16, b->qs, 16);

            uint32_t qh_raw;
            memcpy(&qh_raw, b->qh, 4);
            uint32_t qh_packed = 0;
            for (int j = 0; j < 4; j++) {
                for (int bb = 0; bb < 4; bb++) {
                    qh_packed |= ((qh_raw >> (4 * j + bb))      & 1u) << (4 * (2 * j)     + bb);
                    qh_packed |= ((qh_raw >> (16 + 4 * j + bb)) & 1u) << (4 * (2 * j + 1) + bb);
                }
            }
            memcpy(dst + nib_len + idx * 4, &qh_packed, 4);

            const float d = repack_half_bits_to_f32(&b->d);
            const ggml_fp16_t m = ggml_fp32_to_fp16(-16.0f * d);
            uint8_t * dm = dst + nib_len + qh_len + idx * 4;
            memcpy(dm, &b->d, 2);
            memcpy(dm + 2, &m, 2);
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

// MXFP4: each 32-weight sub-block stores its 16-weight low half (8 B) then high half (8 B),
// each in the nibble layout the 16-entry expand expects (word0 bytes: w0|w4, w1|w5, w2|w6,
// w3|w7), then a 1-byte e8m0 scale plane. Zero e8m0 decodes to 2^-127, not 0, so kernels
// guard on sb < n_sub rather than relying on the padding scale.
static void repack_mxfp4_host(const block_mxfp4 * blocks, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    const int64_t n_blocks = ne0 / 32;
    const int64_t nsp      = repack_q4k_nsp(ne0);
    const size_t  nib_len  = (size_t) ne1 * nsp * 16;
    memset(dst, 0, nib_len + (size_t) ne1 * nsp);
    for (int64_t row = 0; row < ne1; row++) {
        for (int64_t blk = 0; blk < n_blocks; blk++) {
            const block_mxfp4 * b = &blocks[row * n_blocks + blk];
            const size_t idx = (size_t)(row * nsp + blk);
            uint8_t * q = dst + idx * 16;
            // -0 (code 8) is canonicalized to +0 (code 0) so the device LUT's sign
            // arithmetic never sees a negative zero.
            uint8_t lo[16], hi[16];
            for (int i = 0; i < 16; i++) {
                lo[i] = b->qs[i] & 0x0F;
                hi[i] = b->qs[i] >> 4;
                lo[i] = lo[i] == 8 ? 0 : lo[i];
                hi[i] = hi[i] == 8 ? 0 : hi[i];
            }
            for (int j = 0; j < 4; j++) {
                // low half: weights j, 4+j, 8+j, 12+j (from qs byte low nibbles)
                q[j]      = (uint8_t)(lo[j]      | (lo[j + 4]  << 4));
                q[j + 4]  = (uint8_t)(lo[j + 8]  | (lo[j + 12] << 4));
                // high half: weights 16+j, 20+j, 24+j, 28+j (from qs byte high nibbles)
                q[j + 8]  = (uint8_t)(hi[j]      | (hi[j + 4]  << 4));
                q[j + 12] = (uint8_t)(hi[j + 8]  | (hi[j + 12] << 4));
            }
            dst[nib_len + idx] = b->e;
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
// MUL_MAT_ID routing kernels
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
// ---------------------------------------------------------------------
// MUL_MAT dispatch
// ---------------------------------------------------------------------

static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, int64_t ne00, int64_t ne01, int64_t ne11,
        int64_t x_stride, cudaStream_t stream);

const block_q8_1 * repack_quantize_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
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

static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, const int64_t ne00, const int64_t ne01, const int64_t ne11,
        const int64_t x_stride, cudaStream_t stream) {
    const ggml_type eff = repack_eff_type(src0->type);
    if (eff == GGML_TYPE_Q8_0 &&
            repack_gcn_q8_dense_slice(w, xq, dst_d, ne00, ne01, ne11, x_stride, stream)) {
        return;
    }
    static const bool no_kq_nc = getenv("GGML_CUDA_NO_KQ_NC") != nullptr;
    const bool eff_nib = eff == GGML_TYPE_Q4_0 || eff == GGML_TYPE_IQ4_NL || eff == GGML_TYPE_IQ4_XS ||
                         eff == GGML_TYPE_MXFP4 || repack_r4_mode_from_type(eff) >= 0;
    if (!no_kq_nc &&
        (((eff == GGML_TYPE_Q4_K || (src0->type == GGML_TYPE_Q3_K && eff == GGML_TYPE_Q6_K) || eff_nib) && ne11 >= 2 && ne11 <= 16) ||
         ((eff == GGML_TYPE_Q5_K || (eff == GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q3_K)) && ne11 >= 9 && ne11 <= 16))) {
        repack_gcn_launch_kq_nc(eff, w, xq, dst_d, ne00, ne01, ne11, x_stride, stream);
        return;
    }
    static const int repack_trace = getenv("REPACK_TRACE") ? atoi(getenv("REPACK_TRACE")) : 0;
    if (repack_trace && ne11 <= 8) {
        fprintf(stderr, "[repack-trace] MM   name=%-28s type=%-6s ne00=%5ld ne01=%6ld ne11=%ld\n",
            src0->name, ggml_type_name(src0->type), (long) ne00, (long) ne01, (long) ne11);
    }
    if (ne11 <= 8) {
        if (ne11 >= 2 && (eff == GGML_TYPE_Q6_K || eff == GGML_TYPE_Q5_K) &&
                repack_gcn_launch_kq_ncols(eff, w, xq, dst_d, ne00, ne01, ne11, x_stride, stream)) {
            return;
        }
        if (ne11 >= 2 && (eff == GGML_TYPE_Q2_K || eff == GGML_TYPE_Q2_0)) {
            static const bool no_q2_nc = getenv("GGML_CUDA_NO_Q2_NC") != nullptr;
            if (!no_q2_nc && repack_gcn_launch_q2_ncols(eff, w, xq, dst_d, ne00, ne01, ne11, x_stride, stream)) {
                return;
            }
        }
        for (int64_t j = 0; j < ne11; j++) {
            repack_gcn_launch_col(eff, w, xq + j * x_stride, dst_d + j * ne01, ne00, ne01, stream);
        }
        return;
    }
    static const bool no_narrow = getenv("GGML_CUDA_NO_MMQ_NARROW") != nullptr;
    const int tn = (no_narrow || ne11 > 48) ? 4 : ne11 <= 16 ? 1 : ne11 <= 32 ? 2 : 3;
    repack_gcn_launch_mmq_dense(tn, eff, w, xq, dst_d, ne00, ne01, ne11, x_stride, stream);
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
const block_q8_1 * repack_quantize_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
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

void repack_gcn_expand_x_slots(const block_q8_1 * xq, block_q8_1 * xe,
        const int x_stride, const int n_used, const int n_assign, cudaStream_t stream) {
    repack_expand_x_slots<<<n_assign, 256, 0, stream>>>(xq, xe, x_stride, n_used);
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
        const bool same_src = rc.ne11 == src1->ne[1] && rc.sis1 == sis1;
        const bool src1_is_dst = src1->ne[1] == n_expert_used && sis1 == n_expert_used;
        if (route_hit && (same_src || src1_is_dst)) {
            p_ids_src1    = same_src ? rc.ids_src1 : rc.ids_dst;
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
                rc.sis1     = sis1;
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
        repack_gcn_launch_id_cols(repack_eff_type(src0->type), w, xq, dst_d, ne00, ne01, ne02, n_assign,
            ids_d, expert_stride, xs_eff, dst_s1, stream);
        return;
    }

    // batch: grouped tile GEMM, thin 16-token tiles (MoE routing spreads
    // tokens across experts; a 64-wide tile would be mostly empty).
    // routing was done above (cached or pool); LEVER-2 returned for n_tokens <= 8
    repack_gcn_launch_mmq_id(repack_eff_type(src0->type), w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
        (uint32_t) x_stride, p_ids_src1, p_ids_dst, p_bounds, p_tile_off, p_tile_expert,
        (uint32_t) ne02, expert_stride, dst_s1, max_tiles, stream);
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
                            wu->type == GGML_TYPE_IQ4_XS || wu->type == GGML_TYPE_MXFP4 ||
                            repack_r4_mode_from_type(wu->type) >= 0;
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
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:  repack_r4_host(tensor->type, src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q4_K: repack_q4k_host ((const block_q4_K *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q5_K: repack_q5k_host ((const block_q5_K *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q6_K: repack_q6k_host ((const block_q6_K *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q5_1: repack_q5_1_host((const block_q5_1 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q5_0: repack_q5_0_as_q5_1_host((const block_q5_0 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q8_0: repack_q8_0_host((const block_q8_0 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_Q4_0: repack_q4_0_host((const block_q4_0 *) src_e, dst_e, ne0, ne1); break;
            case GGML_TYPE_MXFP4: repack_mxfp4_host((const block_mxfp4 *) src_e, dst_e, ne0, ne1); break;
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
