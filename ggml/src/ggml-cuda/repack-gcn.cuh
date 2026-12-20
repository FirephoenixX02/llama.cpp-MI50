#pragma once

#include "common-context.cuh"

// GCN (gfx906) weight-repacking buffer type.
//
// Q4_K weights are transformed at upload into a three-plane layout that
// the repacked matvec kernel streams fully coalesced — the on-disk
// superblock layout only sustains ~58% of HBM bandwidth on wave64
// because nibbles, scales and superblock constants interleave every 144
// bytes. Repacked, the same matvec sustains ~89% (measured 470 -> 740
// GB/s on a 21504x5376 FFN shape, gfx906).
//
// Layout (per 2D tensor [ne0 = K, ne1 = M], row-major rows of K):
//   nibble plane:     M * nsp * 16 bytes — one 16-byte chunk per
//                     32-weight sub-block; uint32 j of a chunk holds
//                     weights 4j..4j+3 in its low nibbles and weights
//                     16+4j..16+4j+3 in its high nibbles (dp4a-ready).
//   scale plane:      M * nsp * 2 bytes — per sub-block the 6-bit
//                     scale then min as two u8 (get_scale_min_k4 output).
//   superblock plane: M * (K/256) * 4 bytes — fp16 d then dmin.
// nsp = K/32, plus one padding sub-block when K/32 is a power of two
// (a power-of-two row stride aliases every row onto the same HBM
// channel: ~3x matvec slowdown).
//
// Enabled by default on GCN devices (runtime env GGML_CUDA_REPACK=off
// opts out). Weights placed
// in this buffer type cannot be read back (get_tensor aborts).
//
// Q2 (Q2_0, Q2_K) keeps the 2-bit payload: one u32 per 16 weights, byte j,
// field k holding weight 4k+j, so (w >> 2k) & 0x03030303 is the dp4a operand
// for q8_1 word k and no expansion to a byte/nibble plane is needed. Planes
// per row: quant (K/4 B, padded by 16 B when that is a power of two), then
// sc|m u8 per 16 weights and fp16 d|dmin per 256 for Q2_K, or fp16 d per 64
// weights for Q2_0. Same bytes per weight as the file (2.625 / 2.25 bpw).

bool ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_type_t buft);

// Returns the repack buffer type for `device`, or nullptr when disabled
// (env GGML_CUDA_REPACK off/false/no/0) or the device is not GCN.
ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int device);

// True if `t` can live in the repack buffer type (contiguous 2D weight or
// 3D expert stack of a supported type, per-type switches opt-out).
bool ggml_cuda_repack_tensor_supported(const ggml_tensor * t);

// MUL_MAT with src0 in the repack buffer type. ne11 == 1 runs the
// repacked dp4a matvec; larger ne11 runs the repacked int8 MMQ GEMM.
// 3D/4D src1 broadcasts the 2D weight per slice.
void ggml_cuda_mul_mat_repacked(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// MUL_MAT_ID with 3D src0 (per-expert repacked slabs) in the repack
// buffer type. Decode (one token) runs one matvec per assignment;
// batches run a grouped tile GEMM over expert-sorted assignments.
void ggml_cuda_mul_mat_id_repacked(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    ggml_tensor * dst);

// MUL_MAT_ID (repacked Q5_1 experts, one token) with the following router-weighted expert sum in one
// kernel, writing the reduction's dst. false: not applicable, run the two ops separately.
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1).
bool ggml_cuda_mul_mat_id_repacked_down_reduce(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * weights, const ggml_tensor * expert_scale, ggml_tensor * dst, bool copy_ids);

// Fused gate+up GLU decode path (Q4_K, dense and MoE).
// q8_1 buffer for a producer kernel to write t's quantized blocks into (nullptr: no repacked consumer).
// With id_blocks_per_row, a MUL_MAT_ID consumer is served too; it then holds the padded per-row stride
// the producer must write (0 = flat layout for a MUL_MAT consumer).
// Ported from furnace gfx906-perf 69db7bf5d (sixvolts + Claude Fable 5.1) for the MUL_MAT_ID part.
void * ggml_cuda_repack_xq_emit_target(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_tensor * t,
        int64_t * id_blocks_per_row = nullptr);
// drop cached q8_1 activations whose source range node writes
// keep: also spare entries produced by this node (the last node of a fused group, whose q8_1 copy the
// fused kernel wrote from final values; the group's elided intermediates may share its memory)
// Ported from furnace gfx906-perf 8a8f44363 (sixvolts + Claude Opus 5.5).
void ggml_cuda_repack_xq_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node,
        const ggml_tensor * keep = nullptr);

bool ggml_cuda_repack_should_fuse_glu(const ggml_tensor * up, const ggml_tensor * gate,
    const ggml_tensor * glu);
void ggml_cuda_mul_mat_repacked_fused_glu(ggml_backend_cuda_context & ctx,
    const ggml_tensor * up_w, const ggml_tensor * gate_w,
    const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, int glu_op);

// dense repacked Q8_0 single-column matvec eligible for ggml_cuda_mul_mat_repacked_multi
bool ggml_cuda_repack_q8_multi_ok(const ggml_tensor * mm);
// token-count independent part of it (graph_optimize grouping)
bool ggml_cuda_repack_q8_multi_group(const ggml_tensor * mm);
bool ggml_cuda_f32_multi_group(const ggml_tensor * mm);
bool ggml_cuda_f32_multi_ok(const ggml_tensor * mm);
// 2-3 such matvecs sharing src1, one launch
void ggml_cuda_mul_mat_repacked_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n);
