#include "common-arch.cuh"
#include <tuple>
#include "common-reduce.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "repack-gcn.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "mm-small-k.cuh"
#include "mm-small-m.cuh"

#include <cctype>
#include <cstring>

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

#if defined(GGML_USE_HIP)
// F32 matvec with few long rows (<= 16 rows, one token): one 1024-thread workgroup per row. The generic
// vector kernel walks each row with one small workgroup (qwen4exp hc_inject [10240 -> 4]: ~21 us per call).
static __global__ void __launch_bounds__(1024) gcn_f32_matvec_fewrows(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const float4 * a4 = reinterpret_cast<const float4 *>(A + blockIdx.x * lda);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K / 4; i += 1024) {
        const float4 a = a4[i];
        const float4 b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = warp_reduce_sum<warp_size>(acc);
    __shared__ float part[1024 / warp_size];
    if (threadIdx.x % warp_size == 0) {
        part[threadIdx.x / warp_size] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 1024 / warp_size; w++) {
            sum += part[w];
        }
        y[blockIdx.x] = sum;
    }
}

// one wave per row (MoE router 2560x512, GDN beta/alpha 2560x48): each lane keeps
// K/256 float4 loads in flight instead of mmvf's 128-thread row loop
// ITERS > 0: K/4 == ITERS*warp_size, all loads issued before the FMAs (latency-bound otherwise)
template <int ITERS>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int M) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    if (row >= M) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(A + row * lda);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    if constexpr (ITERS > 0) {
        float4 a[ITERS];
        float4 b[ITERS];
#pragma unroll
        for (int j = 0; j < ITERS; j++) {
            a[j] = a4[lane + j * warp_size];
            b[j] = x4[lane + j * warp_size];
        }
#pragma unroll
        for (int j = 0; j < ITERS; j++) {
            acc += a[j].x * b[j].x + a[j].y * b[j].y + a[j].z * b[j].z + a[j].w * b[j].w;
        }
    } else {
#pragma unroll 4
    for (int i = lane; i < K / 4; i += warp_size) {
        const float4 a = a4[i];
        const float4 b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    }
    acc = warp_reduce_sum<warp_size>(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// the two kernels above for 2-8 columns (speculative verify): each weight row is read once for all columns
template <int NC>
static __global__ void __launch_bounds__(1024) gcn_f32_matvec_fewrows_nc(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int64_t sx, const int64_t sy) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const float4 * a4 = reinterpret_cast<const float4 *>(A + blockIdx.x * lda);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
    for (int i = threadIdx.x; i < K / 4; i += 1024) {
        const float4 a = a4[i];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 b = reinterpret_cast<const float4 *>(x + c * sx)[i];
            acc[c] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
    __shared__ float part[NC][1024 / warp_size];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (threadIdx.x % warp_size == 0) {
            part[c][threadIdx.x / warp_size] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < NC) {
        const int c = threadIdx.x;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 1024 / warp_size; w++) {
            sum += part[c][w];
        }
        y[c * sy + blockIdx.x] = sum;
    }
}

template <int NC>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_nc(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int M, const int64_t sx, const int64_t sy) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    if (row >= M) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(A + row * lda);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
#pragma unroll 2
    for (int i = lane; i < K / 4; i += warp_size) {
        const float4 a = a4[i];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 b = reinterpret_cast<const float4 *>(x + c * sx)[i];
            acc[c] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (lane == 0) {
            y[c * sy + row] = v;
        }
    }
}

// gcn_f32_matvec_rows<0> (NC == 1) and gcn_f32_matvec_rows_nc<NC> with each lane's loads issued CH at a time
// before the FMAs: the same per-lane sums in the same order, but CH loads in flight instead of one or two
// (the Inkling loop-control downs [4608 x 64] and the router [2304 x 128] run only 16-32 waves, latency bound)
template <int NC, int CH>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_chunk(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int M, const int64_t sx, const int64_t sy) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row = blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    if (row >= M) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(A + row * lda);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
    const int n4 = K / 4;
    int i = lane;
    for (; i + (CH - 1) * warp_size < n4; i += CH * warp_size) {
        float4 a[CH];
        float4 b[NC][CH];
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            a[j] = a4[i + j * warp_size];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                b[c][j] = reinterpret_cast<const float4 *>(x + c * sx)[i + j * warp_size];
            }
        }
#pragma unroll
        for (int j = 0; j < CH; ++j) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                acc[c] += a[j].x * b[c][j].x + a[j].y * b[c][j].y + a[j].z * b[c][j].z + a[j].w * b[c][j].w;
            }
        }
    }
    for (; i < n4; i += warp_size) {
        const float4 a = a4[i];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 b = reinterpret_cast<const float4 *>(x + c * sx)[i];
            acc[c] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (lane == 0) {
            y[c * sy + row] = v;
        }
    }
}

// Up to three F32 single-column matvecs over the same x (K = 2560): GDN beta + alpha, MoE
// router + shared-expert gate. One wave per row as in gcn_f32_matvec_rows<10>.
struct f32_multi_args {
    const float * A[3];
    float *       y[3];
    int64_t       lda[3];
    uint32_t      rows[3];
    uint32_t      start[3];
};

static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_multi(const f32_multi_args args, const float * __restrict__ x) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ITERS = 2560 / 4 / warp_size;
    const uint32_t gw   = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int      lane = threadIdx.x % warp_size;
    const int t = gw >= args.start[2] ? 2 : (gw >= args.start[1] ? 1 : 0);
    const uint32_t row = gw - args.start[t];
    if (row >= args.rows[t]) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(args.A[t] + row * args.lda[t]);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float4 a[ITERS];
    float4 b[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        a[j] = a4[lane + j * warp_size];
        b[j] = x4[lane + j * warp_size];
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        acc += a[j].x * b[j].x + a[j].y * b[j].y + a[j].z * b[j].z + a[j].w * b[j].w;
    }
    acc = warp_reduce_sum<warp_size>(acc);
    if (lane == 0) {
        args.y[t][row] = acc;
    }
}

// the grouped F32 matvec with several activation columns: the weights of a row are loaded once and
// dotted with every column; dst is [rows, ncols] per matrix
template <int NC>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_multi_nc(const f32_multi_args args, const float * __restrict__ x, const int64_t sx1) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ITERS = 2560 / 4 / warp_size;
    const uint32_t gw   = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int      lane = threadIdx.x % warp_size;
    const int t = gw >= args.start[2] ? 2 : (gw >= args.start[1] ? 1 : 0);
    const uint32_t row = gw - args.start[t];
    if (row >= args.rows[t]) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(args.A[t] + row * args.lda[t]);
    float4 a[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        a[j] = a4[lane + j * warp_size];
    }
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const float4 * x4 = reinterpret_cast<const float4 *>(x + c * sx1);
        acc[c] = 0.0f;
#pragma unroll
        for (int j = 0; j < ITERS; j++) {
            const float4 b = x4[lane + j * warp_size];
            acc[c] += a[j].x * b.x + a[j].y * b.y + a[j].z * b.z + a[j].w * b.w;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (lane == 0) {
            args.y[t][(int64_t) c * args.rows[t] + row] = v;
        }
    }
}

// structural part (graph_optimize grouping; independent of the token count, see
// ggml_cuda_repack_q8_multi_group)
bool ggml_cuda_f32_multi_group(const ggml_tensor * mm) {
    static const bool disabled = getenv("GGML_CUDA_NO_F32_MULTI") != nullptr;
    if (disabled || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    return w->type == GGML_TYPE_F32 && w->ne[0] == 2560 && w->ne[1] <= 16384 && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[0] == sizeof(float) && w->nb[1] % 16 == 0 && (!w->buffer || !ggml_backend_buft_is_host(w->buffer->buft)) &&
        mm->src[1]->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32;
}

bool ggml_cuda_f32_multi_ok(const ggml_tensor * mm) {
    const ggml_tensor * x = mm->src[1];
    return ggml_cuda_f32_multi_group(mm) &&
        x->ne[1] >= 1 && x->ne[1] <= 16 && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
        (x->ne[1] == 1 || ggml_is_contiguous(x)) && ggml_is_contiguous(mm);
}

// F32 single-column matvecs sharing their x (grouped by graph_optimize): one launch over the
// concatenated rows. Returns the number of extra nodes fused, 0 if the pattern does not apply.
int ggml_cuda_try_fuse_f32_multi(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
#if defined(GGML_USE_HIP)
    ggml_tensor * node = cgraph->nodes[i];
    if (!ggml_cuda_f32_multi_ok(node) || ggml_cuda_info().devices[cuda_ctx->device].warp_size != 64) {
        return 0;
    }
    int n = 1;
    while (n < 3 && i + n < cgraph->n_nodes && ggml_cuda_f32_multi_ok(cgraph->nodes[i + n]) &&
            cgraph->nodes[i + n]->src[1] == node->src[1] && (cgraph->nodes[i + n]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        n++;
    }
    bool aligned = (uintptr_t) node->src[1]->data % 16 == 0;
    for (int k = 0; k < n; k++) {
        aligned &= (uintptr_t) cgraph->nodes[i + k]->src[0]->data % 16 == 0;
    }
    if (n < 2 || !aligned) {
        return 0;
    }
    f32_multi_args args = {};
    uint32_t waves = 0;
    for (int k = 0; k < 3; k++) {
        args.start[k] = waves;
        if (k < n) {
            const ggml_tensor * mm = cgraph->nodes[i + k];
            args.A[k]    = (const float *) mm->src[0]->data;
            args.y[k]    = (float *) mm->data;
            args.lda[k]  = mm->src[0]->nb[1] / sizeof(float);
            args.rows[k] = (uint32_t) mm->src[0]->ne[1];
            waves += args.rows[k];
        } else {
            args.start[k] = UINT32_MAX;
        }
    }
    const int64_t ncols = node->src[1]->ne[1];
    if (ncols == 1) {
        gcn_f32_matvec_rows_multi<<<(waves + 3) / 4, 256, 0, cuda_ctx->stream()>>>(args, (const float *) node->src[1]->data);
    } else {
        const float * xd  = (const float *) node->src[1]->data;
        const int64_t sx1 = node->src[1]->nb[1] / sizeof(float);
        const dim3 grid((waves + 3) / 4);
        switch (ncols) {
            case 2:  gcn_f32_matvec_rows_multi_nc<2><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 3:  gcn_f32_matvec_rows_multi_nc<3><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 4:  gcn_f32_matvec_rows_multi_nc<4><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 5:  gcn_f32_matvec_rows_multi_nc<5><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 6:  gcn_f32_matvec_rows_multi_nc<6><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 7:  gcn_f32_matvec_rows_multi_nc<7><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 8:  gcn_f32_matvec_rows_multi_nc<8><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 9:  gcn_f32_matvec_rows_multi_nc<9><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 10: gcn_f32_matvec_rows_multi_nc<10><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 11: gcn_f32_matvec_rows_multi_nc<11><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 12: gcn_f32_matvec_rows_multi_nc<12><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 13: gcn_f32_matvec_rows_multi_nc<13><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 14: gcn_f32_matvec_rows_multi_nc<14><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            case 15: gcn_f32_matvec_rows_multi_nc<15><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
            default: gcn_f32_matvec_rows_multi_nc<16><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return n - 1;
#else
    GGML_UNUSED_VARS(cuda_ctx, cgraph, i);
    return 0;
#endif // defined(GGML_USE_HIP)
}

// F32 GEMMs launched on GCN (gfx906), where rocBLAS on ROCm 7.1 ships no gfx906 Tensile for
// some shapes and the MMA-based mmf path needs matrix cores gfx906 lacks.
// Contract: C[m + n*ldc] = sum_k A[m*lda + k]*B[n*ldb + k].
// M > 16: 64x64 output tile per 256-thread block, 4x4 outputs per thread, K staged through LDS in
// 16-wide slices stored k-major so the inner loop reads float4s. qwen4exp router [2560x512] at 2048
// tokens: 3.2 TMAC/s (a plain 16x16 tile, one FMA per two LDS reads, managed 0.6).
#define GCN_F32_RB_BM 64
#define GCN_F32_RB_BN 64
#define GCN_F32_RB_BK 16

template <bool VEC>
static __device__ __forceinline__ void gcn_f32_gemm_tn_rb_body(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc, const int k_begin) {
    __shared__ float As[GCN_F32_RB_BK][GCN_F32_RB_BM + 4];
    __shared__ float Bs[GCN_F32_RB_BK][GCN_F32_RB_BN + 4];

    const int tid = threadIdx.x;
    const int tn  = tid % 16;
    const int tm  = tid / 16;
    const int m0  = blockIdx.y * GCN_F32_RB_BM;
    const int n0  = blockIdx.x * GCN_F32_RB_BN;

    // each thread loads 4 consecutive k of one row of A and one row of B per slice
    const int lr = tid / 4;
    const int lk = (tid % 4) * 4;

    float acc[4][4] = {{0.0f}};

    for (int k0 = k_begin; k0 < K; k0 += GCN_F32_RB_BK) {
        const int k = k0 + lk;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int m = m0 + lr;
        const int n = n0 + lr;
        if (VEC && k + 3 < K) {
            if (m < M) { a = *(const float4 *) (A + (size_t) m * lda + k); }
            if (n < N) { b = *(const float4 *) (B + (size_t) n * ldb + k); }
        } else {
            if (m < M) {
                a.x = k + 0 < K ? A[(size_t) m * lda + k + 0] : 0.0f;
                a.y = k + 1 < K ? A[(size_t) m * lda + k + 1] : 0.0f;
                a.z = k + 2 < K ? A[(size_t) m * lda + k + 2] : 0.0f;
                a.w = k + 3 < K ? A[(size_t) m * lda + k + 3] : 0.0f;
            }
            if (n < N) {
                b.x = k + 0 < K ? B[(size_t) n * ldb + k + 0] : 0.0f;
                b.y = k + 1 < K ? B[(size_t) n * ldb + k + 1] : 0.0f;
                b.z = k + 2 < K ? B[(size_t) n * ldb + k + 2] : 0.0f;
                b.w = k + 3 < K ? B[(size_t) n * ldb + k + 3] : 0.0f;
            }
        }
        As[lk + 0][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        Bs[lk + 0][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < GCN_F32_RB_BK; ++kk) {
            const float4 av = *(const float4 *) &As[kk][tm * 4];
            const float4 bv = *(const float4 *) &Bs[kk][tn * 4];
            const float ar[4] = {av.x, av.y, av.z, av.w};
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += ar[i] * br[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + tn * 4 + j;
        if (n >= N) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + tm * 4 + i;
            if (m < M) {
                C[(size_t) m + (size_t) n * ldc] = acc[i][j];
            }
        }
    }
}

template <bool VEC>
static __global__ void __launch_bounds__(256) gcn_f32_gemm_tn_rb(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc) {
    gcn_f32_gemm_tn_rb_body<VEC>(A, B, C, M, N, K, lda, ldb, ldc, 0);
}

// Split-K (from reinstinct, crossport R8): blockIdx.z takes k in [z*k_chunk, min(K, (z+1)*k_chunk)) and
// writes its partial C to C + z*split_stride; gcn_f32_splitk_reduce sums the slices in z order
// (deterministic). For skinny GEMMs (MoE router, GDN alpha/beta) that give a few tiles on 60 CUs.
// Ported from furnace gfx906-perf c5bc7f986 (sixvolts + Claude Opus 5.5).
template <bool VEC>
static __global__ void __launch_bounds__(256) gcn_f32_gemm_tn_rb_splitk(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const int k_chunk, const int64_t split_stride) {
    const int kb = blockIdx.z * k_chunk;
    gcn_f32_gemm_tn_rb_body<VEC>(A, B, C + (size_t) blockIdx.z * split_stride, M, N, min(K, kb + k_chunk), lda, ldb, ldc, kb);
}

static __global__ void __launch_bounds__(256) gcn_f32_splitk_reduce(
        const float * __restrict__ part, float * __restrict__ y, const int64_t n,
        const int ne0, const int ldc, const int splits) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) {
        return;
    }
    float acc = part[i];
    for (int z = 1; z < splits; z++) {
        acc += part[(size_t) z * n + i];
    }
    y[(i % ne0) + (i / ne0) * ldc] = acc;
}

// Skinny-M variant, M <= 16: one 256-thread block per output column n, K split over
// all threads (float4 loads when the strides allow it), MT partial sums per thread,
// then a wave reduction and a cross-wave LDS reduction per row. A 16x16 tile leaves most
// rows idle and walks K serially for these shapes (qwen4exp hc_*_inject [10240x4]: 0.7 ms -> 0.05 ms). One wave per column with a dependent
// load loop is latency-bound (~0.8 ms), and above M=16 the per-thread A loads make
// this slower than the tile GEMM (M=48: 0.6 ms vs 0.24 ms), so the tile keeps those.
#define GCN_F32_SKINNY_MAX_M   16
#define GCN_F32_SKINNY_THREADS 256

template <int MT, bool VEC>
static __global__ void gcn_f32_gemm_skinny(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_waves   = GCN_F32_SKINNY_THREADS / warp_size;
    __shared__ float red[n_waves][MT];

    const int n    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int wave = tid / warp_size;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    const float * b = B + (size_t) n * ldb;
    if constexpr (VEC) {
        const int K4 = K / 4;
        for (int k4 = tid; k4 < K4; k4 += GCN_F32_SKINNY_THREADS) {
            const float4 bv = *(const float4 *) (b + 4 * k4);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4 av = *(const float4 *) (A + (size_t) m * lda + 4 * k4);
                    acc[m] += av.x * bv.x + av.y * bv.y + av.z * bv.z + av.w * bv.w;
                }
            }
        }
    } else {
        for (int k = tid; k < K; k += GCN_F32_SKINNY_THREADS) {
            const float bk = b[k];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    acc[m] += A[(size_t) m * lda + k] * bk;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = warp_reduce_sum<warp_size>(acc[m]);
            if (lane == 0) {
                red[wave][m] = v;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < n_waves; ++w) {
            s += red[w][tid];
        }
        C[(size_t) tid + (size_t) n * ldc] = s;
    }
}

template <int MT>
static void gcn_f32_gemm_skinny_launch_mt(
        const float * A, const float * B, float * C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const bool vec, cudaStream_t stream) {
    const dim3 block(GCN_F32_SKINNY_THREADS);
    const dim3 grid(N);
    if (vec) {
        gcn_f32_gemm_skinny<MT, true><<<grid, block, 0, stream>>>(A, B, C, M, N, K, lda, ldb, ldc);
    } else {
        gcn_f32_gemm_skinny<MT, false><<<grid, block, 0, stream>>>(A, B, C, M, N, K, lda, ldb, ldc);
    }
}

static void gcn_f32_gemm_skinny_launch(
        const float * A, const float * B, float * C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        cudaStream_t stream) {
    const bool vec = K % 4 == 0 && lda % 4 == 0 && ldb % 4 == 0 &&
                     ((uintptr_t) A % 16 == 0) && ((uintptr_t) B % 16 == 0);
    if (M <= 4) {
        gcn_f32_gemm_skinny_launch_mt<4>(A, B, C, M, N, K, lda, ldb, ldc, vec, stream);
    } else if (M <= 8) {
        gcn_f32_gemm_skinny_launch_mt<8>(A, B, C, M, N, K, lda, ldb, ldc, vec, stream);
    } else {
        gcn_f32_gemm_skinny_launch_mt<16>(A, B, C, M, N, K, lda, ldb, ldc, vec, stream);
    }
}
#endif // defined(GGML_USE_HIP)

// the output type of the cuBLAS GEMM for a compute type: F32 or the compute type (the BF16 GEMM writes a BF16 dst directly)
static ggml_type ggml_cuda_cublas_preferred_type(const ggml_type compute_type, const ggml_type type_dst, const int cc) {
    switch (compute_type) {
        case GGML_TYPE_F16:
            return cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        case GGML_TYPE_BF16:
            return type_dst == GGML_TYPE_BF16 || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_CDNA(cc) ?
                GGML_TYPE_BF16 : GGML_TYPE_F32;
        default:
            return GGML_TYPE_F32;
    }
}

// returns true if the GEMM applied the weight scale of dst
template<ggml_type compute_type>
static bool ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    // the GEMM writes F32 or the compute type, see ggml_cuda_cublas_preferred_type
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == compute_type);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / ggml_type_size(dst->type);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    char * dst_ptr = (char *) dst->data;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    if (dst->type == GGML_TYPE_F32) {
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    bool scale_alpha = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    // a per-tensor weight scale is passed as alpha in device memory if the GEMM takes F32 scalars
    // NVIDIA only: the HIP and MUSA headers do not map the pointer mode, and it is not tested there
    // HGGC does not support device scalars
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_pool_alloc<float> beta_dev(ctx.pool());
    if (scale != nullptr && ggml_nelements(scale) == 1 && cu_compute_type == CUBLAS_COMPUTE_32F) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        beta_dev.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(beta_dev.get(), 0, sizeof(float), main_stream));
        alpha = scale->data;
        beta  = beta_dev.get();
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));
        scale_alpha = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
#if defined(GGML_USE_HIP)
        // ROCm >= 7.2 ships gfx906 Tensile kernels for hipblas and they are faster than the
        // hand-written GCN F32 GEMM (0.8B BF16 prefill: 138 ms hipblas vs 234 ms GCN for the
        // same 366 GEMM dispatches). The custom path is opt-in for ROCm versions without
        // gfx906 kernels.
        static const bool gcn_f32_gemm = getenv("GGML_CUDA_GCN_F32_GEMM") != nullptr;
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (GGML_CUDA_CC_IS_GCN(cc) && gcn_f32_gemm) {
            if (ne01 <= GCN_F32_SKINNY_MAX_M) {
                gcn_f32_gemm_skinny_launch(
                    (const float *) src0_ptr, (const float *) src1_ptr, (float *) dst_ptr,
                    (int) ne01, (int) ne11, (int) ne10,
                    (int) s01, (int) s11, (int) ldc, main_stream);
                CUDA_CHECK(cudaGetLastError());
                return scale_alpha;
            }
            const dim3 block(256);
            const dim3 grid((ne11 + GCN_F32_RB_BN - 1) / GCN_F32_RB_BN, (ne01 + GCN_F32_RB_BM - 1) / GCN_F32_RB_BM);
            const bool vec = s01 % 4 == 0 && s11 % 4 == 0 &&
                (uintptr_t) src0_ptr % 16 == 0 && (uintptr_t) src1_ptr % 16 == 0;
            // skinny problems: split K until ~2 tiles per CU, each slice >= 128 deep
            // (ported from furnace gfx906-perf c5bc7f986, sixvolts + Claude Opus 5.5)
            static const bool no_splitk = getenv("GGML_CUDA_NO_F32_SPLITK") != nullptr;
            int splits = 1;
            while (!no_splitk && (int64_t) grid.x * grid.y * splits < 120 && ne10 / (2 * splits) >= 128) {
                splits *= 2;
            }
            if (splits > 1) {
                const int k_chunk = (int) ((((ne10 + splits - 1) / splits) + GCN_F32_RB_BK - 1) / GCN_F32_RB_BK * GCN_F32_RB_BK);
                const int64_t n_out = (int64_t) ne0 * ne11;
                ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) n_out * splits);
                const dim3 gridz(grid.x, grid.y, splits);
                if (vec) {
                    gcn_f32_gemm_tn_rb_splitk<true><<<gridz, block, 0, main_stream>>>(
                        (const float *) src0_ptr, (const float *) src1_ptr, part.get(),
                        (int) ne01, (int) ne11, (int) ne10, (int) s01, (int) s11, (int) ne0, k_chunk, n_out);
                } else {
                    gcn_f32_gemm_tn_rb_splitk<false><<<gridz, block, 0, main_stream>>>(
                        (const float *) src0_ptr, (const float *) src1_ptr, part.get(),
                        (int) ne01, (int) ne11, (int) ne10, (int) s01, (int) s11, (int) ne0, k_chunk, n_out);
                }
                gcn_f32_splitk_reduce<<<(n_out + 255) / 256, 256, 0, main_stream>>>(part.get(), (float *) dst_ptr, n_out, (int) ne0, (int) ldc, splits);
                CUDA_CHECK(cudaGetLastError());
                return scale_alpha;
            }
            if (vec) {
                gcn_f32_gemm_tn_rb<true><<<grid, block, 0, main_stream>>>(
                    (const float *) src0_ptr, (const float *) src1_ptr, (float *) dst_ptr,
                    (int) ne01, (int) ne11, (int) ne10, (int) s01, (int) s11, (int) ldc);
            } else {
                gcn_f32_gemm_tn_rb<false><<<grid, block, 0, main_stream>>>(
                    (const float *) src0_ptr, (const float *) src1_ptr, (float *) dst_ptr,
                    (int) ne01, (int) ne11, (int) ne10, (int) s01, (int) s11, (int) ldc);
            }
            CUDA_CHECK(cudaGetLastError());
            return scale_alpha;
        }
#endif // defined(GGML_USE_HIP)
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && ne03 == 1 && ne02 > 1 && is_src0_cont_2 && is_src1_cont_2) {
        // src0 is broadcast across dim 3 only and src0, src1 are contiguous across dim 2
        // use one cublasGemmStridedBatchedEx per dim 3 index
        const int64_t stride_c = nbd2 / ggml_type_size(dst->type);
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            CUBLAS_CHECK(
            cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr,           cu_data_type_a, s01, s02,       // strideA
                           src1_ptr + i13*s13, cu_data_type_b, s11, s12,       // strideB
                    beta,   dst_ptr + i13*nbd3, cu_data_type,   ldc, stride_c, // strideC
                    ne12,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else {
        const size_t nb02_eff = s02 * sizeof(cuda_t);
        const size_t nb03_eff = s03 * sizeof(cuda_t);
        const size_t nb12_eff = s12 * sizeof(cuda_t);
        const size_t nb13_eff = s13 * sizeof(cuda_t);

        // cublasGemmBatchedEx receives device pointer arrays and cannot inspect per-batch alignment on the host;
        // on architectures with 16-byte-aligned kernels (e.g. Blackwell TMA), unaligned batch pointers silently corrupt results.
        const bool batched_ptrs_aligned =
            ((uintptr_t) src0_ptr % 16 == 0) && (ne02 == 1 || nb02_eff % 16 == 0) && (ne03 == 1 || nb03_eff % 16 == 0) &&
            ((uintptr_t) src1_ptr % 16 == 0) && (ne12 == 1 || nb12_eff % 16 == 0) && (ne13 == 1 || nb13_eff % 16 == 0) &&
            ((uintptr_t)  dst_ptr % 16 == 0) && (ne12 == 1 || nbd2     % 16 == 0) && (ne13 == 1 || nbd3     % 16 == 0);

        if (batched_ptrs_aligned) {
            // use cublasGemmBatchedEx
            const int64_t ne23 = ne12*ne13;

            ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
            ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

            const int threads_x = 16;
            const int threads_y = 16;
            const dim3 block_dims(threads_x, threads_y);

            const dim3 grid_dims(
                (ne13 + threads_x - 1) / threads_x,
                (ne12 + threads_y - 1) / threads_y
            );
            k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                    src0_ptr, src1_ptr, dst_ptr,
                    ptrs_src.get(), ptrs_dst.get(),
                    ne12, ne13,
                    ne23,
                    nb02_eff, nb03_eff,
                    nb12_eff, nb13_eff,
                    nbd2, nbd3,
                    r2, r3);

            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
            cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                           (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                    beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                    ne23,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const int64_t i03 = i13 / r3;
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i02 = i12 / r2;
                    const char * a_i = (const char *) src0_ptr + i02*nb02_eff + i03*nb03_eff;
                    const char * b_i = (const char *) src1_ptr + i12*nb12_eff + i13*nb13_eff;
                          char * c_i = (      char *)  dst_ptr + i12*nbd2     + i13*nbd3;
                    if (compute_type == GGML_TYPE_F32) {
                        CUBLAS_CHECK(
                            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    (const float *) alpha, (const float *) a_i, s01,
                                                           (const float *) b_i, s11,
                                    (const float *) beta,  (float       *) c_i, ldc));
                    } else {
                        CUBLAS_CHECK(
                            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    alpha, a_i, cu_data_type_a, s01,
                                           b_i, cu_data_type_b, s11,
                                    beta,  c_i, cu_data_type,   ldc,
                                    cu_compute_type,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                }
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (scale_alpha) {
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    return scale_alpha;
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// returns true if the GEMM applied the weight scale of dst
static bool ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;
    // the temporary tensor takes this function again so that the F32 GEMM below is chunked for it as well
    const ggml_type type_cublas = ggml_cuda_cublas_preferred_type(compute_type, dst->type, cc);
    if (type_cublas != dst->type) {
        bool scale_applied = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, type_cublas, [&](ggml_tensor * dst_cublas) {
            scale_applied = ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_cublas);
        });
        return scale_applied;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            bool scale_applied = false;
            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                const bool scale_applied_chunk = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
                GGML_ASSERT(i01 == 0 || scale_applied_chunk == scale_applied);
                scale_applied = scale_applied_chunk;
            }
            return scale_applied;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
        case GGML_TYPE_BF16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        default:
            GGML_ABORT("fatal error");
    }
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // GCN-repacked weights have a non-canonical layout; they take their
    // own matvec / dequant+GEMM path (see repack-gcn.cu). BF16 weights
    // are the exception: they are stored as f16 (set_tensor), so the
    // type relabels and the stock f16 path runs from here.
    if (src0->buffer != nullptr && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        if (src0->type == GGML_TYPE_BF16) {
            // The buffer holds f16 bytes (set_tensor converts bf16 -> f16), only the
            // gguf type label says bf16. The relabelled tensor must not live on this
            // call frame: its address escapes into the stock dispatch below, and a
            // frame-resident copy gets clobbered by callee stack reuse there.
            static thread_local ggml_tensor f16_weights;
            f16_weights = *src0;
            f16_weights.type = GGML_TYPE_F16;
            src0 = &f16_weights;
        } else {
            ggml_cuda_mul_mat_repacked(ctx, src0, src1, dst);
            return false;
        }
    }
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        if (getenv("REPACK_BF16_DEBUG") != nullptr) {
            fprintf(stderr, "mm: pre-cublas %s type=%d ne=%lld,%lld,%lld ne1s=%lld bpc=%d s1t=%d dstt=%d\n", src0->name,
                (int) src0->type, (long long) ne00, (long long) ne01, (long long) ne02, (long long) ne11,
                (int) bad_padding_clear, (int) src1->type, (int) dst->type);
        }
        return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    }

    // tiny inner dimension (e.g. NemoChonk's 3-stream hyper-connection mixing): BLAS GEMV/GEMM handle K <= 8 badly
    if (ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {
        ggml_cuda_mul_mat_small_k(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // few src1 columns and skinny weights: the kernels assume 32-lane warps
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (ggml_cuda_should_use_gemv16(src0, src1, dst)) {
            ggml_cuda_mul_mat_gemv16(ctx, src0, src1, dst);
            return false;
        }
        if (ggml_cuda_should_use_mm_small_m(src0, src1, dst, ggml_cuda_info().devices[ctx.device].nsm)) {
            ggml_cuda_mul_mat_small_m(ctx, src0, src1, dst);
            return false;
        }
    }

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

#if defined(GGML_USE_HIP)
    static const bool no_f32_nc = getenv("GGML_CUDA_NO_F32_NC") != nullptr;
    // 2..16 columns (and chunked up to 128 for few-row gates or 32 for routers): each weight row
    // read once per chunk
    const int64_t f32_nc_max = (ne01 <= 16 && ne00 >= 2048) ? 128 : (ne01 <= 1024 ? 32 : 16);
    if (!no_f32_nc && GGML_CUDA_CC_IS_GCN(cc) && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ne11 >= 2 && ne11 <= f32_nc_max && ne00 >= 1024 &&
            ne00 % 4 == 0 && ne01 <= 16384 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            nb00 == sizeof(float) && nb10 == sizeof(float) && nb01 % 16 == 0 && nb11 % 16 == 0 && nb0 == sizeof(float) && nb1 % sizeof(float) == 0 &&
            (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0) {
        const float * A  = (const float *) src0->data;
        const float * x  = (const float *) src1->data;
        float       * y  = (float *) dst->data;
        const int64_t lda = nb01 / sizeof(float);
        const int64_t sx  = nb11 / sizeof(float);
        const int64_t sy  = nb1  / sizeof(float);
        const int rows_per_block = 256 / warp_size;
        for (int64_t c0 = 0; c0 < ne11; c0 += 16) {
            const int64_t nc_cur = std::min<int64_t>(16, ne11 - c0);
            const float * x_c = x + c0 * sx;
            float       * y_c = y + c0 * sy;
            if (nc_cur == 1) {
                if (ne01 <= 16 && ne00 >= 2048) {
                    gcn_f32_matvec_fewrows<<<ne01, 1024, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda);
                } else {
                    static const bool no_chunk = getenv("GGML_CUDA_NO_F32_ROWS_CHUNK") != nullptr;
                    const int nblk = (ne01 + rows_per_block - 1) / rows_per_block;
                    if (!no_chunk && warp_size == 64) {
                        gcn_f32_matvec_rows_chunk<1, 9><<<nblk, 256, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, (int) ne01, 0, 0);
                    } else {
                        gcn_f32_matvec_rows_nc<1><<<nblk, 256, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, (int) ne01, 0, 0);
                    }
                }
                continue;
            }
            auto launch = [&](auto nc) {
                constexpr int NC = decltype(nc)::value;
                if (ne01 <= 16 && ne00 >= 2048) {
                    gcn_f32_matvec_fewrows_nc<NC><<<ne01, 1024, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, sx, sy);
                } else {
                    static const bool no_chunk = getenv("GGML_CUDA_NO_F32_ROWS_CHUNK") != nullptr;
                    const int nblk = (ne01 + rows_per_block - 1) / rows_per_block;
                    if (!no_chunk && warp_size == 64) {
                        constexpr int CH = NC <= 3 ? 9 : NC <= 5 ? 6 : 4;
                        gcn_f32_matvec_rows_chunk<NC, CH><<<nblk, 256, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, (int) ne01, sx, sy);
                    } else {
                        gcn_f32_matvec_rows_nc<NC><<<nblk, 256, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, (int) ne01, sx, sy);
                    }
                }
            };
            switch (nc_cur) {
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
        }
        CUDA_CHECK(cudaGetLastError());
        return false;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ne11 == 1 && ne01 <= 16 && ne00 >= 2048 &&
            ne00 % 4 == 0 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            nb00 == sizeof(float) && nb10 == sizeof(float) && nb01 % 16 == 0 && nb0 == sizeof(float) &&
            (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0) {
        gcn_f32_matvec_fewrows<<<ne01, 1024, 0, ctx.stream()>>>(
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data, (int) ne00, nb01 / sizeof(float));
        CUDA_CHECK(cudaGetLastError());
        return false;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ne11 == 1 && ne01 > 16 && ne01 <= 16384 &&
            ne00 >= 1024 && ne00 % 4 == 0 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            nb00 == sizeof(float) && nb10 == sizeof(float) && nb01 % 16 == 0 && nb0 == sizeof(float) &&
            (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
            getenv("GGML_CUDA_NO_F32_ROWS") == nullptr) {
        const int rows_per_block = 256 / warp_size;
        const dim3 grid((ne01 + rows_per_block - 1) / rows_per_block);
        auto args = std::make_tuple((const float *) src0->data, (const float *) src1->data, (float *) dst->data, (int) ne00, (int64_t) (nb01 / sizeof(float)), (int) ne01);
        if (warp_size == 64 && ne00 == 2560) {
            std::apply([&](auto... a) { gcn_f32_matvec_rows<10><<<grid, 256, 0, ctx.stream()>>>(a...); }, args);
        } else if (warp_size == 64 && getenv("GGML_CUDA_NO_F32_ROWS_CHUNK") == nullptr) {
            gcn_f32_matvec_rows_chunk<1, 9><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const float *) src1->data,
                (float *) dst->data, (int) ne00, (int64_t) (nb01 / sizeof(float)), (int) ne01, 0, 0);
        } else {
            std::apply([&](auto... a) { gcn_f32_matvec_rows<0><<<grid, 256, 0, ctx.stream()>>>(a...); }, args);
        }
        CUDA_CHECK(cudaGetLastError());
        return false;
    }
#endif // defined(GGML_USE_HIP)

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, dst->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32);
            });
            return false;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    // GCN-repacked expert stacks take their own path (see repack-gcn.cu)
    if (src0->buffer != nullptr && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        ggml_cuda_mul_mat_id_repacked(ctx, src0, src1, ids, dst);
        return false;
    }

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?
        ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}
