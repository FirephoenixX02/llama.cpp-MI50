#pragma once

#include "common.cuh"

#include <type_traits>

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl(T value, int src_lane, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_sync(mask, value, src_lane, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_up(T value, unsigned delta, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_up_sync(mask, value, delta, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_xor_sync(mask, value, lane_mask, width);
}

static __device__ __forceinline__ ggml_cuda_thread_mask_t ggml_cuda_ballot(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __ballot_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_popc(ggml_cuda_thread_mask_t x) {
    static_assert(sizeof(ggml_cuda_thread_mask_t) == 4 || sizeof(ggml_cuda_thread_mask_t) == 8, "unsupported thread mask type");
    if constexpr (sizeof(ggml_cuda_thread_mask_t) == 4) {
        return __popc(x);
    } else {
        return __popcll(x);
    }
}
template<typename T> static __device__ __forceinline__ int ggml_cuda_popc(T x) = delete; // Makes implicit type casts result in an error.

static __device__ __forceinline__ int ggml_cuda_all(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __all_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_any(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __any_sync(mask, predicate);
}

// If only_lane0_is_used is set to true, then the performance can be better but only lane 0 is guaranteed to have the correct result.
template<typename T, int width, bool only_lane0_is_used = false>
static __device__ __forceinline__ T warp_reduce_sum_impl(T x) {
#if defined(GGML_USE_HIP)
    if constexpr (width <= 64 && width <= ggml_cuda_get_physical_warp_size()) {
        static_assert(width >= 2 && width <= 64 && (width & (width - 1)) == 0, "width must be a power of two between 2 and 64");
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
        if constexpr (width >= 4) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
        }
        if constexpr (width >= 8) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
        }
        if constexpr (width >= 16) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
        }
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x);
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x);
            if constexpr (only_lane0_is_used) {
                return ggml_hip_dpp_update<GGML_HIP_DPP_WAVE_ROR_1>(x);
            } else {
                return ggml_cuda_shfl(x, 63, 64);
            }
        }
        if constexpr (width == 32) {
            return x + ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x);
        }
        return x;
    } else
#endif // defined(GGML_USE_HIP)
    {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x += ggml_cuda_shfl_xor(x, offset, width);
        }
        return x;
    }
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    if (width == WARP_SIZE) {
        return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return warp_reduce_sum_impl<int, width, only_lane0_is_used>(x);
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
    return warp_reduce_sum_impl<float, width, only_lane0_is_used>(x);
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
    a.x = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.x);
    a.y = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.y);
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_sum(half2 a) {
#ifdef FP16_AVAILABLE
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a = __hadd2(a, ggml_cuda_shfl_xor(a, offset, width));
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_all(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_all(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) && x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_any(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_any(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) || x;
        }
        return x;
    }
}

#if defined(GGML_USE_HIP) && defined(GCN)
// DPP-based warp max on GCN: __shfl_xor lowers to ds_bpermute_b32 (LDS
// roundtrip + s_waitcnt per step), while DPP exchanges lanes in VALU with
// v_max_f32 fused into the op. s_nop prefixes are the VALU->DPP hazard waits.

#define GGML_GCN_DPP_F32(name, barrier, dpp_ctrl, vop_instr)                \
    static __device__ __forceinline__ float name(const float x) {           \
        float r;                                                            \
        asm volatile(                                                       \
            barrier                                                         \
            vop_instr " %0, %1, %1 " dpp_ctrl " row_mask:0xf bank_mask:0xf" \
            : "=v"(r) : "v"(x) : "memory");                                 \
        return r;                                                           \
    }

GGML_GCN_DPP_F32(ggml_gcn_max_xor1_f32, "s_nop 4\n", "quad_perm:[1,0,3,2]", "v_max_f32_dpp")
GGML_GCN_DPP_F32(ggml_gcn_max_xor2_f32, "s_nop 1\n", "quad_perm:[2,3,0,1]", "v_max_f32_dpp")
GGML_GCN_DPP_F32(ggml_gcn_max_xor8_f32, "s_nop 1\n", "row_ror:8",           "v_max_f32_dpp")

#undef GGML_GCN_DPP_F32

// Pure xor-lane transfer of a 32-bit payload. off in {1, 2, 4, 8, 16}.
template <int off>
static __device__ __forceinline__ int ggml_gcn_xfer_xor_i32(const int x) {
    int d;
    if constexpr (off == 1) {
        asm volatile("s_nop 4\n"
                     "v_mov_b32_dpp %0, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                     : "=v"(d) : "v"(x) : "memory");
    } else if constexpr (off == 2) {
        asm volatile("s_nop 4\n"
                     "v_mov_b32_dpp %0, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
                     : "=v"(d) : "v"(x) : "memory");
    } else if constexpr (off == 4) {
        // No single-op swap-of-4 on Vega: two masked row shifts.
        asm volatile("v_mov_b32 %0, %1\n"
                     "s_nop 1\n"
                     "v_mov_b32_dpp %0, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n"
                     "v_mov_b32_dpp %0, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n"
                     : "=v"(d) : "v"(x) : "memory");
    } else if constexpr (off == 8) {
        asm volatile("s_nop 4\n"
                     "v_mov_b32_dpp %0, %1 row_ror:8 row_mask:0xf bank_mask:0xf"
                     : "=v"(d) : "v"(x) : "memory");
    } else {
        static_assert(off == 16, "unsupported xor offset");
        // ds_swizzle is a single in-place permutation (no LDS storage),
        // cheaper than the bpermute lowering of __shfl_xor.
        asm volatile("ds_swizzle_b32 %0, %1 offset:swizzle(SWAP,16)\n"
                     "s_waitcnt lgkmcnt(0)\n"
                     : "=v"(d) : "v"(x) : "memory");
    }
    return d;
}

static __device__ __forceinline__ float ggml_gcn_xfer_xor4_f32(const float x) {
    return __int_as_float(ggml_gcn_xfer_xor_i32<4>(__float_as_int(x)));
}
static __device__ __forceinline__ float ggml_gcn_xfer_xor16_f32(const float x) {
    return __int_as_float(ggml_gcn_xfer_xor_i32<16>(__float_as_int(x)));
}

template <int width>
static __device__ __forceinline__ float ggml_gcn_warp_reduce_max_f32(float x) {
    static_assert(width >= 1 && (width & (width - 1)) == 0, "width must be a power of 2");
    if constexpr (width >=  2) { x = ggml_gcn_max_xor1_f32(x); }
    if constexpr (width >=  4) { x = ggml_gcn_max_xor2_f32(x); }
    if constexpr (width >=  8) { x = fmaxf(x, ggml_gcn_xfer_xor4_f32(x)); }
    if constexpr (width >= 16) { x = ggml_gcn_max_xor8_f32(x); }
    if constexpr (width >= 32) { x = fmaxf(x, ggml_gcn_xfer_xor16_f32(x)); }
    if constexpr (width >= 64) { x = fmaxf(x, ggml_cuda_shfl_xor(x, 32, 64)); }
    return x;
}
#endif // defined(GGML_USE_HIP) && defined(GCN)

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#if defined(GGML_USE_HIP) && defined(GCN)
    return ggml_gcn_warp_reduce_max_f32<width>(x);
#else
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    }
    return x;
#endif // defined(GGML_USE_HIP) && defined(GCN)
}

template<typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    static_assert(width <= ggml_cuda_get_physical_warp_size(), "width must not exceed the physical warp size");
#if defined(GGML_USE_HIP)
    if constexpr (std::is_same_v<T, float> && (width == 32 || width == 64)) {
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_1, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_2, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_4, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_8, 0xf, false>(x);

#if defined(GCN) || defined(CDNA)
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15, 0xa, false>(x);
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31, 0xc, false>(x);
        }
#else
        // Propagate the previous 16-lane row sum to rows 1 and 3.
        const float sum_16 = __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(x), 0xffffffffu, 0xffffffffu, false, false));
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xa, false>(sum_16);

        if constexpr (width == 64) {
            // Propagate the lower 32-lane sum to rows 2 and 3.
            const float sum_32 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 31));
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xc, false>(sum_32);
        }
#endif // defined(GCN) || defined(CDNA)
        return x;
    }
#endif // defined(GGML_USE_HIP)
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = ggml_cuda_shfl_up(x, offset, width);
        if (lane_id >= offset) {
            x += t;
        }
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_prefix_inclusive_sum(float2 a) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const float t_x = ggml_cuda_shfl_up(a.x, offset, width);
        const float t_y = ggml_cuda_shfl_up(a.y, offset, width);
        if (lane_id >= offset) {
            a.x += t_x;
            a.y += t_y;
        }
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_prefix_inclusive_sum(half2 a) {
#ifdef FP16_AVAILABLE
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const half2 t = ggml_cuda_shfl_up(a, offset, width);
        if (lane_id >= offset) {
            a = __hadd2(a, t);
        }
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

enum class block_reduce_method {
    MAX,
    SUM,
};

template<block_reduce_method method_t, typename T>
struct block_reduce_policy;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);

template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

template <typename T> struct block_reduce_policy<block_reduce_method::SUM, T> {
    static __device__ T reduce(T val) {
        if constexpr(is_any<T, float, float2, half2, int>) {
            return warp_reduce_sum(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return 0.0f;
        } else if constexpr (std::is_same_v<T, float2>) {
            return make_float2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, int>) {
            return 0;
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }
};

template <typename T> struct block_reduce_policy<block_reduce_method::MAX, T> {
    static __device__ T reduce(T val) {
        if constexpr (is_any<T, float, half2>) {
            return warp_reduce_max(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return -INFINITY;
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(-INFINITY, -INFINITY);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }
};

template <block_reduce_method reduce_method_t, const unsigned int block_size_template = 0, typename T>
static __device__ T block_reduce(T val, [[maybe_unused]] T * shared_vals) {
    // for multi-warp reductions, callers must not reuse shared_vals until all reads from this invocation have completed
    val                           = block_reduce_policy<reduce_method_t, T>::reduce(val);
    const unsigned int block_size = block_size_template == 0 ? blockDim.x : block_size_template;
    if (block_size > WARP_SIZE) {
        assert((block_size <= 1024) && (block_size % WARP_SIZE) == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            shared_vals[warp_id] = val;
        }
        __syncthreads();
        val = block_reduce_policy<reduce_method_t, T>::sentinel();
        if (lane_id < (static_cast<int>(block_size) / WARP_SIZE)) {
            val = shared_vals[lane_id];
        }
        return block_reduce_policy<reduce_method_t, T>::reduce(val);
    }

    return val;
}

static __device__ __forceinline__ half ggml_cuda_hmax(const half a, const half b) {
#ifdef FP16_AVAILABLE

#if !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX
    return __float2half(fmaxf(__half2float(a), __half2float(b)));
#else
    return __hmax(a, b);
#endif // !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX

#else
   NO_DEVICE_CODE;
   GGML_UNUSED(b);
   return a;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ half2 ggml_cuda_hmax2(const half2 a, const half2 b) {
#if defined(GGML_USE_HIP)
    return half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
#elif CUDART_VERSION >= CUDART_HMAX
    return __hmax2(a, b);
#else
    half2 ret;
    reinterpret_cast<half&>(ret.x) = __float2half(fmaxf( __low2float(a),  __low2float(b)));
    reinterpret_cast<half&>(ret.y) = __float2half(fmaxf(__high2float(a), __high2float(b)));
    return ret;
#endif
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_max(half2 x) {
#pragma unroll
   for (int offset = width/2; offset > 0; offset >>= 1) {
       x = ggml_cuda_hmax2(x, ggml_cuda_shfl_xor(x, offset, width));
   }
   return x;
}

#if (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || \
    (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
static __device__ __forceinline__ uint32_t __hgt2_mask(const half2 a, const half2 b) {
    const uint32_t mask_low  = 0x0000FFFF * (float( __low2half(a)) > float( __low2half(b)));
    const uint32_t mask_high = 0xFFFF0000 * (float(__high2half(a)) > float(__high2half(b)));
    return mask_low | mask_high;
}
#endif // (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
