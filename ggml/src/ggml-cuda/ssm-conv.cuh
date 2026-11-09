#include "common-context.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
// T: the type of x and the result, the window is read rounded to T
template <typename T>
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const T *       x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);

// Recurrent conv step (decode / verify): GET_ROWS(conv cache) -> CONCAT(state, x^T) -> tail CPYs (+ SSM_CONV ->
// SILU), one launch. Returns the number of nodes after i that the launch covered, or -1 when the CONCAT at i
// does not qualify. (ported from furnace gfx906-perf 3a30ac2c2 + 075dbfe61)
int  ggml_cuda_try_conv_step_fusion(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// true: this conv-state gather is read in place by its fused conv step and must not be computed
bool ggml_cuda_conv_state_gather_elidable(const ggml_cgraph * cgraph, const ggml_tensor * gr);
// ggml_cuda_is_view_or_noop, exported for the fusion matchers
bool ggml_cuda_is_view_or_noop_public(const ggml_tensor * t);
// graph_optimize: move the conv step's SSM_CONV -> SILU behind its CONCAT so the step fusion covers them
void ggml_cuda_conv_step_graph_optimize(ggml_cgraph * cgraph);
