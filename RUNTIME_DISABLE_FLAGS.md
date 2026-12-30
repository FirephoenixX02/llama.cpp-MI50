# Runtime Opt-Out Flags

Fork-specific runtime environment variables that disable GCN/gfx906 optimizations. Set them
before the process starts: most are cached in function-local statics on first use.

Value conventions:

- `any` means any set value, including `=0`, unless noted otherwise.
- The repack switches use `repack_env_enabled()`: unset means default on; any other value is on;
  `0...`, `off`, `false`, `no` (case-insensitive) turn it off.
- `GGML_CUDA_NO_MMQ_MOE_WIDE` applies to the canonical MMQ path (`mmq.cu`), not the repacked one.

| Area | Env var | Value to disable | Default | Optimization disabled | Source |
|------|---------|------------------|---------|-----------------------|--------|
| Repack | `GGML_CUDA_REPACK` | `off` / `false` / `no` / `0...` | on | Master switch: all GCN repacked weight layouts and kernels | `ggml/src/ggml-cuda/repack-gcn.cu:1453` |
| Repack | `GGML_CUDA_REPACK_Q3_K` | `off` / `false` / `no` / `0...` | on | Q3_K repack (stored as Q6_K planes) | `ggml/src/ggml-cuda/repack-gcn.cu:18` |
| Repack | `GGML_CUDA_REPACK_Q4_K` | `off` / `false` / `no` / `0...` | on | Q4_K repack and the fused gate/up GLU decode | `ggml/src/ggml-cuda/repack-gcn.cu:19` |
| Repack | `GGML_CUDA_REPACK_Q5_K` | `off` / `false` / `no` / `0...` | on | Q5_K repack | `ggml/src/ggml-cuda/repack-gcn.cu:20` |
| Repack | `GGML_CUDA_REPACK_Q6_K` | `off` / `false` / `no` / `0...` | on | Q6_K repack | `ggml/src/ggml-cuda/repack-gcn.cu:21` |
| Repack | `GGML_CUDA_REPACK_Q8_0` | `off` / `false` / `no` / `0...` | on | Q8_0 repack matvec, MMQ and GLU kernels | `ggml/src/ggml-cuda/repack-gcn.cu:31` |
| Repack | `GGML_CUDA_REPACK_Q5_1` | `off` / `false` / `no` / `0...` | on | Q5_1 repack | `ggml/src/ggml-cuda/repack-gcn.cu:39` |
| Repack | `GGML_CUDA_REPACK_Q5_0` | `off` / `false` / `no` / `0...` | on | Q5_0 repack (stored in the Q5_1 layout) | `ggml/src/ggml-cuda/repack-gcn.cu:40` |
| Repack | `GGML_CUDA_REPACK_Q2_K` | `off` / `false` / `no` / `0...` | on | Q2_K 2-bit repack | `ggml/src/ggml-cuda/repack-gcn.cu:48` |
| Repack | `GGML_CUDA_REPACK_Q2_0` | `off` / `false` / `no` / `0...` | on | Q2_0 2-bit repack | `ggml/src/ggml-cuda/repack-gcn.cu:49` |
| Repack | `GGML_CUDA_REPACK_MXFP4` | `off` / `false` / `no` / `0...` | on | MXFP4 repack (dense and MoE) | `ggml/src/ggml-cuda/repack-gcn.cu:69` |
| Repack | `GGML_CUDA_REPACK_BF16` | `off` / `false` / `no` / `0...` | on | BF16 -> F16 upload conversion repack | `ggml/src/ggml-cuda/repack-gcn.cu:59` |
| Repack | `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` | value starting with `bf` | unset | BF16 -> F16 repack (f16 bits would be read as bf16) | `ggml/src/ggml-cuda/repack-gcn.cu:61` |
| Repack | `GGML_CUDA_Q3K_RELABEL=0` | `0...` | on | Q3_K stored/computed as Q6_K planes | `ggml/src/ggml-cuda/repack-gcn-common.cuh:82` |
| Repack | `GGML_CUDA_REPACK_Q4_0` | `off` / `false` / `no` / `0...` | on | Q4_0 2D weight repack | `ggml/src/ggml-cuda/repack-gcn.cu:75` |
| Repack | `GGML_CUDA_REPACK_IQ` | `off` / `false` / `no` / `0...` | on | IQ4_NL / IQ4_XS / IQ3_S 2D weight repack on Q4_0 planes | `ggml/src/ggml-cuda/repack-gcn.cu:84` |
| Repack dispatch | `GGML_CUDA_NO_REPACK_FLATTEN` | any | unset | Flattening contiguous multi-slice repacked matmuls into one launch | `ggml/src/ggml-cuda/repack-gcn.cu:805` |
| Repack dispatch | `GGML_CUDA_NO_Q2_NC` | any | unset | Q2_0/Q2_K batched 2..8-column decode kernel | `ggml/src/ggml-cuda/repack-gcn.cu:854` |
| Repack dispatch | `GGML_CUDA_NO_MMQ_NARROW` | any | unset | Narrow repacked MMQ token tiles (ne11 <= 48), restores 64-wide tiles | `ggml/src/ggml-cuda/repack-gcn.cu:864` |
| Repack dispatch | `GGML_CUDA_NO_MMQ_MOE_WIDE` | any | unset | GCN wide MoE tile and padding-column skip (canonical MMQ) | `ggml/src/ggml-cuda/mmq.cu:278` |
| Repack dispatch | `GGML_CUDA_NO_KQ_NC` | any | unset | K-quant/nibble 2..16-column matvec, falls back to MMQ loop | `ggml/src/ggml-cuda/repack-gcn.cu:834` |
| Repack dispatch | `GGML_CUDA_NO_KQ_HOIST` | any | unset | Hoisted K-quant loads in dense Q4_K/Q5_K/Q6_K matvec and Q4_K GLU | `ggml/src/ggml-cuda/repack-gcn-common.cuh:159` |
| Repack dispatch | `GGML_CUDA_NO_Q4K_FENCE` | any | unset | Q4_K schedule fence around hoisted loads | `ggml/src/ggml-cuda/repack-gcn-common.cuh:141` |
| Repack dispatch | `GGML_CUDA_NO_MOE_DEDUP` | any | unset | Few-token MoE expert dedup GLU (read each expert once) | `ggml/src/ggml-cuda/repack-gcn-common.cuh:283` |
| Repack dispatch | `GGML_CUDA_NO_MOE_SMALL` | any | unset | Small MoE path | `ggml/src/ggml-cuda/repack-gcn.cu:1142`, `:1312` |
| Repack dispatch | `GGML_CUDA_REPACK_NO_ROUTE_CACHE` | any | route cache on | MoE routing cache | `ggml/src/ggml-cuda/repack-gcn.cu:877` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_LDS_NC` | any | unset | Activation-in-LDS staged 4..8-column Q8_0 kernel | `ggml/src/ggml-cuda/repack-gcn-q8.cu:868` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_NC_CHUNK` | any | unset | Wide 5..16-column chunked kernel and >8..32-column nc path | `ggml/src/ggml-cuda/repack-gcn-q8.cu:844`, `:1139` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_LDS_ROWS` | any | unset | Activation-in-LDS Q8_0 rows kernel for 2..4 columns | `ggml/src/ggml-cuda/repack-gcn-q8.cu:1023` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_NC` | any | unset | Q8_0 multi-column nc kernels | `ggml/src/ggml-cuda/repack-gcn-q8.cu:1138` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_NCU` | any | unset | Iteration unrolling in the Q8_0 nc kernel, uses `<NC, 0>` | `ggml/src/ggml-cuda/repack-gcn-q8.cu:1191` |
| Q8_0 kernels | `GGML_CUDA_Q8_ROWU=old` | value starting with another letter (`old`) | `d` (r2 at 4096, rowu at 6144) | Row-unrolled Q8_0 decode dispatch; falls back to the generic kernel | `ggml/src/ggml-cuda/repack-gcn-q8.cu:1078` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_MULTI` | any | unset | Grouping sibling Q8_0 matvecs into one launch | `ggml/src/ggml-cuda/repack-gcn.cu:1481` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_MULTI_UNROLL` | any | unset | Loads-first unrolled Q8_0 multi matvec | `ggml/src/ggml-cuda/repack-gcn-q8.cu:1251` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_EMIT` | any | unset | Emitting q8_1 blocks from a producer directly into a consumer matmul | `ggml/src/ggml-cuda/repack-gcn.cu:960` |
| Q8_0 kernels | `GGML_CUDA_NO_Q8_GLU_UNROLL` | any | unset | Loads-first unrolled Q8_0 GLU matvec | `ggml/src/ggml-cuda/repack-gcn-glu.cu:660` |
| Q4_K GLU | `GGML_CUDA_NO_Q4K_GLU16` | any | unset (on) | Q4_K MoE 16-lane GLU decode | `ggml/src/ggml-cuda/repack-gcn-glu.cu:741` |
| Q4_K GLU | `GGML_CUDA_NO_GLU16_Q8` | any | unset | q8_1 emission by GLU16 for the following down projection | `ggml/src/ggml-cuda/repack-gcn-glu.cu:745` |
| MoE reduce | `GGML_CUDA_DOWN_REDUCE_R=0` | `0` or negative | `4` | Fused Q5_1 down+reduce MoE kernel | `ggml/src/ggml-cuda/repack-gcn-matvec.cu:1339` |
| MoE reduce | `GGML_CUDA_Q5_1_DOWN_R=0` | `0` or negative | `4` | Thread-packed Q5_1 MoE matvec, falls back to the SEG kernel | `ggml/src/ggml-cuda/repack-gcn-matvec.cu:887` |
| MoE reduce | `GGML_CUDA_KQ_DOWN_R=0` | `0` or negative | `4` | Thread-packed K-quant MoE matvec, falls back to per-slot 2-row kernels | `ggml/src/ggml-cuda/repack-gcn-matvec.cu:858` |
| F32 | `GGML_CUDA_NO_F32_SPLITK` | any | unset | Split-K on the custom GCN F32 GEMM | `ggml/src/ggml-cuda/mm.cu:858` |
| F32 | `GGML_CUDA_NO_F32_ROWS` | any | unset | Wave-per-row F32 matvec | `ggml/src/ggml-cuda/mm.cu:1310` |
| F32 | `GGML_CUDA_NO_F32_NC` | any | unset | 2..128-column F32 wave-per-row kernels | `ggml/src/ggml-cuda/mm.cu:1228` |
| F32 | `GGML_CUDA_NO_F32_MULTI` | any | unset | Merging F32 single-column matvecs that share their input | `ggml/src/ggml-cuda/mm.cu:374` |
| F32 | `GGML_CUDA_NO_F32_ROWS_CHUNK` | any | unset | Chunked float4 loads in the F32 row matvecs | `ggml/src/ggml-cuda/mm.cu:1251`, `:1266`, `:1316` |
| F32 | `GGML_CUDA_GCN_F32_GEMM` | any set value | unset (hipblas) | Opts out of the hipblas default and runs the slower custom GCN F32 GEMM | `ggml/src/ggml-cuda/mm.cu:841` |
| Fusion | `GGML_CUDA_DISABLE_FUSION` | nonzero (`=1`) | unset | All CUDA graph fusion, generic and fork | `ggml/src/ggml-cuda/ggml-cuda.cu:200` |
| Fusion | `GGML_CUDA_NO_ADD_UNARY_FUSION` | any | unset | GDN gate ADD -> softplus -> MUL (plus beta sigmoid) fusion | `ggml/src/ggml-cuda/fusion.cu:2914` |
| Fusion | `GGML_CUDA_NO_NORM_PAIR_FUSION` | any | unset | GDN q/k l2-norm pair fusion (`rms_norm_scale2`) | `ggml/src/ggml-cuda/fusion.cu:2876` |
| Fusion | `GGML_CUDA_NO_ADD_NORM_FUSION` | any | unset | Residual ADD -> RMS_NORM -> MUL fusion | `ggml/src/ggml-cuda/fusion.cu:2826` |
| Fusion | `GGML_CUDA_NO_CONV_STEP_FUSION` | any | unset | Fused recurrent conv step and GET_ROWS state-gather elision | `ggml/src/ggml-cuda/ssm-conv.cu:614`, `:630`, `:655` |
| Fusion | `GGML_CUDA_NO_CONV_STEP_CONV` | any | unset | SSM_CONV -> SILU absorption into the fused conv step | `ggml/src/ggml-cuda/ssm-conv.cu:570`, `:655` |
| FATTN | `GGML_CUDA_FATTN_PATH=force_convert` | `force_convert` | `auto` | Native q8_0/q4_0 FATTN tile, forces the f16 shadow convert path | `ggml/src/ggml-cuda/fattn-common.cuh:32` |
| FATTN | `GGML_CUDA_FATTN_TILE_GQA` | any set value | unset (always grouped) | GCN always-grouped tile GQA, restores upstream `gqa_limit = 16` | `ggml/src/ggml-cuda/fattn-tile.cuh:1723` |
| GDN | `GGML_CUDA_GDN_PROLOGUE=1` | `1` | auto (gate on GCN for `n_tokens > 1`) | GCN prologue gate, runs upstream fused GDN prologue on multi-token (2.2x plain on gfx906); `=0` forces the fused prologue off | `ggml/src/ggml-cuda/gated_delta_net.cu:442` |
| MoE top-k | `GGML_CUDA_NO_TOPK_RANK` | any | unset | Parallel rank-selection kernel for 256/512-expert routers on GCN | `ggml/src/ggml-cuda/topk-moe.cu:524` |

Notes:

- `FORK_TRACKING.md` lists the route-cache opt-out as `REPACK_NO_ROUTE_CACHE`; the actual env var is
  `GGML_CUDA_REPACK_NO_ROUTE_CACHE`.
- Debug and trace variables (`GFXPROF`, `GFXPROF_NAMES`, `GGML_CUDA_REPACK_TRACE`, `REPACK_TRACE`,
  `GGML_CUDA_FUSE_DEBUG`, `REPACK_BF16_DEBUG`) and tuning selectors (`GGML_CUDA_Q2_LPR`,
  `GGML_CUDA_Q2_ROWS`, `GGML_CUDA_Q8_HOIST`, `GGML_CUDA_Q8_LDS_ROWS_ROUNDS`, `GGML_CUDA_DOWN_REDUCE_R`,
  `GGML_CUDA_Q5_1_DOWN_R`, `GGML_CUDA_KQ_DOWN_R`) are not listed as disable switches unless a value
  turns an optimization off.
