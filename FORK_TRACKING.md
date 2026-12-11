# Fork Tracking - llama.cpp-MI50 (gfx906) vs Mainline

> Tracks divergence of this fork (`FirephoenixX02/llama.cpp-MI50`) from upstream `ggml-org/llama.cpp`.
> Branch: `gfx906/mi50-optimization` - ROCm/HIP optimizations for **MI50 / Vega20 (gfx906)**.

## Snapshot

| Field | Value |
|-------|-------|
| **Fork repo** | `https://github.com/FirephoenixX02/llama.cpp-MI50` |
| **Upstream** | `https://github.com/ggml-org/llama.cpp` |
| **Fork branch (published)** | `origin/gfx906/mi50-optimization` at `d637b199c` (2026-12-02) - the pre-rebase published tip; needs a force-push after the 2026-12-10 rebase |
| **Local branch** | `gfx906/mi50-optimization` rebased onto `master` = `9aeaa889c` (2026-12-10), 139 commits ahead, clean |
| **Base / merge-base** | `9aeaa889c` - `vulkan : fix scalar flash attention for narrow KV tiles (#33779)` |
| **Base date** | 2026-12-10 |
| **Commits ahead of base** | 137 on `HEAD` (`git rev-list --count 9aeaa889c..HEAD`) |
| **Last doc update** | 2026-12-10, see [Update Log](#update-log) |
| **Upstream `origin/master`** | `9aeaa889c` (2026-12-10) - rebase done, see "Rebase 2026-12-10" below |
| **Backup** | `backup/mi50-pre-rebase-20261210` at `4a0fa3f06` (pre-rebase HEAD), plus `backup/mi50-pre-rebase-20261130` at `b47b1cb38`, `backup/mi50-pre-rebase-20261108` at `270fc1275` and `backup/mi50-pre-rebase-20261018` at `87f850290` |
| **Donor** | `furnace/gfx906-perf` at `fc353a5ac` (2026-10-04, sixvolts) - 11 single-GPU generic opts ported, GDN/qwen4exp/server/tests-only excluded; round 2 at `4f30c1bda` (2026-11-01) - LDS rows, deterministic top-k, per-type switches, M-RoPE fusion (see below) |

### Update Log

Newest first. Detail for each entry is in the section named after it.

- **2026-12-11** - batched Q2 matvec (`a0b37e5d6`): 2..8 columns read the weight planes once
  instead of once per column, +32% on Qwen3.5-9B Q2_K batched decode at B=8, which closes the one
  batched-decode loss the Q2_K row exposed. Same day: the GDN prologue gate (`a7d49079d`).
- **2026-12-11** - GDN prologue gate (`a7d49079d`): upstream now fuses the q/k RMS-norm, the beta
  sigmoid and the gate softplus into `gated_delta_net_cuda`, and on gfx906 that instance is 2.2x the
  plain kernel (60 vs 44 VGPR), which cost 15% of the 0.8B and 7% of the 9B prefill after the
  rebase. Refused for multi-token batches on GCN; decode keeps it.
- **2026-12-10** - rebase onto `9aeaa889c` (299 upstream commits): 10 conflict sites resolved and two
  API adaptations (the MMID helper's new dedup/dst arguments, the vec `kv_rows` variant upstream
  restricted to one query per sequence). The FILL/TRI/DIAG half of `348182b7d` is upstream's now,
  only the GCN `SOLVE_TRI` cap is left. `test-backend-ops` 7118/7118 on the op groups plus
  `FLASH_ATTN_EXT` 4674/4674 and `GATED_DELTA_NET,SSM_CONV` inside the 4843 rerun. Baseline
  re-measured against the new base: 9B +30.3% pp512 / +27.4% tg128, 0.8B BF16 +68.1% / +2.5%, Spark
  4B Q8_0 +33.1% / +7.8% and 9B UD-Q2_K_XL +43.6% / +19.6% (best of two rounds, as in the README),
  and batched 1..12 requests +45-62% / +13-35% prefill and +2-5% / +2-25% decode up to B=8 (the 9B
  Q2_K is the exception, its batched decode loses from B=4). See "Benchmark vs upstream master
  (2026-12-10)" and "Rebase 2026-12-10".
- **2026-12-06** - q8_0 KV decode on the native FATTN tile instead of VEC, keyed on `gqa_ratio % 4`,
  plus `GGML_CUDA_FA_QUANTS` dropping the dead bf16/fp8 instances. See "q8_0 KV Decode Attention".
- **2026-12-02** - three Q2_0 prefill GEMM commits (`4e9557ba5`, `187fbdbc7` plus the doc rewrite
  `b4f369797`): row grouping, the factored epilogue and the transposed LDS tiles, together
  13.03 -> 16.0 TFLOPS and pp512 253.4 -> 305 t/s. See "Where the prefill GEMM's time goes (PMC,
  2026-12-02)", which also records the four ways of taking the remaining 18% that lost.
- **2026-12-02** - Q2_0/Q2_K repack on GCN, its two matvec follow-ups and the repack graph-capture
  fix (`411832eda`..`d637b199c`): inventory rows 123-127 and "Q2_0 / Q2_K Repack on GCN". The int4
  dot product (`v_dot8_i32_i4`) is 2.05x `dp4a` in registers but only +23% on the Q2 GEMM, +25% on
  pp512, and needs 4-bit activations: measured and not taken, see "int4 Dot Product for the Q2 GEMM".
  Ten decode/prefill attempts measured zero or negative, listed in "Decode and Prefill: measured and
  rejected" together with the two bench-harness traps that made earlier numbers wrong.
- **2026-11-30** - rebase onto `616c931e4`, baseline re-measured against it (9B +27.2% pp512 /
  +28.7% tg128, 0.8B BF16 +50.2% / +4.9%, Spark 4B Q8_0 +34.9% / +9.3%), batched decode 1..12
  requests on the 0.8B and the 4B, README rewritten as a fork-first page. See "Benchmark vs upstream
  master (2026-11-30)" and "Rebase 2026-11-30".
- **2026-11-23** - FATTN `kv_rows` on the GCN tile and vector kernels: SWA layers walk only the
  window list, multi-sequence ubatches get per-slice lists. See "FATTN kv_rows on the GCN kernels".
- **2026-11-21** - memory rollback snapshot fixes ported from furnace `f654124d8` + `9bdf9fb00`.
  See "Memory rollback snapshot fixes". No new generic perf in furnace since 2026-11-01: its tail is
  QSA sparse decode, server and memory-rollback correctness.
- **2026-11-09** - HIP fast-math flags (compile/IR/ISA + op-tests 288/288, neutral on the bench
  models), GCN F32 GEMM chunk-`ldc` fix, GDN gate fusion, fused conv step, GDN q/k norm-pair fusion,
  fattn-tile GQA-limit experiment (default stays grouped) and chunked GDN prefill (measured +67% at
  the op level, rejected).
- **2026-11-08** - rebase onto `a691b2345`, MMID tile-spec adaptation, per-chunk HIP graph guard,
  FATTN quantized-KV decode GQA gap measured. See "Rebase 2026-11-08" and "FATTN Decode Attention".
- **2026-10-19** - rebase onto `7951f601e`, F32 GEMM default flipped to hipblas on ROCm 7.2.4. See
  "Baselines before 2026-12-10".
- **2026-10-05** - furnace round-1 ports (11 single-GPU generic opts).
- **2026-09-13** - milpster port batch: native `q8_0` FATTN tile, FATTN mask fix, HIP graph kernel
  guard, Vega20 MMQ rows.
- **2026-09-10** - turbo ports: `add-id` vec4, `rope_yarn` fast transcendentals, `vecdotq` fast
  `b1/b2` memcpy + MXFP4 `v_perm`; MMQ config work for the 64 KiB LDS budget.

### How to refresh this snapshot

```bash
# fetch upstream if you add it as a remote (recommended)
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream master
git fetch origin

# base and drift
git merge-base --fork-point origin/master HEAD || git merge-base origin/master HEAD
git log --oneline origin/master..origin/gfx906/mi50-optimization --reverse
git diff --stat origin/master..origin/gfx906/mi50-optimization
git diff --shortstat origin/master..origin/gfx906/mi50-optimization

# what upstream did since fork point
git log --oneline 9aeaa889c..upstream/master | head -n 50
git rev-list --count 9aeaa889c..upstream/master   # upstream commits since the base

# if local is behind published
git log --oneline HEAD..origin/gfx906/mi50-optimization
```

---

## TL;DR - What this fork does

All changes target **gfx906 (MI50/Radeon VII) on ROCm/HIP**. Goal: make this GCN card performant for modern quantized models (Q4_K, Q5_K, Q6_K, Q8_0, Q3_K) and MoE/hybrid models (Qwen 3.x, Gemma 4, GDN) in both single-stream and concurrent decode.

Key pillars:

1. **GCN weight-repack buffer type** (`GGML_CUDA_REPACK=1`) - transforms weights at upload into a plane layout (nibbles/scales/superblock, a 2-bit payload plus its scales and `d` planes for Q2_0/Q2_K) the decode matvec streams fully coalesced (~58% -> ~89% HBM bandwidth on matvec).
2. **Repacked MMQ GEMM for prefill** - 2D-tiled dp4a GEMM consuming repacked planes directly.
3. **Multi-quant + broadcast + MoE extensions** - Q5_K/Q6_K/Q8_0/Q3_K/Q2_0/Q2_K in the repacked path, 2D weight x 3D activation broadcast (GDN hybrid), 3D MUL_MAT_ID / expert-stack.
4. **Concurrent-decode batching** - batched `ncols` matvecs and MoE per-token loops so 2-8 slots scale.
5. **GCN-specific correctness + micro-opts** - DPP warp reductions, `solve_tri` fix, GCN `supports_op` gate fix (FILL/TRI/DIAG), per-op profiler, ssm-conv / async memcpy / FATTN mask / HIP graph kernel guard / `J_max` padding fixes, Vega20 MMQ tuning (`Q6_K` `I=64 occ2`), native `q8_0` FATTN tile (shadow skip, `GGML_CUDA_FATTN_PATH`), FATTN `kv_rows` on the tile and vector kernels (SWA window lists, per-slice lists).

Known limits, measured (2026-12-02, Ternary-Bonsai-2.5-27B Q2_0, Pro VII, `-ctk q8_0 -ctv q8_0`):

- **Decode** is HBM2-bound: 7.36 GiB of weights per token at 51.9 t/s is ~408 GB/s average, and the
  Q2_0 matvec that streams them runs at ~534 GB/s in situ (~64% of the ~830 GB/s practical rate).
  It is not instruction-, issue- or occupancy-bound (10 waves/SIMD, 46 VGPR, no spills, dp4a pipe at
  ~14%), and five structural attempts to move it measured 0 or negative.
- **Prefill** is at 13.3 TFLOPS = 25% of the `dp4a` pipe, but also only 31% of the 21.75 T-MAC/s that
  a register-only `sdot4` loop reaches, so most of the time is feeding and stalls rather than dots.
  Tile shape, occupancy, LDS bytes and pipelining were each swept or attempted and none moved it.
- **int4 (`v_dot8_i32_i4`)** is the only 2x the hardware offers (44.6 vs 21.8 T-MAC/s in registers);
  it converts to +25% on the GEMM because of the point above, and needs 4-bit activations. See
  "int4 Dot Product for the Q2 GEMM".

---

## Commit Inventory (oldest -> newest)

| # | SHA (short) | Date | Title | Category | Upstream? |
|---|-------------|------|-------|----------|-----------|
| 1 | `eaf93efda` | 2026-06-09 | `ggml-hip: support k up to 64 in solve_tri, cap GCN at 64x64` | Fix / GCN cap | fork-original |
| 2 | `10fa3e74f` | 2026-06-09 | `ggml-hip: DPP-based warp reductions on GCN` | Perf / ISA | fork-original |
| 3 | `e4e59766d` | 2026-06-10 | `ggml-hip: GCN Q4_K weight-repacking buffer type (GGML_CUDA_REPACK=1)` | Core infra | fork-original |
| 4 | `478d68a07` | 2026-06-10 | `ggml-hip: repacked int8 MMQ tile GEMM for GCN prefill` | Perf / Prefill | fork-original |
| 5 | `b0bfca2c8` | 2026-06-10 | `ggml-hip: Q5_K/Q6_K/Q8_0 repack + 2D-x-3D broadcast for repacked weights` | Feature | fork-original |
| 6 | `1e7e7b8b6` | 2026-06-10 | `ggml-hip: retune the repacked Q8_0 matvec for small dense shapes` | Tuning | fork-original |
| 7 | `052e2c139` | 2026-06-10 | `ggml-hip: MUL_MAT_ID / 3D expert-stack support for repacked weights` | Feature / MoE | fork-original |
| 8 | `592a7ccfb` | 2026-06-10 | `ggml-hip: half-sub-block work units for the ID-matvec path` | Tuning | fork-original |
| 9 | `40c80a0c4` | 2026-06-10 | `ggml-hip: direct in-kernel expert routing -> MoE decode parity; repack default-on for GCN` | Perf / MoE | fork-original |
| 10 | `97640c395` | 2026-06-16 | `cuda: add Q3_K to the GCN weight-repack kernels` | Feature | fork-original |
| 11 | `1df36ed30` | 2026-06-17 | `cuda: env-gated per-op GFXPROF profiler` | Debug / Tooling | fork-original |
| 12 | `189ca8109` | 2026-07-11 | `cuda(gfx906): batched repacked matvec for concurrent decode` | Perf / Concurrency | cherry-pick |
| 13 | `7b5477e4d` | 2026-07-11 | `cuda(gfx906): batched repacked matvec for dense Q5_K` | Perf / Concurrency | cherry-pick |
| 14 | `7f515c0e5` | 2026-07-11 | `cuda(gfx906): fold per-sequence ssm_out into the batched matvec` | Perf / GDN | cherry-pick |
| 15 | `7007e6d90` | 2026-07-11 | `cuda(gfx906): always set device before async memcpy (#21140/#18313)` | Fix | cherry-pick (upstream #21140) |
| 16 | `12c6d2884` | 2026-07-11 | `cuda: bound ssm_conv_long_token_f32 staging read to valid columns` | Fix | cherry-pick (upstream bug from #20128) |
| 17 | `84851ada7` | 2026-09-10 | `build: enable GCN repack for MI50 (gfx906) in ROCm build script` | Build | fork-original |
| 18 | `476e1f96d` | 2026-09-10 | `ggml/cuda: add Vega20 (gfx906) MMQ tuning for MI50` | Tuning / MMQ | fork-original |
| 19 | `c684f2985` | 2026-09-10 | `ggml/cuda: port turbo GCN opts - add-id vec4, rope __sincosf, vecdotq fast` | Perf | fork-original turbo port |
| 20 | `257a4eb74` | 2026-09-10 | `ggml/cuda: add mi50grad single-GPU GCN opts - RMSNorm vec4, dual 4x, GEMV v8, FA v3` | Perf | fork-original mi50 port |
| 21 | `80c2c188d` | 2026-09-10 | `ggml/cuda: fix mi50 ops DCE and update fork tracking with MoE bench` | Fix / Docs | fork-original |
| 22 | `ec929cfa6` | 2026-09-10 | `fattn: clamp Vega20 (gfx906) to nstages=1, occupancy=1 for 64KB LDS` | Fix / FATTN | fork-original |
| 23 | `2e744389a` | 2026-09-10 | `docs: update FORK_TRACKING snapshot and file impact for 671a00b66` | Docs | fork-original |
| 24 | `e65c33084` | 2026-09-11 | `ggml/cuda: add GCN vectorized fused RMSNorm+MUL for gfx906` | Perf / Fusion | fork-original |
| 25 | `36a923808` | 2026-09-11 | `docs: update FORK_TRACKING for fused RMSNorm+MUL ca6deda1a` | Docs | fork-original |
| 26 | `cbf4da8a7` | 2026-09-11 | `ggml/cuda: fix Vega Q2_0 MMQ gap, graph global capture, test filter` | Fix / Testing | fork-original |
| 27 | `7434e6c40` | 2026-09-11 | `docs: sync FORK_TRACKING SHA for Vega fix` | Docs | fork-original |
| 28 | `b5c3a4a4f` | 2026-09-11 | `docs: finalize FORK_TRACKING for Vega fix` | Docs | fork-original |
| 29 | `38eabe071` | 2026-09-13 | `ggml/cuda: GCN native q8_0 FATTN tile, FATTN mask fix, HIP graph kernel guard, MMQ padding` | Perf / Fix / FATTN+MMQ+Graph | port from `milpster/gfx906-llama-cpp` |
| 30 | `48fa1ee0d` | 2026-09-13 | `docs: update FORK_TRACKING for GCN native FATTN 9b984f6f8` | Docs | fork-original |
| 31 | `65179a48a` | 2026-09-21 | `ggml/cuda: fix preprocessor typo in rebased GCN MMQ dispatch` | Fix / Rebase | fork-original (rebase adaptation) |
| 32 | `9d7aca12c` | 2026-09-21 | `ggml/cuda: fall back to upstream GCN MMQ config for untuned J` | Fix / Rebase | fork-original |
| 33 | `a0ce9cf3e` | 2026-06-16 | `cuda: plain-FMA F32 GEMM for GCN without rocBLAS` | Perf / F32 | port from furnace `d1adf86fb`, sixvolts + Claude Opus 4.8 |
| 34 | `98013f751` | 2026-09-14 | `cuda: skinny-M F32 GEMM for GCN (M <= 16)` | Perf / F32 | port from furnace `8c8ac0ee6`, sixvolts + Claude Fable 5.1 |
| 35 | `2595f8731` | 2026-09-23 | `cuda: register-blocked F32 GEMM for GCN, replacing the 16x16 tile` | Perf / F32 | port from furnace `674d0d666`, sixvolts + Claude Opus 5.5 |
| 36 | `d838f70a6` | 2026-09-23 | `cuda: tiled transpose path for dim-0 concat with a transposed src1` | Perf / Concat | port from furnace `19822e03a`, sixvolts + Claude Opus 5.5 |
| 37 | `01f0e8c56` | 2026-09-24 | `cuda: F32 matvec for few long rows on GCN (one workgroup per row)` | Perf / F32 | port from furnace `8d74e9e3c`, sixvolts + Claude Opus 5.5, tests dropped |
| 38 | `9eaa0ab8f` | 2026-09-24 | `cuda: re-enable the repacked gate/up/GLU fusion` | Perf / Fusion | port from furnace `bd43d856a`, sixvolts + Claude Opus 5.5 |
| 39 | `0a03edf27` | 2026-09-24 | `cuda: fuse the shared-expert gate tail (SIGMOID -> MUL -> ADD)` | Perf / Fusion | port from furnace `efdceeee4`, sixvolts + Claude Opus 5.5, qwen4exp SCALE/SILU parts excluded, tests dropped |
| 40 | `49a04cdd2` | 2026-09-24 | `cuda: topk-moe - parallel rank selection for 256/512 experts on HIP` | Perf / MoE (reverted next) | port from furnace `4a8dee414`, sixvolts + Claude Opus 5.5 |
| 41 | `dbd94a61e` | 2026-10-01 | `ggml/cuda: add overlap check to shared-expert gate fusion` | Fix / Fusion guard | manual, subset of furnace `22a1849de` (sixvolts + Claude Opus 5.5), qwen4exp parts excluded |
| 42 | `d93f0a30a` | 2026-09-24 | `cuda: topk-moe - drop the rank-selection kernel` | Revert / MoE | port from furnace `a9356d3ed`, sixvolts + Claude Opus 5.5 (rank kernel slower, tests kept) |
| 43 | `49fe0f131` | 2026-10-01 | `ggml/cuda: allow in-place aliasing in shared-expert fusion` | Fix / Fusion guard | manual, subset of furnace `d8e22b45e` (sixvolts + Claude Opus 5.5), qwen4exp parts excluded |
| 44 | `bc4c2bb17` | 2026-09-24 | `cuda: GCN F32 matvec with one wave per row (router, GDN beta/alpha)` | Perf / F32 | port from furnace `2658517c7`, sixvolts + Claude Opus 5.5, tests dropped |
| 45 | `45794e4fa` | 2026-09-26 | `cuda: F32 row matvec - issue all loads up front for K=2560` | Perf / F32 | port from furnace `c60c156f1`, sixvolts + Claude Opus 5.5 |
| 46 | `84e34bd1d` | 2026-09-27 | `cuda: get_rows - pack short rows into one block` | Perf / GET_ROWS | port from furnace `596c95b54`, sixvolts + Claude Opus 5.5 |
| 47 | `8355cd56d` | 2026-09-27 | `cuda: HIP top-k radix select - parallel bin search` | Perf / TOPK | port from furnace `47e140b4d`, sixvolts + Claude Opus 5.5 |
| 48 | `42571eefb` | 2026-09-27 | `cuda: topk-moe - DPP lane moves in the argmax butterfly on GCN` | Perf / MoE | port from furnace `0a2860296`, sixvolts + Claude Opus 5.5 |
| 49 | `955532403` | 2026-10-01 | `docs: update FORK_TRACKING for furnace generic-opt ports with attribution` | Docs | fork-original |
| 50 | `536067055` | 2026-10-01 | `ggml/hip: Q5_1 repack for GCN (manual port of furnace 4998a31c5)` | Perf / Repack | manual port of furnace `4998a31c5` |
| 51 | `395eccfe0` | 2026-10-01 | `ggml/hip: Q5_1 short-row seg matvec (manual port of furnace 91c65edd7)` | Perf / Repack | manual port of furnace `91c65edd7` |
| 52 | `3ea398089` | 2026-10-01 | `ggml/hip: Q8_0 short-row seg and splitk matvec (manual port of furnace 5770fe67b)` | Perf / Repack | manual port of furnace `5770fe67b` |
| 53 | `a784f00bf` | 2026-10-01 | `ggml/hip: Q8_0 flat K320 and rowu K6144 plus GLU one-row wave (manual port of furnace 09115fed0, c0070db50, a765d59d8)` | Perf / Repack | manual port of furnace `09115fed0` |
| 54 | `cc06d22d2` | 2026-10-01 | `ggml/hip: Q4_K MoE GLU 16-lane decode (manual port of furnace 112246080)` | Perf / Repack | manual port of furnace `112246080` |
| 55 | `6393be01c` | 2026-09-23 | `ggml-hip: fold the Q5_K high bit into int8 at LDS staging in the repacked MMQ` | Perf / MMQ | port from furnace `783fee0db`, sixvolts + Claude Opus 5.5 |
| 56 | `c203cd2ac` | 2026-09-23 | `cuda: repack MMQ MoE - hoist ids gather, parallel tile->expert map, occupancy 4` | Perf / MMQ | port from furnace `6bed0852d`, sixvolts + Claude Opus 5.5 |
| 57 | `4752a7897` | 2026-09-23 | `cuda: repack MMQ Q8_0 - b128 X/W LDS planes, K-tail skip, coalesced epilogue` | Perf / MMQ | port from furnace `efa372001`, sixvolts + Claude Opus 5.5 |
| 58 | `b18d9f63b` | 2026-09-23 | `cuda: repack MMQ Q4_K MoE - 1-wave 64x16 tile, 4x4 per-lane micro-tile` | Perf / MMQ | port from furnace `2d06ccf8e`, sixvolts + Claude Opus 5.5 |
| 59 | `a16230716` | 2026-09-23 | `cuda: repack MMQ Q4_K MoE - drop the GGML_CUDA_REPACK_Q4K_OLD A/B path` | Cleanup / MMQ | port from furnace `243742bf5`, sixvolts + Claude Opus 5.5 |
| 60 | `74982b323` | 2026-09-23 | `cuda: repack MMQ Q8_0 dense - W register prefetch, occupancy 3` | Perf / MMQ | port from furnace `4d7f65477`, sixvolts + Claude Opus 5.5 |
| 61 | `7d862d9fa` | 2026-09-26 | `cuda: merge dense repacked Q8_0 matvecs that share their activation` | Perf / Batching | port from furnace `782a256af`, sixvolts + Claude Opus 5.5, quantize via local pattern |
| 62 | `a8ee04e73` | 2026-09-26 | `cuda: group sibling matvecs independent of the token count` | Perf / Batching | port from furnace `063188a8f`, sixvolts + Claude Opus 5.5 |
| 63 | `d162bc263` | 2026-09-26 | `cuda: merge F32 single-column matvecs that share their input` | Perf / Batching | port from furnace `8a1434bd1`, sixvolts + Claude Opus 5.5, launch block only (grouping already in 60) |
| 64 | `d485e675a` | 2026-10-01 | `ggml/hip: Q8_0 matvec for 2-8 columns (manual port of furnace 5029cad4e)` | Perf / Repack | manual port of furnace `5029cad4e` |
| 65 | `aa7196db7` | 2026-10-01 | `ggml/cuda: repack MUL_MAT_ID route and activation cache (manual port of furnace 45f7f7eba)` | Perf / Cache | manual port of furnace `45f7f7eba` |
| 66 | `c9a3f602d` | 2026-09-27 | `cuda: repacked MoE for 2-8 tokens through the per-slot decode kernels` | Perf / Batching | port from furnace `9d82e1845`, sixvolts + Claude Opus 5.5, LEVER-2 loop replaced by single-grid + expansion |
| 67 | `60456aa94` | 2026-09-27 | `cuda: faster 2-8 token forwards (split-K / short-row Q8_0, MoE GLU, F32)` | Perf / Batching | port from furnace `eadd8281a`, sixvolts + Claude Opus 5.5, GLU adapted to local quantize |
| 68 | `26b5ade28` | 2026-09-27 | `cuda: small-batch paths up to 16 tokens` | Perf / Batching | port from furnace `acf92306c`, sixvolts + Claude Opus 5.5 |
| 69 | `eeab2d030` | 2026-10-01 | `ggml/cuda: Q8_0 fused GLU and per-graph activation cache (manual port of furnace 8ac1bc756)` | Perf / Fusion+Cache | manual port of furnace `8ac1bc756` |
| 70 | `ad544ffe8` | 2026-09-27 | `cuda: fold one-column broadcast slices into the Q8_0 nc matvec; nc load prefetch` | Perf / Repack | port from furnace `9791f13e8`, sixvolts + Claude Opus 5.5, broadcast-fold deferred (LEVER-4 kept) |
| 71 | `d73122740` | 2026-09-28 | `cuda: flatten contiguous src1 slices in repacked mul_mat; repack check covers 3D src1 and ids views` | Perf / Repack | fork-original |
| 72 | `39f7c3b3a` | 2026-09-28 | `cuda: single-token fusions for a few columns (verify batches, several sequences)` | Perf / Fusion | fork-original |
| 73 | `0484cc06d` | 2026-10-01 | `docs: update FORK_TRACKING for repack tiling ports with attribution` | Docs | fork-original |
| 74 | `ef5ede140` | 2026-10-01 | `tests: add SIGMOID_MUL_ADD whole-graph cases for shared-expert fusion` | Testing | fork-original |
| 75 | `f1a249def` | 2026-10-05 | `ggml/cuda: port 11 furnace single-GPU opts (MoE, repack, MMQ, F32, topk)` | Perf / Repack | fork-original |
| 76 | `976c7a7c2` | 2026-10-05 | `docs: update FORK_TRACKING for 11 furnace single-GPU ports` | Docs | fork-original |
| 77 | `6c337e2ff` | 2026-10-05 | `llama-batch: skip recurrent pos scan when batch pos is given` | fork-original | fork-original |
| 78 | `5223e6bef` | 2026-10-05 | `ggml/cuda: native q8_0-K/q4_0-V FATTN tile on GCN` | Perf / FATTN | fork-original |
| 79 | `0850184e6` | 2026-10-05 | `docs: update FORK_TRACKING for milpster gfx906 ports` | Docs | fork-original |
| 80 | `348182b7d` | 2026-10-18 | `ggml/cuda: fix GCN supports_op gate forcing FILL/TRI/DIAG onto CPU` | Fix | fork-original |
| 81 | `6962b6a81` | 2026-10-18 | `docs: update FORK_TRACKING for GCN supports_op gate fix` | Docs | fork-original |
| 82 | `69d04b20e` | 2026-10-19 | `ggml/cuda: fix GCN repack buffer type iface for the new upstream hooks` | Fix / Rebase | fork-original (rebase adaptation) |
| 83 | `888ee0ffc` | 2026-10-19 | `docs: update FORK_TRACKING for the rebase onto upstream master 7951f601e` | Docs | fork-original (rebase adaptation) |
| 84 | `b54d2b4d2` | 2026-10-19 | `ggml/cuda: make hipblas the default for F32 GEMM on gfx906` | Perf / F32 | fork-original |
| 85 | `3786d5abd` | 2026-10-19 | `docs: add master-vs-fork benchmark and the F32 GEMM default flip` | Docs | fork-original |
| 86 | `edbf09230` | 2026-11-05 | `cuda: quantize all activation columns in ggml_cuda_mul_mat_repacked_multi` | Perf / Repack | fork-original |
| 87 | `339e7ae04` | 2026-11-05 | `cuda: Q8_0 repack matvec with the activation in LDS for 2..4 columns` | Perf / Repack | fork-original |
| 88 | `eeba2cad3` | 2026-11-05 | `ggml/cuda: RMS_NORM+MUL+ROPE fusion for M-RoPE / IMRoPE` | Perf / Rope | fork-original |
| 89 | `07b3f01f6` | 2026-11-05 | `ggml/hip: per-type K-quant repack switches` | Perf / Repack | fork-original |
| 90 | `e759484c0` | 2026-11-05 | `docs: update FORK_TRACKING for the furnace round-2 ports` | Docs | fork-original |
| 91 | `4d0235cec` | 2026-11-05 | `ggml/hip: turn Q8_0 and Q5_1 repack on by default` | Perf / Repack | fork-original |
| 92 | `41d7176d5` | 2026-11-05 | `docs: Qwen round-2 bench numbers, Q8_0/Q5_1 default-on flags and validation` | Docs | fork-original |
| 93 | `0916859a5` | 2026-11-05 | `ggml/hip: BF16 -> F16 upload conversion repack for GCN` | Perf / Repack | fork-original (resolves the BF16 WIP section below) |
| 94 | `f598baea5` | 2026-11-06 | `cuda: bounds-check the MoE weighted-reduction fused-node walk` | Fix / Graph | port from `mx-llama.cpp ef7246cd9` |
| 95 | `d76ecc556` | 2026-11-06 | `docs: gfx906 ISA optimization notes + build-object register audit tool` | Docs / Tooling | fork-original |
| 96 | `a41d10eea` | 2026-11-06 | `cuda: lds_nc column groups of 4 for NC = 6..8; rms_norm_mul_rope SGPR slim` | Perf / Repack + Rope | fork-original (restructure of the `69db7bf5d` port + notes sec. 12 SGPR slim); validated same day, see below |
| 97 | `a80f2aa4c` | 2026-11-06 | `docs: lds_nc column-group + rope SGPR slim validation results` | Docs | fork-original |
| 98 | `ce1a8640a` | 2026-11-06 | `docs: trim fork-tracking - compress early rounds, dedup donor tables` | Docs | fork-original |
| 99 | `8c34e3315` | 2026-11-08 | `ggml/cuda: adapt GCN repack and HIP graph guard to the chunked graph API` | Perf / Repack | fork-original |
| 100 | `64fa3f48c` | 2026-11-08 | `docs: update FORK_TRACKING for the rebase onto a691b2345` | Docs | fork-original (rebase adaptation) |
| 101 | `f48ac3101` | 2026-11-09 | `ggml/cuda: drop the unused fattn-mma gfx906 config clamp` | Perf / FATTN | fork-original |
| 102 | `ed36c78ba` | 2026-11-09 | `ggml-hip: enable fast math like CUDA's -use_fast_math` | Perf / HIP | fork-original |
| 103 | `4406f1b71` | 2026-11-09 | `cuda: write GCN F32 GEMM chunks at the destination row stride` | Perf / F32 | fork-original |
| 104 | `6e5187685` | 2026-11-09 | `cuda: add GGML_CUDA_FATTN_TILE_GQA fattn-tile ungrouping A/B on gfx906` | Perf / FATTN | fork-original |
| 105 | `dd17d5431` | 2026-11-09 | `docs: update FORK_TRACKING for HIP fast math, F32 ldc fix and the tile GQA A/B` | Docs | fork-original |
| 106 | `b861f2f8e` | 2026-11-09 | `cuda: fuse the GDN gate ADD -> UNARY -> MUL and the beta SIGMOID` | Perf / GDN | fork-original |
| 107 | `6674c2205` | 2026-11-09 | `cuda: fused recurrent conv step for decode and verify` | Perf / GDN | fork-original |
| 108 | `7ab2fb78c` | 2026-11-09 | `cuda: one launch for the GDN q and k l2 norms` | Perf / GDN | fork-original |
| 109 | `a1f25dd67` | 2026-11-12 | `cuda: fix MTP garbage from the fused conv step consuming nothing` | Fix / Fusion | fork-original (shared conv-step scan backs both the elision and the fusion decisions) |
| 110 | `2ea56abd6` | 2026-11-21 | `llama-memory : do not apply the destination's pending rollback to a cell added by seq_cp` | Fix / Memory | port of furnace `f654124d8` (sixvolts); hybrid-idx hunk QSA-only, excluded |
| 111 | `a08666a3a` | 2026-11-21 | `llama-memory : move the rollback snapshots of a cell that find_slot displaces` | Fix / Graph + Memory | port of furnace `9bdf9fb00` (sixvolts), adapted to the refactored `build_rs` (no `s_copy_extra`, plane count from the gather) |
| 112 | `6d90dae1a` | 2026-11-21 | `docs: update FORK_TRACKING for the memory rollback snapshot fixes` | Docs | fork-original |
| 113 | `109b425b8` | 2026-11-23 | `cuda: read K/V through kv_rows in the GCN tile and vector kernels` | Perf / FATTN | fork-original (MMA-only gate; SWA window lists + per-slice lists) |
| 114 | `c54a08500` | 2026-11-23 | `docs: update FORK_TRACKING for FATTN kv_rows on GCN` | Docs | fork-original |
| 115 | `fd4b596c4` | 2026-11-27 | `hip : remove -fgpu-flush-denormals-to-zero, causes memory scheduling issue on MMQ MXFP4` | Perf / MMQ | fork-original |
| 116 | `c040102e2` | 2026-11-27 | `ggml/cuda: bench-swept gfx906 MMQ tile config, one GCN config table` | Perf / MMQ | fork-original |
| 117 | `8c69ceb44` | 2026-11-29 | `ggml/cuda: resweep gfx906 MMQ J=64 rows over all quant types` | Perf / MMQ | fork-original |
| 118 | `66e81c697` | 2026-11-30 | `ggml/cuda: fix the rebase onto 616c931e4` | Fix / Rebase | fork-original (rebase adaptation) |
| 119 | `573d1ecd5` | 2026-11-30 | `docs: update FORK_TRACKING for the rebase onto 616c931e4` | Docs | fork-original |
| 120 | `55b7beb02` | 2026-11-30 | `docs: add the fork section to the README, re-measure against 616c931e4` | Docs / Benchmark | fork-original |
| 121 | `599cf981e` | 2026-11-30 | `docs: rewrite the README header as a fork-first page` | Docs | fork-original |
| 122 | `8813dde63` | 2026-11-30 | `docs: add the batched decode numbers to FORK_TRACKING` | Docs / Benchmark | fork-original |
| 123 | `749b5fd81` | 2026-12-01 | `llama : keep f32 hadamard rotations off the weight buffer type` | Fix / Repack + Hadamard | fork-original (a model with `prism.hadamard` metadata and repacked weights, Ternary-Bonsai Q2_0, aborted in `set_tensor` at load) |
| 124 | `77caa22ec` | 2026-12-01 | `ggml/cuda: repack Q2_0 and Q2_K weights on GCN` | Feature / Repack (2-bit) | fork-original, see "Q2_0 / Q2_K Repack on GCN" |
| 125 | `2417c62f6` | 2026-12-01 | `ggml/cuda: drop the per-half sums from the Q2_0 matvec` | Perf / Repack (decode) | fork-original (Q2_0 stores `d*(q-1)`, so `ds.y` carries the whole block sum; Q2_K keeps its 4 `dp4a` per 16 weights) |
| 126 | `6af942124` | 2026-12-01 | `ggml/cuda: split a Q2 row over fewer lanes so a wave covers more rows` | Perf / Repack (decode) | fork-original (per-lane work, not layout or lane utilization, is the limiter at K=4096..5120) |
| 127 | `b6a6a5c36` | 2026-12-02 | `ggml/cuda: do not grow the repack xq slots while capturing` | Fix / Repack + HIP graphs | fork-original (capture pass fills the xq ring in a different order, so a slot could need `cudaMalloc` while capturing) |
| 128 | `f13a8d6dc` | 2026-12-02 | `ggml/cuda: keep two rows of the Q2 GEMM micro-tile live and factor the Q2_0 epilogue` | Perf / Repack (prefill) | fork-original, see "Where the prefill GEMM's time goes" |
| 129 | `5f29bca3c` | 2026-12-02 | `docs: rewrite FORK_TRACKING as a whole, cover the 2-bit work, prune superseded rounds` | Docs | fork-original |
| 130 | `74d442119` | 2026-12-02 | `ggml/cuda: transpose the Q2 GEMM LDS tiles so the row index is the fast axis` | Perf / Repack (prefill) | fork-original (bank conflicts 28.8M -> 9.0M cycles, VALUBusy 39.5% -> 57%) |
| 131 | `3038e4d15` | 2026-12-02 | `docs: record the Q2 GEMM prefill work in FORK_TRACKING` | Docs | fork-original |
| 132 | `0c7daef4b` | 2026-12-06 | `build: drop the bf16 and fp8 FlashAttention instances` | Build / FATTN | fork-original |
| 133 | `2dedec7ed` | 2026-12-06 | `ggml/cuda: use the native q8_0 tile kernel for decode FATTN` | Perf / FATTN | fork-original |
| 134 | `9e92d28c8` | 2026-12-06 | `docs: record the q8_0 decode FATTN round in FORK_TRACKING` | Docs | fork-original |
| 135 | `b81891ad8` | 2026-12-06 | `build: use ccache as the compiler launcher` | Build | fork-original |
| 136 | `f39a975c7` | 2026-12-10 | `ggml/cuda: keep the vec kv_rows variant for every tile width` | Fix / FATTN (rebase follow-up) | fork-original (upstream `#32520` restricted the variant to `cols_per_block == 1` without softcap and asserts it) |
| 137 | `b83a82cb5` | 2026-12-10 | `docs: update FORK_TRACKING for the rebase onto 9aeaa889c` | Docs | fork-original (rebase adaptation) |
| 138 | `a7d49079d` | 2026-12-11 | `ggml/cuda: keep the GDN prologue kernel off the multi-token path on GCN` | Perf / GDN | fork-original (upstream's fused prologue instance is 2.2x the plain kernel on gfx906; see "Rebase 2026-12-10") |
| 139 | `fe5e5d9f9` | 2026-12-11 | `docs: record the GDN prologue gate and the re-measured bench` | Docs | fork-original |
| 140 | `a0b37e5d6` | 2026-12-11 | `ggml/cuda: batch the decode columns in the Q2 repacked matvec` | Perf / Repack (decode) | fork-original (Q2 was the last repacked type without a batched `ncols` kernel) |
| 141 | _this commit_ | 2026-12-11 | `docs: record the Q2 batched matvec and the Q2_K bench` | Docs | fork-original |

> `git log --reverse --oneline origin/master..HEAD` reproduces this order (regenerated 2026-12-10: all SHAs
> were rewritten by the rebase onto `9aeaa889c`; SHAs cited in the sections below are pre-rebase and
> resolve only in `backup/mi50-pre-rebase-20261210`). The last row is the docs commit that carries
> this table: it cannot name its own SHA, so it says `_this commit_`. Furnace ports keep original `Author: sixvolts <rigel@sixvolts.org>` and `Co-Authored-By: Claude` trailers via cherry-pick; manual guards (`51d1cf038`, `4e78727bc`) credit the furnace source commit in the body.
>
> Filter applied (donor `furnace/gfx906-perf` at `fc353a5ac`, range `905021dba..7bac8169e`): A: multigpu excluded (none new in range). B: non-opt excluded (`300fdfe3b` server `/props` config, `746887a5c` tests-only bench shapes, `47f6e5b8a` server `_exit`). C: GDN/qwen4exp arch excluded (`058d97848` GDN gather elision fix, `50798f69b` GDN gate/softplus/beta fusion, `a2207dd89` GDN q/k norm pairs, `3a30ac2c2` recurrent conv-step fusion; 2026-11-08 update: the "no GDN fusion base" reason is wrong at base `a691b2345` - the fused `GATED_DELTA_NET` op is default-on there and profiles at 3.3-4.4% GPU time on qwen35, see "GDN and attention shares" below; these micro-fusions remain excluded on share grounds, not on base grounds). D: only `sixvolts` + `Claude` commits ported. Earlier filter (donor at `905021dba`): multigpu (`TurboPrefill`, `NO_PEER_COPY`, layer-split), README/tests-only/server/MTP/`llama` scheduler staging, `QSA`/sparse/`hc`/`dsv4` arch, `cohere2` handler, build switches, `solve_tri` scope, bounce fix; redundant skipped (`b3c18e502`, `2ffa92b3c`). Prior repack-tiling deferrals resolved via manual LEVER-adapted ports. qwen4exp arch still deferred per request.

---

## File-level Impact (vs `9aeaa889c`)

Raw: 54 files, 20633 insertions(+), 227 deletions(-) vs `origin/master` (2026-12-10; full
per-file listing via `git diff --stat origin/master..HEAD`). The 11 furnace ports that were
uncommitted on 2026-10-05 are a single commit in the pre-rebase history.

The 2026-11-30 rebase moved fork code between translation units, because upstream split
`ggml-cuda.cu`: `fusion.cu` now carries the fork fusion hooks (+231), `graph.cuh` the per-chunk
HIP graph guard (+9), `mmq-config-gcn.cuh` the bench-swept gfx906 rows (+111, `mmq-config-vega.cuh`
is gone), `fattn-tile.cuh` +509/-36 and `norm.cu` +410 (native q8_0/q4_0 tile, kv_rows gather,
norm-pair and conv-step kernels). `tests/test-backend-ops.cpp` +83 carries the kv_rows, M-RoPE and
SIGMOID_MUL_ADD cases.

Recent file movement is in the commit inventory above; this table is a snapshot of the current
shape. The three largest fork files are `repack-gcn.cu` (+7154, the repacked matvec/MMQ/MoE and
broadcast machinery plus the Q2_0/Q2_K planes), `bench/mmq/*` (+6306 of sweep drivers, CSVs and
results) and `FORK_TRACKING.md` (this doc).

### What each file does

| File | Lines | Role in fork |
|------|-------|--------------|
| `ggml/src/ggml-cuda/repack-gcn.cu` | +7361 (new) | Entire repacked matvec/MMQ + MoE + broadcast machinery, Q5_1/Q4_0/IQ repack, BF16-as-f16 upload, Q2_0/Q2_K planes and their matvec/GEMM, the `xq` activation ring; `lds_nc` column groups of 4 for NC 6..8. ~90% of fork delta. |
| `ggml/src/ggml-cuda/repack-gcn.cuh` | +92 (new) | Public API for repack buffer type and `ggml_cuda_mul_mat_*_repacked`. |
| `ggml/src/ggml-cuda/mmq-config-gcn.cuh` | +111/-1 | Upstream GCN rows (occupancy 2, per-J `I`), plus a gfx906 block with bench-swept rows per type (`Q4_0 256/2/64`, `Q8_0 256/2/64`, `Q4_K 256/2/128`, `Q5_K 512/3/64`, `Q6_K 256/3/64`). Replaces `mmq-config-vega.cuh`, whose `256/1/128` rows were an unbenchmarked RDNA2 port. |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | +988/-14 | Repack buft hook + `mi50_force_link` + `FATTN`/`MMQ`/`REPACK` dispatch; `GFXPROF`, `set_device` fix (#21140), `Global` graph capture, HIP `kernel_funcs` graph guard (`2b620d7b9`); furnace ports: plain-FMA/skinny/register-blocked F32 GEMM, F32 row matvecs + multi-nc, transpose dispatch, shared-expert fusion + guards, GLU re-enable; MoE weighted-reduction walk bounds + zero-token alloc deps (`5a2255fcc`, ported from mx-llama.cpp); bf16 -> f16 relabel (`d2685bff2`). |
| `ggml/src/ggml-cuda/common.cuh` | +124 | `GCN` DPP lane-transfer helpers + `warp_reduce_max` (the sum path is upstream `#32215` now), `V_DOT2` gating, `MATRIX_ROW_PADDING`, `CC_GCN`/`VEGA20`, `W64`, repack route/xq cache structs. The graph structs moved to `graph.cuh`. |
| `ggml/src/ggml-cuda/norm.cu` | +410 | `GCN` `RMSNorm` `float4` 4× `vec` (`tid*4`), `block_reduce` DPP, `rsqrtf` — `elementwise_v2.hip:62` port + `rms_norm_f32_gfx906_fused<256/1024>` `fused RMSNorm+MUL(+ADD)` `1` launch vs `2` (`2817c3c0d`). |
| `ggml/src/ggml-cuda/add-id.cu` | +114/-11 | Turbo `float4` `vec4` + `contiguous` fast paths for `MoE` `ADD_ID` (`ne0%4` aligned). |
| `ggml/src/ggml-cuda/rope.cu` | +53/-27 | `GCN` `__sincosf`+`__logf` in `rope_yarn`; f32 rounding before the f16 store in the fused norm+rope kernel (`rope_store_cast`); kernel SGPR slim - i32 strides + plain mul-modulo (`ffc7e39c1`). The M-RoPE path is upstream's since 2026-11-30. |
| `ggml/src/ggml-cuda/vecdotq.cuh` | +59 | `GCN` `memcpy` `b1/b2_fast`, `v_perm` `MXFP4` `8-entry`, `GGML_GCN_VEC_DOT_MXFP4` `Q8_0` fast. |
| `ggml/src/ggml-cuda/gated_delta_net.cu` | +13 | `ggml_cuda_gated_delta_net_prologue_supported` refuses upstream's fused prologue instance on GCN for `n_tokens > 1` (`GGML_CUDA_GDN_PROLOGUE` override). |
| `ggml/src/ggml-cuda/mmq.cuh` | +6/-4 | Vega `MMQ` `GCN`/`__gfx906__` dispatch into `mmq-config-gcn.cuh` (the `J_max`/`+128` overread padding is upstream's exact `J_best-1` pad since 2026-11-30). |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | dropped 2026-11-08 | The `GCN` MMA clamp (+17/-1, commit 19) removed: no MMA dispatch site was ever reachable on gfx906 at any fork base (see FATTN Decode Attention); provenance was a defensive import of vLLM-gfx906 Triton tuning, never an upstream or measured llama.cpp behavior. File is byte-identical to `origin/master` now |
| `ggml/src/ggml-cuda/fattn-common.cuh` | +122 | `GGML_USE_HIP` `FATTN` auto native decision (`GGML_CUDA_FATTN_PATH`) + per-device `free_mem` probe (`2b620d7b9`). |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | +509/-36 | GCN native `q8_0`/`q4_0` `half2`/`float` loaders (f16 mul, gather through the kv_rows list), SW-pipelined `KQ` prefetch, narrow tile cascade + occupancy-tuned 256 config, `GGML_CUDA_FATTN_TILE_GQA` A/B. Re-expressed on upstream's `flash_attn_load_tile` since 2026-11-30. |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | +10/-11 | Mask stride `nb31/2` fix for sequence-split `ne11` slice vs full mask rows; `use_kv_rows` kernel variant selected for the fork's GCN kv_rows routing. |
| `ggml/src/ggml-cuda/fattn.cu` | +107/-14 | GCN native `q8_0`/`f16+q8_0`/`q8_0+q4_0` predicates + alloc skip + `VEC` vs `TILE` routing for quantized KV; GCN falls through to the regular heuristic for kv_rows; `use_gqa_opt` derives the KV length from the list. |
| `ggml/src/ggml-cuda/solve_tri.cu` | +62/-47 | `MAX_K_FAST` 64 + `GCN` cap `64x64`. Cold path since base `a691b2345` - the fused `GATED_DELTA_NET` op covers qwen35 prefill and decode (`delta-net-base.cpp` fused defaults + `llama-context.cpp:348-350`) |
| `ggml/src/ggml-cuda/ssm-conv.cu` | +373/-1 | Fused recurrent conv step (GET_ROWS -> CONCAT -> tail CPYs (+ SSM_CONV -> SILU), one launch) + the shared `conv_step_scan` behind the elision and the fusion decision; bound `ssm_conv_long_token_f32` OOB fix. |
| `ggml/src/ggml-cuda/concat.cu` | +78 | Tiled `dim-0` transpose path from furnace `19822e03a` (sixvolts + Claude Opus 5.5). |
| `ggml/src/ggml-cuda/getrows.cu` | +49 | Short-row packing from furnace `596c95b54` (sixvolts + Claude Opus 5.5). |
| `ggml/src/ggml-cuda/top-k.cu` | +33/-13 | Radix-select bin search from furnace `47e140b4d` (sixvolts + Claude Opus 5.5) + the partial-sum histogram unroll. The deterministic column-order gather was dropped on 2026-11-30: upstream `#31084` does the same. |
| `ggml/src/ggml-cuda/topk-moe.cu` | +203/-12 | Parallel rank selection for 256/512 experts + DPP argmax moves from furnace (`0a2860296`), adapted to the physical warp size (`topk_moe_argmax_reduce<32\|64>`). |
| `ggml/src/ggml-cuda/unary.cu` / `unary.cuh` | +79/+10 | `sigmoid_mul_add` kernel for shared-expert fusion from furnace `efdceeee4` (sixvolts + Claude Opus 5.5). |
| `ggml/src/ggml-cuda/fusion.cu` | +231/-7 | The fork fusion hooks, moved here when upstream split them out of `ggml-cuda.cu` (`#33087`): repacked gate/up/GLU (incl. the re-enable), shared-expert gate tail, residual ADD -> RMS_NORM -> MUL, MoE down-projection + weighted reduction, GDN gate ADD -> UNARY -> MUL + beta SIGMOID, conv step, fused GDN q/k norm pair, Q8_0/F32 multi-matvec. |
| `ggml/src/ggml-cuda/fusion.cuh` | +3 | Declaration of `ggml_cuda_try_fuse_f32_multi` (the F32 multi-matvec entry point lives in `ggml-cuda.cu`, a `__global__` cannot cross translation units). |
| `ggml/src/ggml-cuda/graph.cuh` | +9/-1 | `cuda_graph` `kernel_funcs` per chunk + `unstable_disabled` (HIP kernel-set guard), merged with upstream's cluster check. |
| `ggml/src/ggml-cuda/norm.cuh` | +9 | `add_rms_norm_fused` and `rms_norm_scale2` declarations for the fusion hooks. |
| `ggml/src/ggml-cuda/ssm-conv.cuh` | +11 | Fused conv step / gather elision / `is_view_or_noop` export declarations. |
| `ggml/src/ggml-cuda/gfx906-mi50-opts.cuh` | +233 (new) | MI50 single-GPU GCN opts: RMSNorm vec4, dual 4x, GEMV v8, FA v3. |
| `ggml/src/ggml-hip/CMakeLists.txt` | +10 | GCN repack build switches. |
| `bench/mmq/*` | +6306 (new) | Static residency + timing sweep drivers and their results (`RESULTS.md`), the source of the gfx906 MMQ rows. |
| `ggml/src/ggml-cuda/mmq.cu` | +6/-4 | NVFP4 `y_scale` + `ids_dst` `+J_max` / `+128` padding for `J`-wide overread (`2b620d7b9`). |
| `build-llamacpp-rocm.sh` | +40 (new) | ROCm 7.2.4 `HIPCXX` `GFX906` isolation (the inert `-D REPACK` lines dropped in `961362c5c`). |
| `MI50_ISA_OPTIMIZATION_NOTES.md` | +490 (new) | gfx906 ISA digest: verified hardware config, hazard tables, dot/packed ops, applied register/LDS fixes and audit backlog (sections 0-12). |
| `amdgcn-audit.py` | +191 (new) | Per-kernel VGPR/SGPR/LDS audit from HIP code-object metadata in the build objects (no ROCm tooling or GPU needed). |
| `FORK_TRACKING.md` | +1895 (new) | This doc. |
| `.gitignore` | +10 | `results.*` `rocprof` traces + `build-llamacpp-rocm.sh`. |
| `README.md` | +116/-1 | Fork-first page: the pillars, the measured deltas against upstream (single-stream and batched), build and run instructions. |
| `ggml/CMakeLists.txt` | +1/-1 | `GGML_CUDA_FA_QUANTS` default trimmed to `q4_0-q4_0;q8_0-q8_0;f16-f16` (2026-12-06). |
| `docs/build.md` | +1/-1 | Documents the fork build script / `GPU_TARGETS=gfx906`. |
| `src/llama-model.cpp` | +9/-6 | `make_gpu_buft_list` `extra_bufts` precedence + 2D→3D broadcast. |
| `src/llama-batch.cpp` | +8/-3 | Skip the recurrent position scan when the batch positions are given. |
| `src/llama-graph.cpp` / `.h` | +4/-10 | Recurrent-state input: the fork's `s_copy` plane carrying was reverted on 2026-11-30, upstream keeps the rollback snapshots in the state rows. |
| `src/llama-memory-recurrent.cpp` / `.h` | +7 | Rollback-snapshot fixes (`seq_cp` pending rollback, `find_slot` cell move), reduced to upstream's layout. |
| `tests/test-backend-ops.cpp` | +83/-6 | Substring `matches_filter`, furnace `512`-expert topk cases (`4a8dee414`), `SIGMOID_MUL_ADD` whole-graph cases, `kv_rows` FA cases (74: shuffled per-slice lists, padding, ALiBi) and the M-RoPE/IMRoPE `rope_dims` cases. Per-commit kernel tests dropped to keep diff small. |

---

## Early Rounds: what each commit bought (2026-06..10)

> One row per early round, with the measured result. These SHAs are historical: they were rewritten by
> the 2026-10-19, 2026-11-08 and 2026-11-30 rebases, so use the commit inventory above (or
> `git log --reverse --oneline 616c931e4..HEAD`) for current ones.

The 2026-06..09 rounds compressed to one row each; the commit bodies (`git show <sha>`) keep the
full why/change/files text. Rounds from 2026-09-13 on have their own sections below (FATTN, furnace
rounds 1-2, bf16 repack, ISA notes). Two rows were pruned as superseded: the build-script repack
defaults (`961362c5c` dropped them, runtime env took over) and the GCN FATTN MMA clamp (dead code on
every fork base, see "FATTN Decode Attention").

| # | SHA | Change | Result |
|---|-----|--------|--------|
| 1 | `0beb3a854` | solve_tri `MAX_K_FAST=64` + GCN cap 64x64 (Qwen3-Next delta-net prefill needs k=64) | fixes delta-net prefill (cold path since base `a691b2345`: qwen35 prefill takes the fused GDN op; solve_tri reached only if fused ops are disabled) |
| 2 | `562a6764a` | DPP warp reductions (`quad_perm`/`row_ror`/`ds_swizzle`, float/float2/int) instead of shfl -> `ds_bpermute` LDS roundtrips | gemma4 31B tg128 +4.7% |
| 3 | `d7fe6c82c` | GCN Q4_K repack buffer type: 3-plane host repack, pow2 `MATRIX_ROW_PADDING` HBM fix, 2D f32 MUL_MAT only | matvec ~58% -> ~89% HBM BW |
| 4 | `00cca237f` | Repacked int8 MMQ tile GEMM (64x64, BK=4, 4x4 micro-tile, LDS-staged sub-blocks), `GGML_CUDA_REPACK_NO_MMQ` fallback | gemma4 pp512 +14.2%, tg128 22.29 -> 26.57 |
| 5 | `d6b882696` | Q5_K/Q6_K/Q8_0 repack planes; 2D weight x 3D activation broadcast (`supports_op`) for GDN hybrid | pure-Q8_0 0.8B pp512 +43% |
| 6 | `12cf36601` | Q8_0 matvec retune: 4-wave blocks, 16-weight half-sub-block units | 0.8B tg128 222.7 -> 231.0 |
| 7 | `c2f7fb648` | MUL_MAT_ID 3D expert-stack: per-expert slabs, HAS_IDS matvec/MMQ, 16-token MoE tiles | qwen3.6 pp512 +12.0% (tg still gated) |
| 8 | `f80e84a60` | Half-sub-block units for ID matvec (Q4_K/Q5_K split `deff*sx`, Q6_K folded -32) | tg128 +0.8% |
| 9 | `349128ba3` | In-kernel expert routing for n_tokens<=8 (compaction only >8), fused gate+up GLU; repack default-on for GCN | qwen3.6 tg128 parity 89.94 vs 89.86 |
| 10 | `5bd62a7c1` | Q3_K repack: 2-bit lo + 1-bit hi plane, Q6_K-style scale+bias | Q3_K MoE/dense via dp4a |
| 11 | `470fb288c` | `GFXPROF=1` per-op HIP-event profiler (distro ROCm ships no rocprof) | tooling |
| 12 | `b739ac2f7` | Batched Q6_K repacked matvec (`ncols` kernels) + MoE per-token loop for n_tokens<=8 | batched decode +34-72% |
| 13 | `aceb9bdac` | Batched Q5_K repacked matvec (for fused `attn_qkv`) | batched decode +7-9% |
| 14 | `7e274ffeb` | Fold per-sequence GDN `ssm_out` [d,1,n_seqs] into one ne11=n_seqs matvec; adds `REPACK_TRACE`/`REPACK_NOFOLD` | batched decode +3-6% |
| 15 | `a62a93461` | Always set device before async memcpy (upstream #21140/#18313) | stale-device fix |
| 16 | `e95f70b60` | Bound `ssm_conv_long_token_f32` staging read (upstream bug #20128) | spec-decode memfault fix |
| 17 | `8ed3854ef` | Vega20 MMQ config: `mmq-config-vega.cuh`, occupancy 1, `I=128`, `launch_bounds(256,1)` | MMQ fits the 64 KiB LDS; that table was later replaced by the bench-swept `mmq-config-gcn.cuh` (#116), so only the 64 KiB-occupancy lesson survives |
| 18 | `0b8b50219` | Q2_0 MMQ config rows (fixes `J_best=0` abort), `Global` graph capture, substring `matches_filter` | MUL_MAT 1288/1288 OK |
| 19 | `2b620d7b9` | Milpster port batch: native q8_0 FATTN tile + SW prefetch, FATTN mask `s31` fix, HIP graph kernel-func guard, MMQ `Q6_K I=64 occ2` + `J_max`/NVFP4 padding | see FATTN section below |

---

## Benchmark vs upstream master (2026-12-10)

Baseline built in a worktree of `9aeaa889c` (the base of this branch) with
`build-llamacpp-rocm.sh`, fork built from `32079b21b`, both on the same Radeon Pro VII, same
session, default `llama-bench -m <model>` flags (no `-ngl`, no `-fa`; all layers offloaded, FA
auto), 5 reps, two rounds each (r1 / r2):

| Model | Test | upstream `9aeaa889c` (r1 / r2) | fork `a7d49079d` (r1 / r2) | delta |
|-------|------|------------------------------:|---------------------------:|------:|
| Qwen3.5-9B UD-Q4_K_XL | pp512 | 774.24 / 768.18 | 1008.87 / 1004.56 | **+30.3%** |
| Qwen3.5-9B UD-Q4_K_XL | tg128 | 76.64 / 76.40 | 97.62 / 97.38 | **+27.4%** |
| Qwen3.5-9B UD-Q2_K_XL | pp512 | 637.90 / 634.36 | 915.75 / 913.56 | **+43.6%** |
| Qwen3.5-9B UD-Q2_K_XL | tg128 | 79.35 / 79.38 | 94.59 / 94.97 | **+19.6%** |
| Qwen3.5-0.8B BF16 | pp512 | 4004.81 / 4055.45 | 6819.11 / 6791.00 | **+68.1%** |
| Qwen3.5-0.8B BF16 | tg128 | 222.27 / 222.29 | 227.78 / 227.80 | **+2.5%** |
| Spark-X2.6-4B Q8_0 | pp512 | 1656.74 / 1655.47 | 2205.01 / 2159.17 | **+33.1%** |
| Spark-X2.6-4B Q8_0 | tg128 | 115.97 / 116.08 | 124.56 / 125.17 | **+7.8%** |

The same table is in the fork's [README](README.md). The 0.8B is the prefill-heavy case (repacked
Q8_0/Q5_1 defaults + F32 GEMM/row matvecs), the 9B Q4_K the decode case (repack matvec + GDN/MoE
fusions), Spark the Q8_0 case that also takes the FATTN native tile at depth. The 9B Q2_K pair
exercises the 2-bit repack (`411832eda`): +43.6% prefill and +19.6% single-stream decode, and its
batched decode is +16-24% up to B=8 after `a0b37e5d6` added the batched Q2 matvec (see the batched
table below).

Delta is computed from the best of the two rounds, as the [README](README.md) table quotes the same
numbers. The in-run stddev is 0.1-1.4% everywhere; the round-to-round spread stays under 2%, except
Spark pp512 (2205 vs 2159, 2.1%).

Re-measured after `a7d49079d` (the GDN prologue gate, see "Rebase 2026-12-10"): the first pass on
the plain rebase put the 0.8B at 5801 and the 9B at 946 pp512, because upstream fuses the GDN
prologue into the kernel and that instance is 2.2x the plain one on gfx906. Upstream `9aeaa889c`
pays the same fusion, so its column moved with the session too (9B pp512 766 -> 772.8).

Absolute levels also depend on how the process is run: `llama-bench -m <model>` measures tg128
right after five pp512 reps, which reads 4-5% lower than a fresh `-p 0 -n 128` process on this box
(0.8B tg128 218 vs 228). The table uses the default invocation, as the 2026-11-30 one did.

### Batched decode 1..12 requests (2026-12-10)

`llama-batched-bench -ngl 99 -fa 1 -c 12288 -npp 128 -ntg 128 -npl 1,2,4,8,12`, one Radeon Pro VII,
ROCm 7.2.4, fork build `a7d49079d` with the defaults (repack on, FATTN auto) against the upstream
`9aeaa889c` baseline build, same session. S_PP / S_TG are the aggregate t/s over the batch
(`llama-batched-bench` also prints S = all PP+TG tokens of the cell / wall time T; only S_PP and
S_TG are compared here). Every row uses the same 256-token KV per slot (`N_KV` = B*256 in the tool
output), so the rows are directly comparable; `-c 12288` only bounds the allocation and stays above
B*256 for every B, at 6144 the B=12 cell is 3072 and would be the first to be cut if the run grew.

**Qwen3.5-0.8B BF16**

| B | S_PP upstream | S_PP fork | delta | S_TG upstream | S_TG fork | delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 373.65 | 2693.21 | **+620.8%** | 221.60 | 225.02 | **+1.5%** |
| 2 | 3734.83 | 5427.64 | **+45.3%** | 372.05 | 379.58 | **+2.0%** |
| 4 | 4282.83 | 6907.16 | **+61.3%** | 461.07 | 472.05 | **+2.4%** |
| 8 | 4489.00 | 6782.27 | **+51.1%** | 446.71 | 458.26 | **+2.6%** |
| 12 | 4276.96 | 6833.62 | **+59.8%** | 366.90 | 625.74 | **+70.5%** |

**Spark-X2.6-4B Q8_0**

| B | S_PP upstream | S_PP fork | delta | S_TG upstream | S_TG fork | delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 1505.01 | 1700.79 | **+13.0%** | 115.62 | 121.30 | **+4.9%** |
| 2 | 1670.10 | 2095.44 | **+25.5%** | 202.79 | 205.99 | **+1.6%** |
| 4 | 1714.05 | 2306.04 | **+34.5%** | 310.44 | 305.17 | **-1.7%** |
| 8 | 1700.77 | 2292.89 | **+34.8%** | 263.10 | 328.22 | **+24.8%** |
| 12 | 1675.88 | 2122.84 | **+26.7%** | 395.14 | 310.38 | **-21.5%** |

**Qwen3.5-9B UD-Q2_K_XL**

| B | S_PP upstream | S_PP fork | delta | S_TG upstream | S_TG fork | delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 582.72 | 693.71 | **+19.0%** | 78.16 | 92.63 | **+18.5%** |
| 2 | 647.18 | 854.52 | **+32.0%** | 124.42 | 153.66 | **+23.5%** |
| 4 | 642.75 | 910.02 | **+41.6%** | 167.72 | 206.38 | **+23.1%** |
| 8 | 654.51 | 908.62 | **+38.8%** | 223.20 | 259.51 | **+16.3%** |
| 12 | 640.19 | 878.41 | **+37.2%** | 243.31 | 237.49 | **-2.4%** |

- Prefill: the fork is 45-62% ahead at B=2..12 on the 0.8B and 13-35% on the 4B.
- The B=1 prefill delta (+620.8%) is **not** a throughput result and should not be quoted: upstream's
  first 128-token prefill takes 0.34 s against the fork's 0.05 s, which looks like a first-batch
  one-time cost (kernel/module init) in that build - probably a bug on the upstream side, it is 7x and
  nobody has explained it - and not something the steady state shows. Read the B>=2 rows; the B=1 row
  is kept only because the tool prints it.
- The 9B Q2_K used to be the one model where the fork's batched decode lost (-14% at B=8), because
  the Q2 matvec was the only repacked type without a batched `ncols` variant: the per-column loop
  re-read the planes and launched once per column. `a0b37e5d6` adds the batched kernel, and the same
  build with `GGML_CUDA_NO_Q2_NC=1` against it measures B2 125.3 -> 142.3, B4 154.3 -> 190.3 and
  B8 181.4 -> 240.1 t/s (+32.4%). B=12 runs as 8+4 chunks, so it stays within 3% of upstream instead
  of losing 3%, and the absolute decode no longer drops from B=8 to B=12.
- Decode: +1.5-2.6% at B<=8 on the 0.8B and +1.6-25% on the 4B. At B=12 the 0.8B fork keeps scaling
  (625.7 t/s aggregate against upstream's 366.9) while the 4B goes the other way: upstream climbs
  263 -> 395 from B=8 to B=12 and the fork slides 328 -> 310. With the KV per slot held at 256
  tokens in every row this is a column-count effect, not a context-length one: upstream's mmvq still
  gains from the 12-slot batch while the fork's per-slot repacked decode kernels have flattened
  after B=8.
- Fork decode totals are unchanged from the 2026-11-30 run (0.8B aggregate 218/363/463/450/608 ->
  225/380/472/458/626 t/s, Spark within 3%), so the rebase did not touch the batching paths.

---

## Baselines before 2026-12-10

Superseded by the table above; kept only for the numbers that are still referenced elsewhere.

- Against `616c931e4` (2026-11-30, default flags, 5 reps): 9B UD-Q4_K_XL pp512 807.45 / tg128 74.83
  -> 1027.48 / 96.30 (+27.2% / +28.7%), 0.8B BF16 4501.22 / 210.46 -> 6760.73 / 220.74 (+50.2% /
  +4.9%), Spark-X2.6-4B Q8_0 1654.70 / 115.01 -> 2231.55 / 125.70 (+34.9% / +9.3%). Batched decode
  S_TG 0.8B 218/363/463/450/608, Spark 122/206/302/330/309 t/s.

- Against `7951f601e` (2026-10-19, `-ngl 99`, r=3-5): 9B UD-Q4_K_XL pp512 757.3 -> 963.0 (+27%),
  tg128 65.1 -> 83.2 (+28%), pp32 +17%, tg16 +23%; 0.8B BF16 pp512 +9%, tg128 +4%. Those deltas came
  from the repacked MMQ GEMM per type (`mul_mat_q` Q4_K 500.5 ms -> `mmq_gemm_q4k_repacked` 411.3 ms,
  Q5_K 351.5 -> 245.4, Q6_K 132.2 -> 109.9 for a 512-token prefill).
- Against `a691b2345` (2026-11-08, `-ngl 99 -p 512 -n 128 -r 3`): 9B 987.92 pp512 / 83.06 tg128. The
  2026-11-30 table is not directly comparable to it (default flags differ), but the direction and
  size of the deltas against the respective base are unchanged.

### F32 GEMM: hipblas is the default (2026-10-19, still current)

ROCm 7.1 shipped no gfx906 Tensile kernels, so the fork first replaced hipblas with its own GCN F32
GEMM; on ROCm 7.2.4 hipblas has them and wins. `rocprofv3` on the 0.8B BF16 prefill (same 366 GEMM
dispatches): hipblas/Tensile 138.1 ms vs fork `gcn_f32_gemm_tn_rb`/`_splitk`/`_skinny` 234.4 ms GPU
time. 0.8B BF16 pp512: base 4356.2, fork with hipblas 4767.3, fork with the custom path 3347.3. For
the quantized 9B the flip is neutral (pp512 963.0 vs 951.0, tg128 83.2 vs 80.3) and PPL is unchanged
(`6.3304`, repack on). The custom path stays opt-in: `GGML_CUDA_GCN_F32_GEMM=1`.

## Rebase 2026-10-19 (onto upstream master `7951f601e`)

History only; superseded by the 2026-11-08 and 2026-11-30 rebases. The fork history carried two
copies of the first 29 commits (pre-`rebase-test` set on `ec91ab5ad`, rebased set on `4364bf723`,
joined by merge `f3d2967a5`); the trees were identical, so the redundant set (32 commits), both
merges and the empty `d87a4cd04` were dropped and the branch rebuilt as `master` + 32 + 50
post-merge commits. Resolutions that still matter at the next rebase: GCN `rms_norm` kernels live
inside upstream's `rms_norm_f32_dispatch`; the fork `J_max` MMQ padding and the `__vsub4` hunks are
upstream's now; the repack buft implements upstream's `alloc_buffer_n`/`get_alloc_size_n` slots.

## Rebase 2026-11-08 (onto upstream master `a691b2345`)

Rebased the 99-commit stack from `7951f601e` onto `a691b2345` (468 upstream commits). All branch
SHAs were rewritten; `git log --reverse --oneline a691b2345..HEAD` is authoritative. Backup of the
pre-rebase tip: `backup/mi50-pre-rebase-20261108` at `270fc1275`.

Conflicts resolved:

- `ggml-cuda.cu` include block: keep upstream `top-k-mask.cuh` and the guarded
  `gfx906-mi50-opts.cuh` include.
- `ggml-cuda.cu` HIP graph guard: upstream split graph capture into chunks
  (`ggml_cuda_graph::instances`, `ggml_cuda_graph_launch_chunk`). The guard now operates per chunk
  (`ggml_cuda_graph_update_executable(graph, idx, cuda_graph)`), and `kernel_funcs` became a vector
  of per-chunk vectors.
- `unary.cuh`: keep upstream `ggml_cuda_op_glu_single` switch and add the fork
  `ggml_cuda_op_sigmoid_mul_add` declaration.
- `tests/test-backend-ops.cpp`: keep both upstream 384-expert top-k cases and the fork 512-expert
  cases; keep upstream `yarn`/`truncate` RMS_NORM_MUL_ROPE fields plus the fork `rope_dims`.
- `ggml-cuda.cu` RMS_NORM+MUL+ROPE: upstream already accepts M-RoPE/IMRoPE in
  `ggml_cuda_should_fuse_rope_set_rows`; keep that mode check (the fork env gate remains in
  `ggml_cuda_should_fuse_rms_norm_mul_rope`).

Code adaptations required by upstream API changes (not conflicts):

- `mmid.cu` now emits `ggml_cuda_mm_id_tile_spec` instead of `expert_bounds`.
  `ggml_cuda_mul_mat_id_repacked` passes a `tile_spec` buffer and the 16-wide tile width, then
  rebuilds `expert_bounds` from the compact routing (`repack_expert_histogram` +
  `repack_expert_bounds_scan`) before running the existing `repack_tile_map`; the routed MMQ kernels
  are unchanged. The tail specs cannot be used for bounds: the helper mutates `col_low` while
  emitting seam tiles.

Validation (1x MI50 gfx906, ROCm 7.2.4, `build-llamacpp-rocm.sh` clean):

- `test-backend-ops -b ROCm0 -o MUL_MAT,MUL_MAT_ID,RMS_NORM,RMS_NORM_MUL_ROPE,ROPE,TOPK,ADD,FLASH_ATTN_EXT,GET_ROWS,UNARY,SOFT_MAX`:
  9193/9193 tests passed, 2/2 backends passed.
- `llama-bench -ngl 99 -p 512 -n 128 -r 3`, upstream `a691b2345` vs this branch, same session,
  both built with `build-llamacpp-rocm.sh`:

  | Model | master pp512 | fork pp512 | pp delta | master tg128 | fork tg128 | tg delta |
  |-------|-------------:|-----------:|---------:|-------------:|-----------:|---------:|
  | Qwen3.5-9B UD-Q4_K_XL | 793.34 +/- 3.18 | 987.92 +/- 31.66 | +24.5% | 67.60 +/- 0.22 | 83.06 +/- 0.14 | +22.9% |
  | Qwen3.5-0.8B BF16 | 4386.02 +/- 59.30 | 6635.71 +/- 115.05 | +51.3% | 184.87 +/- 0.35 | 198.32 +/- 0.28 | +7.3% |
  | Spark-X2.6-4B-Q8_0 | 1370.77 +/- 13.52 | 2149.44 +/- 12.02 | +56.8% | 110.43 +/- 0.08 | 121.52 +/- 0.27 | +10.0% |

  These are the same gains as before the rebase (pre-rebase fork 963.0/83.2, 4767.3/190.4),
  so the 2026-11-08 base did not regress the fork optimizations.
- `llama-perplexity -c 512 --chunks 2` (wikitext-2, chunk PPL): Ling-3.0-tiny Q8_0 MoE repack on
  `8.1083, 12.4490` vs `GGML_CUDA_REPACK=0` `8.0729, 12.5455`; Spark-X2.6-4B Q8_0 repack on
  `39.2040, 24.5763` vs off `39.2735, 24.6055`. This MoE check is what caught the first
  `expert_bounds` reconstruction attempt (tail-spec `col_low` is mutated by the seam loop; PPL
  blew up to 255).

---

## Rebase 2026-11-30 (onto upstream master `616c931e4`)

Rebased the 118-commit stack from `a691b2345` onto `616c931e4` (672 upstream commits). All branch
SHAs were rewritten; `git log --reverse --oneline 616c931e4..HEAD` is authoritative. Backup of the
pre-rebase tip: `backup/mi50-pre-rebase-20261130` at `b47b1cb38`.

Conflict rule, unchanged from the earlier rebases: keep the upstream side where upstream superseded
the fork, re-express fork-only work on the new APIs.

Conflicts, by fork commit:

| Fork commit | Conflict | Resolution |
|---|---|---|
| `e9fcb8eb5` DPP warp reductions | `common.cuh` | upstream `#32215` landed the same sum path: kept only `warp_reduce_max`, dropped the int/float/float2 sum helpers. The mask changed to `ggml_cuda_thread_mask_t` (`#31617`), so the max exchange uses `ggml_cuda_shfl_xor` |
| `ab72b15aa` repack buft | `ggml-cuda.cu` | `ggml_cuda_mul_mat` returns `bool` since the scale-fold change: the repacked dispatch returns `false`. The three fusion guards moved to `fusion.cu` (`#33087`) |
| `d0d7b7d94` MoE repack | `ggml-cuda.cu` | same `bool` adaptation; the `supports_op` 2D/3D gate merged |
| `e5dc2d4c1` in-kernel routing | `ggml-cuda.cu` | the fused-GLU hook moved into `fusion.cu::ggml_cuda_try_fuse`; the stale copy of the old fusion body dropped |
| `8d1ae719a` GFXPROF | `ggml-cuda.cu` | block kept at its new place, stale fusion body dropped |
| `81c632101` turbo GCN opts | `add-id.cu` | the vec4/contiguous kernels stride over `ne2` (upstream caps `gridDim.y` at 65535) |
| `68f3a4488` GCN FATTN tile | `common.cuh`, `graph.cuh`, `ggml-cuda.cu`, `fattn-tile/vec.cuh`, `mmq.cu` | structs moved to `graph.cuh` (`#17701e48d`): the per-chunk `kernel_funcs` and `unstable_disabled` re-homed, merged with upstream's cluster check. `mmq.cu` takes upstream's exact `J_best-1` scale pad. `fattn-tile.cuh` was rewritten on upstream's refactored loaders (`#32901`): the q8_0 loaders, the `k_q8_0/v_q8_0` flags and the pipelined KQ loop were re-expressed against `flash_attn_load_tile`, `stride_tile_K` and the typed `K_ptr`/`s11` convention; `fattn-vec.cuh` uses upstream's `s31` for the mask row stride |
| `3f04ba4d6` F32 few-row matvec | `ggml-cuda.cu` | early-outs return `false` now that the function is `bool` |
| `d68e31e6d` repacked GLU fusion | `ggml-cuda.cu`, `fusion.cu` | the deferral expression lives in `fusion.cu::ggml_cuda_should_fuse_mul_mat`; `has_scale` comes from `ggml_get_src_scale` |
| `0460ef324` shared-expert gate tail | `ggml-cuda.cu`, `fusion.cu` | block moved into `ggml_cuda_try_fuse` |
| `9234a9a80`, `54f898f55` | `ggml-cuda.cu`, `fusion.cu` | overlap check and `ggml_cuda_fusion_inputs_ok` moved with the fusion code |
| `7a14915af`, `6dad280c2` multi-matvec | `ggml-cuda.cu`, `fusion.cu` | the Q8_0 merge moved to `fusion.cu`; the F32 merge needs kernels from `ggml-cuda.cu`, so it became the non-static `ggml_cuda_try_fuse_f32_multi` (a `__global__` cannot cross translation units without RDC) |
| `17c66c48a` xq cache | `ggml-cuda.cu`, `fattn-common.cuh` | `fattn-common.cuh` needs `<mutex>`; the invalidate call keeps upstream's `ggml_cuda_fusion_disabled()` guard |
| `10ddc0939` few-column fusions | `ggml-cuda.cu` | `ncols` dispatch ported into `ggml_cuda_try_fuse_f32_multi` |
| `872e1be9e` SIGMOID_MUL_ADD cases | `tests/test-backend-ops.cpp` | `test_sigmoid_mul_add` re-inserted next to `test_dsv4_hc_chain`, which git had interleaved |
| `e132e2811` 11 furnace opts | `ggml-cuda.cu`, `fusion.cu` | the MoE down-reduce and the residual ADD -> RMS_NORM -> MUL hook moved into `ggml_cuda_try_fuse`; `cuda_ctx->cur_cgraph` set before the fusion |
| `4218a63fe` FILL/TRI/DIAG gate | `ggml-cuda.cu` | kept upstream's `DIAG` type check plus `FILL` returning true |
| `5ce3b024b` deterministic radix top-k | `top-k.cu` | dropped: upstream `#31084` makes tied selections deterministic itself. The partial-sum histogram unroll from the earlier furnace port stays |
| `a50438333` M-RoPE fusion | `rope.cu`, `fusion.cu`, tests | upstream already accepts M-RoPE/IMRoPE in the fused kernel and the mode check: kept only `rope_store_cast` (f32 rounding before the f16 store) and the fork's `rope_dims` test coverage |
| `6abbf842a`, `b62676613`, `aa70b45fe` GDN fusions | `ggml-cuda.cu`, `fusion.cu`, `norm.cuh`, `ssm-conv.cu` | hooks moved into `ggml_cuda_try_fuse`; `ggml_cuda_is_view_or_noop_public` defined in `ssm-conv.cu` (the helper is static in `common.cuh`) |
| `2f2345d91`, `93851f34d` GCN MMQ config | `mmq-config-gcn.cuh` | only the gfx906 block was ported in front of upstream's newer generic rows (`gfx906` argument, `mmq-config-vega.cuh` still removed) |
| `09dae7007`, `6d6b84b20` rollback snapshots | `llama-graph.cpp`, `llama-memory-recurrent.*` | upstream moved the snapshots into the state rows (`n_rs_seq` row groups) and `build_rs` derives `i0 = n_rs - state_copy->ne[0]`: reverted the fork's plane carrying `s_copy` (`get_n_s_copy`/`set_input_s_copy` removed). The fork's plane version produced a negative-size view and tripped `ggml_reshape_3d` on the first `-c 1024` perplexity run |
| `585b8400a` kv_rows on GCN | `fattn-tile.cuh`, `fattn-vec.cuh`, `fattn.cu` | upstream only selects the `use_kv_rows` kernel variants on the indexed-bias path, so the fork's new GCN routing read dense rows (74 `kv_rows` op-test failures). The tile dispatch now goes through `launch_fattn_tile_switch_kv_rows`, the vector dispatch picks `use_kv_rows` when `src[5]` is set, and the native q8_0/q4_0 loaders gather through the list |

Code adaptations required by upstream API changes (not conflicts):

- `norm.cu`: the GCN fused kernels write f32 only; upstream added a BF16 dst instantiation of the
  same dispatch, so both fast paths are guarded with `if constexpr (std::is_same_v<T, float>)`.
- `repack-gcn.cu`: `quantize_row_q8_1_cuda` lost its `ids`/`type_src0` arguments (`#32018`), and the
  file needs `<mutex>`.
- `ggml-cuda.cu`: `ggml_cuda_mul_mat` is `bool` (scale fold), so every fork early-out returns
  `false`; one preprocessor block that the merge left unbalanced was closed.
- `fattn-common.cuh`/`fattn.cu`: the FATTN path decision and the native-tile predicates now also
  exclude indexed bias only (the native loaders gather kv_rows, they cannot apply a bias).

Validation (1x MI50 gfx906, ROCm 7.2.4, `build-llamacpp-rocm.sh` clean):

- `test-backend-ops -b ROCm0 -o MUL_MAT,MUL_MAT_ID,RMS_NORM,RMS_NORM_MUL_ROPE,ROPE,TOPK,TOP_K,ADD,FLASH_ATTN_EXT,GET_ROWS,UNARY,SOFT_MAX,SSM_CONV,GATED_DELTA_NET`:
  11031 OK, 0 failures; `FLASH_ATTN_EXT` alone 2/2 backends passed (including the 74 `kv_rows` cases).
- `llama-perplexity -c 1024 --chunks 2`, Qwen3.5-0.8B BF16: repack on `13.0577`, repack off `13.0759`;
  q8_0 KV `GGML_CUDA_FATTN_PATH=force_native` `13.0639` == `force_convert` `13.0639` (bit-identical).
- `llama-bench -ngl 99 -p 512 -n 128 -r 3 -fa 1`, Qwen3.5-9B UD-Q4_K_XL: pp512 `1022.83 +- 8.02`,
  tg128 `95.04 +- 1.19`. The 2026-11-08 base recorded 987.92 / 83.06, so the base change does not
  regress the fork optimizations.

Open follow-ups from this rebase:

- The DPP mask-type fix landed inside the `topk-moe` commit (`85bf78281`) because it only surfaced
  when that translation unit was built; squash it into the DPP commit if attribution matters.
- The gfx906 FATTN config row (`256/256/16, occupancy 6, nbatch_K 128`) sits in the
  `ggml_cuda_fattn_tile_get_config_amd_rdna` table while the native launch reads
  `get_config_amd`, so it is inert on gfx906. Kept verbatim; needs a decision.
- `mmq-config-gcn.cuh` keeps upstream's generic rows for every non-gfx906 GCN part and for
  `J > 64`; only the five sweep winners per type are fork rows.

---

## Rebase 2026-12-10 (onto upstream master `9aeaa889c`)

Rebased the 135-commit stack from `616c931e4` onto `9aeaa889c` (299 upstream commits). All branch
SHAs were rewritten; `git log --reverse --oneline 9aeaa889c..HEAD` is authoritative. Backup of the
pre-rebase tip: `backup/mi50-pre-rebase-20261210` at `4a0fa3f06`.

Conflict rule, unchanged: keep the upstream side where upstream superseded the fork, re-express
fork-only work on the new APIs.

Conflicts, by fork commit (new SHAs):

| Fork commit | Conflict | Resolution |
|---|---|---|
| `01f0e8c56` F32 few-row matvec | `ggml-cuda.cu` | upstream added `use_mmq_few` in the same block: the GCN F32 path sits after it and the MMVF check keeps upstream's `!use_mmq_few` guard |
| `0a03edf27` shared-expert gate tail | `fusion.cu` | upstream put its SSM_CONV history/state and GDN-prologue hooks at the same place: kept both, the fork block after them |
| `49fe0f131` in-place aliasing | `fusion.cu` | `ggml_cuda_fusion_inputs_ok` placed in front of upstream's new `ggml_cuda_try_fuse_hc_weights` |
| `aa7196db7` route cache | `common.cuh` | kept upstream's `ggml_cuda_internal_async` forward declaration and the fork route-cache struct |
| `eeab2d030`, `ef5ede140` | `ggml-cuda.cu`, tests | `ggml_cuda_repack_xq_invalidate` next to upstream's `ggml_cuda_internal_async_join`; the SIGMOID_MUL_ADD cases next to upstream's `top_k_rows` cases |
| `348182b7d` FILL/TRI/DIAG gate | `ggml-cuda.cu` | upstream's `supports_op` already returns true for `FILL`/`TRI` and type-checks `DIAG`: kept only the GCN `SOLVE_TRI` cap |
| `eeba2cad3` M-RoPE fusion | tests | upstream's `test_rms_norm_mul_rope` gained `layout`/`reused_op`: `rope_dims` added next to them, and the fork cases keep the merged constructor |
| `6674c2205` fused conv step | `fusion.cu`, `ssm-conv.cuh` | upstream's `ggml_cuda_try_fuse_ssm_conv_hist`/`_state` and gdn-prologue hooks plus the fork conv-step fusion kept side by side; both declaration sets stay |
| `109b425b8` kv_rows on GCN | `fattn.cu`, tests | upstream extended kv_rows to the vec kernel on NVIDIA: its block kept verbatim with the GCN fall-through after it. The test struct keeps upstream's `empty_slice`/`v_is_view_of_k` and the fork's `max_bias` (last, so upstream's positional uses stay valid) |
| `66e81c697` rebase fix | `fattn-vec.cuh` | upstream now selects the kv_rows variant itself, restricted to `cols_per_block == 1` (see the follow-up) |

Code adaptations required by upstream API changes (not conflicts):

- `repack-gcn.cu`: `ggml_cuda_launch_mm_ids_helper` gained the dedup/broadcast arguments
  (`write_inverse`, `dst`, `nrows`, `stride_channel_dst`, `stride_col_dst`). The fork route call
  passes `write_inverse = false` with null/0, which is what the kernel reads the extra arguments for.
- `fattn-vec.cuh`: upstream `#32520` instantiated the vec kernel's `kv_rows` variant only for
  `cols_per_block == 1` without softcap and asserts that in the dispatcher, so the fork's nb = 2
  kv_rows cases aborted. Follow-up `f39a975c7` selects the variant whenever `src[5]` is set again and
  drops the assert: the loaders index the row list per KV position, so tile width and softcap do not
  matter. This is the one deliberate deviation from upstream in the rebase.

Validation (1x MI50 gfx906, ROCm 7.2.4, `build-llamacpp-rocm.sh` clean):

- `test-backend-ops -b ROCm0 -o MUL_MAT,MUL_MAT_ID,RMS_NORM,RMS_NORM_MUL_ROPE,ROPE,TOPK,TOP_K,ADD,GET_ROWS,UNARY,SOFT_MAX,SSM_CONV,GATED_DELTA_NET`:
  7118/7118 tests passed, 2/2 backends.
- `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT`: 4674/4674, 2/2 backends (with `f39a975c7`; without
  it the run aborts at the nb = 2 kv_rows cases).
- `llama-perplexity -c 1024 --chunks 2`, Qwen3.5-0.8B BF16 with `-ctk/-ctv q8_0`: repack on
  `13.0639`, repack off `13.0792`; `GGML_CUDA_FATTN_PATH=force_native` `13.0639` == `force_convert`
  `13.0639` (bit-identical). The 2026-11-30 base gave `13.0577` / `13.0759`, so the numerics did not
  move with the rebase.
- The bench pass after the rebase exposed one upstream fusion that is wrong for gfx906: the first
  measurement had the 0.8B at 5801 pp512 where the pre-rebase build of the same branch (worktree at
  `4a0fa3f06`) gives 6838 in the same session. A `rocprofv3 --kernel-trace` diff of the two builds
  pins it on `gated_delta_net_cuda`: upstream fuses the q/k RMS-norm, the beta sigmoid and the gate
  softplus into the kernel (the "prologue" instance) wherever the MMA kernel is unavailable, and on
  gfx906 that instance needs 60 VGPR instead of 44 and takes 104.5 ms for the 72 launches that cost
  47.9 ms plain plus 3.1 ms for the fused q/k norm launch it replaces. `a7d49079d` refuses the
  fusion for multi-token batches on GCN: 0.8B 5827 -> 6838 (+17.3%), 9B UD-Q4_K_XL 960 -> 1023
  (+6.5%), decode unchanged, PPL `13.0577` either way (bit-identical).
- No benchmark or PPL re-run: this box has no model files. The tables below still compare upstream
  `616c931e4` with the fork at `93851f34d`; the fork's repack/FATTN paths are unchanged by the
  rebase, upstream only added code the fork does not route through.

Open follow-ups from this rebase:

- `348182b7d` is now mostly upstream's `supports_op` cleanup; consider dropping the commit and
  folding the `SOLVE_TRI` cap into the repack/GCN gating commit at the next rebase.
- `mmq-config-gcn.cuh` keeps upstream's generic rows for non-gfx906 GCN parts and `J > 64`; only the
  five sweep winners per type are fork rows (unchanged, but upstream reshaped `mmq.cuh` again).
- `ggml_cuda_gated_delta_net_prologue_supported` is now GCN-conditional (`a7d49079d`). Re-measure if
  upstream splits the prologue kernel or the MMA GDN kernel reaches gfx906.

---

## Correctness Notes

- All repacked matvec/MMQ variants validated via `wikitext PPL` vs GEMM/canonical within noise (tokens in commit logs).
- Q2_0/Q2_K (`411832eda`): PPL 11.0808 with `GGML_CUDA_REPACK_Q2_0=0` and with the repack, 3 chunks of
  wikitext at `-c 512`, and 11.9104 at 8 chunks; `test-backend-ops -o MUL_MAT` covers the type. The
  4-bit-activation variant of the GEMM was measured but not landed, see "int4 Dot Product for the Q2 GEMM".
- `ub=1 PPL` checks: Q5_K/Q6_K, Q8_0 (5.07 vs 5.12), MoE ID paths, FATTN clamp (no PPL regression cited; LDS correctness - clamp kernels are unreachable on gfx906 at base `a691b2345`, see FATTN Decode Attention).
- `n_tokens/ne11==1` paths collapse to original launch -> single-stream byte-unchanged for concurrent-decode batching commits.
- Env gates for debugging without rebuild: `GGML_CUDA_REPACK`, `GGML_CUDA_REPACK_Q2_0`, `GGML_CUDA_REPACK_Q2_K`, `GGML_CUDA_Q2_LPR`, `GGML_CUDA_Q2_ROWS`, `GGML_CUDA_REPACK_Q8_0`, `GGML_CUDA_REPACK_MOE`, `GGML_CUDA_REPACK_NO_MMQ`, `REPACK_TRACE`, `REPACK_NOFOLD`, `GFXPROF` (and `GFXPROF_NAMES`), `GGML_CUDA_FATTN_PATH` (`auto`/`force_convert`/`force_native` for the native `q8_0`/`q4_0` tile), `GGML_CUDA_FATTN_TILE_GQA`, `GGML_CUDA_NO_F32_MULTI`, `GGML_CUDA_NO_F32_ROWS`, `GGML_CUDA_TOPK_MOE_SERIAL`, `GGML_CUDA_NO_ADD_NORM_FUSION`, `GGML_CUDA_NO_ADD_UNARY_FUSION`, `GGML_CUDA_NO_NORM_PAIR_FUSION`, `GGML_CUDA_NO_CONV_STEP_FUSION`, `GGML_CUDA_DISABLE_FUSION`.
- `test-backend-ops` on `gfx906` (`HIP` `ROCm 7.2.4`): after `Vega Q2_0` fix, `MUL_MAT` `1288/1288 OK` (`ROCm0`), `q2_0` `47/47`, `q4_K` `64/64`, `q5_K` `29/29`, `q6_K` `13/13`, `RMS_NORM` `51/51 OK` (fused + vectorized). Prior `J_best=0` abort blocked repack `Q4_K/Q5_K/Q6_K` coverage. `2b620d7b9` adds `mask s31` fix, `graph kernel guard` (MUL_MAT_ID quantize swap), `MMQ` `J_max`/`NVFP4` padding — no PPL delta, graph stable on spec-decode fan-out.
- 2026-10-05 ports: full `build-llamacpp-rocm.sh` clean; `test-backend-ops -o MUL_MAT` / `-o RMS_NORM`
  / `-o TOPK` / `-o ADD` all `OK`; `llama-bench` Qwen3.5-9B UD-Q4_K_XL `-ngl 99 -p32 -n16` runs
  (`pp32 ~385`, `tg16 ~77`). No new `tests/` files (repo policy; furnace `test-repack-host`/
  `test-repack-bench` hunks skipped). The env gates these ports added are all in the Build &
  Runtime Flags table.
- 2026-10-19 F32 GEMM default flip: `GGML_CUDA_GCN_F32_GEMM=1` re-enables the hand-written GCN F32 GEMM; by default hipblas handles F32 GEMM (faster on ROCm 7.2.4). PPL unchanged (`6.3304` on Qwen3.5-9B UD-Q4_K_XL, repack on); see "Baselines before 2026-12-10".
- 2026-10-19 rebase validation (1xMI50 gfx906, ROCm 7.2.4): full `build-llamacpp-rocm.sh` clean (no errors); `test-backend-ops -o MUL_MAT` `2450/2450 OK` on `ROCm0` (upstream grew the matrix since the last rebase), `-o RMS_NORM` / `-o TOPK` / `-o ADD` / `-o MUL_MAT_ID` / `-o FLASH_ATTN_EXT` / `-o GET_ROWS` / `-o UNARY` / `-o SOFT_MAX` all `OK`. `llama-bench` Qwen3.5-9B UD-Q4_K_XL `-ngl 99 -p 32 -n 16 -r 2`: `pp32 392.59 ± 63.02`, `tg16 78.82 ± 2.25` (pre-rebase reference: `pp32 ~385`, `tg16 ~77`). PPL (wikitext `wiki.test.raw`, 2 chunks, ctx 1024, Qwen3.5-9B UD-Q4_K_XL): repack on `4.3965 / 6.3304` vs `GGML_CUDA_REPACK=0` `4.4011 / 6.3036` (within noise). `GGML_CUDA_FATTN_PATH=force_convert` and `force_native` with `-ctk q8_0 -ctv q8_0`: identical `PPL 6.3199`.

---

## Build & Runtime Flags

| Flag / Env | Default | Effect |
|------------|---------|--------|
| `GGML_CUDA_REPACK` (runtime env) | ON for GCN after `349128ba3` (`off`/`false`/`no`/`0` opts out) | Master switch for the repack buffer type. All `GGML_CUDA_REPACK*` switches are runtime env vars - no cmake option consumes them (`961362c5c` dropped the inert `-D` lines from `build-llamacpp-rocm.sh`). |
| `GGML_CUDA_REPACK_Q3_K` / `_Q4_K` / `_Q5_K` / `_Q6_K` | ON (`0`/`off`/`false`/`no` opts out) | Per-type K-quant repack switches (furnace `9a548180e` + `0c63b6968`). Q3_K is stored/run as Q6_K planes but the switch follows the tensor type: `_Q6_K=0` leaves Q3_K on the Q6_K kernels, `_Q3_K=0` does not touch Q6_K. `_Q4_K=0` also gives up the fused gate/up GLU decode. A non-repacked tensor runs the stock MMQ / mmvq path. |
| `GGML_CUDA_REPACK_Q8_0` | ON for GCN since `961362c5c` (2026-11-05, `off` opts out); opt-in before | Spark-X2.6-4B-Q8_0 repacked pp512 `+57%` / tg128 `+6%` vs stock - the retuned decode kernels won, no retune pending anymore |
| `GGML_CUDA_REPACK_Q5_1` | ON for GCN since `961362c5c` (`off` opts out); opt-in before | Q5_1 repack, K multiple of 32 (`qwen4exp ffn_down_exps` has K=640) |
| `GGML_CUDA_REPACK_BF16` | ON, committed `d2685bff2` (`off` opts out); `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` also opts out | 2D MUL_MAT BF16 weights stored as f16 in the repack buffer (`set_tensor` converts bf16 -> f16 row-major); `ggml_cuda_mul_mat` relabels BF16 -> F16 (thread_local tensor) so the stock f16 mmvf/Hgemm path runs. `token_embd` unaffected (loader probe maps it to GET_ROWS, which the repack buft gate rejects, so it stays in the default buffer). |
| `GGML_CUDA_REPACK_MOE=0/1` | OFF until `349128ba3` | Q4_K/Q5_K half-block MoE path |
| `GGML_CUDA_REPACK_NO_MMQ=1` | unset | Force dequant+GemmEx fallback for `ne11>1` repacked |
| `REPACK_TRACE=1` | unset | Log `mul_mat` dispatch shapes |
| `REPACK_NOFOLD=1` | unset | Disable `ssm_out` `ne12` fold |
| `GFXPROF=1` | unset | HIP-events per-op profiler |
| `GGML_CUDA_FATTN_PATH=auto\|force_convert\|force_native` | `auto` | FATTN quantized-KV path selector (`2b620d7b9`): `auto` probes free mem vs `f16` shadow (20% headroom) per device, `force_*` overrides for bench. |
| `GGML_CUDA_NO_NORM_PAIR_FUSION=1` | unset (fusion on) | GDN q/k l2-norm RMS_NORM->SCALE pair fusion off; bit-identical, +0.8% tg on the 0.8B. See GDN q/k Norm-Pair Fusion. |
| `GGML_CUDA_NO_CONV_STEP_FUSION=1` / `NO_CONV_STEP_CONV=1` | unset (fusion on) | GDN conv-step fusion (gather + concat + tail CPYs + SSM_CONV-SILU) off; the second env disables only the SILU absorption. See Fused Recurrent Conv Step. |
| `GGML_CUDA_NO_ADD_UNARY_FUSION=1` | unset (fusion on) | GDN gate ADD -> softplus -> MUL (+ folded SIGMOID) fusion off (ported furnace `50798f69b`). Bit-exact, +1.3% tg on the 9B. |
| `GGML_CUDA_FATTN_TILE_GQA=1` | unset (always-grouped, pre-experiment behavior) | 2026-11-09 experiment, see the Tile GQA-Limit section: any set value enables the `gqa_limit = 16` shape (grouped up to 16 query tokens, ungrouped `ncols2 = 1` beyond, only where an ungrouped site exists: DV <= 256, DKQ not 192/320). Wins -12.5% FA while the KV window fits L2, loses +6% once it crosses; default stays grouped. |
| `GGML_CUDA_GDN_PROLOGUE=1\|0` | auto (GCN: off for `n_tokens > 1`, on for single-token decode) | Selects upstream's fused GDN prologue instance (q/k norm + beta sigmoid + gate softplus in `gated_delta_net_cuda`). The gfx906 instance is 2.2x the plain kernel, so prefill keeps the separate ops and the fork's norm-pair/beta/gate fusions instead. See `a7d49079d`. |
| `GGML_CUDA_REPACK_Q2_0` / `_Q2_K` | ON for GCN since `411832eda` (`0` opts out) | 2-bit repack: payload stays at 2 bits, planes split into quant + `d` (Q2_0) or quant + `sc\\|m` + `d\\|dmin` (Q2_K). Decode-only win (tg128 +67.7% on Ternary-Bonsai 27B Q2_0), prefill is at parity with the stock path |
| `GGML_CUDA_NO_Q2_NC=1` | unset (batched kernel on) | Q2_0/Q2_K batched decode back to the per-column loop for the A/B |
| `GGML_CUDA_Q2_LPR` / `GGML_CUDA_Q2_ROWS` | auto (`32`/`16`/`64` by row length) / `2` | Q2 matvec lanes per row and rows per lane; `LPR=32` with `ROWS=2` is the model-level best (`55f099a79`, `56481b03d`) |
| `GGML_CUDA_REPACK_Q4_0=1` / `GGML_CUDA_REPACK_IQ=1` | ON (0 opts out) | Q4_0 / IQ4_NL / IQ4_XS / IQ3_S repack, 2D weights only (`7f70fff53` port) |
| `GGML_CUDA_Q3K_RELABEL=1` | ON (0 keeps 3-bit kernels) | Q3_K stored/computed as Q6_K planes (exact) |
| `GGML_CUDA_NO_MMQ_NARROW=1` | unset | Restore 64-wide MMQ token tile for <=48 columns |
| `GGML_CUDA_NO_KQ_NC=1` | unset | KQ/nibble 2..16-col matvec back to MMQ/LEVER path |
| `GGML_CUDA_NO_MOE_DEDUP=1` | unset | Few-token MoE expert-dedup GLU off |
| `GGML_CUDA_GCN_F32_GEMM=1` | unset (hipblas is the default) | Use the hand-written GCN F32 GEMM instead of hipblas |
| `GGML_CUDA_NO_F32_SPLITK=1` | unset | Skinny F32 GEMM split-K off (only with `GGML_CUDA_GCN_F32_GEMM=1`) |
| `GGML_CUDA_NO_TOPK_RANK=1` | unset | 256/512-expert rank top-k off |
| `GGML_CUDA_NO_ADD_NORM_FUSION=1` | unset | Residual ADD into RMSNORM+MUL off |
| `GGML_CUDA_NO_NORM_MROPE_FUSION=1` | unset (fusion on) | RMSNORM+MUL+ROPE M-RoPE / IMRoPE modes back to separate rope + set_rows (furnace `963dc1514`) |
| `GGML_CUDA_DOWN_REDUCE_R=N` / `GGML_CUDA_Q5_1_DOWN_R=N` / `GGML_CUDA_KQ_DOWN_R=N` | 4 (0 off) | Fused down+reduce / pack kernel row groups |
| `GGML_CUDA_NO_Q8_LDS_NC` / `NO_Q8_NC_CHUNK` / `NO_Q8_MULTI_UNROLL` / `NO_Q8_GLU_UNROLL` | unset | Q8_0 staged-nc / chunk / unroll variants off |
| `GGML_CUDA_NO_Q8_LDS_ROWS=1` | unset (path on) | Q8_0 2..4-column activation-in-LDS matvec back to `_nc` (furnace `01f700b37` + `013ad9e02`) |
| `GGML_CUDA_Q8_LDS_ROWS_ROUNDS=N` | auto (1 round, 2 from 64K rows) | Force the resident-block round count of `q8_lds_rows` |
| `GGML_CUDA_NO_KQ_HOIST=1` / `GGML_CUDA_NO_Q4K_FENCE=1` | unset | KQ hoisted loads / Q4_K sched fence off |
| `GGML_CUDA_Q8_HOIST=1` (opt-in) / `GGML_CUDA_Q8_ROWU=all\|r2\|old` | unset / default rowu@6144 | Q8_0 hoist A/B; row-unrolled dispatch select |
| `GGML_CUDA_ALLREDUCE=internal\|nccl` | auto | Multi-GPU all-reduce backend choice |
| `GPU_TARGETS=gfx906` | - | HIP compile target |

Build via: `./build-llamacpp-rocm.sh` (requires `/opt/rocm-7.2.4`).

---

## What Needs Upstream Attention

| Area | Status | Next step |
|------|--------|-----------|
| `ssm_conv_long_token_f32` OOB fix | Upstream bug (#20128), cherry-picked here; should be PR'd if not already | Check `upstream/master` - if missing, open PR with `e95f70b60` diff |
| `ggml_cuda_set_device` fix | Upstream #21140/#18313, already merged upstream via other PRs - verify not needed after rebase | Drop on next merge-base bump if upstream contains it |
| `FATTN` mask `s31` fix | Upstream bug (mask stride vs sequence-split slice), fixed here `2b620d7b9` | PR upstream if still missing - see `fattn-vec.cuh:111` |
| gfx906 packed-byte subtraction | Upstream merged PR #29478 (`__vsub4` + VMEM sched barrier) - the fork port `d87a4cd04` was dropped in the 2026-10-19 rebase | Nothing left to port |
| `MUL_MAT` `J_max`/`NVFP4` padding | Upstream bug (stream-k tail overread). Upstream reworked the padding (`src1_q8_1_padding` + `J_best`) and kept the `NVFP4` `y_scale` `+128` guard, so the fork hunk was dropped in the 2026-10-19 rebase | Nothing left to port - re-check at the next rebase |
| `HIP` graph `hipGraphExecUpdate` kernel guard | HIP bug (launch-bounds not validated on func change) | Keep; consider upstreaming `common.cuh:1411` + `ggml-cuda.cu:2676` |
| Repack buffer type | Fork-only; invasive (~2.5k LOC). Upstreaming would need feature-flag review | Keep fork-local, rebase-friendly, avoid touching hot paths when gated off |
| FATTN GCN clamp | Fork-only; dropped 2026-11-08 (was dead code on every fork base, see FATTN Decode Attention) | Done - file matches `origin/master`; nothing left to port or validate |
| GDN prologue fusion on non-MMA devices | Upstream fuses q/k norm + beta sigmoid + gate softplus into `gated_delta_net_cuda`; on gfx906 that instance is 2.2x the plain kernel (60 vs 44 VGPR) | Report upstream if a non-MMA device matters there; the fork keeps it off the multi-token path (`a7d49079d`) |
| FATTN GCN native `q8_0` tile | Fork-only; GCN 64KB LDS compact vs `f16` shadow | Keep; `GGML_USE_HIP` gated, validated via `ggml_cuda_fattn_use_native_tile` probe |
| Vega20 MMQ table | Derived from RDNA2 occupancy 1; `Q6_K I=64 occ2` after `2b620d7b9` (`+4.2%` PP) | Keep; upstream MMQ tables live in `mmq.cuh` and change often - rebase conflict expected |
| DPP warp reductions | GCN-only `#ifdef`; no CDNA/RDNA impact | Keep; re-check if upstream refactors `common.cuh` reductions |
| `MoE` weighted-reduction empty-tail | Fixed here `5a2255fcc` (node-walk bounds + zero-token alloc deps, ported from mx-llama.cpp `ef7246cd9`) | Check if upstream still walks past `n_nodes` on empty last-layer chains; PR if missing - see `ggml-cuda.cu:3968` |
| FATTN quantized-KV decode at batch=1 | On GCN (and by the same dispatch shape on CUDA), nc=1 with quantized K/V always runs `fattn-vec` with `cols_per_block=1`: the per-(q-head, chunk) kernel re-does V dequant + P.V FMA per q head. Loads are L2-absorbed; the VALU work is not. Measured 2026-11-08, see "FATTN Decode Attention" below | Both grouped routes falsified 2026-11-08 (head-grouped VEC 2-3x worse; grouped native tile 1409/2288/2852). The gap is wave-count-bound, not op-count-bound; leave it, or revisit with a new kernel geometry |

---

## Rebase / Merge Checklist

1. Update `origin/master` (or `upstream/master`):
   ```bash
   git fetch origin
   git rev-list --count 9aeaa889c..origin/master   # how many upstream commits since base
   ```
2. Rebase fork branch:
   ```bash
   git branch backup/mi50-pre-rebase-$(date +%Y%m%d)   # keep the old HEAD reachable
   git checkout gfx906/mi50-optimization
   git rebase origin/master   # or `git rebase upstream/master` then `git push --force-with-lease origin gfx906/mi50-optimization`
   ```
    Expected conflicts: `ggml-cuda.cu` and `fusion.cu` (every fork fusion hook, upstream keeps moving
    them), `fattn-tile.cuh`/`fattn-vec.cuh`/`fattn.cu` (native q8_0/q4_0 and kv_rows), `norm.cu`
    (GCN fused paths), `mmq-config-gcn.cuh`, `mmq.cu`, `topk-moe.cu`, `top-k.cu`, `rope.cu`,
    `common.cuh`, `graph.cuh` (graph structs), `repack-gcn.cu` (buft iface), `ssm-conv.cu`,
    `llama-graph.cpp`/`llama-memory-recurrent.*` (rollback snapshots).
3. Verify no silent behavior change when repack is off (`GGML_CUDA_REPACK=0` PPL vs upstream) and when `GGML_CUDA_FATTN_PATH=force_convert` matches non-native path.
4. Bump **Base / merge-base** and **Commits ahead** in this doc.
5. Update **File-level Impact** (`git diff --shortstat origin/master..HEAD`) and this checklist if upstream adds new files (e.g., `fattn.cu` tile changes).
6. Re-run `./build-llamacpp-rocm.sh` and `test-backend-ops` (`-o MUL_MAT`, `-o RMS_NORM`, `-o TOPK`) on `gfx906` before pushing.

---

## Branch Topology

```
upstream/master (ggml-org)  ──────────────────────►  9aeaa889c  (2026-12-10, current base)
origin/master (this repo)      ──────────────────────►  9aeaa889c  (synced, no fork commits)
origin/gfx906/mi50-optimization  ─── 616c931e4 ──► d637b199c  (published tip, pre-2026-12-10-rebase, needs force-push)
backup/mi50-pre-rebase-20261018  ─── 4364bf723 ──► 87f850290  (older pre-rebase backup)
backup/mi50-pre-rebase-20261108  ─── 7951f601e ──► 270fc1275  (tip before the 2026-11-08 rebase)
backup/mi50-pre-rebase-20261130  ─── a691b2345 ──► b47b1cb38  (tip before the 2026-11-30 rebase)
backup/mi50-pre-rebase-20261210  ─── 616c931e4 ──► 4a0fa3f06  (tip before the 2026-12-10 rebase)
local gfx906/mi50-optimization   ─── 9aeaa889c ──► 139 commits
```

---

## Links & References

- Upstream issues/PRs cited: `#20024`, `#20128`, `#21140`, `#21383`, `#28330`, `#28667`, s390x repack.
- Ported from: `https://github.com/milpster/gfx906-llama-cpp` (`d14628d04` `q8_0-native`, `eaca6d43` `mixed`, `7cfc00904` dispatch, `923a9661d` wip, `42fc61855` `fattn-vec`+graph, `cd97aeae0` `Q6_K`, `469de3c3d` `MMQ OOB`, `91259ac30` probe) -> local `2b620d7b9`.
- Related files: see the File-level Impact table above.

---

## Turbo High-Value Ports (2026-09-10, `a1bc8adc6`)

From `arte-fact/llamacpp-gfx-906-turbo` (`gfx906/` 29-file W64 kernels). Landed: `add-id` `float4`
vec4 + contiguous fast path (`add-id.cu`), `rope_yarn` `__sincosf`+`__logf` on GCN (`rope.cu`),
`vecdotq` fast `b1/b2` memcpy + MXFP4 `v_perm` LUT. Deferred: turbo asm `quantize_mmq_q8_1`
(high-risk, low gain), `mmvq` warp-coop, `mmq` vectorize/prefetch, `sgemm/mmf`, `fattn-q8` tile
(the native FATTN tile later landed a better version). Bench Qwen3.5-9B UD-Q4_K_XL pp512/tg128
neutral, and Ling-3.0-tiny Q8_0 MoE shows the add-id/vecdotq gains (pp 2076.98 -> 2082.00,
tg 109.93 -> 110.83). Dense Q4_K shows no gain (dual/v8/FA v3 target GPTQ+head_dim 256, not
Q4_K).

## mi50grad Single-GPU Ports (2026-09-10, staged)

From the `mi50grad/` standalone HIP stack; multi-GPU (kernel P2P AR, deferred AR, fused GEMV+AR)
excluded per request. Landed: `rms_norm_f32_gfx906<256/1024>` - `float4` 4x per thread + DPP
`block_reduce` + `rsqrtf` (`norm.cu`, gate `GCN && ncols%4==0`). Compiled but gated-inactive in
`gfx906-mi50-opts.cuh` (GCN-only, kept by `ggml_cuda_mi50_force_link()` in `ggml_cuda_init()`;
an earlier gate-only build had the kernels DCE'd - fix `05526fce6`): `mi50_gemv_dual_fused_4x`,
`mi50_gemv_v8_coop`, `mi50_flash_attn_256_v3_prefill` target GPTQ dequant-dot + head_dim 256
prefill and need Q4_K repack gate+up wiring. `FUTURE_RESEARCH.md`: `v_dot8`, fused QKV deferred.

## Fused RMSNorm+MUL GCN (2026-09-11, `2817c3c0d`)

`rms_norm_f32_gfx906_fused<256/1024,do_add>` (`norm.cu:338`): 4x `float4` `x` loads, broadcast
`mul/add` fastdiv, DPP `block_reduce`, `rsqrtf` - one launch instead of `rms_norm` +
`k_bin_bcast`/`scale_f32`. Gate `GCN && ncols%4==0 && ncols<8192` in `rms_norm_mul_f32_cuda`;
`test-backend-ops -o RMS_NORM` 51/51 OK. Bench: Merged 1.9B BF16 pp 1174 -> 1179, tg 93.2 -> 93.6
(neutral). A F16/BF16 repack prototype (`GGML_CUDA_REPACK_F16/BF16`, q8-quantized matvec) was much
slower on 0.8B BF16 (pp 2995 -> ~900; rocBLAS Hgemm already optimal, quant overhead) and was
reverted - bf16 later landed correctly as `d2685bff2` (stored as f16, no quant step). `.gitignore`
carries `results.*` / rocprof traces.

## GCN Native FATTN q8_0 Tile + HIP Graph + MMQ (2026-09-13, `2b620d7b9`, ported from `milpster/gfx906-llama-cpp`)

Ported from `https://github.com/milpster/gfx906-llama-cpp` (`d14628d04`, `eaca6d43`, `7cfc00904`,
`923a9661d`, `42fc61855`, `cd97aeae0`, `469de3c3d`, `91259ac30`), adapted to `311d4211b`,
HIP/GCN-only. Four areas (detail: change-log row 21 + the commit body):

- `FATTN` native q8_0 KV tile: `fattn-common.cuh:6` auto decision (`GGML_CUDA_FATTN_PATH=auto |
  force_convert | force_native`, 20% free-mem headroom per device, re-checked when KV grows),
  `fattn-tile.cuh:6` q8_0 K/V loaders (once-per-block dequant, no `f16` shadow materialization),
  16-wide narrow tile for Q<=16 verify batches, `256/256/16` occupancy 3. Default `auto` keeps the
  `f16` convert while the shadow fits and switches to the native tile at deep KV.
- `fattn-tile.cuh:293` SW double-buffer prefetch hides ~31% LDS wait; `fattn-vec.cuh:111` mask
  stride `nb31/2` fix for sequence-split slices (upstream still open - see Upstream Attention).
- HIP graph kernel-func guard `common.cuh:1411` + `ggml-cuda.cu:2676`: `hipGraphExecUpdate` does not
  validate `launch_bounds` on a function change, so a MUL_MAT_ID quantize-kernel swap (128 vs 32)
  replayed UB; the guard compares kernel-func sets and re-instantiates on change.
- `mmq-config-vega.cuh` `Q6_K` retune `I=64 occ2` (+4.2% PP) and `mmq.cu`/`mmq.cuh` `J_max`/NVFP4
  `+128` tail padding (padding since superseded upstream).
- Table merged into `mmq-config-gcn.cuh` (2026-11-27): the Vega-only rows are gone and the five
  types carry bench-swept rows (see `bench/mmq/RESULTS.md`); `J > 64` keeps the generic GCN rows.
  Non-repacked MMQ `q4_K` GEMM (n=512, m=4096, k=14336) 7431 -> 5137 us, ffn shape 5444 -> 3558 us;
  model pp unchanged because prefill runs the repacked GEMM. Note `K_vram` must stay at
  `MMQ_ITER_K`: larger values skip K work silently (checksum-proven).

## Furnace gfx906-perf Generic-Opt Ports (2026-10-01, donor `905021dba`; 2026-10-05, donor `fc353a5ac`)

Source: `/home/otis/Dokumente/Build/llamacpp-gfx906-furnace` branch `gfx906-perf`; author sixvolts
<rigel@sixvolts.org> with `Co-Authored-By: Claude` (Opus 4.8 / Fable 5.1 / Opus 5.5, see commit
trailers). Cherry-picked with original authorship preserved; every Commit Inventory row from
`73d46a563` through `5e601af03` carries its donor SHA and adaptation notes, so no per-port table
is repeated here.

Coverage by area: repack tiling and kernels (Q3_K relabel, Q4_K GLU/fence/hoist, Q5_K/Q5_1/Q8_0/
Q4_0/IQ repack and matvec/mmq variants), dispatch (2-16-column matvecs incl. the LDS-staged
`lds_rows`/`lds_nc` kernels, sibling-matvec grouping, small-batch paths to 16 tokens, per-graph
activation cache), MoE (route cache, expert dedup, decode chain down+reduce), F32 (GEMM variants,
row matvecs), fusion (residual add/norm, GLU, shared-expert SIGMOID tail), and single kernels
(concat dim-0 transpose, get_rows short-row packing, radix top-k, topk-moe DPP moves).

Port filter (excluded): multigpu (`TurboPrefill`, `NO_PEER_COPY`, layer-split), server bits
(`300fdfe3b`, `47f6e5b8a`), tests-only shapes (`746887a5c`), `QSA`/sparse/`hc`/`dsv4`/GDN/qwen4exp/
`MTP` arch (no local base; qwen4exp deferred per request), build switches, bounce fix, redundant
(`b3c18e502`, `2ffa92b3c`).

Validation (2026-10-05, 1x MI50): full clean build; `test-backend-ops -o MUL_MAT` (all repack types
incl. Q4_0/IQ + narrow tiles) / `-o RMS_NORM` / `-o TOPK` / `-o ADD` all `OK`; `llama-bench` 9B
`-p32 -n16` runs (`pp32 ~385`, `tg16 ~77`); the 2026-10-19 rebase validation re-ran the full
2450/2450 `MUL_MAT` matrix.

## Furnace gfx906-perf Ports, Round 2 (2026-11-05, donor `4f30c1bda`)

Source: `/home/otis/Dokumente/Build/llamacpp-gfx906-furnace` branch `gfx906-perf` at `4f30c1bda` (2026-11-01). Author `sixvolts <rigel@sixvolts.org>` (`01f700b37`, `013ad9e02`, `5ab3eaa4a`, `963dc1514`, `0c63b6968`) with `Co-Authored-By: Claude Opus 5.5`; `Nik <69503704+nik343@users.noreply.github.com>` (`9a548180e`) with `Co-authored-by: Codex`. Manual ports credit the source commit in code comments and commit body.

| Local | Furnace | Change | Status |
|-------|---------|--------|--------|
| `2ba96ded4` | - | `ggml_cuda_mul_mat_repacked_multi` quantized only one activation column (`ne1 = 1`), so repack Q8_0 at ubatch 2..16 produced garbage. Use `repack_quantize_x` as the donor does. | Fork fix |
| `3b56169f8` | `01f700b37` + `013ad9e02` | Q8_0 2..4-column matvec with the activation in LDS; grid in whole rounds of resident blocks (`GGML_CUDA_NO_Q8_LDS_ROWS`, `GGML_CUDA_Q8_LDS_ROWS_ROUNDS`). `unary.cu` gate hunk not applicable (no `add_unary_mul`). | Ported |
| `01a6f0ce6` | `5ab3eaa4a` | Deterministic radix top-k: per-chunk count/gather, column-order ties. | Ported |
| `ed4f655a6` | `9a548180e` + `0c63b6968` | Per-type GCN K-quant repack switches (`GGML_CUDA_REPACK_Q3_K` / `_Q4_K` / `_Q5_K` / `_Q6_K`) and `repack_env_enabled()` (`off` / `false` / `no`). | Ported |
| `1e2bfa436` | `963dc1514` | RMS_NORM + MUL + ROPE fusion for M-RoPE / IMRoPE (`GGML_CUDA_NO_NORM_MROPE_FUSION`) plus the f16 store rounding fix; new `RMS_NORM_MUL_ROPE` IMRoPE/M-RoPE cases. | Ported, adapted to the sample/channel grid clamping |

Excluded: `0eb61b009` (batch embd view; targets MTP-specific copy overhead, fork has newer `llama_batch_ext` / mixed-batch code), `77eda3529` (GDN/MTP verify fusion, model-specific), `ed263812e` (needs `rms_norm_scale2`, absent). Model-specific Qwen/QSA/GDN/MTP work excluded per the donor criteria.

Validation (2026-11-05, 1x MI50 gfx906, ROCm 7.2.4, `Spark-X2.6-4B-Q8_0`):

- `test-backend-ops -b ROCm0`: `TOP_K` 533/533 (incl. tied keys), `ROPE` 450/450, `RMS_NORM_MUL_ROPE` 240/240 (incl. IMRoPE/M-RoPE, full and 64-dim rotary, with and without SET_ROWS).
- `llama-perplexity` wikitext-2 ch512, ub4: LDS rows, `q8_lds_nc` and per-column fallback give identical chunk PPL (38.9503, 24.4469, 19.7742, 20.9448). `GGML_CUDA_REPACK=off` and `GGML_CUDA_REPACK_Q8_0=off` match the stock path exactly.
- `llama-bench -p512 -n128 -r3`: repack off pp512 `1347.67`, tg128 `112.83`; Q8_0 repack on pp512 `2113.85`, tg128 `119.60`.
- `llama-batched-bench -npp 128 -ntg 128 -ub 512`, TG t/s with `GGML_CUDA_NO_Q8_LDS_ROWS=1` -> on: B=2 `169.95` -> `199.24` (+17.2%), B=3 `231.53` -> `262.74` (+13.5%), B=4 `254.71` -> `295.09` (+15.9%). B=1 unchanged within run noise.
- `llama-bench` defaults, commit `c68bd0d45`, `-ngl 99 -p512 -n128 -r5`: `Qwen3.5-0.8B BF16` pp512 `4785.28 ± 330.75`, tg128 `194.60 ± 0.88` (2026-10-19 ref `4767.3` / `190.4`, +0.4% / +2.2%); `Qwen3.5-9B UD-Q4_K_XL` pp512 `974.42 ± 14.91`, tg128 `83.75 ± 0.43` (2026-10-19 ref `963.0` / `83.2`, +1.2% / +0.7%). M-RoPE fusion A/B on the 9B (tg128, `-p16 -r3`): `GGML_CUDA_NO_NORM_MROPE_FUSION=1` `83.16 ± 0.85` vs default `84.16 ± 0.30` (~+1%). No regression on either Qwen model.
- Q8_0 / Q5_1 repack default-on (`961362c5c`): `Spark-X2.6-4B-Q8_0` `llama-bench` with no env pp512 `2127.86 ± 50.99`, tg128 `118.96 ± 0.51` = the repack-on reference above; `llama-perplexity` wikitext-2 ch512 ub4 `--chunks 2` PPL `24.5763` matches the repack-on chunk values; `test-backend-ops -o MUL_MAT` all `OK`. `Qwen3.5-9B` (its Q8_0 tensors now repack): pp512 `997.70 ± 23.03`, tg128 `83.02 ± 0.37` vs `974.42` / `83.75` with Q8_0 off (prefill +2.4%, tg within noise).

---

## BF16 -> F16 Upload Conversion Repack (2026-11-05, committed `d2685bff2`)

Design: gfx906 has no bf16 compute, so the stock path dequantizes bf16 weights to f32 and runs Sgemm at half the
packed-f16 rate. 2D MUL_MAT BF16 weights are stored in the repack buffer as f16 instead: `set_tensor` converts
bf16 -> f16 row-major (`repack_bf16_as_f16_host`, same 2 bytes, no interleave) and `ggml_cuda_mul_mat` relabels
the tensor BF16 -> F16 so the stock f16 mmvf/Hgemm path runs. Opt-outs: `GGML_CUDA_REPACK_BF16=off` and
`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` (that env would read the f16 bits as bf16). Committed as
`d2685bff2`: `repack-gcn.cu` +21 (`nbytes`/`supported`/`set_tensor` cases), `ggml-cuda.cu` +31/-3
(relabel + `REPACK_BF16_DEBUG` dispatch prints).

Bench (1xMI50, ROCm 7.2.4, `llama-bench -p512 -n128 -r3`, Qwen3.5-0.8B BF16):
| run | pp512 | tg128 |
|---|---|---|
| repack bf16 ON | 5808 ± 1453 | 173.1 ± 6.4 |
| repack bf16 OFF (stock) | 4384 ± 766 | 171.7 ± 1.5 |

pp +30-35% (matches the +33% cited in the commit comment); tg neutral. tg drifts 173 -> 197 t/s between sessions
(clock noise ~±12%), so treat single-run tg deltas as noise. PPL wikitext ch1 c1024: ON 7.8480 vs OFF 7.8239
(bf16 -> f16 mantissa truncation; within the ±1.03 error bar, re-check on a target eval before trusting exactness).

### Crash: frame-resident relabelled tensor (fixed 2026-11-05 - pattern to remember)

First WIP build segfaulted on every run: `ggml_backend_buffer_get_usage(buffer=0x4)` from the
`bad_padding_clear` line in `ggml_cuda_mul_mat`. Forensics (gdb + hardware watchpoint): the
frame-resident `ggml_tensor f16_weights = *src0;` stack copy never materialized - HIP clang 20
(-O2 host compile) does not reliably store a large frame struct whose address escapes, so `src0`
kept pointing at stale junk a shallower call had left at the same stack depth
(`get_rows_switch_src0_type` had written `0x4`-looking garbage there). A debug printf flipping the
outcome 5/5 crash -> 5/5 pass marked the whole thing as codegen-sensitive == looked
nondeterministic.

Fix: the relabelled tensor is now `static thread_local` inside `ggml_cuda_mul_mat` (stable address,
per backend thread). Validated: 5/5 runs + 4-chunk PPL clean, `llama-batched-bench` clean,
2450/2450 `MUL_MAT`.

Rule for future ports: never put a `ggml_tensor` copy on the call frame when a pointer to it is
passed to another function - use `static thread_local`, heap, or mutate/restore in place. The same
pattern still exists for `dst_vec` (transposed F32 vector path) and `src0_chunk`/`dst_chunk`
(cublas chunked convert) in `ggml_cuda_mul_mat`; if a crash shows up with `buffer=<small int>`
garbage or an empty tensor name from one of these copies, treat it as this bug first. Repro:

    gdb -ex "break ggml_backend_buffer_get_usage" -ex "cond 1 buffer < 0x10000"
    # then dump the stack around src0; a hardware watchpoint armed at ggml_cuda_op_get_rows
    # (first graph op at the same depth) shows whether the copy ever stored

---

## ISA Notes + Kernel Register Audit (2026-11-06, `2aa788490`)

`MI50_ISA_OPTIMIZATION_NOTES.md` (committed) distills the "Vega" 7nm ISA doc and the verified
MI50 hardware config; `amdgcn-audit.py` (committed) reads per-kernel VGPR/SGPR/LDS and spill
counts from the HIP code-object metadata inside the built `.o` files - no ROCm tooling or GPU
needed, occupancy math `min(10, 1024/VGPR, 800/SGPR)` + `floor(64 KiB / LDS_per_wg)`.

Audit findings (notes sec. 11): `flash_attn_tile` dkq128/J>=8 spills ~900 dword (J<=4: 5-12);
`gcn_f32_matvec_rows_multi_nc<7..16>` V256 + spill up to 394; `rms_norm_mul_rope` SGPR 100 +
spill 15-20; `lds_nc<6>/<8>` occupancy co-bound by LDS (6912/9212 B), so VGPR-only shaving was
a dead end.

### lds_nc column-group + rope SGPR slim: committed `ffc7e39c1`, validated 2026-11-06

Both changes are output-preserving restructures. The in-tree `libggml-hip` was built after the
edits (library 17:44 vs sources 17:38), so every run below includes them; no separate rebuild or
`amdgcn-audit.py` re-audit was done - run the two audit commands in notes sec. 12 to confirm
the register/LDS expectations.

| File | Change | Result |
|---|---|---|
| `repack-gcn.cu` | `lds_nc` column groups of 4 for NC = 6..8 (LDS 6912/9216 -> 4608 B, live acc 16; NC <= 5 single-pass unchanged). Per (row, column) K order unchanged - bit-identical; pass 2 re-reads weight halves as L2 hits | validated: batched-bench B=8 TG `326.3-328.0` vs per-column fallback `254-268` (+22%); B=2..4 match the recorded refs within noise; B=6 dips (`~271-275`: group 4+2 leaves 25% dead slots, below B=4's `295`) - pack concurrent slots to multiples of 4, best 8 |
| `rope.cu` | `rms_norm_mul_rope`: x/mul/dst strides -> i32 (2^31-element asserts in the fused entry), per-channel mul dims -> plain `%` (per-element fastdiv kept). Bit-identical | validated: 0.8B BF16 tg128 `197.65 +/- 0.91` on vs `195.95 +/- 0.93` fusion-off (+0.9%); 48-token greedy text identical; SGPR audit still pending |

Validation (2026-11-06, 1x MI50 gfx906, ROCm 7.2.4, build `2aa788490` + WIP):

- `test-backend-ops -o MUL_MAT` 240/240 OK; `-o RMS_NORM_MUL_ROPE` OK.
- `Spark-X2.6-4B-Q8_0` wikitext `-c 512 --chunks 4`: chunk PPL bit-identical across rope fusion
  on/off (`GGML_CUDA_NO_NORM_MROPE_FUSION`), staged vs per-column fallback (`GGML_CUDA_NO_Q8_LDS_NC`
  / `GGML_CUDA_NO_Q8_LDS_ROWS`), and `-b 512` (n_seq=1) vs `-b 2048` (n_seq=4): `39.2040, 24.5763,
  19.8034, 20.9564`. The pooled `--chunks 2` ref `24.5763` from `e80a06d39` reproduces bit-exactly.
- The old 4-chunk list (`38.9503, 24.4469, 19.7742, 20.9448`) is not digit-exact anymore: the
  perplexity tool's Final/pooling semantics changed since the 2026-11-05 validation ("Final
  estimate" now prints the last chunk's value) - tooling artifact, not a WIP signal (all
  invariance toggles on this build are bit-identical).
- `llama-bench -ngl 99 -p512 -n128 -r5`: `Spark-X2.6-4B-Q8_0` pp512 `2165.48 +/- 39.63` / tg128
  `120.93 +/- 1.46` (recorded `2127.86 +/- 50.99` / `118.96 +/- 0.51`); `Qwen3.5-0.8B-BF16` pp512
  `6516.33 +/- 501.34` (vs `4785.28 +/- 330.75`; the prefill jump is the committed bf16 repack, not
  this WIP), tg128 `197.65 +/- 0.91` (vs `194.60`).
- `llama-batched-bench -npp 128 -ntg 128 -ub 512 -c 4096` TG t/s: B2 `200.37` (ref `199.24`), B3
  `266.64` (ref `262.74`), B4 `295.65` (ref `295.09`); new: B6 `271-275`, B7 `280-305`, B8
  `326.3-328.0`. `GGML_CUDA_NO_Q8_LDS_NC=1` (per-column fallback): B6 `265-266`, B7 `262-266`,
  B8 `254-268`.
- Open: B=6/7 vs the pre-WIP single-pass `lds_nc<6>/<7>` needs a pre-WIP `.so` A/B (rebuild
  declined); the env-fallback numbers above are the available bound. Also seen while benching:
  `llama-batched-bench` OOMs unless `-c` is pinned (default context allocates ~36 GB at N_KV for
  8 sequences), and `GFXPROF=1` aborts in `llama-cli` (pre-existing tooling issue, untouched).

## GDN and attention shares (2026-11-08, same Pro VII pass, qwen35 + one dense model)

Method note: the GDN op was invisible to `GFXPROF=1` tables because the fused-node walker
(`ggml-cuda.cu` gated_delta_net + state-cpy fused into one launch) evaluates outside the per-node
loop the profiler hooks. A temporary event-timed hook around `ggml_cuda_op_gated_delta_net_fused_cache`
(measured, then reverted) closed the blind spot. Fused-op defaults confirmed at
`llama-context.cpp:348-350` (`fused_gdn_ar/ch = true`), in-graph via a 3-line trace (measured,
reverted): prefill nt=512 and decode nt=1 both take `build_delta_net_fused`.

Share table (serialized GPU ms, nograph; GDN op includes its fused state-cpy):

| op | qwen35 pp4096 | qwen35 decode d4K | qwen35 decode d8K |
|---|---:|---:|---:|
| GATED_DELTA_NET+cpy (fused) | 188.7 ms = 4.4% | 418 us/tok = 3.6% | 358 us/tok = 3.3% |
| FLASH_ATTN_EXT (8 full-attn layers) | 195.8 ms = 4.6% | 556 us/tok = 4.8% | 688 us/tok = 6.4% |
| dense-model FLASH_ATTN_EXT (`Spark-X2.6-4B` pp4096) | 509.3 ms = 23.8% | - | - |
| rest (repaked matvecs, MoE, glue) | ~91% | ~91.6% | ~90% |

Consequences:

- GDN recurrence tuning is a dead end on this base: the upstream fused op plus the fused-cache
  path already run the recurrence at 3.3-4.4% of GPU time on the GDN-hybrid flagships. A 2x
  better GDN kernel would move the wall by ~2%. GDN decode is depth-invariant (linear attention),
  as expected. `solve_tri` is cold: only the non-fused chunking branch uses it, which nothing
  takes at these defaults.
- Attention-side work is dense-model-weighted: the tile prefill inefficiency (5.8% of `v_dot2`
  peak, FATTN section above) costs ~24% of pp GPU time on dense models but only ~4.6% on the
  GDN-hybrid; quantized-KV decode GQA grouping matters 21-25% on dense models (FATTN Decode
  Attention) vs <7% on the hybrid. Both candidates pay only where full-attention layers
  dominate, i.e. for dense-architecture targets.

---

## HIP Fast Math + F32 GEMM ldc Fix (2026-11-09, applied and validated)

### HIP fast math: off -> on

Upstream history: `-ffast-math` HIP (#23862) + `-fno-finite-math-only` (#25373), disabled (#25495); then `-funsafe-math-optimizations` (#24668), removed in #26696 because its implied `-fassociative-math` reorders FP reductions and flipped greedy argmax on RDNA3.5. Base `a691b2345` ships HIP fast math off (the CUDA branch of `ggml/src/ggml-cuda/CMakeLists.txt` keeps its own `-use_fast_math`).

Applied to `ggml/src/ggml-hip/CMakeLists.txt` (same hunk as the recent PR, comment included):

```
-funsafe-math-optimizations -fno-associative-math -fno-math-errno -fno-rounding-math -fgpu-flush-denormals-to-zero -fsigned-zeros -fgpu-approx-transcendentals
```

Verified offline with the ROCm 7.2.4 clang 22 cross-compile for gfx906 (no GPU execution):

| Check | Result |
|---|---|
| expf lowering | ~20-inst OCML polynomial + clamps -> 2 insts: `v_mul_f32` (x*log2e) + `v_exp_f32` |
| tanhf / silu / rsqrtf / 1/x | brev/bfi 2-inst form / bare `v_rsq_f32` / `v_rcp_f32` (was `v_div_scale` Newton chain) |
| mixed test kernel body | 121 -> 77 instrs (`-funsafe-math` alone: 94; the 94->77 step is `-fgpu-flush-denormals-to-zero`) |
| `-fgpu-approx-transcendentals` alone | inert (implied by `-funsafe-math-optimizations`, kept for symmetry with the PR) |
| IR `reassoc` | `unsafe` alone: 2 -> with `-fno-associative-math`: 0 (the #26696 regression class is off) |
| IR `nsz` | `unsafe` alone: 2 -> with `-fsigned-zeros`: 0 |
| FMA contraction | still fast (8/8 `v_fma` in a serial MAD loop preserved) |
| finite-math | stays off (`-ffinite-math-only` not enabled) -> INFINITY masking in SOFT_MAX/FATTN safe |
| FP mode metadata | `float_denorm_mode_32` 3 -> 0 (FTZ f32 only), `round_mode` stays RN, f16/f64 denorm mode unchanged |

Ops affected: silu/GLU MoE gate (expf), SOFT_MAX + FATTN softmax (expf per KQ element), logit-softcap tanhf, rms-style rsqrtf (`norm.cu` already called it explicitly). dp4a/integer repack+MMQ paths and hipblas are untouched. `ggml-hip` rebuilt clean with the flags on 2026-11-09 (fattn-tile q8 spill counts unchanged, see audit below).

Runtime validation (this host, Radeon Pro VII 16 GB, ROCm 7.2.4, r=3, same host+session A/B vs a second build dir `build-nofm` with the flag set removed; keep that dir around until the round is closed):

- `test-backend-ops -b ROCm0 -o SOFT_MAX -o UNARY -o FLASH_ATTN_EXT -o RMS_NORM -o RMS_NORM_MUL_ROPE`: 288/288 OK.
- `Qwen3.5-9B UD-Q4_K_XL`: no-fast-math pp512 `1016.25 +/- 9.47` / tg128 `84.26 +/- 0.02` vs fast-math pp512 `1013.23 +/- 11.16` / tg128 `84.31 +/- 0.01` - neutral (the pre-fast-math recorded refs of 987.92/83.06 are from the MI50 box, cross-machine; on this host the delta is noise).
- `Qwen3.5-0.8B BF16`: pp512 `6566.97 +/- 575.47` / tg128 `199.00 +/- 0.56` vs `6565.81 +/- 592.93` / `198.89 +/- 0.35` - identical within noise.
- PPL (9B, wikitext, c 1024, 2 chunks): fast-math `6.2945` vs recorded repack-on `6.3304` / repack-off `6.3036` (different host + approx-transcendental kernels; within the +/- 0.49 error bar, no regression signal).

Interpretation: flags behave exactly as the PR claims on gfx906, numerics gate passes, but both bench models under-represent the affected kernels (repacked MMQ/hipblas prefill, small expf share) so end-to-end is neutral. Kept for CUDA parity and for the expf/silu-heavy paths the bench models do not cover (Ling-type MoE GLU decode, softcap models, FATTN q8 tile softmax). Worth a GFXPROF per-op A/B on a GLU-heavy MoE model before judging it done.

### GCN GEMM ldc fix for chunked dst (build-validated 2026-11-09; PPL check pending)

Fork-latent bug, env-gated (`GGML_CUDA_GCN_F32_GEMM=1` + `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` + F16/BF16 weights whose F32 copy exceeds 512 MiB). Upstream `#29442` (`ab09ea4c1`, 2026-10-06) added F16/BF16 -> F32 conversion chunking that calls `ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>` with a dst view (data offset one chunk, `ne[0]` = chunk rows, `nb[1]` = full row stride kept). The fork's own GCN GEMM (`41dee49df`, 2026-09-23, predates the chunking) passed `(int) ne0` as the output-stride arg to `gcn_f32_gemm_skinny` / `gcn_f32_gemm_tn_rb`: on the first chunk that equals the true stride, on later chunks every output column past the first row-block is written at the chunk stride instead of the full stride — same bug class as mx-llama.cpp `2f5cf9337` (their `chunk_src0` branch and the outer-chunk loop do not exist in this base; the fix does not map 1:1).

Fix applied in `ggml-cuda.cu`: skinny and tn_rb call sites pass `(int) ldc` (`ldc = nb1/sizeof(float)`, equals `ne0` for full tensors so unchanged there); split-K part slices stay contiguous with `ne0` (kernel calls unchanged) and `gcn_f32_splitk_reduce` gained `ne0`/`ldc` params and scatters `y[(i % ne0) + (i / ne0) * ldc]`, an identity when `ldc == ne0`. The mx commit (`2f5cf9337`) itself needs no port. Still to run: PPL on a BF16 model with a >512 MiB F32 copy and `GGML_CUDA_GCN_F32_GEMM=1` (e.g. 0.8B BF16, 1.5 GiB F32).

### Attention candidate refresh (audit on the 2026-11-09 fast-math rebuild)

Method: `amdgcn-audit.py` on the in-tree objects; cross-checked against the fattn-tile dispatch (`fattn-tile.cuh:1592` `cols_per_block = DKQ <= 128 ? 64 : 32`, `Q->ne[1] > 4` -> `flash_attn_tile<DKQ, DV, cols_per_block/ncols2, ncols2>`).

| Item | Measured (fast-math rebuild, audit re-run 2026-11-09) | Candidate |
|---|---|---|
| `flash_attn_tile` dkq128/dv128 f16 | spill-free at V128, LDS 29696 (2 WG/CU) | ok, no action |
| `flash_attn_tile` dkq128/dv128 quantized (k_q8_0 / v_q8_0 / v_q4_0) | spill 867-920 dwords at every ncols1 >= 8 geometry, unchanged by fast math: exactly the geometries the native q8 prefill/batch-decode tile dispatches for GQA r=8 (8x8) and r=4 (16x4) with cols_per_block 64; driver is `Q_k[2][cpw][cpy_ne]` + cpw=16 unroll | flag-aware config table: nthreads 512/occ1 for quantized instances at ncols >= 32 (halves cpw 16 -> 8 and the double-buffer register state); ~40-line diff, measurable via GFXPROF spill -> 0 |
| `flash_attn_tile` dkq256/dv256 quantized | spill 120-130 (cols_per_block 32 -> smaller ncols); f16 spill-free | same fix, smaller payoff (Spark dense prefill) |
| `flash_attn_tile` VKQ (P*V) phase | `__hmul2`+`__hadd2` with f16 accumulators: 1 inst per scalar madd, while the KQ phase already runs `v_dot2_f32_f16` asm (0.5 inst + f32 acc) via `ggml_cuda_mad` | transposed KQ'/V' LDS staging (k-adjacent pairs contiguous per jc and per v) would convert the VKQ loop to dot2: halves the P*V instruction count and lifts the f16 accumulator. LDS traffic equal (each element read once either way). NOT bit-identical (pairwise f32 accumulation order differs; f16 accumulator today), so needs the PPL chain. Bigger restructure, the 5.8%-of-`v_dot2`-peak item from the ISA notes; do config table first |
| `flash_attn_mask_to_KV_max<32>/<64>` | SGPR spill 108/331 (decode helper) | low priority |
| `rms_norm_mul_rope_f32` | S100 + SGPR spill 3-14 per instance (i32 slim from `ffc7e39c1` did not fully clear it, fast math does not move SGPR), occupancy 8; grid y/z clamped to 65535 so the channel/sample loops never fold away | port mx-llama.cpp `f6da2e696`: template the loop-carrying norm kernels, use a no-loop instance when the grid fits (norm family kernels in `norm.cu:17/124/332` share the pattern). Target S <= 80 (10 waves) + spill 0. Runs per decode token on M-RoPE models |

Falsified routes from 2026-11-08 remain falsified (quantized-KV decode GQA grouping, native tile at nc=1); the decode attention gap stays open per FORK_TRACKING.

## Tile GQA-Limit Experiment (2026-11-09, `GGML_CUDA_FATTN_TILE_GQA`, default reverted to grouped)

Hypothesis: upstream skips the fattn-tile GQA grouping when `Q->ne[1] > 16` on NVIDIA because "the GQA optimizations seem detrimental in some cases"; gfx906 always groups (`gqa_limit = INT_MAX`), so prefill tiles always launch grouped (`ncols2 = gqa_ratio`). The tile-GQA grouping fixes `cols_per_block` (64 for DKQ <= 128) as the total ncols regardless of ncols2, so grouping only trades K/V tile re-reads (L2-absorbed) against work-group count.

Experiment: first as an env toggle (`GGML_CUDA_FATTN_TILE_GQA=0` -> ungrouped everywhere), then folded into the dispatch. Protocol: `GGML_CUDA_DISABLE_GRAPHS=1 GFXPROF=1 llama-bench`, FA `tot_ms` on 16 pp512 FA calls, 2x interleaved runs per variant (the 2026-11-08 measurement-hygiene rule); 9B (dkq128, GQA r8, f16 KV), Pro VII.

| Phase | grouped (old default) | ungrouped | Delta |
|---|---:|---:|---|
| pp512 fill FA tot | 40.8-41.1 ms | 35.7-36.8 ms | **ungrouped -12.5%** (4/4 interleaved runs consistent) |
| end-to-end pp512 (graphs) | 999.5 +/- noise | 991.7-1009 | ~+0.5% (FA is 3.9% of the pp wall on this hybrid model) |
| decode FA d0..129 | n/a (identical dispatch) | n/a | no dispatch change: the `K->ne[1] % FATTN_KQ_STRIDE` condition blocks grouping for depths 1..255 in both the old and new defaults; the 3 interleaved pairs showing G < U (239.5-245.4 vs 252.9-260.8 ms) are session drift, not dispatch |
| 0.8B BF16 pp512 FA | 27.6-33.6 | 29.0-35.0 | unresolvable in noise (drift +/-25% swamps the ~0.3 ms/call delta at this size) |
| PPL (9B, c 1024, 2 chunks) | 6.3304 / 6.3036 refs | 6.3005 | within band, no quality shift |

pp4096 A/B (with graphs, GFXPROF per-op FA, 2x interleaved pairs per model; pp4096 also tightened the e2e sigma to +/-0.3-0.5%):

| Phase | grouped (old default) | ungrouped (beyond 16 tokens) | Verdict |
|---|---:|---:|---|
| pp4096 FA per-op, 9B (96 calls) | 317.5/318.7 ms, 2.480-2.490 ms/call | 338.2/340.0 ms, 2.642-2.656 ms/call | **ungrouped +6%** (2/2 tight pairs) |
| pp4096 FA per-op, 0.8B (96 calls) | 135.6/136.8 ms, 1.412-1.425 ms/call | 144.1/144.5 ms, 1.501-1.505 ms/call | **ungrouped +6%** (2/2 tight pairs) |
| pp4096 e2e, 9B | 991.3 +/- 0.3% mean | 989.3 +/- 0.3% | grouped +0.2% (2/3 pairs ordered, borderline) |
| pp4096 e2e, 0.8B | 6430 +/- 0.4% mean | 6374.6 +/- 0.6% | grouped +0.9% (2/3 pairs ordered) |
| pp512 fill FA (nograph) | 40.8-41.1 ms | 35.7-36.8 ms | ungrouped -12.5% (4/4; the first round's win) |

Depth explains the flip: each FA call's KV working set grows with depth; at pp512 (<=1 MB per call) the 8x K/V re-reads of the ungrouped geometry stay inside the 8 MiB L2 and the extra work-groups win (-12.5%); once the KV window crosses L2 (8.4 MB at pp4096) the re-reads pay HBM (+6%). Deep prompts are the common case, so the net is negative.

Landed decision (revert): the gfx906 dispatch is back to always-grouped (pre-experiment behavior). `GGML_CUDA_FATTN_TILE_GQA` (any set value) re-enables the `gqa_limit = 16` shape (grouped up to 16 query tokens, ungrouped `ncols2 = 1` beyond), valid only for `DV <= 256 && DKQ != 192 && DKQ != 320` (`576/320/512-DV512`/192/320 have no ungrouped site - the first landing GGML_ABORT'ed there, caught by `test-backend-ops -o FLASH_ATTN_EXT`). Validation after the revert: 9B pp4096 per-op FA 318.5 ms / 2.4887 ms/call = the grouped number; FLASH_ATTN_EXT suite all OK; `build-llamacpp-rocm.sh` clean.

Follow-up idea if ever revisited: a depth-conditional gqa_limit (ungrouped only while `K->ne[1] * DKQ * 4B * gqa_ratio` fits L2) would recover the shallow-fill win without the deep-prompt cost, for <1% pp in exchange for a dynamic dispatch rule - not taken under the simplicity bias. A dense-model (Spark dkq256) check is likewise pending with the reverted default.

## Chunked GDN Prefill: measured and rejected (2026-11-09, no code landed)

Source: mx-llama.cpp iacopPBK PR #2 (`1248e5e37`, 2026-08-08, merged into mx master) - a chunked `GATED_DELTA_NET` prefill kernel filling the TODO at `gated_delta_net.cu` (`launch_gated_delta_net`). The kernel lives at mx `ggml/src/ggml-cuda/gated_delta_net_chunk.cu/.cuh` (+331/16 lines, self-contained) plus a 15-line dispatch hook; re-applying is a drop-in (provenance header + hook at the TODO site). Not landed here.

Mechanism: one (head, sequence) block loops over CS-token chunks (CS 64, 16 for the per-feature KDA gate) with the `S_v x S_v` recurrent state in registers across the whole prefill; one launch replaces the per-token step kernel. Engages when `!keep_rs` (K == 1, standard prefill) and `n_tokens >= 2*CS` and `S_v <= 128`; covers both the non-KDA branch (Qwen GDN, glm5-next, clef, bailingmoe3) and KDA (kimi-linear/k3/k3.1). Ships a dedicated `__gfx906__` branch with DPP/`ds_swizzle` warp reduces; the only wave64-sensitive line is the final `__shfl_xor_sync(0xffffffff, r, 32, 64)` stage - validated OK on wave64 by the S_v 64/128 test shapes.

Measurement (9B qwen35 pp4096, 3x interleaved pairs, Pro VII, build f518082a3 + port):

| variant | pp4096 t/s |
|---|---:|
| chunked (as shipped, 2 warps) | 961.8-968.6 |
| chunked with 4-warp launcher | 971.02 +/- 2.23 |
| per-token step kernel (base) | 989.1-999.2 |

The chunked op runs ~315 ms vs the step kernel's 188.7 ms (+67%; e2e -3.1% consistent 3/3). The step kernel wins on CTA efficiency (4 column segments of 16 lanes each with cheap 16-lane reduces vs the chunk kernel's 2 warps x full-64-lane reduces) and its per-token costs (state round trips ~16 ms + launches ~10 ms at pp4096) are far below the gap at this shape. A 4-warps-per-CTA launcher variant recovers about a third of it but stays behind.

Quality (measured while the port was in tree, for the record if ever revived): `test-backend-ops -o GATED_DELTA_NET -o GATED_DELTA_NET_CACHE_FUSION` 43/43 OK with the chunked route engaged (chunked shapes 64/127/256/65/100/200 tokens, KDA 64/33/100, K>1 snapshots, cache fusion). PPL 9B c1024x2 chunked `4.3786 / 6.2862` vs step `4.3684 / 6.2945` (within the +/- 0.49 bar; not bit-identical by construction). Build clean via the script.

Revisit triggers: a Kimi-class model in the bench set (KDA chunk = 16 tokens, smaller S_v, possibly different CTA economics), or a future upstream/mx performance fix to the chunk kernel's column layout. Not worth keeping as an env on this card: every default-ON route regresses pp on the only models benched.

## GDN Gate Fusion: ADD -> UNARY -> MUL + folded SIGMOID (2026-11-09, committed)

Ported from furnace gfx906-perf `50798f69b` (sixvolts + Claude Opus 5.5, adapted). New `add_unary_mul_kernel<op>` + `ggml_cuda_op_add_unary_mul` in `unary.cu/.cuh` (+72) and a pattern hook in `ggml_cuda_try_fuse` (ggml-cuda.cu, +22): `softplus(alpha + dt_bias) * ssm_a` and the beta `sigmoid(beta_proj)` (when it is the next non-view node and independent) run in one launch per recurrent layer per token instead of three. Gate: `GGML_CUDA_NO_ADD_UNARY_FUSION=1`; the base `ggml_cuda_fusion_disabled()` global guard covers it too.

Adapted to the base's newer fuse checker: furnace used the legacy 4-arg `ggml_can_fuse`; this tree calls `ggml_can_fuse_subgraph(cgraph, i, 3, {ADD, UNARY, MUL}, {i+2}, 1)` (the new API asserts a non-empty `outputs` list, so the MUL is declared the keep-node; ADD/UNARY uses must confine to the subgraph).

Measurement (9B qwen35, Pro VII, 3x interleaved pairs, tg1024 + pp4096, GFXPROF nograph at n=1):

| | fusion off | fusion on |
|---|---:|---:|
| launches per decode token (GFXPROF rows) | 50 ADD + 48 UNARY | 2 ADD + 48 fused |
| serialized per-token GPU total | 131.0 | 120.9 |
| tg1024 | 82.99 mean | 84.11 mean (**+1.3%**, 3/3) |
| pp4096 | ~980.6/989.5 | ~986.5/991.5 (+0.3-0.7%, 2/2) |
| PPL 9B c1024x2 | 4.3684 / 6.2945 | **4.3684 / 6.2945 (bit-identical)** |

The beta SIGMOID fold-in is opportunistic (checks the same size, contiguity, no-data-overlap against the gate output and independence); it did not engage on qwen35-9B in this run - the win is the 3-node gate folding alone. Same-arithmetic per element, so PPL is bit-exact. `test-backend-ops -o UNARY -o ADD -o RMS_NORM -o GLU` all OK; `build-llamacpp-rocm.sh` clean.

Applies to every GATED_DELTA_NET model (qwen3.5 family, Kimi KDA, glm5-next, clef, bailingmoe3). Donor's own reference on Qwen3.5-4B: launches 745 -> 634, tg256 +6.6%.

## Fused Recurrent Conv Step (2026-11-09, committed)

Ported from furnace gfx906-perf `3a30ac2c2` + `075dbfe61` (sixvolts + Claude Opus 5.5). For the GDN conv state on decode / verify batches: GET_ROWS(conv cache) -> RESHAPE -> CONCAT(state, x^T) and the state-tail CPYs run as one launch (`conv_step_concat_f32` in `ssm-conv.cu`, +334 lines; the gather is elided - the kernel reads the cache through the row indices - when nothing between the gather and the concat writes the cache rows or reuses the index memory; one thread per channel reads every sequence before writing any, so the multi-sequence write-under-read hazard is excluded). The SSM_CONV -> SILU that reads the concat is then absorbed into the same step kernel: `graph_optimize` moves it right behind the CONCAT's CPYs (`ggml_cuda_conv_step_graph_optimize`, pre-allocation; the moved nodes need only the concat and the conv weights), and the step computes silu(conv) per channel in `ssm_conv_f32<true>` order. Gates: `GGML_CUDA_NO_CONV_STEP_FUSION=1` (whole thing) and `GGML_CUDA_NO_CONV_STEP_CONV=1` (SILU absorption only; parity on this card - the base's SSM_CONV+ADD+SILU fusion already covers it - kept as a launch-count notch for when general fusion is off).

Changes: `ssm-conv.cu` +251, `ssm-conv.cuh` +11, `ggml-cuda.cu` +26 (CONCAT hook first in `try_fuse`, the conv-state `GET_ROWS` elision continue in the capture loop, the graph_optimize call beside the q8-multi-group moves, `ggml_cuda_is_view_or_noop_public`).

Validation (0.8B BF16 + 9B qwen35, Pro VII):

- Launches at 1 decode token (GFXPROF nograph): CONCAT 36 -> 0, GET_ROWS 76 -> 40 (the 36 conv-state gathers elided on the 0.8B).
- PPL, both models (c 1024, 2 chunks): bit-identical on/off (`0.8B 7.8077 / 13.0645`; `9B 4.3684 / 6.2945`).
- tg1024 A/B (2x interleaved each): 0.8B 200.08-200.12 vs **202.85-205.98** (+1.4-3%); 9B 83.44-83.55 vs **84.82-85.21** (+1.6-2%).
- Batched decode `-npp 128 -ntg 128 -npl 1,2,4,8` (S_TG, on vs off): B=1 205.9 vs 197.2 (+4.4%), B=2 312.9 vs 298.0 (+5.0%), B=4 435.7 vs 424.3 (+2.7%), B=8 422.5 vs 419.7 (+0.7%).
- `test-backend-ops -o SSM_CONV -o GATED_DELTA_NET` all OK; `build-llamacpp-rocm.sh` clean.

### MTP corruption fixed 2026-11-12 (elision / fusion decision mismatch)

Live server with `--spec-type draft-mtp` (Kestrel-4B-Coder Q8_0, qwen35) decoded garbage after about
a sentence, deterministic at temp 0. The conv-state GET_ROWS elision and the step fusion decided
independently: the eval walk skipped the gather whenever a qualifying concat exists, while the
concat-side scan could end with nothing consumed beyond the concat (launch + skip 0). MTP graphs
produce those shapes - the verify and draft-head steps have no state-tail CPYs (the fused GDN op
writes the conv cache itself) and the SILU absorb declines - and with nothing consumed the walk
re-ran the stock CONCAT over the elided, never-computed gather result, clobbering the kernel's
correct output with uninitialized memory. Plain decode graphs always have tails or absorb (skip
1-3), which is why they stayed bit-identical and why PPL/tg missed it.

Fix: one shared scan (`conv_step_scan` in `ssm-conv.cu`) now backs both decisions -
`conv_state_gather_elidable` requires `last > cat_idx`, and the fusion returns -1 on `last == i`
(stock gather + concat + conv for those shapes). A temp trace env (`GGML_CUDA_TRACE_CONV_STEP`,
removed with the fix) showed the skip-0 engagements in the MTP graphs; an elision-off toggle gave
the clean control run.

Validation (fix on, 1x Pro VII): Kestrel server with MTP on and off, byte-identical outputs to
`GGML_CUDA_NO_CONV_STEP_FUSION=1` on the live reproducer + 3x 600-token long prompts + a two-turn
conversation; `test-backend-ops -b ROCm0 -o SSM_CONV -o GATED_DELTA_NET` 43/43; PPL bit-identical
(0.8B `7.8077 / 13.0645`, 9B `4.3684 / 6.2945`); batched decode TG with the fused path intact
(B=1 204.7 vs 199.7 off, B=8 412.2 vs 391.7 off).

Protocol note: the original conv-step validation had no sampled-text check with MTP engaged, and
tg runs recorded t/s only - the corruption was invisible to both. Sampled greedy text + a
determinism check now belong to the conv-step validation set.

## GDN q/k Norm-Pair Fusion (2026-11-09, committed)

Ported from furnace gfx906-perf `a2207dd89` (sixvolts + Claude Opus 5.5), adapted for bit-exactness. Two same-shape RMS_NORM -> SCALE pairs back to back (the GDN q and k l2 norms, views in between) run as one launch: `rms_norm_scale2_f32<block, vpt, vec>` in `norm.cu` (+105) picks the pair with `blockIdx.z / nsamples`, launch shape matching the single-pair dispatch table exactly (block/vpt/vec by n4, shared 32 floats when block > WARP_SIZE). Hook first in the RMS_NORM branch of `ggml_cuda_try_fuse` via `ggml_can_fuse_subgraph({RMS_NORM, SCALE}, {i+1})` for both pairs, views skipped between; host rejects differing strides/eps/scale/bias, misaligned pairs (vec0 != vec1), and output/input overlaps (sc0 vs sc1, sc0 vs x1). Grid z doubled, guarded `nsamples <= 32767` (otherwise the single path). `GGML_CUDA_NO_NORM_PAIR_FUSION=1` opts out. Note: the furnace kernel's `s * (scale*x) + b` body was replaced by this tree's `rms_norm_f32<.., do_scale>` arithmetic (`make_float4(scale*v)` then `*s` in the vec path, `s * (scale*x)` in the scalar path) so results are bit-identical to the two single launches, and SCALE's 2 params (s, bias=0) carry over from the base fuse wrapper.

Measurement (0.8B qwen35 decode, GFXPROF nograph n=1): serialized per-token 92.5 -> 89.5 ms (-3.2%). tg1024 (2x interleaved): 0.8B 206.87-207.76 -> 207.68-209.43 (+0.8%); 9B 86.53-86.68 vs 86.54-86.77 (+0.1%, parity at that scale). PPL bit-identical on both models (constants unchanged). `test-backend-ops -o RMS_NORM -o GATED_DELTA_NET -o UNARY` all OK; build clean.

## Memory rollback snapshot fixes (2026-11-21)

> Superseded 2026-11-30: upstream now widens the state tensor by `n_rs_seq` row groups and
> `build_rs` derives `i0 = n_rs - state_copy->ne[0]`, so the fork's extra snapshot planes in the
> `s_copy` list are gone and the two ports below reduce to upstream's layout (see "Rebase
> 2026-11-30"). Kept for the reasoning. The conv-state/replay half (`get_rs_replay`,
> `rep_*`) is still fork-visible and unchanged.

Ported from furnace gfx906-perf `f654124d8` + `9bdf9fb00` (sixvolts, 2026-11-07), adapted to the
upstream-refactored `build_rs`: this tree has no `s_copy_extra` - the custom-getter path gathers
`s_copy_tail` (a view of s_copy from row 1 to the end), and the extra copy derives the plane count
from the gather size (`1 + (ne[0] + i0 - n_rs)/n_extra`, asserted consistent) instead of extra
view shapes. `rs_size` left its `GGML_UNUSED` and is the plane stride again. Two fixes:

- `seq_cp`: clear the destination's pending rollback (`rs_idx[seq_id_dst] = 0`) so it cannot roll
  back the cell it now shares with the source. C-API reachable only (the server clears the
  destination before `seq_cp`). The shared-cell `seq_rm` refuse of the same donor commit is already
  upstream (`b9acf138a`) - only the seq_cp hunk ported. Hybrid-idx hunks are QSA-only, excluded.
- displaced cells: `s_copy` is sized `n_rs + (n_rs - n_seqs)*n_rs_seq` (`get_n_s_copy`),
  `set_input_s_copy` fills the plane-0 rows plus the snapshot planes `1..n_rs_seq` of the extra
  cells (plain `src0 + p*mem->size`, no pending-idx offset), and the extra copy writes every plane
  through a `[state_size, n_extra, 1 + n_rs_seq]` view (plane stride `rs_size`). Before, the extra
  copy moved only plane 0, so a cell displaced by find_slot lost its snapshots and a later rollback
  read another sequence's state (spec verify step in the first ubatch, then a ubatch whose cells
  straddle it). `n_rs_seq > 0` engages with the speculative types that need rs rollback
  (`common/common.h need_n_rs_seq`) and changes no graph ops otherwise.

Validation (only `llama`, `llama-perplexity`, `test-backend-ops` linked; the `llama-cli` target
fails on the inert `llama-ui-assets` rule, pre-existing, unrelated):
- `test-backend-ops -b ROCm0 -o GATED_DELTA_NET` OK; full `llama` + tools build clean (host TUs only).
- PPL bit-identical to the recorded refs: 0.8B BF16 `7.8077 / 13.0645`, 9B UD-Q4_K_XL
  `4.3684 / 6.2945` (c 1024, 2 chunks), and `7.8077 / 13.0645` again at `-b 512` (n_seq 2).
- Both commits exercise no numeric change at `n_rs_seq = 0`; the planes path only engages with
  speculative rollback contexts. A live n_rs_seq > 0 check (draft-mtp server) is still open, as
  before for any snapshot-path change.

## FATTN kv_rows on the GCN kernels (2026-11-23, committed `585b8400a`)

> Rewritten 2026-11-30 on upstream's refactored tile loaders (`#32901`) and dispatch: the six
> hand-written tile loaders became one `gather` flag threaded into upstream's
> `flash_attn_load_tile` (`KV_indirection` now includes `use_kv_rows`), and the kernel variants are
> selected by `launch_fattn_tile_switch_kv_rows` / the vector `use_kv_rows` instantiation, because
> upstream only wires that variant on the indexed-bias path. The list convention (`KV_rows_ptr +
> sequence*ne11`, negative = row 0), the SWA window win and the measurements below are unchanged.

`ggml_flash_attn_ext_rows` - attention over an explicit K/V cell list per slice, used by the
unified KV cache (`cparams.fused_kv_rows`, default on with `kv_unified`) - was implemented only in
the NVIDIA MMA kernel. On gfx906 `ggml_cuda_flash_attn_ext_supported()` returned false, the fused-op
probe disabled the feature, and attention fell back to a dense mask over the whole cache range.

Both GCN kernels now read row i of a KV chunk through the per-slice list
(`KV_rows_ptr + sequence*ne11`); negative entries (list padding) read row 0 and stay masked, the
same convention as the MMA kernel. What the list changes, and why it is worth more than the
multi-sequence case alone:

- SWA layers: `get_kv_rows_slices` starts the list at the sliding-window `p_min`, so the kernel
  walks only the window. The dense fallback keeps the full range: `flash_attn_mask_to_KV_max` can
  only trim trailing all-`-inf` blocks, not the leading out-of-window columns. On Spark-X2.6-4B
  (`n_swa` 512, 30 of 36 layers SWA) a 1-token decode at 2K context attends 512 columns instead of
  2304. This is the main single-sequence win on GCN.
- Multi-sequence ubatches: each slice gets its own list instead of the union of the whole unified
  cache (see the B=2/B=4 rows below).
- A single non-SWA sequence whose cells are the whole used range: nothing to skip, so the kernel
  does the same work (plus the gather).

Changes: `fattn-tile.cuh` +89/-33, `fattn-vec.cuh` +25/-6, `fattn.cu` +6/-3,
`tests/test-backend-ops.cpp` +12/-3.

- `fattn-tile.cuh`: the six tile loaders (f16 half2/float, q8_0 half2/float, q4_0 half2/float) are
  templated on `gather`; the dense instance keeps the original address math and the gather
  instance applies the row list. The row-list branch is taken once per loader call, not per row:
  a per-row `gather ? rows[i] : i_KV_0 + i` select removed the 64-bit multiply the unrolled copy
  loop used to hoist and measured 7% slower on the *dense* path (FA 400 vs 429 ms at the
  Spark 4B 2048-token prefill/decode mix), so `gather == false` reproduces the old code exactly.
  The kernel forwards the list through `flash_attn_tile_iter`/`iter_KQ`.
- `fattn-vec.cuh`: same row indirection for Q <= 2; the base pointers stay per head/slice and the
  list supplies the row. One list load per lane per KV chunk, broadcast with `__shfl_sync`; a
  direct per-row read measured 13% TG worse at 8K (Spark 4B q8_0 KV: 78-80 vs 90 t/s) because the
  load sat on the critical path of every V row.
- `fattn.cu:711`: `kv_rows` on GCN falls through to the regular vector/tile heuristic instead of
  returning TILE, so q8_0/q4_0 decode at Q <= 2 is VEC again and needs no f16 shadow. The
  `use_gqa_opt` check in `launch_fattn_tile_switch_ncols2` derives the KV length from the list when
  present (otherwise `K->ne[1]`), so the 192/320/512/576 tile dispatch cannot abort on a rows op.

Measured (Radeon Pro VII, ROCm 7.2.4, `llama-batched-bench -fa on -kvu`, rows on vs
`LLAMA_KV_ROWS_DISABLE=1`; on/off pairs back to back, one pass unless noted):

| case | kv | PP on/off (t/s) | TG on/off (t/s) |
|---|---|---|---|
| Spark 4B, 512+64 t, B=1 | f16 | 2088/2045 | 111.6/112.6 (-0.9%) |
| Spark 4B, 512+64 t, B=1 | q8_0 | 2025/1995 | 98.3/100.3 (-2.0%, 4 interleaved pairs) |
| Spark 4B, 2048+64 t, B=1 | f16 | 1918-1921/1921-1930 | 110.2/104.1 (+5.9%, 2 pairs) |
| Spark 4B, 2048+64 t, B=1 | q8_0 | 1885/1903 | 97.5-97.9/93.0-93.6 (+4.7%, 2 pairs) |
| Spark 4B, 8192+32 t, B=1 | f16 | - | 105.0/96.7 (+8.6%) |
| Spark 4B, 8192+32 t, B=1 | q8_0 | - | 88.0/84.8 (+3.8%) |
| Spark 4B, 512+64 t, B=2 | f16 | 2095/1958 (+7.0%) | 187.0/170.4 (+9.8%) |
| Spark 4B, 512+64 t, B=4 | f16 | 2095/1798 (+16.5%) | 267.3/253.2 (+5.6%) |
| Spark 4B, 512+64 t, B=2 | q8_0 | 2003/1911 (+4.8%) | 165.7/149.8 (+10.6%) |
| Spark 4B, 512+64 t, B=4 | q8_0 | 2048/1752 (+16.9%) | 230.5/229.1 (+0.6%) |
| Spark 4B, 2048-token ubatch, 2 seq | f16 | 1883/1733 (+8.6%) | 183.9/147.2 (+24.9%) |
| Spark 4B, 2048-token ubatch, 2 seq | q8_0 | 1858/1706 (+8.9%) | 156.9/124.8 (+25.7%) |

The B=1 512-token pair is the non-SWA case (window covers the cache): f16 parity, q8_0 about -2%
from the vector gather. Tile at depth was ~2-3% behind VEC before the vector change and now the
two kernels trade places by depth; no depth-conditional kernel choice was added. Ubatch-level
PP gains grow with the number of sequences: each slice's prefill attention stops covering the
other slots' cells, and the KQ mask tensor plus its CPU fill shrink from `n_tokens * n_kv` to
`n_tokens * n_kv_rows` halves per ubatch.

Validation: `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` 4378/4378, including 74 `kv_rows` cases
(`nb` 1..512, `n_slices` 1/4, f16 and q8_0, shuffled per-slice row lists, plus `nb=2` and two
`max_bias=8` ALiBi cases added so the vector kernel's `ncols=2` and f16 routes are covered).
PPL 0.8B BF16 c1024x2 is bit-identical to the dense fallback (`13.0645`, matches the recorded
reference); q8_0 KV at n_seq=4 gives 10.3749/16.4962 on vs 10.3768/16.5101 off (different column
bounds, same mask semantics). `GGML_CUDA_FATTN_TILE_GQA` and the other tile switches are
unaffected.

## Milpster gfx906-llama-cpp Ports (2026-10-05, donor `HEAD` at `1373e889a`)

From `https://github.com/milpster/gfx906-llama-cpp` (`/home/otis/Dokumente/Build/gfx906-llama-cpp`,
branch `master`), ported with `Original author: milp` credit. Excluded: multi-GPU/offload
(`a2bf395db`, `916727ecf`, `2eb48f94c`), cross-backend MTP/spec (`87110171f`), GDN/SSM arch
(`80d985f4a`, `f81efa909`, `4d41a52d6`), server/loader/journal/bench, VEGA_TUNE experiments
(superseded by `GGML_CUDA_FATTN_PATH`), already-equivalent commits, upstream-PR MMVQ merge
(arrives via rebase; repack bypasses canonical mmvq anyway).

| Local | Donor | Change | Status |
|---|---|---|---|
| `d87a4cd04` | `1373e889a` | `__vsubss4`->`__vsub4` + VMEM sched barrier (donor Q6_K tg ~+8%) | dropped 2026-10-19: upstream merged PR #29478 |
| `ec5e7a7a7` | `2da432a72` | Skip recurrent pos scan when batch pos is given (`llama-batch.cpp`) | landed |
| `137d79114` | `2da432a72` | Native q8_0-K / q4_0-V FATTN tile (engages with quantized KV only; wins are memory - no f16 shadow for q4_0 V) | landed |
| `bc87c64d0` | - | Fix GCN `supports_op` gate that forced FILL/TRI/DIAG onto CPU (KDA/delta-net PPL blowup on Ling-3.0-tiny: b1 c32 29.6 -> 1838.7; fix restores 28.03) | fork-original fix |

---

## FATTN Decode Attention: quantized-KV GQA gap measured (2026-11-08, no code landed)

Problem: at single-token decode (`Q->ne[1] == 1`) on GCN with quantized K/V, `fattn.cu` always
returns `BEST_FATTN_KERNEL_VEC`: the three native-tile predicates (`fattn.cu:556/572/588`) require
`Q->ne[1] > 2`, and the GCN guard at `fattn.cu:732` falls through to VEC below that. VEC then runs
with `cols_per_block = 1` (`fattn-vec.cuh:560-569`), i.e. one block per (q-head, KV chunk), mapping
`K += nb12*(head / gqa_ratio)` (`fattn-vec.cuh:112-113`): per q-head K/V loads, and per q-head
re-executed V dequant + P.V FMA. f16/f32 KV with `gqa_opt_applies` already routes to the TILE kernel
with `ncols2 = gqa_ratio_eff` (heads grouped per KV head), so only quantized-KV decode pays the
linear-in-heads loop. Same dispatch shape exists on CUDA (`fattn.cu` Turing/MMA branch returns VEC at
`Q->ne[1] == 1` for quantized KV): not GCN-specific.

Measurement (Radeon Pro VII 16 GB, ROCm 7.2.4, build `f518082a3`, `GGML_CUDA_DISABLE_GRAPHS=1`
(see side finding below), `GFXPROF=1` per-op HIP events): model `Spark-X2.6-4B-Q8_0` (36 layers,
16 heads, 4 KV heads, GQA r=4, head_dim 256, dense attention), `llama-bench -fa on -p 0 -d <L>
-n {1,129} -r 1 --no-warmup`, decode attention per token = `(FLASH_ATTN_EXT tot_ms at n=129 -
tot_ms at n=1) / 128` (depth fill cancels out; call counts in the GFXPROF rows confirm the
ubatch bookkeeping).

| KV | kernel at nc=1 | depth 512 | 4K | 8K |
|---|---|---:|---:|---:|
| f16 | TILE, grouped (ncols2=4) | 966 | 1373 | 1609 |
| q8_0 | VEC, cols=1 (current dispatch) | 1504 | 2138 | 2669 |
| q8_0 | native TILE at ncols1=1 (4-line patch + `GGML_CUDA_FATTN_PATH=force_native`) | 1409 | 2288 | 2852 |

(all values `us/token` over 36 layers)

Findings:

- Loads are not the cost: the x4 K/V re-read is mostly L2-absorbed (641 MB HBM per step once-read,
  ~241 GB/s effective). The kernel is VALU bound: V dequant + P.V FMA run once per q head (x4
  here); the duplicated K-side dp4a is cheap.
- Depth scaling confirms compute/latency bound, not bandwidth: x16 depth grows time only 1.77x;
  steady-state segment ~258 GB/s once-read equivalent, vs 751 GB/s the f16 TILE sustains at the
  same nc1=1 x ncols2=4 geometry - the hardware headroom is real.
- Rerouting decode to the existing native q8_0 tile is falsified: a 4-line patch (relax
  `Q->ne[1] > 2` to `>= 1` in `fattn.cu:556/572/588` and the `fattn-tile.cuh:1598` native-cascade
  gate, A/B via `GGML_CUDA_FATTN_PATH`, validated with `test-backend-ops -o FLASH_ATTN_EXT` first)
  measured 1409/2288/2852 - the tile's int8/V LDS staging does not amortize at ncols1=1. Patch
  measured and reverted; tree and build match `f518082a3`.
- Grouping inside the VEC kernel itself is falsified as well (2026-11-08, same protocol, env-gated
  WIP on `f518082a3`, reverted after measurement): template `flash_attn_ext_vec` with
  `head_grouped` - one block covers all `gqa_ratio` q heads of one KV head, KQ dot lanes 4 -> 8 to
  halve the per-head q8 VGPR (D=256/hg=4 247 VGPR, D=128/hg=8 255 VGPR, both spill-free per
  `amdgcn-audit.py`; hg 8 gated to D <= 128, D=256/hg=8 = 256 VGPR + 32 spill). hg must equal
  `gqa_ratio`. `launch_fattn<D, 1, hg>` and `flash_attn_combine_results` reused unchanged. Dispatch
  gate `GGML_CUDA_FATTN_GQA_VEC=1`, GCN-only. Correctness: `test-backend-ops -o FLASH_ATTN_EXT`
  4304/4304 with the env set. Measured decode attention per token (FLASH tot n129 - n1, r=1
  no-warmup, `force_native`, Spark 4B q8_0 KV, interleaved OFF/ON per depth): stock
  1484/2144/2797 us at d512/4K/8K (matches the 1504/2138/2669 recorded above) vs grouped hg=4
  4794/4909/5475 - 2.0-3.2x WORSE at every depth. End-to-end tg128 d8K: 88.59 stock vs 70.42
  grouped. Reverted; tree and build match `f518082a3`.
- Why grouping loses (corrected bottleneck model): decode attention concurrency is bounded by work
  units = KV heads x KV chunks (4 x ~4 = 16 units at d512). Stock VEC manufactures 4x more units
  (q heads x chunks) out of the redundant per-head K/V reads - reads that are mostly L2 absorbed,
  i.e. nearly free parallelism. Grouping amortizes the V dequant but cannot create units: at d512
  the grouped grid holds 16 blocks x 2 warps = 32 wave64s on 60 CUs (over half the machine idle)
  while each wave does up to 4x the work. Deep KV raises parallel_blocks (~30 at 8K fills the
  machine), but the 247 VGPR 4-head Q state cuts occupancy to 4 waves/CU (vs 7 at 129 VGPR) and
  the per-wave ILP still carries the x4 work - still ~2x. The ceiling priced the fix at the f16
  tile's 751 GB/s streaming rate; the q8_0 decode path is compute/latency bound, not bandwidth
  bound, so amortizing reads cannot pay for the lost wave count.
- Measurement hygiene: GFXPROF FA deltas from back-to-back r=1 runs drift with clock/cache state.
  Always interleave OFF/ON per depth in one session; the first (sequential) pass of the grouped-VEC
  A/B produced flat-off stock numbers that made the regression look like nothing - the interleaved
  pass above reproduced the doc's stock rows exactly.
- End-to-end cost of the gap (`llama-bench -n 128 -r 3`, nograph): q8_0 KV tg128 d4K `98.27 +/- 0.76`
  / d8K `92.99 +/- 0.73` vs f16 KV `110.84 +/- 1.30` / `109.74 +/- 1.34`. Attention share of decode
  wall: q8_0 21% (d4K) / 25% (d8K); f16 15% / 18%. Quantized KV currently costs 8-16% tg for the
  VRAM it saves (~1 GB at 8K on this card).

Candidate fix (built and falsified 2026-11-08): the head-grouped narrow decode variant inside
`fattn-vec.cuh` - block = (KV chunk, all r q-heads of one KV head), K/V loads and V dequant once,
per-head KQ dp4a + online max, reusing the VEC KV-split + `k_combine` merge and the GCN fast
vecdotq, spill-free at 247-255 VGPR via 8-lane KQ dots - measured 2.0-3.2x WORSE than stock at
every depth; see the grouped-VEC bullet above. Also not worth pursuing (checked):
`parallel_blocks` tuning (does not remove the xgqa VALU work; and the unit count, not the split,
is the binding constraint), `force_convert` at decode (re-copies KV to f16 per step, >=3x
traffic), mixed K/V type tricks (no native tile path exists for them at nc=1), and sub-groups
(hg < gqa_ratio would need a partial-group grid; the unit-count argument covers it). With
grouping falsified in both the VEC and the TILE geometry, the quantized-KV decode gap on GCN is
structural at this kernel generation: closing it needs a different kernel shape (per-wave work
must not scale with gqa_ratio while unit count stays KV heads x chunks - a hard ask on wave64
dp4a), otherwise accept the 8-16% tg cost for the VRAM quantized KV saves.

Side findings:

- `llama-bench` decode aborts under HIP graphs on this build: `operation not permitted when stream
  is capturing` in the buffer pool alloc (`ggml-cuda.cu:565`), also reproducing on the documented
  `-p 512 -n 128 -r 1` invocation without GFXPROF. Prefill completes; the abort hits the first
  decode capture. Probably VRAM/allocator-timing dependent - the 2026-11-08 validation runs pass
  on the 32 GB MI50 per the table above, this is the 16 GB Pro VII. Open item, unrelated to FATTN;
  all numbers here are nograph.
- `ggml_cuda_fattn_auto_native` keeps f16-convert while the f16 shadow fits (20% free-mem headroom),
  so for small caches the native tile machinery is dormant by design; it only engages via
  `GGML_CUDA_FATTN_PATH=force_native`, and then only where the `fattn.cu` predicates pass
  (`Q->ne[1] > 2` today). Relevant whenever touching the tile dispatch.
- fattn-mma is unreachable on gfx906 at base `a691b2345`: every `BEST_FATTN_KERNEL_MMA_F16`
  return site is gated on Turing/Volta (NVIDIA), `amd_mfma_available` (CDNA only,
  `common.cuh:359-361`) or `amd_wmma_available` (RDNA3/4, `common.cuh:367-368`). Per the
  Vega 7nm ISA doc, gfx906 has no MFMA/matrix-core instructions at all: packed math only
  (`V_PK_FMA_F16`, `V_DOT2_F32_F16`, `V_DOT4_I32_I8`, `V_DOT8_I32_I4`). What runs is fattn-tile,
  which does emit real `v_dot2_f32_f16` (`V_DOT2_F32_F16_AVAILABLE`, `common.cuh:902-904`).
- Fork commit 19 (`b143fd169`, 2026-09-10) clamped the fattn-mma config for GCN
  (nstages=1, occupancy=1), justified in the body by vLLM-gfx906 Triton flash-attn tuning
  ("2 stages doubles K+V LDS > 64KB, spills"). It never had a live window: at every fork base
  (`ec91ab5ad`, `311d4211b`, `a691b2345`) the dispatch already excluded gfx906, upstream has no
  analogous behavior (no GCN references in upstream `fattn-mma-f16.cuh`), and no fork commit ever
  touched the MMA dispatch sites. No llama.cpp measurement ever backed the "kills FATTN spill"
  effect. Dropped 2026-11-08: `fattn-mma-f16.cuh` is byte-identical to `origin/master` now,
  build clean, `llama-bench` smoke pass.
- fattn-tile efficiency on gfx906 (same GFXPROF data): prefill attention at the depth-512 fill,
  f16 KV = 51.1 ms for 38.7 GMAC whole-model = 0.76 TMAC/s = 5.8% of the `v_dot2` peak
  (13.1 TMAC/s at 1.82 GHz, same quarter-wave-rate accounting as the ~28 TMAC/s dp4a figure),
  ~21% of the pp512 wall on `Spark-X2.6-4B-Q8_0`. A same-instruction-class tiled kernel holds
  ~13% of peak - roughly 2.3x headroom. Open item: better tiled prefill attention geometry, or
  leave if prefill share benchmarks smaller on the main bench models.

## Q2_0 / Q2_K Repack on GCN (2026-12-01, committed `411832eda`..`55f099a79`)

The 2-bit types stream 0.28 B per weight, so a Q2_0 model is limited by its block layout long before
it is limited by ALU. Until this round they had no repack path: they ran the generic `mmvq` matvec
(whose `vec_dot_q2_0_q8_1` builds a `v_perm_b32` index vector per group, ~5-10 ALU per `dp4a`) and
the stock MMQ GEMM. The repack keeps the payload at 2 bits and only fixes the layout and the planes.

Layout (`repack_q2_qrow` / `repack_q2_pad`, `repack-gcn.cu:34-66`):

```
one u32 per 16-weight chunk, byte j and 2-bit field k hold weight 4k+j,
so (w >> 2k) & 0x03030303 is already the dp4a operand of q8_1 word k
  Q2_0 planes per row: quant plane (K/4 B, +16 B when K/4 is a power of two), then fp16 d per 64 weights
  Q2_K planes per row: the same quant plane, then sc|m per 16 weights, then fp16 d|dmin per 256 weights
same bytes per weight as the file
```

Two points that made this worth doing rather than relabelling onto the Q4_K planes: the activation
stays in its natural order, so the 2-bit fields can be the dp4a operands directly; and a
byte- or nibble-per-weight plane would read exactly what the Q4_K repack reads and gain nothing.

Kernels mirror the Q4_K ones so the request shape is unchanged: `mul_mat_vec_q2_repacked` (a lane
owns a 64-weight unit, `LPR` lanes split a row, `ROWS` rows share one activation read) and
`mmq_gemm_q2_repacked` (the 64x64x4 tile GEMM, staging int8 in LDS).

Measured, `Ternary-Bonsai-2.5-27B Q2_0`, `-ctk q8_0 -ctv q8_0`, Pro VII:

| test | stock generic path | repack | delta |
|---|---|---|---|
| tg128 | 30.93 t/s | **51.88 t/s** | +67.7% |
| pp512 | 255.52 / 251.06 t/s | 253.87 / 252.73 t/s | parity (noise) |
| PPL, wikitext | 11.0808 (3 chunks, `GGML_CUDA_REPACK_Q2_0=0`) | 11.0808 (3 chunks) / 11.9104 (8 chunks) | identical |

So the 2-bit repack is a decode win only: prefill is compute-bound and both paths land at the same
~13.3 TFLOPS, which later turned out to be the ceiling of this GEMM shape on this card (see below).

Two follow-ups landed with it:

- `56481b03d`: Q2_0 stores `x = d*(q-1)`, so its offset is the sum of a whole 32-weight `q8_1`
  block, which `ds.y` already carries; the four `dp4a` against `0x01010101` that Q2_K needs per
  16-weight half are dropped. Rows per lane became a template parameter, 2 wins at the model level
  (tg128 46.30 -> 48.41, rows 4 46.99, rows 8 35.50). The isolated per-shape bandwidth moves the
  other way (ffn 5120x17408 388 -> 470 GB/s with 4 rows), which is why the model-level A/B is the
  one that counts here.
- `55f099a79`: a lane owns 64 weights and reads 72 B of activation for them, so with a whole wave
  on one row a lane has only 1-2 units of work and the groups cannot share the activation read
  (389 GB/s isolated at K=4096..5120). A wave is now `GROUPS` row groups of `LPR` lanes,
  `LPR=32` with `ROWS=2`: 8 rows in a wave, 2.5 units per lane, 4 groups reading the same units.
  tg128 LPR 64 47.62 -> 32 52.82 (16 52.01); isolated 333 GB/s at LPR 64, 346 at 32, 446 at 16;
  pp512 253.58 (was 254.27), PPL unchanged. The isolated numbers do not rank the configs the way
  the model does.

The graph-capture fix `d637b199c` belongs to the same area: the `xq` activation ring is filled by
rotation, and a capture pass misses every entry of the warmup pass, so it fills the slots in a
different order and could land on a slot smaller than the request. `repack_rc_reserve` correctly
refuses to `cudaMalloc` while capturing, and the code then fell back to the pool, whose legacy
allocator does `cudaMalloc` - "operation not permitted when stream is capturing" at model load with
`-ctk q8_0 -ctv q8_0`. `repack_xq_reserve` now keeps every slot at the size of the largest request
seen, grown only outside capture, so a capture pass never allocates. tg128/PPL unchanged, LDS ring
costs `N_XQ = 4` buffers of the largest activation (~50 KB at decode, ~40 MB at ub512).

## int4 Dot Product for the Q2 GEMM: measured +25%, not taken (2026-12-02)

`V_DOT8_I32_I4` exists on gfx906 (ISA line 42) and clang emits it from
`__builtin_amdgcn_sdot8`: 8 signed 4-bit MACs per instruction against `dp4a`'s 4. Measured
register-only on the Pro VII (60 CU x 256 threads, 4 independent accumulators, 1.7 GHz):

| instruction | rate | vs peak |
|---|---|---|
| `sdot4` (int8 x int8) | 21.75 T-MAC/s | 83% of 26.1 |
| `sdot8` (int4 x int4) | **44.58 T-MAC/s** | 85% of 52.2 |

So the vendor's INT4 = 2x INT8 figure is real (ratio 2.05), and it is the only 2x that this
hardware offers for these kernels. A performance-representative prototype of the Q2 GEMM (nibble
weight staging in LDS, 4 x `sdot8` per row and 32-weight chunk instead of 8 x `dp4a`, the
activation read as nibbles) measured:

| test | dp4a (current) | int4 prototype | delta |
|---|---|---|---|
| GEMM 4096x4096x512 | 13.21 TFLOPS | **16.36 TFLOPS** | +23% |
| pp512, 27B Q2_0 | 253.4 t/s | **317.6 / 316.1 t/s** | +25% |

Registers 125, no spills, 8 waves/SIMD, LDS 23552 -> 19456. Not taken, for two reasons:

1. +25% is not the 2x the instruction rate suggests. The same microbenchmark shows the current
   GEMM at 6.7 T-MAC/s, i.e. only 31% of the plain `sdot4` ceiling, so three quarters of its time
   is feeding and stalls rather than dots; halving the dot count converts to about a quarter.
2. `v_dot8` needs 4-bit on **both** operands, so it forces 4-bit activations. Emulated on the
   prefill path only (round each 32-value group to the int4 grid, then requantize) with 8 x 512
   wikitext chunks: symmetric grid 12.1417 (+1.94% vs 11.9104), asymmetric 16-level grid with a
   zero point 11.6943 (-1.81%). Both are inside the +/-0.805 standard error, so the quality cost
   is a ~2% band whose sign depends on the grid - not free, but not the 2% the symmetric grid
   suggested either. A real kernel would also need a per-32-weights sum-of-weights term for the
   activation zero point, computed at staging like the Q2_K `smv` path.

Reopen only if the feeding/stall gap is understood first (the `sdot4` microbenchmark says there is
3x there before any instruction change matters), or if a logit-level KLD run (see
`bench/kld-compare.sh`, floor ~0.0095) shows the asymmetric 4-bit grid is cheaper than PPL over
4096 tokens can resolve.

## Decode and Prefill: measured and rejected (2026-12-02)

Ten structural attempts on the Q2_0 kernels, all measured on the same Pro VII with llama-bench and
the `bench/mmq` harness; everything below the max-ilp row was reverted, max-ilp is measured but not
committed. Listed so they are not retried:

| area | change | result |
|---|---|---|
| decode matvec | stage the activation in LDS per block (conflict-free 80 B slots, 1 KiB chunks) | 0% at K=5120, -28% at K=17408 (two staging passes, half-idle tail) |
| decode matvec | emit the activation's `q8_1` from the FWHT producer instead of a `quantize_q8_1` launch | -0.0%; 1285 launches per 4 tokens removed, invisible, because that kernel was ~0.1 us of real time |
| prefill/decode prep | fold `ADD -> RMS_NORM -> MUL -> MUL(signs) -> Hadamard` into one kernel | -3%; the norm's full-row reduction pins it to one block, so the fold serialises the rotation's 5 blocks |
| decode matvec | persistent grid, one block per resident slot looping over row tiles | 0% at 94/357 MB, -3% at 25 MB; the hardware block scheduler already overlaps the tail |
| decode matvec | lane owns two adjacent units (1 KiB per row-group request, 64 B in flight) | -2% at 25 MB, -4..-10% at 94 MB; the single-unit pattern is already fully coalesced (512 B contiguous per request) |
| prefill GEMM | `TM=8` (BM 128) at occupancy 1 | -14% (pp512 218 vs 253): the bigger tile costs the waves that hide latency |
| prefill GEMM | force 3 blocks/CU (`__launch_bounds__` occ 3) | -61% (5.23 TFLOPS): 48 of 85 registers spill |
| prefill GEMM | stage the 2-bit payload instead of int8 (halves LDS weight bytes) | +0.5% (noise): LDS bytes are not the limiter |
| prefill GEMM | BK=2 with double-buffered chunk staging, one barrier per chunk | -4.3% (12.79 TFLOPS): two kk steps cannot cover the global load latency; retried after the transpose at BK=2/2 buffers, -8%, because only 128 of 256 threads stage a half-size chunk |
| prefill GEMM | tile-major LDS (transposed: kk outer, row inner) | **+5-6%** (15.1 -> 15.8-16.0 TFLOPS, pp512 294 -> 305): bank conflicts 28.8M -> 9.0M cycles, VALUBusy 39.5% -> 57%, the 2 register spills gone. Committed `187fbdbc7` |
| prefill GEMM | whole-tile row group (RG=4) on the transposed layout | -5% (15.1 vs 15.8) |
| prefill GEMM | Q2_0 scale plane as one float instead of four copies | Q2_0 +1-2% but Q2_K -4..5% (12.1-12.6 vs 12.7-13.2), so the shared kernel loses; needs a separate Q2_0 instantiation |
| prefill GEMM | full staging pipeline: 2-bit payload + scalar scale + 2 x 14.3 KiB buffers, 1 barrier per chunk | -2% (15.2 vs 15.5): buying the second buffer inside the 32 KiB budget costs the 2-bit payload, whose expansion in the hot loop (14 mask/shift ops per 32 weights, loop already 57% busy) eats the overlap |
| prefill GEMM | two-kernel split: stage dp4a-ready weights to global, dot kernel with no LDS | no code written, priced out: the staged form is 4x the bytes (32 B per 32 weights), i.e. 29.4 GB for this model; a per-layer scratch fits (0.49 GB) but must be written once and re-read per 64-token tile, 282 GB per ubatch = ~470 ms against the ~270 ms of staging it removes. It only wins at BN >= 256 (2 re-reads), which needs 4x the LDS = 1 block/CU |
| prefill GEMM | `-mllvm -amdgpu-sched-strategy=max-ilp` on every HIP source except `mmvq.cu` (from the `llama-of-vega.cpp` fork) | **+1.5-1.8% pp512 (253.4 -> 257.5/257.0/258.0), +2-4% tg128, PPL identical**; the microbench GEMM at 4096x4096x512 is 2% *down*, so the gain is in the other kernels of the pp graph. Two-hunk CMake change, not committed yet |

### Where the prefill GEMM's time goes (PMC, 2026-12-02)

`rocprofv3 --pmc` works on gfx906 with ROCm 7.2.4 as long as the workload is small (it hangs when
the 27B model load is profiled, because PMC replays every dispatch). On the microbench shape
4096x4096x512, kernel 1312 us, 60 CU at 1.7 GHz:

| counter | value | meaning |
|---|---|---|
| `SQ_INSTS_VALU` | 70.15 M | all vector-ALU wave instructions; `dp4a` is 33.55 M of them (48%) |
| `GRBM_GUI_ACTIVE` | 2.055 M of 2.234 M cycles | a CU is busy 92% of the kernel |
| `SQ_WAVES` | 2048 | 8.5 waves/SIMD, i.e. full occupancy |
| `SQ_WAIT_INST_LDS` | 34.0 M SIMD-cycles | 6.4% of the 535 M SIMD-cycles available |
| `SQ_LDS_BANK_CONFLICT` | 17.8 M | 52% of the LDS wait is bank conflicts |
| `TCC_HIT` / `TCC_MISS` | 5.22 M / 0.65 M | 89% L2 hits: at this shape the 5.24 MB of weights fit the 8 MB L2 |

Derived: the VALU pipe is **52% occupied and `dp4a` is 25% of it** (33.55 M x 4 SIMD-cycles per
wave instruction = 134 M of 535 M), so 42% of the SIMD cycles issue nothing at all. That idle share
is not LDS (6%) and not the barriers alone (~3% by estimate): it is the 8 waves stalling together,
because a 4x4 micro-tile needs ~124 of the 128 VGPR a 2-block occupancy allows, which caps the card
at 8 waves and leaves no registers for deeper scheduling or a wider pipeline.

Two controls on the same shape confirm the trade: `__launch_bounds__(256, 1)` (4 waves, 134 VGPR)
gives 9.12 TFLOPS instead of 13.2, and double-buffered chunk staging at BK=4 (47 KiB LDS, 6 waves)
gives 10.02. The microbenchmark's 21.75 T-MAC/s runs at 10 waves with ~30 VGPR, no LDS, no staging
and no barriers, so it is not a reachable target for a staged tile GEMM on this card.

Isolating the phases on the same shape (each a temporary patch, checksum ignored) shows where the
missing issue slots are *not*:

| variant | TFLOPS | what it removes |
|---|---|---|
| baseline | 13.03 | - |
| stage only the first chunk (weights and activations) | 13.60 | all global staging |
| ... and no barriers inside the chunk loop | 13.90 | staging and the `__syncthreads` |
| transposed LDS tiles (row index fastest) | 13.13 | half the bank-conflict cycles (17.8M -> 9.0M, confirmed by PMC) but 44% more LDS instructions |

So staging costs 4%, the barriers 2%, and bank conflicts are worth nothing measurable: the
remaining idle time is the compute loop's own dependency stalls. What did move it is giving the
scheduler registers to play with: **Q2_0 now keeps two rows of the micro-tile live at a time
instead of four** (`constexpr int RG = IS_K ? MMQ_RP_TM : 2`, `mmq_gemm_q2_repacked`), which is

| test | before | after | delta |
|---|---|---|---|
| GEMM 4096x4096x512, Q2_0 | 1318.5 us / 13.03 TFLOPS | 1254.6 us / **13.69** | +5.1% |
| pp512, 27B Q2_0 | 253.4 t/s | **264.9 / 261.9** | +3.3-4.5% |
| GEMM 4096x4096x512, Q2_K | 1325.6 us / 12.96 | 1325.9 us / 12.96 | unchanged (Q2_K keeps the 4-row tile, it loses 1% with the split) |
| PPL, wikitext 3 x 512 | 11.0808 | 11.0808 | bit-identical (harness checksum also identical) |

A second step in the same direction is the epilogue itself: for Q2_0 all four scale slots hold the
same `d`, so it can be factored the way the decode matvec already writes it,
`acc += d * (dx * (d0 + d1) - (s0 + s1))`, which removes about 15% of the VALU instructions in the
chunk loop. Both together:

| test | before | after | delta |
|---|---|---|---|
| GEMM 4096x4096x512, Q2_0 | 1318.5 us / 13.03 TFLOPS | 1156.6 us / **14.85** | +14% |
| pp512, 27B Q2_0 | 253.4 t/s | **286.3 / 291.8** | +13-15% |
| tg128, 27B Q2_0 | 51.5 t/s | 51.3 t/s | unchanged (decode kernel untouched) |
| GEMM 4096x4096x512, Q2_K | 1325.6 us / 12.96 | 1327.8 us / 12.94 | unchanged (keeps RG=4 and the general epilogue) |
| PPL, wikitext 8 x 512 | 11.9104 | 11.9297 | +0.16% (the factored epilogue rounds differently, same form as the decode matvec) |

1156.6 us is 34% of the 21.75 T-MAC/s microbenchmark rate, up from 30%. The remaining gap is the
dependency stall pattern of a 4x4 micro-tile that needs ~128 VGPR to be scheduled well and 85 to fit
three blocks per CU; no tile size satisfies both at once (`RG` only moved which side of that the
micro-tile sits on, and a 2x2 quarter-tile lost 8%).

A third step, `187fbdbc7`, was the LDS layout, and it is the one that shows why stale verdicts are
dangerous: the same transposition had been measured at +0.8% "neutral" earlier in the session, and
was worth 5-6% once the row grouping and the cheaper epilogue had shifted the balance. With kk as the
outer axis a wave's four `ty` reads are 16 B apart instead of 128 B, which is:

```
LDSBankConflict    28.8M -> 9.0M cycles      VALUBusy   39.5% -> 57.0%
SQ_WAIT_INST_LDS   23.7M -> 15.4M            VGPR       128 + 2 spills -> 127, none

GEMM 4096x4096x512, Q2_0  15.1 -> 15.8-16.0 TFLOPS      pp512  294 -> 304.9-305.4 t/s
Q2_K GEMM                 12.96 -> 13.18                PPL    11.9297, unchanged
```

Cumulative for the Q2_0 prefill path: **13.03 -> 16.0 TFLOPS (+23%), pp512 253.4 -> 305 t/s (+20%)**,
with the only numeric change the +0.16% from the factored epilogue.

Re-running the stale probes after each step is what found the last one: with the conflicts gone,
removing staging and barriers is worth **18%** (18.7-19.4 TFLOPS) where it had been 7%, so the staging
phase became the next dominant cost. Every way to take it is now measured and priced: see the four
rows above (BK=2 buffers -8%, 2-bit payload -11%, full 2-block pipeline -2%, two-kernel split ~1.8x
more traffic than it removes). At two blocks per CU there are 32 KiB of LDS, the staged chunk is
23.5 KiB, and any second buffer therefore has to be bought by moving work into a compute loop that is
already 57% busy - that is the whole trade, and it loses in all four forms.

Two measurement gotchas that cost time and are worth remembering:

- `bench/mmq/mmq-bench.cpp` has a ~24 us floor per `ggml_backend_graph_compute` (an `m=16`,
  single-block shape also reports 24.1 us), so short shapes report GB/s that are understated by up
  to 1.8x. The Q2_0 matvec's marginal rate is ~633-714 GB/s, not the 390-446 GB/s those runs show,
  and the harness re-reads one tensor so up to a third of that is L2 (8 MB) rather than HBM2.
- `rocprofv3 --kernel-trace` serialises the dispatches it records: the ~3.5 us it reports for a
  one-wave kernel is tracing overhead, which is why deleting 1285 such launches measured zero. Use
  a non-serialised profile (`rocprof-sys-run`) or PMC counters (which hang on this box with ROCm
  7.2 and gfx906) before trusting any per-kernel attribution under ~10 us.
- The standalone HIP microbenchmarks in this tree must link the ROCm the build uses
  (`-L/opt/rocm-7.2.4/lib -Wl,-rpath,/opt/rocm-7.2.4/lib`); with `/usr/bin/hipcc` and its default
  search path they pick `libamdhip64.so.5` from `/lib/x86_64-linux-gnu` and abort with
  "free(): invalid pointer" inside `hipGetDevice`.

## q8_0 KV Decode Attention: in-kernel dequant tile instead of VEC (2026-12-06, `2dedec7ed`)

Motivation: a 27B Q2_0 (qwen35 hybrid, gqa 6) with `-ctk/-ctv q8_0` lost 40% of its decode speed
between 8k and 60k context, from 50 to 30 t/s. The Q2_0 repack kernels are context independent, so
the loss had to be attention: at 60k the q8_0 K/V read is 2.2 GB per token on that model, and with
`Q->ne[1] <= 2` the dispatch took the VEC kernel unconditionally (`fattn.cu` GCN quantized branch,
`fattn.cu:844`), the kernel that reads K/V once per Q head. The in-kernel dequant tile that already
existed for prefill (`Q->ne[1] > 2`) was unreachable at decode for two independent reasons: the
`Q->ne[1] > 2` predicate, and `ggml_cuda_fattn_auto_native()` preferring an f16 shadow, which at
decode would be rewritten once per token.

Changes (3 files):

- `fattn.cu:842-855` and `fattn.cu:964-973`: decode (`Q->ne[1] <= 2`) selects the native tile when
  the dequant loaders apply, without consulting the shadow policy. The shadow reservation in
  `ggml_cuda_flash_attn_ext_get_alloc_size()` uses the same expression, so no shadow is reserved and
  none is written.
- `fattn-common.cuh:82-99`: `ggml_cuda_fattn_use_native_tile(device, dst, native_decode)`; the
  `GGML_CUDA_FATTN_PATH` env keeps its meaning (`force_convert` = old VEC path).
- `fattn-common.cuh:120-138`: `ggml_cuda_fattn_decode_use_tile()` - decode only uses the tile when it
  will be grouped at least 4 Q columns wide (`gqa_ratio % 4 == 0` and the usual GQA conditions). See
  the geometry table below; at `ncols2 <= 2` the tile loses.
- `fattn-tile.cuh:1435-1547`: the native launch cascade is reachable at `Q->ne[1] >= 1` and it now
  forwards `use_kv_rows` into the kernel instantiation. This second part is a **latent bug fix**: the
  native launch hardcoded `use_kv_rows = false`, and it advanced the K/V base pointer by the row
  offset *and* applied the row list inside the loader, so any `kv_rows` op that reached it read the
  wrong rows. Unreachable before (the AUTO policy always chose f16-convert for `Q->ne[1] > 2`), which
  is why `test-backend-ops` had 4 failures (`hs=64,nh=4,gqa=2,kv=768,q8_0`, nb 1/2) as soon as
  decode could reach it.
- `fattn-tile.cuh:626-640,930-950`: the gather variants take the head base as the pointer; the row
  list indexes the cache directly (the f16 loaders always worked this way).
- `fattn-tile.cuh:401,458,506,568`: the tile loaders keep the `J == 0` division defined. `nbatch_K_last
  = DKQ % nbatch_K` is 0 for the shapes where `nbatch_K` divides `DKQ`, the corresponding template is
  still instantiated (the call is guarded by `if (nbatch_K_last > 0)`) and clang reports
  `-Wdivision-by-zero` for it on every build. Dead code, but the warning drowns real ones.
- `ggml/CMakeLists.txt:208`: `bf16-bf16` and `f8_e4m3-f8_e4m3` dropped from the default
  `GGML_CUDA_FA_QUANTS` list, leaving `q4_0-q4_0;q8_0-q8_0;f16-f16`. BF16 K/V is converted to an f16
  shadow for the kernel anyway; FP8 E4M3 needs hardware fp8 that gfx906 does not have (every
  conversion goes through the emulated `convert.cu` cases) and it exists upstream for the
  DeepSeek/GLM-class models that carry per-tensor `k_cache_s`/`v_cache_s` scales, not as a general
  "pick your KV type" option. Requesting either combination still works:
  `ggml_cuda_flash_attn_ext_vec()` falls back to the f16-f16 instance with a one-time warning.
  `build-llamacpp-rocm.sh` passes `-U GGML_CUDA_FA_QUANTS` so the cached value of an older configure
  cannot survive the change of the default.

Measured, `llama-bench`, Pro VII, `-fa on -ctk q8_0 -ctv q8_0 -p 0 -n 64`, e2e tg t/s (d=0 is
unchanged by any of this):

| model (gqa -> ncols2) | depth | VEC (`force_convert`) | native tile | f16 KV | native vs VEC |
|---|---|---:|---:|---:|---:|
| Spark 4B (gqa 4 -> 4) | 4096 | 95.29 | **98.69** | 110.62 | +3.6% |
| Spark 4B | 8192 | 89.63 | **93.50** | 105.98 | +4.3% |
| Spark 4B | 16384 | 80.47 | **86.06** | 101.83 | +7.0% |
| Spark 4B | 32768 | 66.77 | **72.77** | 93.60 | +9.0% |
| Qwen3.5-9B (gqa 8 -> 8) | 8192 | 77.90 | **80.09** | - | +2.8% |
| Qwen3.5-9B | 16384 | 71.23 | **74.69** | - | +4.9% |
| Ternary-Bonsai-2.5-27B (gqa 6 -> 2) | 16384 | 30.98 | 29.26 | - | **-5.5%** |
| Ternary-Bonsai-2.5-27B | 60000 | 23.67 | 14.09 | - | **-40%** |

The win scales with `ncols2`, as expected: the dequant writes an f16 LDS tile that is paid once per
Q column of the block, so a 4-column tile amortizes it 4x better than a 2-column one, while at
`ncols2 = 1` (no GQA grouping) it re-reads K/V per Q head. Hence the `gqa_ratio % 4 == 0` gate; gqa 6
(ncols2 2) and ungrouped shapes keep their previous kernel. The 27B at 60k also shows why the gate
matters: the same model improved 22.6 -> 23.7 t/s before the gate existed, i.e. the *prefill-oriented*
tile was being applied to decode where it is 40% slower.

Not parity with f16 yet: 7-15% behind on gqa 4 at 8k-32k, 3-5% on gqa 8. The remaining gap is the
dequant itself: per 32 weights the f16 tile issues 16 `v_dot2` and nothing else, the q8_0 tile issues
the same 16 `v_dot2` plus ~48 conversion ops (16 int->f16, 16 pack, 16 `hmul2`) and expands to the same
f16 LDS tile. At these depths the kernel is not bandwidth bound, so halving the global bytes does not
pay for the conversion. Closing it needs `v_dot4_i32_i8` on an int8 LDS tile (no conversion, 4 MAC per
instruction, half the LDS), which changes the PV accumulation too (P must be quantized per row, V per
32-block scale folded after the dot) - see the open item below.

Rejected in this round (all measured on Spark 4B, `-d 8192 -n 64`, e2e vs the 103.3-103.7 t/s of the
current loader):

| change | result |
|---|---|
| dequant loaders store 16 B per thread (one 8-value chunk) instead of one q8_0 block, so a warp writes a contiguous 512 B run; motivated by the V tile's 16-way LDS bank conflict on the block-per-thread store | **-6%** (97.0-98.2). Store conflicts are not the limiter |
| same, plus per-lane rotated store order to spread the 4 bank groups | **-5%**, and the same pattern lost on the q4_0 loader |
| `q8_0` K + f16 V native launch (diagnostic, split the K and V cost) | K side is *cheaper* than f16 K; the penalty is on the V side. Removed again; asymmetric KV is not a target |

Side findings worth keeping:

- The per-op `GFXPROF` difference protocol (FA `tot_ms` at `-n 1` vs `-n 129`) is unusable once
  prefill and decode can take different kernels: the fill's kernel changes with
  `GGML_CUDA_FATTN_PATH`, so the subtraction no longer cancels. Use e2e tg for this comparison.
- Session drift on this box is 5-10% once the GPU has been busy for an hour (a Minecraft launcher
  on the CPU makes it worse); interleave the variants and compare ratios within one session.
- On the 27B (`qwen35`, 17 attention layers, no SWA) the KV row list is not a multiple of
  `FATTN_KQ_STRIDE` (`n_kv = 16416` at `-d 16384`), so `gqa_opt_applies` is false, `ncols2 = 1`, and
  the tile falls back to converting all of K/V to an f16 shadow once per token. That is the
  pre-existing path (30.98 t/s at 16k) and it beats the in-kernel dequant at `ncols2 = 1`
  (29.26 t/s), which is another reason the gate keys on the grouping rather than on the types.

Validation: `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` 4539/4539 OK; PPL on Spark 4B with
`-ctk/-ctv q8_0` (c 1024, 2 chunks) identical on both paths, `22.3945 +/- 2.51249`; `llama-bench`
smoke pass on 0.8B/4B/9B/27B. Not validated: an MTP server run (speculative verify batches exercise
`Q->ne[1] == 2`, which now also takes the native tile, and the `kv_rows` fix above changes exactly the
paths MTP uses - see the 2026-11-12 conv-step note for why that matters), and a long-context
sampled-text determinism check.

Open items, in order of expected return:

1. int8/dp4a tile path for q8_0 K/V (both KQ and PV) - the only way to reach f16 parity, and it
   should pass it given the byte savings. `V_DOT8_I32_I4` (int4) is a separate, larger question, see
   the int4 section above.
2. `ncols2 = gqa_ratio` support for gqa ratios that are not powers of two (6 is common: any model
   with 24/4 heads). Needs config rows for the non-power-of-two `ncols` values the `ncols1` cascade
   instantiates (`64/6`, `32/6`, `16/6`, `8/6`) or a compile-time guard per cascade arm; then the
   27B-class geometry reads K/V once per block instead of 3x and can use the tile at all.
3. Pad the KV row list to `FATTN_KQ_STRIDE` so hybrid models without SWA get `ncols2 >= 2` at decode
   instead of the per-token f16 shadow.

Reproduce:

```sh
./build-llamacpp-rocm.sh   # only build path, all cores
llama-bench -m Spark-X2.6-4B-Q8_0.gguf -fa on -ctk q8_0 -ctv q8_0 -p 0 -d 8192 -n 64 -r 2
GGML_CUDA_FATTN_PATH=force_convert llama-bench ... # old VEC path
./build/bin/test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT
```

## Maintaining This Document

- Build with `./build-llamacpp-rocm.sh` and nothing else, with all threads (`-j$(nproc)`, which the
  script already uses). Never hand-run a partial `cmake --build build -j<n>` with a reduced `-j` or a
  single target: the HIP template instances dominate the build time and a reduced or partial build
  silently leaves the kernels that were not recompiled stale, which is how a source change gets
  measured against an old binary.
- Edit this file on every `git push` to `gfx906/mi50-optimization` or `origin/master` sync.
- Three places move together: the **Snapshot** (base, commit count, published tip), the **Commit
  Inventory** (one row per commit, oldest first) and the **Update Log** (one bullet per date, newest
  first, pointing at the section that has the detail). Keep them consistent; nothing else needs to
  restate a commit.
- Keep the commit table in `git log --reverse` order. The full commit bodies stay in
  `git show <sha>` - do not paraphrase from memory; the doc mirrors them for the current rounds and
  compresses older ones into the early-rounds table.
- Performance deltas come from commit messages and the measured runs behind them - include
  `llama-bench` / `llama-batched-bench` / `wikitext PPL` numbers when present, and say which model,
  quant, flags and device they were taken on. Numbers taken through a profiler or the bench harness
  need the caveat that applies (see the gotchas in "Decode and Prefill: measured and rejected").
- New feature sections go after the last dated feature section (currently the Q2_0/Q2_K and int4
  ones), not into the snapshot. Rejected work gets a row in a "measured and rejected" table rather
  than a section of its own.
- Prune on every rebase: collapse sections for work that is superseded (an old benchmark table, a
  rebase note) into a couple of lines, drop rows whose setting no longer exists, and re-check that
  every quoted "Section Name" reference still resolves.
