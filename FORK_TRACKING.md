# Fork Tracking - llama.cpp-MI50 (gfx906) vs Mainline

> Tracks divergence of this fork (`FirephoenixX02/llama.cpp-MI50`) from upstream `ggml-org/llama.cpp`.
> Branch: `gfx906/mi50-optimization` - ROCm/HIP optimizations for **MI50 / Vega20 (gfx906)**.

## Snapshot

| Field | Value |
|-------|-------|
| **Fork repo** | `https://github.com/FirephoenixX02/llama.cpp-MI50` |
| **Upstream** | `https://github.com/ggml-org/llama.cpp` |
| **Fork branch (published)** | `origin/gfx906/mi50-optimization` at `5758ad7bc9` (2026-12-21) - pre-2026-12-27-rebase tip; needs a force-push |
| **Local branch** | `gfx906/mi50-optimization` rebased onto `master` = `fd36a77cf9` (2026-12-27), 138 commits ahead |
| **Base / merge-base** | `fd36a77cf9` - `sampling: take top-k candidates straight from the logits when possible (#32458)` |
| **Base date** | 2026-12-27 |
| **Commits ahead of base** | 138 on `HEAD` (`git rev-list --count fd36a77cf9..HEAD`) |
| **Last doc update** | 2027-01-01 |
| **Upstream `origin/master`** | `fd36a77cf9` (2026-12-27) |
| **Latest benchmark base** | `fd36a77cf9` (2026-12-30, README single-stream table) |
| **Backup** | `backup/mi50-pre-rebase-20261227` at `5758ad7bc9`; older pre-rebase backups retained locally |
| **Donors** | `furnace/gfx906-perf` (`fc353a5ac`, `4f30c1bda`), `milpster/gfx906-llama-cpp`, `mx-llama.cpp`, `mi50-lab`, `ruby-gfx906` (R4 IQ repack) (see commit bodies and [Links & References](#links--references)) |

### Update Log

Newest first. Older rebase notes, donor tables and superseded benchmark runs were pruned; `git show <sha>`
keeps the full per-commit history.

- **2027-01-01** - Ported the Ruby (ruby-gfx906) R4 lossless IQ repack for IQ2_XXS / IQ2_XS / IQ2_S /
  IQ3_XXS / IQ3_S to the GCN repack buffer: 4-bit code plane plus a per-256-weight header with the
  original `d` and integer scales, dense and 3D expert stacks, decode matvec, 2-16 column and fused
  gate/up GLU decode, and MMQ dense/MoE tile GEMM. Verified against CPU `MUL_MAT` / `MUL_MAT_ID`
  with `ggml_quantize_chunk` on all five types (NMSE ~6e-5, activation quantization noise only).
  Benchmarked against upstream `fd36a77cf9` on requantized Qwen3.5-0.8B: pp512 +27.6% to +35.0%,
  tg128 +38.5% to +61.3% (see "R4 IQ repack (ruby-gfx906 port)" under Benchmarks).
- **2026-12-21** - MXFP4 repack on GCN (17 B/32 weights, VRAM-neutral) for dense/MoE decode, narrow
  batches, MMQ tiles and fused gate+up GLU. See "Latest rounds (2026-12-20..21)".
- **2026-12-20** - rebase onto `18e1bd7e51` (later moved to `fd36a77cf9` on 2026-12-27): upstream
  header splits and MMID signature changes, ThreadLocal graph-capture fix, IQ sign masks expanded
  with integer ops, repack kernels split into per-family TUs, F32 wave-per-row chunked loads, MMQ
  MoE padding-skip wide tile, README benchmarks refreshed. See "Latest rounds (2026-12-20..21)" and
  "Rebase / Merge Checklist".
- **2026-12-11** - batched Q2 decode matvec (`057b48b729`): 2..8 columns read the weight planes once,
  closing the batched-decode loss on Qwen3.5-9B Q2_K (+32% op-level at B=8); GDN prologue gate
  (`0b3591bedb`) keeps upstream's fused GDN prologue off the multi-token path on gfx906 (prefill
  +17.3% on 0.8B, +6.5% on 9B, decode unchanged, PPL bit-identical).
- **2026-12-06** - `q8_0` KV decode on the native FATTN tile when the geometry groups at least 4 Q
  columns; `GGML_CUDA_FA_QUANTS` drops dead bf16/fp8 instances; ccache launcher. See "FATTN on GCN".
- **2026-12-02** - Q2_0/Q2_K repack round: prefill GEMM 13.03 -> 16.0 TFLOPS (pp512 253.4 -> 305 t/s)
  via two live rows, factored Q2_0 epilogue and transposed LDS tiles. int4 `v_dot8` measured +25%
  and not taken; ten decode/prefill attempts measured zero or negative. See "Q2_0 / Q2_K Repack on
  GCN", "int4 Dot Product for the Q2 GEMM: measured +25%, not taken" and "Decode and Prefill: measured and rejected".
- **2026-11 and earlier** - see the commit inventory for the full list. Current features and
  still-relevant measured findings are summarized below; superseded rounds were removed.

### How to refresh this snapshot

```bash
# fetch upstream if you add it as a remote (recommended)
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch upstream master
git fetch origin

# base and drift
git merge-base --fork-point origin/master HEAD || git merge-base origin/master HEAD
git log --oneline --reverse origin/master..HEAD
git diff --stat origin/master..HEAD

# what upstream did since the base
git merge-base --fork-point origin/master HEAD
git rev-list --count fd36a77cf9..upstream/master

# if local is behind published
git log --oneline HEAD..origin/gfx906/mi50-optimization
```

---

## TL;DR - What this fork does

All changes target **gfx906 (MI50/Radeon VII) on ROCm/HIP**. Goal: make this GCN card performant for modern quantized models (Q2..Q6_K, Q8_0, Q5_1, Q4_0, IQ, MXFP4) and MoE/hybrid models (Qwen 3.x, Gemma 4, GDN) in both single-stream and concurrent decode.

Key pillars:

1. **GCN weight-repack buffer type** (`GGML_CUDA_REPACK`, default on for GCN) - transforms weights at
   upload into a coalesced plane layout (2-bit payload plus scales and `d` planes for Q2_0/Q2_K;
   16 B split-half nibbles plus 1 B e8m0 scale per 32 weights for MXFP4) so decode matvec streams
   coalesced (~58% -> ~89% HBM bandwidth on matvec). BF16 weights upload as F16.
2. **Repacked MMQ GEMM for prefill** - 2D-tiled dp4a GEMM consuming repacked planes directly, with
   wide MoE tiles and padded-column skip on the canonical MMQ path.
3. **Multi-quant + broadcast + MoE extensions** - Q2_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/Q5_1/Q4_0/IQ/
   MXFP4 in the repacked path, 2D weight x 3D activation broadcast (GDN hybrid), 3D MUL_MAT_ID /
   expert stacks, route cache and expert dedup.
4. **Concurrent-decode batching** - batched `ncols` matvecs and MoE per-token loops so 2-8 slots
   scale.
5. **GCN-specific correctness + micro-opts** - DPP warp reductions, GCN `solve_tri` cap, per-op
   GFXPROF profiler, ssm-conv / async memcpy / FATTN mask / HIP graph
   guard fixes, bench-swept gfx906 MMQ config, native `q8_0`/`q4_0` FATTN tile (shadow skip,
   `GGML_CUDA_FATTN_PATH`), FATTN `kv_rows` on tile and vector kernels, GDN prologue gate, and the
   fork's GDN/MoE fusions.

Known limits, measured (Pro VII, gfx906):

- **Decode** is HBM2-bound on 2-bit weights: on Ternary-Bonsai-2.5-27B Q2_0 (7.36 GiB weights/token)
  the matvec streams at ~534 GB/s in situ (~64% of the ~830 GB/s practical rate). It is not
  instruction-, issue- or occupancy-bound; structural attempts that lost are listed in "Decode and
  Prefill: measured and rejected".
- **Prefill** reaches 16.0 TFLOPS on the Q2_0 GEMM (34% of the 21.75 T-MAC/s register-only microbench)
  after the row/epilogue/LDS work; staging, barriers and tile shape were swept and further gains
  need a different feeding strategy. See "Where the prefill GEMM's time goes".
- **int4 (`v_dot8_i32_i4`)** has 2x the register dot rate (44.58 vs 21.75 T-MAC/s), but converts to
  +25% on the GEMM because the kernel is feed/stall bound, and needs 4-bit activations. See "int4 Dot Product for the Q2 GEMM: measured +25%, not taken".

---

## Commit Inventory (oldest -> newest)

| # | SHA (short) | Date | Title | Category | Origin |
|---|-------------|------|-------|----------|--------|
| 1 | `7e07e5a0b2` | 2026-06-09 | `ggml-hip: support k up to 64 in solve_tri, cap GCN at 64x64` | Fix / GCN cap | fork-original |
| 2 | `3cac9abd8f` | 2026-06-09 | `ggml-hip: DPP-based warp reductions on GCN` | Perf / ISA | fork-original |
| 3 | `f7006bfbdd` | 2026-06-10 | `ggml-hip: GCN Q4_K weight-repacking buffer type (GGML_CUDA_REPACK=1)` | Core infra | fork-original |
| 4 | `45a89e0e85` | 2026-06-10 | `ggml-hip: repacked int8 MMQ tile GEMM for GCN prefill` | Perf / Prefill | fork-original |
| 5 | `4a8a91c654` | 2026-06-10 | `ggml-hip: Q5_K/Q6_K/Q8_0 repack + 2D-x-3D broadcast for repacked weights` | Feature | fork-original |
| 6 | `964ea41d8a` | 2026-06-10 | `ggml-hip: retune the repacked Q8_0 matvec for small dense shapes` | Tuning | fork-original |
| 7 | `f384751c18` | 2026-06-10 | `ggml-hip: MUL_MAT_ID / 3D expert-stack support for repacked weights` | Feature / MoE | fork-original |
| 8 | `c98263c636` | 2026-06-10 | `ggml-hip: half-sub-block work units for the ID-matvec path` | Tuning | fork-original |
| 9 | `27730158f3` | 2026-06-10 | `ggml-hip: direct in-kernel expert routing -> MoE decode parity; repack default-on for GCN` | Perf / MoE | fork-original |
| 10 | `ce0ffbdcd4` | 2026-06-16 | `cuda: add Q3_K to the GCN weight-repack kernels` | Feature | fork-original |
| 11 | `04a3aaa965` | 2026-06-17 | `cuda: env-gated per-op GFXPROF profiler` | Debug / Tooling | fork-original |
| 12 | `53bac07a04` | 2026-07-11 | `cuda(gfx906): batched repacked matvec for concurrent decode` | Perf / Concurrency | cherry-pick |
| 13 | `0b5703f72a` | 2026-07-11 | `cuda(gfx906): batched repacked matvec for dense Q5_K` | Perf / Concurrency | cherry-pick |
| 14 | `233c6def7d` | 2026-07-11 | `cuda(gfx906): fold per-sequence ssm_out into the batched matvec` | Perf / GDN | cherry-pick |
| 15 | `ce2e06fdb9` | 2026-07-11 | `cuda(gfx906): always set device before async memcpy (#21140/#18313)` | Fix | cherry-pick (upstream #21140) |
| 16 | `fbfbfad828` | 2026-07-11 | `cuda: bound ssm_conv_long_token_f32 staging read to valid columns` | Fix | cherry-pick (upstream bug from #20128) |
| 17 | `d3b3ab7b30` | 2026-09-10 | `build: enable GCN repack for MI50 (gfx906) in ROCm build script` | Build | fork-original |
| 18 | `7741e8c1cf` | 2026-09-10 | `ggml/cuda: add Vega20 (gfx906) MMQ tuning for MI50` | Tuning / MMQ | fork-original |
| 19 | `38e0bc4a22` | 2026-09-10 | `ggml/cuda: port turbo GCN opts - add-id vec4, rope __sincosf, vecdotq fast` | Perf | fork-original turbo port |
| 20 | `0a2272afca` | 2026-09-10 | `docs: update FORK_TRACKING snapshot and file impact for 671a00b66` | Docs | fork-original |
| 21 | `9ec65a495e` | 2026-09-11 | `ggml/cuda: fix Vega Q2_0 MMQ gap, graph global capture, test filter` | Fix / Testing | fork-original |
| 22 | `82ff3d4677` | 2026-09-11 | `docs: sync FORK_TRACKING SHA for Vega fix` | Docs | fork-original |
| 23 | `9073fefdce` | 2026-09-11 | `docs: finalize FORK_TRACKING for Vega fix` | Docs | fork-original |
| 24 | `c8bace3f95` | 2026-09-13 | `ggml/cuda: GCN native q8_0 FATTN tile, FATTN mask fix, HIP graph kernel guard, MMQ padding` | Perf / Fix / FATTN+MMQ+Graph | port from `milpster/gfx906-llama-cpp` |
| 25 | `0c8a6105c9` | 2026-09-13 | `docs: update FORK_TRACKING for GCN native FATTN 9b984f6f8` | Docs | fork-original |
| 26 | `ec5749069e` | 2026-09-21 | `ggml/cuda: fall back to upstream GCN MMQ config for untuned J` | Fix / Rebase | fork-original |
| 27 | `d7965dedd7` | 2026-06-16 | `cuda: plain-FMA F32 GEMM for GCN without rocBLAS` | Perf / F32 | port from furnace `d1adf86fb`, sixvolts + Claude Opus 4.8 |
| 28 | `32ee1caf12` | 2026-09-14 | `cuda: skinny-M F32 GEMM for GCN (M <= 16)` | Perf / F32 | port from furnace `8c8ac0ee6`, sixvolts + Claude Fable 5.1 |
| 29 | `b3a51ed958` | 2026-09-23 | `cuda: register-blocked F32 GEMM for GCN, replacing the 16x16 tile` | Perf / F32 | port from furnace `674d0d666`, sixvolts + Claude Opus 5.5 |
| 30 | `c395665069` | 2026-09-23 | `cuda: tiled transpose path for dim-0 concat with a transposed src1` | Perf / Concat | port from furnace `19822e03a`, sixvolts + Claude Opus 5.5 |
| 31 | `ef2aebc930` | 2026-09-24 | `cuda: F32 matvec for few long rows on GCN (one workgroup per row)` | Perf / F32 | port from furnace `8d74e9e3c`, sixvolts + Claude Opus 5.5, tests dropped |
| 32 | `a05a30ed32` | 2026-09-24 | `cuda: re-enable the repacked gate/up/GLU fusion` | Perf / Fusion | port from furnace `bd43d856a`, sixvolts + Claude Opus 5.5 |
| 33 | `1e7b358ca7` | 2026-09-24 | `cuda: fuse the shared-expert gate tail (SIGMOID -> MUL -> ADD)` | Perf / Fusion | port from furnace `efdceeee4`, sixvolts + Claude Opus 5.5, qwen4exp SCALE/SILU parts excluded, tests dropped |
| 34 | `67370fabc1` | 2026-09-24 | `cuda: topk-moe - parallel rank selection for 256/512 experts on HIP` | Perf / MoE (reverted next) | port from furnace `4a8dee414`, sixvolts + Claude Opus 5.5 |
| 35 | `2c04dfa860` | 2026-10-01 | `ggml/cuda: add overlap check to shared-expert gate fusion` | Fix / Fusion guard | manual, subset of furnace `22a1849de` (sixvolts + Claude Opus 5.5), qwen4exp parts excluded |
| 36 | `e58d8f6923` | 2026-09-24 | `cuda: topk-moe - drop the rank-selection kernel` | Revert / MoE | port from furnace `a9356d3ed`, sixvolts + Claude Opus 5.5 (rank kernel slower, tests kept) |
| 37 | `e7afc7c120` | 2026-10-01 | `ggml/cuda: allow in-place aliasing in shared-expert fusion` | Fix / Fusion guard | manual, subset of furnace `d8e22b45e` (sixvolts + Claude Opus 5.5), qwen4exp parts excluded |
| 38 | `c408ad8bfa` | 2026-09-24 | `cuda: GCN F32 matvec with one wave per row (router, GDN beta/alpha)` | Perf / F32 | port from furnace `2658517c7`, sixvolts + Claude Opus 5.5, tests dropped |
| 39 | `cf0f10914b` | 2026-09-26 | `cuda: F32 row matvec - issue all loads up front for K=2560` | Perf / F32 | port from furnace `c60c156f1`, sixvolts + Claude Opus 5.5 |
| 40 | `06183a74ef` | 2026-09-27 | `cuda: get_rows - pack short rows into one block` | Perf / GET_ROWS | port from furnace `596c95b54`, sixvolts + Claude Opus 5.5 |
| 41 | `cab922196f` | 2026-09-27 | `cuda: HIP top-k radix select - parallel bin search` | Perf / TOPK | port from furnace `47e140b4d`, sixvolts + Claude Opus 5.5 |
| 42 | `4e373ab21c` | 2026-09-27 | `cuda: topk-moe - DPP lane moves in the argmax butterfly on GCN` | Perf / MoE | port from furnace `0a2860296`, sixvolts + Claude Opus 5.5 |
| 43 | `b22bf9d235` | 2026-10-01 | `docs: update FORK_TRACKING for furnace generic-opt ports with attribution` | Docs | fork-original |
| 44 | `4a42b2a544` | 2026-10-01 | `ggml/hip: Q5_1 repack for GCN (manual port of furnace 4998a31c5)` | Perf / Repack | manual port of furnace `4998a31c5` |
| 45 | `a18ae9629d` | 2026-10-01 | `ggml/hip: Q5_1 short-row seg matvec (manual port of furnace 91c65edd7)` | Perf / Repack | manual port of furnace `91c65edd7` |
| 46 | `1d2dbc6ee6` | 2026-10-01 | `ggml/hip: Q8_0 short-row seg and splitk matvec (manual port of furnace 5770fe67b)` | Perf / Repack | manual port of furnace `5770fe67b` |
| 47 | `8a4627e294` | 2026-10-01 | `ggml/hip: Q8_0 flat K320 and rowu K6144 plus GLU one-row wave (manual port of furnace 09115fed0, c0070db50, a765d59d8)` | Perf / Repack | manual port of furnace `09115fed0` |
| 48 | `717f925886` | 2026-10-01 | `ggml/hip: Q4_K MoE GLU 16-lane decode (manual port of furnace 112246080)` | Perf / Repack | manual port of furnace `112246080` |
| 49 | `f1deb325d1` | 2026-09-23 | `ggml-hip: fold the Q5_K high bit into int8 at LDS staging in the repacked MMQ` | Perf / MMQ | port from furnace `783fee0db`, sixvolts + Claude Opus 5.5 |
| 50 | `d07298d6bd` | 2026-09-23 | `cuda: repack MMQ MoE - hoist ids gather, parallel tile->expert map, occupancy 4` | Perf / MMQ | port from furnace `6bed0852d`, sixvolts + Claude Opus 5.5 |
| 51 | `8f309f34c8` | 2026-09-23 | `cuda: repack MMQ Q8_0 - b128 X/W LDS planes, K-tail skip, coalesced epilogue` | Perf / MMQ | port from furnace `efa372001`, sixvolts + Claude Opus 5.5 |
| 52 | `5704f8aeeb` | 2026-09-23 | `cuda: repack MMQ Q4_K MoE - 1-wave 64x16 tile, 4x4 per-lane micro-tile` | Perf / MMQ | port from furnace `2d06ccf8e`, sixvolts + Claude Opus 5.5 |
| 53 | `565947e7d8` | 2026-09-23 | `cuda: repack MMQ Q4_K MoE - drop the GGML_CUDA_REPACK_Q4K_OLD A/B path` | Cleanup / MMQ | port from furnace `243742bf5`, sixvolts + Claude Opus 5.5 |
| 54 | `83db053317` | 2026-09-23 | `cuda: repack MMQ Q8_0 dense - W register prefetch, occupancy 3` | Perf / MMQ | port from furnace `4d7f65477`, sixvolts + Claude Opus 5.5 |
| 55 | `bfab17c616` | 2026-09-26 | `cuda: merge dense repacked Q8_0 matvecs that share their activation` | Perf / Batching | port from furnace `782a256af`, sixvolts + Claude Opus 5.5, quantize via local pattern |
| 56 | `9513204259` | 2026-09-26 | `cuda: group sibling matvecs independent of the token count` | Perf / Batching | port from furnace `063188a8f`, sixvolts + Claude Opus 5.5 |
| 57 | `04cb031207` | 2026-09-26 | `cuda: merge F32 single-column matvecs that share their input` | Perf / Batching | port from furnace `8a1434bd1`, sixvolts + Claude Opus 5.5, launch block only (grouping already in 60) |
| 58 | `589463736c` | 2026-10-01 | `ggml/hip: Q8_0 matvec for 2-8 columns (manual port of furnace 5029cad4e)` | Perf / Repack | manual port of furnace `5029cad4e` |
| 59 | `99fc6f38bb` | 2026-10-01 | `ggml/cuda: repack MUL_MAT_ID route and activation cache (manual port of furnace 45f7f7eba)` | Perf / Cache | manual port of furnace `45f7f7eba` |
| 60 | `258f2f335c` | 2026-09-27 | `cuda: repacked MoE for 2-8 tokens through the per-slot decode kernels` | Perf / Batching | port from furnace `9d82e1845`, sixvolts + Claude Opus 5.5, LEVER-2 loop replaced by single-grid + expansion |
| 61 | `17e93031df` | 2026-09-27 | `cuda: faster 2-8 token forwards (split-K / short-row Q8_0, MoE GLU, F32)` | Perf / Batching | port from furnace `eadd8281a`, sixvolts + Claude Opus 5.5, GLU adapted to local quantize |
| 62 | `9c2fe1051c` | 2026-09-27 | `cuda: small-batch paths up to 16 tokens` | Perf / Batching | port from furnace `acf92306c`, sixvolts + Claude Opus 5.5 |
| 63 | `76940c54ff` | 2026-10-01 | `ggml/cuda: Q8_0 fused GLU and per-graph activation cache (manual port of furnace 8ac1bc756)` | Perf / Fusion+Cache | manual port of furnace `8ac1bc756` |
| 64 | `e25844fb2c` | 2026-09-27 | `cuda: fold one-column broadcast slices into the Q8_0 nc matvec; nc load prefetch` | Perf / Repack | port from furnace `9791f13e8`, sixvolts + Claude Opus 5.5, broadcast-fold deferred (LEVER-4 kept) |
| 65 | `c651c3834e` | 2026-09-28 | `cuda: flatten contiguous src1 slices in repacked mul_mat; repack check covers 3D src1 and ids views` | Perf / Repack | fork-original |
| 66 | `9eda6dd542` | 2026-09-28 | `cuda: single-token fusions for a few columns (verify batches, several sequences)` | Perf / Fusion | fork-original |
| 67 | `f9a545999b` | 2026-10-01 | `docs: update FORK_TRACKING for repack tiling ports with attribution` | Docs | fork-original |
| 68 | `a3e820f6ad` | 2026-10-01 | `tests: add SIGMOID_MUL_ADD whole-graph cases for shared-expert fusion` | Testing | fork-original |
| 69 | `e1a60e90b5` | 2026-10-05 | `ggml/cuda: port 11 furnace single-GPU opts (MoE, repack, MMQ, F32, topk)` | Perf / Repack | fork-original |
| 70 | `9034bd6672` | 2026-10-05 | `docs: update FORK_TRACKING for 11 furnace single-GPU ports` | Docs | fork-original |
| 71 | `5d1f213ace` | 2026-10-05 | `llama-batch: skip recurrent pos scan when batch pos is given` | fork-original | fork-original |
| 72 | `ce514ee59e` | 2026-10-05 | `ggml/cuda: native q8_0-K/q4_0-V FATTN tile on GCN` | Perf / FATTN | fork-original |
| 73 | `777028b8fd` | 2026-10-05 | `docs: update FORK_TRACKING for milpster gfx906 ports` | Docs | fork-original |
| 74 | `b07985d6cb` | 2026-10-18 | `docs: update FORK_TRACKING for GCN supports_op gate fix` | Docs | fork-original |
| 75 | `db813a1e96` | 2026-10-19 | `ggml/cuda: fix GCN repack buffer type iface for the new upstream hooks` | Fix / Rebase | fork-original (rebase adaptation) |
| 76 | `9eba67d63c` | 2026-10-19 | `docs: update FORK_TRACKING for the rebase onto upstream master 7951f601e` | Docs | fork-original (rebase adaptation) |
| 77 | `e721e7ad87` | 2026-10-19 | `ggml/cuda: make hipblas the default for F32 GEMM on gfx906` | Perf / F32 | fork-original |
| 78 | `d3e4a81b2b` | 2026-10-19 | `docs: add master-vs-fork benchmark and the F32 GEMM default flip` | Docs | fork-original |
| 79 | `b0953c70a1` | 2026-11-05 | `cuda: quantize all activation columns in ggml_cuda_mul_mat_repacked_multi` | Perf / Repack | fork-original |
| 80 | `09e199d6ce` | 2026-11-05 | `cuda: Q8_0 repack matvec with the activation in LDS for 2..4 columns` | Perf / Repack | fork-original |
| 81 | `b647094564` | 2026-11-05 | `ggml/cuda: RMS_NORM+MUL+ROPE fusion for M-RoPE / IMRoPE` | Perf / Rope | fork-original |
| 82 | `589a3f2c3e` | 2026-11-05 | `ggml/hip: per-type K-quant repack switches` | Perf / Repack | fork-original |
| 83 | `2bbb6f7030` | 2026-11-05 | `docs: update FORK_TRACKING for the furnace round-2 ports` | Docs | fork-original |
| 84 | `d5ac8df466` | 2026-11-05 | `ggml/hip: turn Q8_0 and Q5_1 repack on by default` | Perf / Repack | fork-original |
| 85 | `4c16adecd0` | 2026-11-05 | `docs: Qwen round-2 bench numbers, Q8_0/Q5_1 default-on flags and validation` | Docs | fork-original |
| 86 | `020030deda` | 2026-11-05 | `ggml/hip: BF16 -> F16 upload conversion repack for GCN` | Perf / Repack | fork-original |
| 87 | `851d92f60c` | 2026-11-06 | `cuda: bounds-check the MoE weighted-reduction fused-node walk` | Fix / Graph | port from `mx-llama.cpp ef7246cd9` |
| 88 | `ffc78c652d` | 2026-11-06 | `docs: gfx906 ISA optimization notes + build-object register audit tool` | Docs / Tooling | fork-original |
| 89 | `3302cd048f` | 2026-11-06 | `cuda: lds_nc column groups of 4 for NC = 6..8; rms_norm_mul_rope SGPR slim` | Perf / Repack + Rope | fork-original (restructure of the `69db7bf5d` port + notes sec. 12 SGPR slim); validated same day |
| 90 | `278cded84a` | 2026-11-06 | `docs: lds_nc column-group + rope SGPR slim validation results` | Docs | fork-original |
| 91 | `a6267e676a` | 2026-11-06 | `docs: trim fork-tracking - compress early rounds, dedup donor tables` | Docs | fork-original |
| 92 | `d8b68a3c85` | 2026-11-08 | `ggml/cuda: adapt GCN repack and HIP graph guard to the chunked graph API` | Perf / Repack | fork-original |
| 93 | `0d31b24711` | 2026-11-08 | `docs: update FORK_TRACKING for the rebase onto a691b2345` | Docs | fork-original (rebase adaptation) |
| 94 | `4825b66719` | 2026-11-09 | `ggml-hip: enable fast math like CUDA's -use_fast_math` | Perf / HIP | fork-original |
| 95 | `634a6ed2bb` | 2026-11-09 | `cuda: write GCN F32 GEMM chunks at the destination row stride` | Perf / F32 | fork-original |
| 96 | `021b45a77d` | 2026-11-09 | `cuda: add GGML_CUDA_FATTN_TILE_GQA fattn-tile ungrouping A/B on gfx906` | Perf / FATTN | fork-original |
| 97 | `b72b357eac` | 2026-11-09 | `docs: update FORK_TRACKING for HIP fast math, F32 ldc fix and the tile GQA A/B` | Docs | fork-original |
| 98 | `98b757ed4c` | 2026-11-09 | `cuda: fuse the GDN gate ADD -> UNARY -> MUL and the beta SIGMOID` | Perf / GDN | fork-original |
| 99 | `9f7aaa7e1b` | 2026-11-09 | `cuda: fused recurrent conv step for decode and verify` | Perf / GDN | fork-original |
| 100 | `e68fdf5ad1` | 2026-11-09 | `cuda: one launch for the GDN q and k l2 norms` | Perf / GDN | fork-original |
| 101 | `2091e2a658` | 2026-11-12 | `cuda: fix MTP garbage from the fused conv step consuming nothing` | Fix / Fusion | fork-original (shared conv-step scan backs both the elision and the fusion decisions) |
| 102 | `a14d8af172` | 2026-11-21 | `llama-memory : do not apply the destination's pending rollback to a cell added by seq_cp` | Fix / Memory | port of furnace `f654124d8` (sixvolts); hybrid-idx hunk QSA-only, excluded |
| 103 | `fd85b2ebc1` | 2026-11-21 | `docs: update FORK_TRACKING for the memory rollback snapshot fixes` | Docs | fork-original |
| 104 | `969f22082b` | 2026-11-23 | `cuda: read K/V through kv_rows in the GCN tile and vector kernels` | Perf / FATTN | fork-original (MMA-only gate; SWA window lists + per-slice lists) |
| 105 | `632da07786` | 2026-11-23 | `docs: update FORK_TRACKING for FATTN kv_rows on GCN` | Docs | fork-original |
| 106 | `dbc275a8a9` | 2026-11-27 | `hip : remove -fgpu-flush-denormals-to-zero, causes memory scheduling issue on MMQ MXFP4` | Perf / MMQ | fork-original |
| 107 | `974701563f` | 2026-11-27 | `ggml/cuda: bench-swept gfx906 MMQ tile config, one GCN config table` | Perf / MMQ | fork-original |
| 108 | `f3334c15ea` | 2026-11-29 | `ggml/cuda: resweep gfx906 MMQ J=64 rows over all quant types` | Perf / MMQ | fork-original |
| 109 | `c3092dda6d` | 2026-11-30 | `ggml/cuda: fix the rebase onto 616c931e4` | Fix / Rebase | fork-original (rebase adaptation) |
| 110 | `7867756225` | 2026-11-30 | `docs: update FORK_TRACKING for the rebase onto 616c931e4` | Docs | fork-original |
| 111 | `675ca9e2f0` | 2026-11-30 | `docs: add the fork section to the README, re-measure against 616c931e4` | Docs / Benchmark | fork-original |
| 112 | `c23d40a482` | 2026-11-30 | `docs: rewrite the README header as a fork-first page` | Docs | fork-original |
| 113 | `3ea883d7e9` | 2026-11-30 | `docs: add the batched decode numbers to FORK_TRACKING` | Docs / Benchmark | fork-original |
| 114 | `10a1f7cb2a` | 2026-12-01 | `llama : keep f32 hadamard rotations off the weight buffer type` | Fix / Repack + Hadamard | fork-original (a model with `prism.hadamard` metadata and repacked weights, Ternary-Bonsai Q2_0, aborted in `set_tensor` at load) |
| 115 | `9a4bc43d94` | 2026-12-01 | `ggml/cuda: repack Q2_0 and Q2_K weights on GCN` | Feature / Repack (2-bit) | fork-original, see "Q2_0 / Q2_K Repack on GCN" |
| 116 | `a0dae16d40` | 2026-12-01 | `ggml/cuda: drop the per-half sums from the Q2_0 matvec` | Perf / Repack (decode) | fork-original (Q2_0 stores `d*(q-1)`, so `ds.y` carries the whole block sum; Q2_K keeps its 4 `dp4a` per 16 weights) |
| 117 | `4b8f8e1db1` | 2026-12-01 | `ggml/cuda: split a Q2 row over fewer lanes so a wave covers more rows` | Perf / Repack (decode) | fork-original (per-lane work, not layout or lane utilization, is the limiter at K=4096..5120) |
| 118 | `9eef6192e3` | 2026-12-02 | `ggml/cuda: do not grow the repack xq slots while capturing` | Fix / Repack + HIP graphs | fork-original (capture pass fills the xq ring in a different order, so a slot could need `cudaMalloc` while capturing) |
| 119 | `03d67180ee` | 2026-12-02 | `ggml/cuda: keep two rows of the Q2 GEMM micro-tile live and factor the Q2_0 epilogue` | Perf / Repack (prefill) | fork-original, see "Where the prefill GEMM's time goes" |
| 120 | `f2570e29c5` | 2026-12-02 | `docs: rewrite FORK_TRACKING as a whole, cover the 2-bit work, prune superseded rounds` | Docs | fork-original |
| 121 | `ae2d5aa2e3` | 2026-12-02 | `ggml/cuda: transpose the Q2 GEMM LDS tiles so the row index is the fast axis` | Perf / Repack (prefill) | fork-original (bank conflicts 28.8M -> 9.0M cycles, VALUBusy 39.5% -> 57%) |
| 122 | `c031fb6d16` | 2026-12-02 | `docs: record the Q2 GEMM prefill work in FORK_TRACKING` | Docs | fork-original |
| 123 | `439af3efee` | 2026-12-06 | `build: drop the bf16 and fp8 FlashAttention instances` | Build / FATTN | fork-original |
| 124 | `db1d70dd92` | 2026-12-06 | `ggml/cuda: use the native q8_0 tile kernel for decode FATTN` | Perf / FATTN | fork-original |
| 125 | `010b520c2a` | 2026-12-06 | `docs: record the q8_0 decode FATTN round in FORK_TRACKING` | Docs | fork-original |
| 126 | `af92def3c0` | 2026-12-06 | `build: use ccache as the compiler launcher` | Build | fork-original |
| 127 | `bfeff53d68` | 2026-12-11 | `ggml/cuda: keep the vec kv_rows variant for every tile width` | Fix / FATTN (rebase follow-up) | fork-original (upstream `#32520` restricted the variant to `cols_per_block == 1` without softcap and asserts it) |
| 128 | `27155f97a9` | 2026-12-11 | `docs: update FORK_TRACKING for the rebase onto 9aeaa889c` | Docs | fork-original (rebase adaptation) |
| 129 | `0b3591bedb` | 2026-12-11 | `ggml/cuda: keep the GDN prologue kernel off the multi-token path on GCN` | Perf / GDN | fork-original (upstream's fused prologue instance is 2.2x the plain kernel on gfx906; see "GDN fusions and prologue gate") |
| 130 | `544f257448` | 2026-12-11 | `docs: record the GDN prologue gate and the re-measured bench` | Docs | fork-original |
| 131 | `057b48b729` | 2026-12-11 | `ggml/cuda: batch the decode columns in the Q2 repacked matvec` | Perf / Repack (decode) | fork-original (Q2 was the last repacked type without a batched `ncols` kernel) |
| 132 | `b34585559a` | 2026-12-11 | `docs: record the Q2 batched matvec and the Q2_K bench` | Docs | fork-original |
| 133 | `7f4220e5c7` | 2026-12-20 | `ggml/cuda: fix the 18e1bd7e51 rebase build and graph capture` | Fix / Rebase | fork-original (rebase adaptation) |
| 134 | `5057ec06ba` | 2026-12-20 | `ggml/cuda: expand IQ sign masks with integer ops` | Perf / IQ | port from mi50-lab strata-0.2.32-mi50.patch |
| 135 | `0907396c68` | 2026-12-20 | `ggml/cuda: split the repack-gcn kernels into per-family TUs` | Build / TU split | fork-original |
| 136 | `38c107ef56` | 2026-12-20 | `ggml/cuda: chunk GCN F32 wave-per-row matvec loads` | Perf / F32 | port from furnace 33ece2e9c + f34f4dec7 |
| 137 | `2d420e18d4` | 2026-12-20 | `ggml/cuda: skip padding columns in GCN MMQ MoE tiles` | Perf / MMQ | port from furnace eecd4a1d9 + f23b8f226 |
| 138 | `6744df186a` | 2026-12-21 | `ggml/cuda: port MXFP4 repack to GCN` | Feature / Repack | port from mx-llama.cpp a96f8aa92 |

> `git log --reverse --oneline fd36a77cf9..HEAD` reproduces this order. All SHAs in this table are
> from the current `fd36a77cf9` base; SHAs in older commit bodies that refer to earlier bases resolve
> only in the pre-rebase backups. Furnace ports keep original `Author: sixvolts <rigel@sixvolts.org>`
> and `Co-Authored-By: Claude` trailers via cherry-pick. Earlier filter excluded multi-GPU,
> server-only, tests-only, build-switch and unrelated-arch commits; GDN/qwen4exp exclusions were
> later relaxed where the fused GDN base made them viable.

---

## File-level Impact (vs `fd36a77cf9`)

Raw: 68 files, 20819 insertions(+), 279 deletions(-). The 2026-12-20 commit `0907396c68` split the
former 7362-line `repack-gcn.cu` into per-family translation units so they compile in parallel
(longest TU 35.2 s -> 13.6 s). Recent file movement is in the commit inventory; this table is the
current shape.

### What each file does

| File | Lines | Role in fork |
|------|-------|--------------|
| `ggml/src/ggml-cuda/repack-gcn.cu` | +1456 (new) | Host upload, repack buffer type, routing cache, dispatch; shared helpers moved out in the TU split. |
| `ggml/src/ggml-cuda/repack-gcn-common.cuh` | +326 (new) | Shared repack helpers/launch wrappers, env switches, Q4_K/KQ fences and hoists, MoE dedup. |
| `ggml/src/ggml-cuda/repack-gcn-matvec.cu` | +1566 (new) | Repacked decode matvecs, ncols/MoE/down-reduce paths. |
| `ggml/src/ggml-cuda/repack-gcn-mmq.cu` | +1738 (new) | Repacked MMQ tile GEMMs (dense and MoE) incl. MXFP4. |
| `ggml/src/ggml-cuda/repack-gcn-q8.cu` | +1265 (new) | Q8_0 specialized matvecs, LDS rows/columns and narrow-column variants. |
| `ggml/src/ggml-cuda/repack-gcn-glu.cu` | +768 (new) | Q8_0/Q4_K fused GLU matvecs and GLU16 paths. |
| `ggml/src/ggml-cuda/repack-gcn-q2.cu` | +384 (new) | Q2_0/Q2_K decode matvec and lane/row layout selection. |
| `ggml/src/ggml-cuda/repack-gcn-kq-nc.cu` | +207 (new) | K-quant narrow-column matvec variants. |
| `ggml/src/ggml-cuda/repack-gcn.cuh` | +94 (new) | Public API for the repack buffer type and `ggml_cuda_mul_mat_*_repacked`. |
| `ggml/src/ggml-cuda/mmq-config-gcn.cuh` | +111/-1 | Upstream GCN rows plus the bench-swept gfx906 block per type (`Q4_0 256/2/64`, `Q8_0 256/2/64`, `Q4_K 256/2/128`, `Q5_K 512/3/64`, `Q6_K 256/3/64`); `J > 64` keeps generic GCN rows. |
| `ggml/src/ggml-cuda/mmq-config.cuh` | +6/-4 | Config table dispatch updates for the fork table. |
| `ggml/src/ggml-cuda/mmq.cuh` | +28/-2 | GCN/Vega20 MMQ dispatch into the gfx906 config; GCN fixes. |
| `ggml/src/ggml-cuda/mmq.cu` | +9 | GCN wide MoE tile selection (`GGML_CUDA_NO_MMQ_MOE_WIDE` opt-out). |
| `ggml/src/ggml-cuda/mmq-vec-dot.cuh` | +122 (new) | `_jsup` Q8_0/Q8_0_16 dot variants skipping padded columns past `j_sup` for MoE tiles. |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh`, `mmq-few.cu` | +14/-22, +2/-4 | IQ sign-mask expansion with integer multiply/mask and byte-wise negate (`mi50-lab`). |
| `ggml/src/ggml-cuda/quantize-unpack.cuh` | +11 | Shared IQ sign/negate helper. |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | +270/-14 | Repack hooks, `mi50_force_link`, graph chunk/kernel-func guard, `set_device`/async-memcpy fix, fusion hooks, graph-capture cleanup. |
| `ggml/src/ggml-cuda/fusion.cu` | +231/-7 | Fork fusion hooks: repacked GLU, shared-expert gate tail, residual ADD -> RMS_NORM -> MUL, MoE down+reduction, GDN gate, conv step, GDN q/k norm pair, Q8_0/F32 multi-matvec. |
| `ggml/src/ggml-cuda/fusion.cuh` | +3 | `ggml_cuda_try_fuse_f32_multi` declaration. |
| `ggml/src/ggml-cuda/common-context.cuh`, `common-reduce.cuh` | +45, +79 | GCN DPP/reduce helpers and context/route-cache structs after upstream header splits. |
| `ggml/src/ggml-cuda/graph.cuh` | +9/-1 | Per-chunk `kernel_funcs` + `unstable_disabled` (HIP kernel-set guard), merged with upstream cluster check. |
| `ggml/src/ggml-cuda/fattn-common.cuh` | +122 | `GGML_USE_HIP` FATTN native/convert policy (`GGML_CUDA_FATTN_PATH`), per-device free-mem probe, decode `gqa_ratio % 4` gate. |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | +515/-42 | GCN native `q8_0`/`q4_0` tile loaders, K/V gather through `kv_rows`, SW-pipelined KQ prefetch, narrow tile cascade, `GGML_CUDA_FATTN_TILE_GQA` A/B. |
| `ggml/src/ggml-cuda/fattn.cu` | +108/-14 | GCN native-tile predicates, alloc skip, decode tile routing, VEC vs TILE selection for quantized KV. |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | +10/-11 | Mask stride `s31` fix and `kv_rows` variant selection for every tile width/softcap (deliberate deviation from upstream restriction). |
| `ggml/src/ggml-cuda/mm.cu` | +790 | GCN F32 GEMM (plain-FMA/skinny/register-blocked/split-K), F32 row matvecs + multi-NC + chunked loads, hipblas default, transpose dispatch. |
| `ggml/src/ggml-cuda/norm.cu`, `norm.cuh` | +241, +9 | GCN vectorized fused RMSNorm+MUL(+ADD), `rms_norm_scale2` GDN q/k pair, fused norm+rope helpers. |
| `ggml/src/ggml-cuda/add-id.cu` | +114/-11 | Turbo `float4` vec4 + contiguous fast paths for MoE ADD_ID. |
| `ggml/src/ggml-cuda/rope.cu` | +56/-30 | GCN `__sincosf`/`__logf` in `rope_yarn`, f32 rounding before f16 store (`rope_store_cast`), SGPR slim. |
| `ggml/src/ggml-cuda/vecdotq.cuh` | +74/-25 | GCN fast b1/b2 memcpy, MXFP4 `v_perm`, Q8_0 fast path, IQ sign expansion. |
| `ggml/src/ggml-cuda/gated_delta_net.cu` | +13/-1 | GDN prologue gate: refuse upstream's fused prologue instance on GCN for `n_tokens > 1` (`GGML_CUDA_GDN_PROLOGUE` override). |
| `ggml/src/ggml-cuda/ssm-conv.cu`, `.cuh` | +373/-1, +11 | Fused recurrent conv step (GET_ROWS -> CONCAT -> tail CPYs + SSM_CONV/SILU), shared `conv_step_scan`, OOB staging bound fix. |
| `ggml/src/ggml-cuda/unary.cu`, `.cuh` | +79, +10 | `sigmoid_mul_add` for shared-expert gate fusion. |
| `ggml/src/ggml-cuda/top-k.cu`, `topk-moe.cu` | +33/-13, +203/-12 | Radix-select bin search, partial-sum unroll, parallel rank selection for 256/512 experts, DPP argmax moves. |
| `ggml/src/ggml-cuda/getrows.cu`, `concat.cu` | +49, +78 | Short-row packing; tiled dim-0 transpose path. |
| `ggml/src/ggml-cuda/solve_tri.cu` | +62/-47 | `MAX_K_FAST` 64 + GCN 64x64 cap (cold path under fused GDN). |
| `ggml/src/ggml-hip/CMakeLists.txt` | +10 | HIP fast-math flags without flush-denormals. |
| `ggml/CMakeLists.txt` | +1/-1 | Default `GGML_CUDA_FA_QUANTS` trimmed to `q4_0-q4_0;q8_0-q8_0;f16-f16`. |
| `build-llamacpp-rocm.sh` | +40 (new) | ROCm 7.2.4 (`/opt`) build script with GPU_TARGETS=gfx906 and ccache launcher. |
| `bench/mmq/*` | +6306 (new) | Static residency/timing sweep drivers, CSVs and `RESULTS.md` behind the gfx906 MMQ rows. |
| `MI50_ISA_OPTIMIZATION_NOTES.md`, `amdgcn-audit.py` | +490, +191 | gfx906 ISA digest and per-kernel VGPR/SGPR/LDS audit from HIP code-object metadata. |
| `tests/test-backend-ops/*` | +52/-5 | `matches_filter`, 512-expert topk, `SIGMOID_MUL_ADD`, `kv_rows` FA cases, M-RoPE/IMRoPE `rope_dims`, GEMM cases. |
| `src/llama-batch.cpp` | +8/-3 | Skip recurrent position scan when batch positions are given. |
| `src/llama-memory-recurrent.cpp` | +5 | Clear destination's pending rollback on `seq_cp`. |
| `src/llama-model.cpp` | +9/-6 | Extra-buffer-type precedence in GPU buft list; hadamard rotation tensor stays out of repack buft. |
| `docs/build.md`, `.gitignore`, `README.md` | +1/-1, +1, +116/-1 | Fork build script/target notes, local artifacts, fork-first README. |
| `FORK_TRACKING.md` | this doc | Fork tracking. |

---

## Latest rounds (2026-12-20..21)

- **Rebase to `18e1bd7e51`, then `fd36a77cf9`** (`7f4220e5c7`): adapt to upstream header splits and
  MMID signature changes, and switch graph capture from `hipStreamCaptureModeGlobal` to
  `ThreadLocal` so other streams are not invalidated during capture. README benchmarks refreshed on
  `18e1bd7e51`. The branch was then rebased onto `fd36a77cf9` (2026-12-27)
  without a new benchmark pass.
- **IQ sign masks with integer ops** (`5057ec06ba`): replace `__vcmpne4`/`__vsub4` with a
  multiply/mask and byte-wise negate (IQ grid bytes are never zero, so the add cannot carry across
  bytes). Covers IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S in vecdotq, MMQ load tiles and mmq-few. Validated
  on gfx906: MUL_MAT 3041/3041 (574 IQ cases), MUL_MAT_ID IQ 222/222, IQ3_XXS PPL unchanged at
  19.2873, Qwen3.5-0.8B IQ3_XXS tg128 290.55 -> 302.28 t/s (+4.0%), pp512 within noise.
- **Repack kernel TU split** (`0907396c68`): move matvec, Q8, MMQ, GLU, Q2 and K-quant ncols kernels
  out of `repack-gcn.cu` into per-family TUs; host upload/buft/routing/dispatch stay in
  `repack-gcn.cu`, shared helpers in `repack-gcn-common.cuh`. Build clean; MUL_MAT 3041/3041 and
  MUL_MAT_ID 1761/1761.
- **F32 wave-per-row chunked loads** (`38c107ef56`): `gcn_f32_matvec_rows_chunk` issues `CH` float4
  loads of A and each activation column before the FMAs; F32 NC chunks columns up to 16, extending
  the few-row range to 128 for gates and 32 for routers. Qwen3.5-0.8B BF16 tg128 +0.5 to +0.8%, pp512
  unchanged, batched B=1..12 no consistent gain. Opt-out `GGML_CUDA_NO_F32_ROWS_CHUNK=1`.
- **Canonical MMQ MoE padding skip + wide tile** (`2d420e18d4`): `_jsup` copies of Q8_0/Q8_0_16 DP4A
  dot functions skip columns >= `j_sup`, used only for Q8_0/NVFP4 at `J <= 64`; on GCN the MoE
  prefill tile width is `max(1.5 * mean, 32)` rounded to 16 from 4 tokens per expert. Ling-3.0-tiny
  Q8_0 MoE (repack off): pp512 2498-2567 -> 3562-3734 t/s (+42%), pp64 +5.5%, pp128 unchanged, tg32
  unchanged; `GGML_CUDA_NO_MMQ_MOE_WIDE=1` restores upstream behavior. The same change in the repack
  Q8_0 tile GEMM was neutral/slower and was reverted.
- **MXFP4 repack on GCN** (`6744df186a`): 16 B split-half nibbles plus 1 B e8m0 scale per 32 weights
  (17 B/block, VRAM-neutral). Covers dense and MoE decode matvecs, narrow batches, MMQ tiles and
  dense fused gate+up GLU. Disable with `GGML_CUDA_REPACK_MXFP4=off`.

---

## Benchmarks

Numbers below are from README, measured on one Radeon Pro VII, ROCm 7.2.4, `llama-bench -m <model>`
default flags, 5 reps, best of two rounds; upstream baseline `fd36a77cf9` built with the same
`build-llamacpp-rocm.sh`. Older `18e1bd7e51` / `9aeaa889c` / `616c931e4` tables were superseded and
removed.

| Model | Quant | Test | upstream `fd36a77cf9` | fork | Delta |
|-------|-------|------|---------------------:|-----:|------:|
| Qwen3.5-9B | UD-Q4_K_XL | pp512 | 891.19 | 1028.50 | +15.4% |
| Qwen3.5-9B | UD-Q4_K_XL | tg128 | 76.30 | 97.01 | +27.1% |
| Qwen3.5-9B | UD-Q2_K_XL | pp512 | 882.87 | 1002.88 | +13.6% |
| Qwen3.5-9B | UD-Q2_K_XL | tg128 | 82.11 | 95.99 | +16.9% |
| Qwen3.5-0.8B | BF16 | pp512 | 4373.15 | 7124.89 | +62.9% |
| Qwen3.5-0.8B | BF16 | tg128 | 225.56 | 227.80 | +1.0% |
| Spark-X2.6-4B | Q8_0 | pp512 | 1770.74 | 2222.32 | +25.5% |
| Spark-X2.6-4B | Q8_0 | tg128 | 108.63 | 122.55 | +12.8% |

### R4 IQ repack (ruby-gfx906 port)

Qwen3.5-0.8B-BF16 requantized with `llama-quantize --pure` to each R4-covered format
(`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`; IQ2 used a 20-chunk imatrix from
`wikitext-2-raw/wiki.train.raw`, IQ3_XXS also used it). One Radeon Pro VII, ROCm 7.2.4,
sequential ABBA rounds, `llama-bench -r 5 -ngl 99 -p 512 -n 128`, best of two rounds
(four for IQ3_S). The parallel-run numbers from the first attempt were discarded.

| Model (0.8B) | Quant | Test | upstream `fd36a77cf9` | R4 repack | Delta |
|--------------|-------|------|---------------------:|----------:|------:|
| Qwen3.5-0.8B | IQ2_S | pp512 | 6612.25 | 8435.03 | +27.6% |
| Qwen3.5-0.8B | IQ2_S | tg128 | 233.12 | 348.68 | +49.6% |
| Qwen3.5-0.8B | IQ2_XS | pp512 | 6594.09 | 8490.07 | +28.8% |
| Qwen3.5-0.8B | IQ2_XS | tg128 | 233.28 | 345.73 | +48.2% |
| Qwen3.5-0.8B | IQ2_XXS | pp512 | 6655.24 | 8583.48 | +29.0% |
| Qwen3.5-0.8B | IQ2_XXS | tg128 | 233.74 | 361.45 | +54.6% |
| Qwen3.5-0.8B | IQ3_S | pp512 | 6360.86 | 8590.29 | +35.0% |
| Qwen3.5-0.8B | IQ3_S | tg128 | 217.70 | 351.10 | +61.3% |
| Qwen3.5-0.8B | IQ3_XXS | pp512 | 6490.85 | 8654.99 | +33.3% |
| Qwen3.5-0.8B | IQ3_XXS | tg128 | 247.29 | 342.40 | +38.5% |

### Batched decode 1..12 requests

`llama-batched-bench -ngl 99 -fa 1 -c 12288 -npp 128 -ntg 128 -npl 1,2,4,8,12`, same
`fd36a77cf9` builds/session, two interleaved rounds, best of two.
Every row holds the KV cache at 256 tokens per slot; S_PP / S_TG are aggregate t/s over the batch.

**Qwen3.5-0.8B BF16**

| B | S_PP upstream | S_PP fork | Delta | S_TG upstream | S_TG fork | Delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 378.54 | 1975.52 | +421.9% | 222.55 | 224.74 | +1.0% |
| 2 | 4055.77 | 5609.36 | +38.3% | 377.78 | 360.37 | -4.6% |
| 4 | 4678.92 | 6774.28 | +44.8% | 463.70 | 451.03 | -2.7% |
| 8 | 4673.77 | 7014.08 | +50.1% | 449.65 | 447.23 | -0.5% |
| 12 | 4430.36 | 7391.23 | +66.8% | 369.02 | 624.85 | +69.3% |

**Qwen3.5-9B UD-Q2_K_XL**

| B | S_PP upstream | S_PP fork | Delta | S_TG upstream | S_TG fork | Delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 810.68 | 751.51 | -7.3% | 82.33 | 95.17 | +15.6% |
| 2 | 876.77 | 925.39 | +5.5% | 126.88 | 164.11 | +29.3% |
| 4 | 888.01 | 1011.61 | +13.9% | 160.85 | 214.40 | +33.3% |
| 8 | 870.31 | 1013.90 | +16.5% | 226.81 | 271.77 | +19.8% |
| 12 | 863.30 | 975.83 | +13.0% | 246.07 | 242.39 | -1.5% |

**Spark-X2.6-4B Q8_0**

| B | S_PP upstream | S_PP fork | Delta | S_TG upstream | S_TG fork | Delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 1641.51 | 1608.51 | -2.0% | 107.82 | 121.18 | +12.4% |
| 2 | 1837.15 | 2094.88 | +14.0% | 206.38 | 205.73 | -0.3% |
| 4 | 1844.65 | 2302.20 | +24.8% | 313.39 | 305.55 | -2.5% |
| 8 | 1862.05 | 2342.32 | +25.8% | 374.01 | 438.33 | +17.2% |
| 12 | 1796.89 | 2141.94 | +19.2% | 485.54 | 520.75 | +7.3% |

- Prefill leads by 38-67% on the 0.8B (B >= 2), 6-17% on the 9B (B >= 2; B = 1 is -7.3%) and
  14-26% on the 4B (B >= 2; B = 1 is -2.0%). Ignore the 0.8B B = 1 prefill delta (+422%): it is a
  first-batch one-time cost in the upstream build, not throughput.
- Decode is mixed: the 0.8B leads only at B = 12 (+69%, 369 -> 625 t/s) and is 0.5-4.6% behind at
  B <= 8; the 9B leads by 16-33% up to B = 8 and is 1.5% behind at B = 12; the 4B leads at B = 1
  (+12%) and at B >= 8 (+17% at B = 8, +7% at B = 12), and is within 3% at B = 2/4.
- Absolute levels depend on invocation order: `llama-bench -m <model>` measures tg128 after five
  pp512 reps, 4-5% lower than a fresh `-p 0 -n 128` process on this box.

---

## Q2_0 / Q2_K Repack on GCN

2-bit weights stream 0.28 B/weight; before this round they had no repack path and ran generic `mmvq`
(whose `vec_dot_q2_0_q8_1` builds a `v_perm_b32` index vector per group) plus stock MMQ. The repack
keeps the payload at 2 bits and fixes layout and planes (`9a4bc43d94` and follow-ups):

```
one u32 per 16-weight chunk, byte j and 2-bit field k hold weight 4k+j,
so (w >> 2k) & 0x03030303 is already the dp4a operand of q8_1 word k
  Q2_0 planes per row: quant plane (K/4 B, +16 B when K/4 is a power of two), then fp16 d per 64 weights
  Q2_K planes per row: the same quant plane, then sc|m per 16 weights, then fp16 d|dmin per 256 weights
same bytes per weight as the file
```

The activation stays in natural order, so the 2-bit fields are the dp4a operands directly. Kernels
mirror Q4_K: `mul_mat_vec_q2_repacked` (lane owns a 64-weight unit, `LPR` lanes split a row, `ROWS`
rows share an activation read) and `mmq_gemm_q2_repacked` (64x64x4 tile GEMM staging int8 in LDS).

Measured on Ternary-Bonsai-2.5-27B Q2_0, `-ctk q8_0 -ctv q8_0`, Pro VII:

| test | stock generic | repack | delta |
|---|---|---|---|
| tg128 | 30.93 t/s | **51.88 t/s** | +67.7% |
| pp512 | 255.52 / 251.06 | 253.87 / 252.73 | parity (noise) |
| PPL, wikitext | 11.0808 (3 chunks, repack off) | 11.0808 (3 chunks) / 11.9104 (8 chunks) | identical |

Decode-only win: prefill was compute-bound at the GEMM shape ceiling (later raised to 16.0 TFLOPS).
Follow-ups kept:

- Q2_0 stores `x = d*(q-1)`, so the offset is a whole 32-weight `q8_1` block sum already carried by
  `ds.y`; the four per-16 half `dp4a` against `0x01010101` are dropped for Q2_0 only
  (`a0dae16d40`).
- `LPR=32` with `ROWS=2` (8 rows/wave, 4 groups sharing the activation units) won at model level
  over 64/16 and rows 4/8 (`4b8f8e1db1`); isolated bandwidth does not rank configs the same way.
- Capture pass fills the `xq` activation ring in a different order; `repack_xq_reserve` now keeps
  every slot at the largest request seen, grown only outside capture, so capture never calls
  `cudaMalloc` (`9eef6192e3`).
- Batched Q2 decode (`057b48b729`): 2..8 columns share one plane read; +32% op-level at B=8 and
  closes the Q2_K batched decode gap (`GGML_CUDA_NO_Q2_NC=1` for A/B).

## Where the prefill GEMM's time goes

`rocprofv3 --pmc` works on gfx906 with ROCm 7.2.4 for small workloads (it hangs on the 27B model
load because PMC replays every dispatch). On the microbench shape 4096x4096x512 (kernel 1312 us, 60
CU at 1.7 GHz) the Q2_0 GEMM baseline 13.03 TFLOPS had VALU pipe 52% occupied (`dp4a` 25%), LDS wait
6.4%, 89% L2 hits, 8.5 waves/SIMD at 2 blocks/CU; the idle share is the 4x4 micro-tile's register
pressure (~124 of 128 VGPRs available at 2 blocks/CU). Controls: `__launch_bounds__(256,1)` gives
9.12 TFLOPS; double-buffered BK=4 staging 10.02. The register-only `sdot4` microbenchmark (21.75
T-MAC/s, 10 waves, ~30 VGPR, no LDS/barriers) is not reachable by a staged tile GEMM on this card.

Phase isolation showed staging costs 4%, barriers 2%, and bank conflicts were not the limit until
the layout changed. Improvements that landed:

- Keep two rows of the micro-tile live for Q2_0 (`RG = 2`, Q2_K keeps 4) and factor the Q2_0
  epilogue (`acc += d * (dx * (d0 + d1) - (s0 + s1))`): GEMM 13.03 -> 14.85 TFLOPS, pp512 253.4 ->
  286-292 t/s, PPL 11.9104 -> 11.9297 (+0.16%, different rounding), tg128 unchanged (`03d67180ee`).
- Transpose LDS tiles so row index is the fast axis (`ae2d5aa2e3`): bank-conflict cycles 28.8M ->
  9.0M, VALUBusy 39.5% -> 57%, VGPR 128+2 spills -> 127/no spills; GEMM 15.1 -> 15.8-16.0 TFLOPS,
  pp512 294 -> 305 t/s, Q2_K 12.96 -> 13.18, PPL unchanged. Cumulative Q2_0 prefill: **13.03 ->
  16.0 TFLOPS (+23%), pp512 253.4 -> 305 t/s (+20%)**.

After the conflict fix, removing staging and barriers is worth ~18% (18.7-19.4 TFLOPS), so staging
is the next cost. All four ways to hide it lost: BK=2 buffers -8%, 2-bit payload -11%, full 2-block
pipeline -2%, two-kernel split ~1.8x more traffic than it removes (32 kB LDS at 2 blocks/CU, staged
chunk 23.5 kB leaves no room for a second buffer without moving work into an already 57%-busy loop).

Measurement gotchas that cost time:

- `bench/mmq/mmq-bench.cpp` has a ~24 us floor per `ggml_backend_graph_compute` (even an m=16
  single-block shape reports 24.1 us), so short-shape GB/s is understated up to 1.8x. The Q2_0
  matvec's marginal rate is ~633-714 GB/s, not the 390-446 GB/s those runs show; the harness re-reads
  one tensor, so up to a third of that is L2 (8 MB) rather than HBM2.
- `rocprofv3 --kernel-trace` serialises dispatches: ~3.5 us for a one-wave kernel is tracing
  overhead, which is why deleting 1285 launches measured zero. Use a non-serialised profile or PMC
  counters before trusting per-kernel attribution under ~10 us.
- Standalone HIP microbenchmarks must link the ROCm the build uses
  (`-L/opt/rocm-7.2.4/lib -Wl,-rpath,/opt/rocm-7.2.4/lib`); with `/usr/bin/hipcc` they pick
  `libamdhip64.so.5` from `/lib/x86_64-linux-gnu` and abort with `free(): invalid pointer`.

## Decode and Prefill: measured and rejected

Structural attempts on the Q2_0 kernels, all measured on the same Pro VII with llama-bench and the
`bench/mmq` harness; listed so they are not retried.

| area | change | result |
|---|---|---|
| decode matvec | stage activation in LDS per block (80 B slots, 1 KiB chunks) | 0% at K=5120, -28% at K=17408 |
| decode matvec | emit activation `q8_1` from FWHT producer instead of `quantize_q8_1` | -0.0%; 1285 launches/4 tokens invisible (~0.1 us real) |
| prefill/decode prep | fold `ADD -> RMS_NORM -> MUL -> MUL(signs) -> Hadamard` into one kernel | -3%; norm full-row reduction pins to one block |
| decode matvec | persistent grid, one block per resident slot over row tiles | 0% at 94/357 MB, -3% at 25 MB |
| decode matvec | lane owns two adjacent units (1 KiB/row-group, 64 B in flight) | -2% at 25 MB, -4..-10% at 94 MB |
| prefill GEMM | `TM=8` (BM 128) at occupancy 1 | -14% (pp512 218 vs 253); bigger tile costs hiding waves |
| prefill GEMM | force 3 blocks/CU (`__launch_bounds__` occ 3) | -61% (5.23 TFLOPS); 48 of 85 regs spill |
| prefill GEMM | stage 2-bit payload instead of int8 (half LDS weight bytes) | +0.5% (noise) |
| prefill GEMM | BK=2 double-buffered chunk staging, 1 barrier/chunk | -4.3% (12.79 TFLOPS); retried after transpose -8% |
| prefill GEMM | whole-tile row group (RG=4) on transposed layout | -5% (15.1 vs 15.8) |
| prefill GEMM | Q2_0 scale plane as one float instead of four copies | Q2_0 +1-2% but Q2_K -4..-5%; shared kernel loses |
| prefill GEMM | full 2-bit payload + scalar scale, 2 x 14.3 KiB buffers, 1 barrier/chunk | -2% (15.2 vs 15.5) |
| prefill GEMM | two-kernel split: stage dp4a-ready weights to global, dot kernel no LDS | priced out: 4x bytes (29.4 GB model), ~470 ms traffic vs ~270 ms staging removed |

The Q2 GEMM's current shape and the four remaining hiding attempts are in "Where the prefill GEMM's
time goes".

## int4 Dot Product for the Q2 GEMM: measured +25%, not taken

`V_DOT8_I32_I4` exists on gfx906 and clang emits it from `__builtin_amdgcn_sdot8`: 8 signed 4-bit MACs
against `dp4a`'s 4. Register-only microbenchmark (Pro VII, 60 CU x 256 threads, 4 independent
accumulators): `sdot4` 21.75 T-MAC/s (83% of 26.1), `sdot8` 44.58 T-MAC/s (85% of 52.2) - the vendor
2x figure is real and it is the only 2x this hardware offers for these kernels.

A representative Q2 GEMM prototype (nibble weights in LDS, 4 `sdot8` per row/chunk, nibble
activations) measured GEMM 4096x4096x512 13.21 -> 16.36 TFLOPS (+23%) and pp512 on 27B Q2_0 253.4 ->
317.6/316.1 t/s (+25%); registers 125, no spills, 8 waves/SIMD, LDS 23552 -> 19456. Not taken:

1. +25% is not the 2x the instruction rate suggests: the current GEMM is at 6.7 T-MAC/s = 31% of the
   plain `sdot4` ceiling, so three quarters of its time is feeding/stalls; halving dots converts to
   about a quarter.
2. `v_dot8` needs 4-bit on both operands. Emulated prefill-only activation rounding on 8 x 512
   wikitext chunks: symmetric grid PPL 12.1417 (+1.94% vs 11.9104), asymmetric 16-level grid with
   zero point 11.6943 (-1.81%), both inside the +/-0.805 standard error. A real kernel would also
   need a per-32-weight sum-of-weights term for the activation zero point, like the Q2_K `smv` path.

Reopen only if the feeding/stall gap is understood first, or if a logit-level KLD run
(`bench/kld-compare.sh`, floor ~0.0095) shows the asymmetric 4-bit grid is cheaper than PPL over
4096 tokens can resolve.

---

## FATTN on GCN

### Native quantized-KV tile and decode routing

- `ggml_cuda_fattn_use_native_tile` probes free memory vs the f16 shadow per device (20% headroom);
  `GGML_CUDA_FATTN_PATH=auto|force_convert|force_native` selects the path for benches. `auto`
  keeps f16-convert while the shadow fits and switches to the native tile at deep KV, without
  reserving/writing a shadow at decode when the tile is chosen.
- Decode (`Q->ne[1] <= 2`) selects the tile when the dequant loaders apply and the launch groups at
  least 4 Q columns (`gqa_ratio % 4 == 0` + usual GQA conditions, `ggml_cuda_fattn_decode_use_tile`).
  At `ncols2 <= 2` the tile loses, so gqa 6 and ungrouped shapes keep their old kernel.
- Tile loaders gather K/V through `kv_rows`: `GGML_CUDA_FA_QUANTS` defaults to
  `q4_0-q4_0;q8_0-q8_0;f16-f16` (bf16 K/V uses the f16 shadow; fp8 needs hardware fp8 absent on
  gfx906). `build-llamacpp-rocm.sh` passes `-U GGML_CUDA_FA_QUANTS` so a cached older default cannot
  survive.
- `kv_rows` on the tile and vector kernels: the row list (`KV_rows_ptr + sequence*ne11`, negative =
  row 0) lets SWA layers walk only the sliding window (Spark 4B: 512 instead of 2304 columns at 2K
  context) and gives multi-sequence ubatches per-slice lists. The tile forwards `use_kv_rows`;
  `fattn.cu` lets GCN fall through to the regular vector/tile heuristic; `use_gqa_opt` derives KV
  length from the list. The vector variant is selected whenever `src[5]` is set, for every tile
  width and softcap (upstream restricts to `cols_per_block == 1` without softcap; the loaders here
  index the row list per KV position).
- Validation: `test-backend-ops -o FLASH_ATTN_EXT` 4539/4539 OK (including kv_rows cases: `nb` 1..512,
  `n_slices` 1/4, f16/q8_0, shuffled lists, `nb=2`, two `max_bias=8` ALiBi cases); PPL on Spark 4B
  with `-ctk/-ctv q8_0` identical on both paths (`22.3945 +/- 2.51249`).

Measured, `llama-bench -fa on -ctk q8_0 -ctv q8_0 -p 0 -n 64`, e2e tg t/s (d=0 unchanged):

| model (gqa -> ncols2) | depth | VEC (`force_convert`) | native tile | f16 KV | native vs VEC |
|---|---|---:|---:|---:|---:|
| Spark 4B (gqa 4 -> 4) | 4096 | 95.29 | **98.69** | 110.62 | +3.6% |
| Spark 4B | 8192 | 89.63 | **93.50** | 105.98 | +4.3% |
| Spark 4B | 16384 | 80.47 | **86.06** | 101.83 | +7.0% |
| Spark 4B | 32768 | 66.77 | **72.77** | 93.60 | +9.0% |
| Qwen3.5-9B (gqa 8 -> 8) | 8192 | 77.90 | **80.09** | - | +2.8% |
| Qwen3.5-9B | 16384 | 71.23 | **74.69** | - | +4.9% |
| Ternary-Bonsai-2.5-27B (gqa 6 -> 2) | 16384 | 30.98 | 29.26 | - | -5.5% |
| Ternary-Bonsai-2.5-27B | 60000 | 23.67 | 14.09 | - | -40% |

Rejected in this round (Spark 4B, `-d 8192 -n 64`, e2e vs 103.3-103.7 t/s): 16 B/thread dequant store
-6%; plus per-lane rotated store -5%; `q8_0` K + f16 V diagnostic showed the V side is the cost, not
K. Still not parity with f16: 7-15% behind on gqa 4 at 8k-32k and 3-5% on gqa 8, because the q8_0
tile issues ~48 conversion ops per 32 weights plus 16 `v_dot2`.

Open items, in expected return order:

1. **int8/dp4a tile path for q8_0 K/V** (both KQ and PV) - the only way to f16 parity; needs
   `v_dot4_i32_i8` on an int8 LDS tile, with P quantized per row and V block scale folded after the
   dot.
2. **Non-power-of-two `ncols2 = gqa_ratio` support** (gqa 6 is common: 24/4 heads): needs config
   rows (`64/6`, `32/6`, `16/6`, `8/6`) or a compile-time guard per cascade arm, so 27B-class
   geometry reads K/V once per block.
3. **Pad the KV row list to `FATTN_KQ_STRIDE`** so hybrid models without SWA get `ncols2 >= 2` at
   decode instead of the per-token f16 shadow.

Side findings worth keeping:

- The per-op `GFXPROF` difference protocol (FA `tot_ms` at `-n 1` vs `-n 129`) is unusable once
  prefill and decode can take different kernels: the fill's kernel changes with
  `GGML_CUDA_FATTN_PATH`, so subtraction no longer cancels. Use e2e tg for this comparison.
- Session drift on this box is 5-10% once the GPU has been busy for an hour; interleave variants and
  compare ratios within one session.
- On the 27B at `-d 16384` the KV row list is not a multiple of `FATTN_KQ_STRIDE` (`n_kv = 16416`),
  so `gqa_opt_applies` is false, `ncols2 = 1`, and the tile falls back to converting all K/V to an
  f16 shadow once per token - pre-existing path and another reason the gate keys on grouping.
- Earlier grouped-VEC decode variants measured 2-3x worse (decode attention concurrency is limited
  by KV heads x chunks; grouping cannot create work units); those falsified probes were pruned.

Reproduce:

```sh
./build-llamacpp-rocm.sh   # only build path, all cores
llama-bench -m Spark-X2.6-4B-Q8_0.gguf -fa on -ctk q8_0 -ctv q8_0 -p 0 -d 8192 -n 64 -r 2
GGML_CUDA_FATTN_PATH=force_convert llama-bench ... # old VEC path
./build/bin/test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT
```

### Tile GQA-limit experiment (default reverted to grouped)

Upstream skips tile GQA grouping at `Q->ne[1] > 16`; gfx906 always grouped (`gqa_limit = INT_MAX`).
Ungrouped won -12.5% on pp512 FA fill (KV working set <= 1 MB stays in L2) but lost +6% on pp4096
per-op FA once the KV window crosses L2 (8.4 MB at pp4096); e2e pp4096 grouped +0.2% on 9B, +0.9% on
0.8B. Deep prompts are common, so the default stays grouped. `GGML_CUDA_FATTN_TILE_GQA` (any set
value) re-enables the `gqa_limit = 16` shape for `DV <= 256 && DKQ != 192 && DKQ != 320`.

### Chunked GDN prefill: measured and rejected

mx-llama.cpp chunked `GATED_DELTA_NET` prefill kernel (CS 64/16 KDA gate, one launch instead of
per-token step kernel, `S_v <= 128`, `n_tokens >= 2*CS`, not landed): measured on 9B qwen35 pp4096
961.8-968.6 t/s (4-warp launcher 971.0) vs per-token step 989.1-999.2 (+67% op time, e2e -3.1%,
3/3). Step kernel wins on CTA efficiency; revisit only if a Kimi-class KDA model enters the bench
set or the chunk kernel's column layout is fixed.

---

## GDN fusions and prologue gate

- **Prologue gate** (`0b3591bedb`): upstream fuses q/k RMS-norm, beta sigmoid and gate softplus into
  `gated_delta_net_cuda` where the MMA kernel is unavailable; on gfx906 that instance needs 60 VGPR
  vs 44 and takes 104.5 ms for the 72 launches vs 47.9 ms plain + 3.1 ms fused q/k norm launch it
  replaces (2.2x). `ggml_cuda_gated_delta_net_prologue_supported` refuses it on GCN for
  `n_tokens > 1`; decode keeps it. Override with `GGML_CUDA_GDN_PROLOGUE=1|0`. Validation: 0.8B
  5827 -> 6838 pp512 (+17.3%), 9B UD-Q4_K_XL 960 -> 1023 (+6.5%), decode unchanged, PPL 13.0577
  bit-identical either way.
- **Gate fusion** (`98b757ed4c`): `add_unary_mul_kernel` in `unary.cu` folds
  `softplus(alpha + dt_bias) * ssm_a` (and opportunistically beta `sigmoid`) into one launch per
  recurrent layer/token using `ggml_can_fuse_subgraph({ADD, UNARY, MUL}, {MUL})`. Bit-exact,
  +1.3% tg on 9B (3/3), +0.3-0.7% pp4096; opt-out `GGML_CUDA_NO_ADD_UNARY_FUSION=1`.
- **Fused recurrent conv step** (`9f7aaa7e1b`): `conv_step_concat_f32` in `ssm-conv.cu` runs
  GET_ROWS(conv cache) -> RESHAPE -> CONCAT(state, x^T) and tail CPYs as one launch, elides the
  gather when nothing between gather and concat writes/reuses cache rows, and absorbs SSM_CONV/SILU
  via `ggml_cuda_conv_step_graph_optimize`. Cuts launches at 1 decode token (CONCAT 36 -> 0,
  GET_ROWS 76 -> 40 on 0.8B), PPL bit-identical, tg +1.4-3% (0.8B), +1.6-2% (9B). Gates:
  `GGML_CUDA_NO_CONV_STEP_FUSION=1` and `GGML_CUDA_NO_CONV_STEP_CONV=1`.
- **MTP corruption fix** (`2091e2a658`): elision and fusion decisions originally diverged on MTP
  graphs without state tails; fusion skipped 0 nodes and stock CONCAT ran over an elided
  never-computed gather, clobbering output. One shared `conv_step_scan` now backs both decisions
  (`conv_state_gather_elidable` requires `last > cat_idx`, fusion returns -1 on `last == i`).
  Lesson: sampled greedy text + determinism checks belong in conv-step validation, not just t/s.
- **GDN q/k norm pair** (`e68fdf5ad1`): two same-shape RMS_NORM -> SCALE pairs (q and k l2 norms)
  run as one launch via `rms_norm_scale2_f32` in `norm.cu`, using the single-pair dispatch shape and
  this tree's arithmetic for bit-identity; rejects differing strides/eps/scale/bias, misaligned
  pairs and output/input overlaps. +0.8% tg on 0.8B, parity on 9B, PPL bit-identical. Opt-out
  `GGML_CUDA_NO_NORM_PAIR_FUSION=1`.
- **Why no more GDN micro-opts**: on qwen35 at base `a691b2345`, the fused
  `GATED_DELTA_NET+cpy` op is 3.3-4.4% of GPU time in pp4096/decode (188.7 ms pp4096, 418/358 us/tok
  at d4K/d8K; FLASH_ATTN_EXT 4.6-6.4%); a 2x better GDN kernel moves the wall ~2%. Attention work
  pays on dense models (Spark pp4096 FA 23.8% of GPU time), not GDN hybrids. `solve_tri` is cold
  under fused GDN.

## Memory rollback snapshots

Current fix (`a14d8af172`, reduced to upstream's layout since the 2026-11-30 rebase): `seq_cp` clears
the destination's pending rollback (`rs_idx[seq_id_dst] = 0`) so it cannot roll back the cell it now
shares with the source. The displaced-cell extra-copy fix (the old `find_slot` snapshot
planes change) was superseded: upstream now widens the state tensor by `n_rs_seq` row groups and `build_rs`
derives `i0 = n_rs - state_copy->ne[0]`, so no extra `s_copy` planes exist. The conv-state/replay
half (`get_rs_replay`, `rep_*`) remains fork-visible and unchanged.

## BF16 -> F16 upload conversion

gfx906 has no bf16 compute, so stock dequantizes bf16 weights to f32 and runs Sgemm at half the
packed-f16 rate. 2D MUL_MAT BF16 weights are stored in the repack buffer as f16 instead:
`set_tensor` converts bf16 -> f16 row-major (`repack_bf16_as_f16_host`, same 2 bytes) and
`ggml_cuda_mul_mat` relabels the tensor BF16 -> F16 so the stock f16 mmvf/Hgemm path runs. Opt-outs:
`GGML_CUDA_REPACK_BF16=off` and `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`; `token_embd` stays in the
default buffer (loader maps it to GET_ROWS, which the repack buft gate rejects). Measured on
Qwen3.5-0.8B BF16: pp +30-35%, tg neutral; PPL ON 7.8480 vs OFF 7.8239 (bf16 -> f16 truncation,
inside the +/-1.03 error bar).

Crash pattern from the first WIP (fixed): the relabelled `ggml_tensor` stack copy never materialized
under HIP clang -O2 host codegen (address-escaped large frame struct), and `src0` kept stale stack
junk (`buffer=0x4` in `ggml_backend_buffer_get_usage`). Fix: `static thread_local` relabelled tensor
inside `ggml_cuda_mul_mat`. Rule: never put a `ggml_tensor` copy on the call frame when a pointer to
it escapes to another function; use `static thread_local`, heap, or mutate/restore in place.

## HIP fast math, F32 GEMM and F32 row matvecs

- HIP fast math is enabled in `ggml/src/ggml-hip/CMakeLists.txt` as
  `-funsafe-math-optimizations -fno-associative-math -fno-math-errno -fno-rounding-math -fsigned-zeros -fgpu-approx-transcendentals`.
  `-fno-finite-math-only` is implicit (INFINITY masking safe), `-fno-associative-math` keeps FP
  reductions ordered, and `-fgpu-flush-denormals-to-zero` was removed (`dbc275a8a9`) because it
  caused memory scheduling issues on MMQ MXFP4. Offline checks showed expf/tanhf/rsqrtf/1/x lower to
  native instructions; end-to-end bench was neutral on 9B/0.8B, kept for CUDA parity and expf/
  silu-heavy paths. Validation: SOFT_MAX/UNARY/FLASH_ATTN_EXT/RMS_NORM/RMS_NORM_MUL_ROPE 288/288.
- **hipblas is the default for F32 GEMM on ROCm 7.2.4** (`e721e7ad87`): `rocprofv3` on 0.8B BF16
  prefill: hipblas/Tensile 138.1 ms vs fork `gcn_f32_gemm_tn_rb/_splitk/_skinny` 234.4 ms GPU; pp512
  fork with hipblas 4767.3 vs custom 3347.3, base 4356.2. Quantized 9B neutral and PPL unchanged
  (`6.3304`, repack on). Custom path opt-in: `GGML_CUDA_GCN_F32_GEMM=1`.
- **F32 GEMM chunked-dst `ldc` fix** (`634a6ed2bb`): upstream `#29442` converts F16/BF16 to F32 in
  chunks and calls `ggml_cuda_mul_mat_cublas_impl<F32>` with a dst view (`ne[0]` = chunk rows,
  `nb[1]` = full stride); the fork's GCN kernels were passing `ne0` as output stride, corrupting
  later chunks. Skinny/tn_rb now pass `ldc = nb1/sizeof(float)`; split-K reduce gained `ne0`/`ldc`
  and scatters at destination stride (identity when `ldc == ne0`).
- **GCN F32 row matvecs / F32 GEMM family** remain in `mm.cu` as opt-in fallback and for the
  router/GDN beta/alpha rows; `38c107ef56` chunks wave-per-row A/activation loads (`CH` float4 up
  front, NC groups up to 16, few-row range 128 gates / 32 routers; tg +0.5-0.8%, batched neutral;
  opt-out `GGML_CUDA_NO_F32_ROWS_CHUNK=1`).

## Other current correctness and tooling notes

- **ISA digest and audit tool**: `MI50_ISA_OPTIMIZATION_NOTES.md` covers the Vega 7nm ISA, hazards,
  dot/packed ops and audit backlog; `amdgcn-audit.py` reads VGPR/SGPR/LDS/spill counts from HIP
  code-object metadata in `.o` files (occupancy `min(10, 1024/VGPR, 800/SGPR)` and
  `floor(64 KiB / LDS_per_wg)`). Re-run it after kernel changes; old per-kernel spill numbers were
  pruned with the superseded rounds.
- **HIP graph kernel-func guard** (`c8bace3f95`, per-chunk since upstream graph split): `hipGraphExecUpdate`
  does not validate `launch_bounds` on a function change, so a MUL_MAT_ID quantize-kernel swap
  replayed wrong geometry; `graph.cuh` tracks per-chunk kernel sets and `unstable_disabled`, and
  re-instantiates on change (`d8b68a3c85`, `7f4220e5c7` uses ThreadLocal capture).
- **GCN supports_op**: an earlier fork `supports_op` gate fix forced FILL/TRI/DIAG onto CPU (KDA/delta-net PPL blowup on
  Ling-3.0-tiny); upstream's `supports_op` now returns true for FILL/TRI and type-checks DIAG, so
  the current fork keeps only the GCN `SOLVE_TRI` cap.
- **FATTN mask stride** (`c8bace3f95`): `fattn-vec.cuh` uses `s31` instead of `ne11` for mask row
  stride under sequence-split slices; still fork-local (see Upstream Attention).
- **`llama-batch` recurrent pos scan** (`5d1f213ace`): skip the linear scan over recurrent cells
  when batch positions are already given.
- **Model buffer list precedence** (`10a1f7cb2a`): GPU buft list adds extra buffer types before the
  device default so weights prefer the repack buft; f32 hadamard rotation tensors stay on the
  device's plain buft instead of the repack buft.
- **MoE weighted-reduction empty tail** (`851d92f60c`): bounds-check the fused-node walk and keep
  zero-token allocation dependencies (ported from mx-llama.cpp `ef7246cd9`); last layer of a prefill
  micro-batch has no output rows, dropping the dependency node alternates node count/layout.

---

## Correctness Notes

- All repacked matvec/MMQ variants validated via wikitext PPL vs GEMM/canonical within noise (tokens
  in commit bodies). Q2_0/Q2_K: PPL 11.0808 with `GGML_CUDA_REPACK_Q2_0=0` and with repack, 3 chunks
  at `-c 512`, 11.9104 at 8 chunks; factored Q2_0 prefill epilogue 11.9297 (+0.16%); test-backend-ops
  MUL_MAT covers the types. Old 4-bit-activation GEMM variant measured and not landed (see "int4 Dot Product for the Q2 GEMM: measured +25%, not taken").
- `Q8_0`/`Q5_K`/`Q6_K`, MoE ID paths, BF16->F16 and FATTN paths checked with `ub=1` PPL and
  `ggml_cuda_mul_mat` single-token collapse (`n_tokens/ne11==1` unchanged for concurrent-decode
  batching commits).
- GDN gates: gate fusion and norm-pair fusion are bit-identical on/off; prologue gate PPL
  13.0577 bit-identical; conv-step PPL bit-identical but MTP sampled-text check is mandatory (see
  MTP fix).
- FATTN q8_0 native vs convert PPL bit-identical (`13.0639` on 0.8B at c1024x2 in the 2026-12-10
  validation; Spark 4B `-ctk/-ctv q8_0` `22.3945 +/- 2.51249` in the decode-tile round).
- Latest gfx906 backend test counts recorded in commit bodies: MUL_MAT 3041/3041 (574 IQ),
  MUL_MAT_ID 1761/1761, FLASH_ATTN_EXT 4539/4539 (before the 2026-12-20 rebase), GATED_DELTA_NET /
  SSM_CONV 43/43. Re-run on the current base before trusting a rebase.
- Env gates for A/B without rebuild are in the Build & Runtime Flags table. Removed flags
  (`GGML_CUDA_REPACK_MOE`, `GGML_CUDA_REPACK_NO_MMQ`, `REPACK_NOFOLD`,
  `GGML_CUDA_NO_NORM_MROPE_FUSION`, `GGML_CUDA_FATTN_GQA_VEC`, `GGML_CUDA_TOPK_MOE_SERIAL`,
  `GGML_CUDA_TRACE_CONV_STEP`) were pruned.

---

## Build & Runtime Flags

| Flag / Env | Default | Effect |
|------------|---------|--------|
| `GGML_CUDA_REPACK` (runtime env) | ON for GCN (`off`/`false`/`no`/`0` opts out) | Master switch for the repack buffer type. All `GGML_CUDA_REPACK*` switches are runtime env vars; no cmake option consumes them. |
| `GGML_CUDA_REPACK_Q3_K` / `_Q4_K` / `_Q5_K` / `_Q6_K` | ON (`0`/`off`/`false`/`no` opts out) | Per-type K-quant repack switches. Q3_K is relabelled/stored as Q6_K planes but the switch follows the tensor type (`_Q6_K=0` leaves Q3_K on Q6_K kernels, `_Q3_K=0` does not touch Q6_K). `_Q4_K=0` also drops fused gate/up GLU decode. Non-repacked tensors use stock MMQ/mmvq. |
| `GGML_CUDA_REPACK_Q8_0` / `_Q5_1` / `_Q5_0` | ON for GCN (`off` opts out) | Q8_0, Q5_1 and Q5_0 repack (Q5_1 K multiple of 32; Q5_0 also accepted now). |
| `GGML_CUDA_REPACK_Q2_0` / `_Q2_K` | ON for GCN (`0` opts out) | 2-bit repack: payload stays 2 bits, planes split quant + `d` (Q2_0) or quant + `sc\|m` + `d\|dmin` (Q2_K). Decode-only win; prefill parity with stock path. |
| `GGML_CUDA_REPACK_MXFP4` | ON for GCN (`off` opts out) | MXFP4 repack: 16 B split-half nibbles + 1 B e8m0 scale per 32 weights (17 B/block, VRAM-neutral); dense/MoE decode, narrow batches, MMQ tiles, dense fused gate+up GLU. |
| `GGML_CUDA_REPACK_BF16` | ON (`off` opts out; `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` also opts out) | 2D MUL_MAT BF16 weights stored as f16 in the repack buffer; relabels BF16 -> F16 so stock f16 mmvf/Hgemm runs. `token_embd` stays default buft. |
| `GGML_CUDA_REPACK_Q4_0` / `_IQ` | ON (`0` opts out) | Q4_0 repack and IQ4_NL / IQ4_XS nibble-plane repack (2D weights only). IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S use the lossless R4 repack (dense and 3D expert stacks). |
| `GGML_CUDA_NO_Q2_NC=1` | unset (batched kernel on) | Q2_0/Q2_K batched decode back to the per-column loop for A/B. |
| `GGML_CUDA_Q2_LPR` / `GGML_CUDA_Q2_ROWS` | auto (`32`/`16`/`64` by row length) / `2` | Q2 matvec lanes per row and rows per lane; `LPR=32` with `ROWS=2` is the model-level best. |
| `GGML_CUDA_Q3K_RELABEL=1` | ON (`0` keeps 3-bit kernels) | Q3_K stored/computed as Q6_K planes (exact). |
| `GGML_CUDA_NO_MMQ_NARROW=1` | unset | Restore 64-wide MMQ token tile for <= 48 columns. |
| `GGML_CUDA_NO_MMQ_MOE_WIDE=1` | unset | Restore upstream mean MoE tile width (disable GCN wide/prefill padding-skip). |
| `GGML_CUDA_NO_KQ_NC=1`, `NO_KQ_HOIST`, `NO_Q4K_FENCE` | unset | KQ/nibble 2..16-col matvec back to MMQ path; KQ hoisted loads / Q4_K sched fence off. |
| `GGML_CUDA_NO_MOE_DEDUP=1`, `NO_MOE_SMALL=1`, `REPACK_NO_ROUTE_CACHE=1` | unset | Few-token MoE expert-dedup GLU, small-MoE path, route cache off. |
| `GGML_CUDA_NO_Q8_LDS_NC` / `NO_Q8_LDS_ROWS` / `NO_Q8_NC` / `NO_Q8_NC_CHUNK` / `NO_Q8_NCU` | unset | Q8_0 staged-nc / activation-in-LDS / chunk / unroll variants off. |
| `GGML_CUDA_NO_Q8_MULTI` / `NO_Q8_MULTI_UNROLL` / `NO_Q8_EMIT` / `NO_Q8_GLU_UNROLL` / `NO_Q4K_GLU16` / `NO_GLU16_Q8` | unset | Q8_0 multi/emit/GLU variants and GLU16 paths off. |
| `GGML_CUDA_Q8_LDS_ROWS_ROUNDS=N` | auto (1 round, 2 from 64K rows) | Force resident-block round count of `q8_lds_rows`. |
| `GGML_CUDA_Q8_HOIST=1` / `GGML_CUDA_Q8_ROWU=all\|r2\|old` | unset / default rowu@6144 | Q8_0 hoist A/B; row-unrolled dispatch select. |
| `GGML_CUDA_GCN_F32_GEMM=1` | unset (hipblas default) | Use hand-written GCN F32 GEMM instead of hipblas. |
| `GGML_CUDA_NO_F32_SPLITK=1`, `NO_F32_ROWS`, `NO_F32_NC`, `NO_F32_MULTI`, `NO_F32_ROWS_CHUNK` | unset | Disable skinny-F32 split-K (with custom GEMM), F32 row matvecs, F32 NC path, F32 multi-matvec, chunked wave-per-row loads. |
| `GGML_CUDA_DOWN_REDUCE_R=N` / `_Q5_1_DOWN_R=N` / `_KQ_DOWN_R=N` | 4 (0 off) | Fused down+reduce / pack kernel row groups. |
| `GGML_CUDA_FATTN_PATH=auto\|force_convert\|force_native` | `auto` | FATTN quantized-KV path selector: `auto` probes free mem vs f16 shadow (20% headroom) per device, `force_*` overrides for bench. |
| `GGML_CUDA_FATTN_TILE_GQA=1` | unset (always-grouped) | Re-enables the `gqa_limit = 16` ungrouped shape (DV <= 256, DKQ not 192/320); loses at deep KV, kept only for A/B. |
| `GGML_CUDA_GDN_PROLOGUE=1\|0` | auto (GCN: off for `n_tokens > 1`, on for single-token decode) | Selects upstream's fused GDN prologue instance; gfx906 instance is 2.2x plain kernel, so prefill keeps separate ops + fork fusions. |
| `GGML_CUDA_NO_NORM_PAIR_FUSION=1` | unset (fusion on) | GDN q/k l2-norm RMS_NORM -> SCALE pair fusion off; bit-identical. |
| `GGML_CUDA_NO_CONV_STEP_FUSION=1` / `NO_CONV_STEP_CONV=1` | unset (fusion on) | GDN conv-step fusion off; second disables only SILU absorption. |
| `GGML_CUDA_NO_ADD_UNARY_FUSION=1` / `NO_ADD_NORM_FUSION=1` / `GGML_CUDA_DISABLE_FUSION` | unset | GDN gate ADD -> softplus -> MUL (+folded sigmoid) off / residual ADD into RMSNORM+MUL off / all fusion off. |
| `GGML_CUDA_NO_TOPK_RANK=1` | unset | 256/512-expert rank top-k off. |
| `GFXPROF=1` / `GFXPROF_NAMES` | unset | HIP-events per-op profiler; optional op-name labels. |
| `GGML_CUDA_REPACK_TRACE=1`, `REPACK_TRACE=1`, `GFXPROF`, `GGML_CUDA_FUSE_DEBUG` | unset | Repack dispatch/capture trace, mul_mat dispatch trace, profiler, fusion debug. |
| `GGML_CUDA_ALLREDUCE=internal\|nccl` | auto | Multi-GPU all-reduce backend choice (upstream). |
| `GPU_TARGETS=gfx906` | - | HIP compile target. |

Build via: `./build-llamacpp-rocm.sh` (requires `/opt/rocm-7.2.4`, all threads, do not use partial
builds).

---

## What Needs Upstream Attention

| Area | Status | Next step |
|------|--------|-----------|
| `ssm_conv_long_token_f32` OOB fix | Upstream bug (#20128), cherry-picked here (`fbfbfad828`) | Check `upstream/master`; PR if missing |
| `ggml_cuda_set_device` fix | Upstream #21140/#18313, still fork-local on `fd36a77cf9` | PR or drop when upstream contains it |
| `FATTN` mask `s31` fix | Fork-local fix (`c8bace3f95`): mask stride vs sequence-split slice length `ne11` | PR upstream if still missing |
| HIP graph kernel-func guard | HIP bug: `hipGraphExecUpdate` does not validate launch bounds on func change | Keep; consider upstreaming `graph.cuh` + `ggml-cuda.cu` |
| MoE weighted-reduction empty-tail | Fork-local bounds check + zero-token deps (`851d92f60c`) | Check if upstream walks past `n_nodes` on empty last-layer chains; PR if missing |
| GDN prologue fusion on non-MMA devices | Upstream fuses q/k norm + beta sigmoid + gate softplus into `gated_delta_net_cuda`; gfx906 instance 2.2x plain kernel (60 vs 44 VGPR) | Report upstream if non-MMA matters; fork keeps it off multi-token path (`0b3591bedb`) |
| FATTN GCN native `q8_0`/`q4_0` tile | Fork-only; GCN 64KB LDS compact vs f16 shadow; `gqa_ratio % 4` decode gate | Keep; `GGML_USE_HIP` gated, validated via free-mem probe |
| FATTN quantized-KV decode gap | Tile now covers grouped decode (`gqa % 4 == 0`), but no int8/dp4a path to f16 parity; non-power-of-two gqa and KV-row-list stride padding remain open | See "FATTN on GCN" open items; grouped-VEC and old native-at-ncols1 probes falsified |
| gfx906 MMQ config table | Bench-swept rows in `mmq-config-gcn.cuh`; upstream reshapes `mmq.cuh` often | Keep; expect rebase conflict; re-sweep if upstream layout changes |
| Repack buffer type | Fork-only, invasive (~20k diff lines including kernels/bench) | Keep fork-local, rebase-friendly, no hot-path cost when gated off |
| DPP warp reductions | GCN-only `#ifdef`; no CDNA/RDNA impact | Keep; re-check if upstream refactors reductions |

---

## Rebase / Merge Checklist

1. Update `origin/master` (or `upstream/master`):
   ```bash
   git fetch origin
   git rev-list --count fd36a77cf9..origin/master   # upstream commits since base
   ```
2. Rebase fork branch:
   ```bash
   git branch backup/mi50-pre-rebase-$(date +%Y%m%d)   # keep old HEAD reachable
   git checkout gfx906/mi50-optimization
   git rebase origin/master   # then force-push with lease
   ```
   Expected conflict areas: `ggml-cuda.cu` and `fusion.cu` (fusion hooks move), `fattn-tile.cuh` /
   `fattn-vec.cuh` / `fattn.cu` (native tile and `kv_rows`), `mm.cu` (F32), `norm.cu`, `mmq.cuh` /
   `mmq.cu` / `mmq-config-gcn.cuh`, `topk-moe.cu`, `top-k.cu`, `rope.cu`, `common*.cuh`, `graph.cuh`,
   the `repack-gcn*.cu` family (buft iface / MMID signature), `ssm-conv.cu`, `gated_delta_net.cu`,
   `src/llama-batch.cpp`, `src/llama-memory-recurrent.cpp`, `src/llama-model.cpp`, and
   `tests/test-backend-ops/*` (upstream splits these often).
   Keep upstream where it superseded fork code, re-express fork-only work on new APIs.
3. Verify no silent behavior change when repack is off (`GGML_CUDA_REPACK=0` PPL vs upstream) and
   `GGML_CUDA_FATTN_PATH=force_convert` matches the convert path; run conv-step MTP sampled-text
   check if touched.
4. Bump **Base / merge-base**, **Base date**, **Commits ahead**, **Last doc update**, published tip
   and **File-level Impact** (`git diff --shortstat origin/master..HEAD`).
5. Re-run `./build-llamacpp-rocm.sh` (all threads) and `test-backend-ops` on gfx906 (`-o MUL_MAT`,
   `-o MUL_MAT_ID`, `-o FLASH_ATTN_EXT`, `-o RMS_NORM`, `-o TOPK`, `-o SSM_CONV`,
   `-o GATED_DELTA_NET`) before pushing. Refresh README benchmark tables against the new base.
6. Prune: remove superseded benchmark tables, old rebase notes, dropped commits/flags and resolved
   open items instead of accumulating them; keep one row per current commit in the inventory.

---

## Branch Topology

```
upstream/master (ggml-org)        -----> fd36a77cf9  (2026-12-27, current base)
origin/master (this repo)        -----> fd36a77cf9
origin/gfx906/mi50-optimization   -----> 5758ad7bc9  (2026-12-21, published tip, pre-2026-12-27-rebase, needs force-push)
backup/mi50-pre-rebase-20261227   -----> 5758ad7bc9  (tip before the 2026-12-27 rebase)
local gfx906/mi50-optimization    -----> fd36a77cf9 .. 138 commits
```

Older backups (`backup/mi50-pre-rebase-20261018`, `-20261108`, `-20261130`, `-20261210`)
remain locally but are not current references.

---

## Links & References

- Donors / ports: `https://github.com/milpster/gfx906-llama-cpp`, `furnace/gfx906-perf` (local),
  `mx-llama.cpp`, `https://github.com/mi50-lab/mi50-lab` (`patches/strata-0.2.32-mi50.patch` for IQ
  sign masks). Commit bodies carry donor SHAs and attribution.
- Related docs: `MI50_ISA_OPTIMIZATION_NOTES.md`, `bench/mmq/RESULTS.md`, `README.md`, and the
  file-level impact table above.
- Upstream issues/PRs still relevant: `#20128`, `#21140` / `#18313`, `#32520`, `#34725`.

---

## Maintaining This Document

- Build with `./build-llamacpp-rocm.sh` and nothing else, all threads (`-j$(nproc)`, which the script
  already uses). Never hand-run a partial `cmake --build build -j<n>` with reduced `-j` or a single
  target: HIP template instances dominate build time and a partial build silently leaves stale
  kernels, which is how a source change gets measured against an old binary.
- Edit this file on every `git push` to `gfx906/mi50-optimization` or `origin/master` sync.
- Four places move together: **Snapshot** (base, commit count, published tip), **Commit Inventory**
  (one row per current commit, oldest first), **Update Log** (one bullet per recent date, newest
  first, pointing at the section with detail), and **Branch Topology**. Keep them consistent;
  nothing else needs to restate a commit.
- Keep the commit table in `git log --reverse` order (`git log --reverse --oneline
  <base>..HEAD`); full commit bodies stay in `git show <sha>` - do not paraphrase from memory.
- Performance deltas come from commit messages and measured runs: include model, quant, flags and
  device, and mark the caveat for profiler/bench-harness numbers (see gotchas in "Where the prefill
  GEMM's time goes").
- New current feature sections go after the last dated feature section, not into the snapshot.
  Rejected work gets a row in a "measured and rejected" table or a short note; superseded work is
  pruned rather than kept as history. Prune on every rebase: collapse or drop old benchmark tables,
  rebase notes, stale SHAs and flags that no longer exist, and re-check that every quoted section
  name resolves.
