<div align="center">

# llama.cpp - MI50 / gfx906 fork

**ROCm/HIP optimizations for AMD Vega20 (Radeon Pro VII, MI50, MI60)**

`FirephoenixX02/llama.cpp-MI50` / branch `gfx906/mi50-optimization` / rebased onto upstream `9aeaa889c` (2026-12-10) / MIT

</div>

<!-- fork: MI50 / gfx906 section, keep at the top; the upstream README starts at "Upstream llama.cpp" below -->
## What this fork changes

A fork of `llama.cpp` for one piece of hardware: AMD Vega20 on ROCm. Everything not listed here is
upstream, and the branch is rebased onto upstream regularly. Commit inventory, per-file impact,
conflict history and the correctness notes are in [FORK_TRACKING.md](FORK_TRACKING.md); ISA
digest and the register/LDS audit tool are in [MI50_ISA_OPTIMIZATION_NOTES.md](MI50_ISA_OPTIMIZATION_NOTES.md).

- **Repacked weights** (`GGML_CUDA_REPACK`, default on for GCN, `=0` opts out): K-quants and Q8_0
  transformed at upload into a three-plane layout the decode matvec streams coalesced (~58% -> ~89%
  of HBM bandwidth), plus a repacked MMQ tile GEMM for prefill, 3D expert stacks and 2D-weight x
  3D-activation broadcast. BF16 weights are uploaded as F16. Per-type switches for Q8_0/Q5_1/IQ.
- **GCN MMQ** tile config table swept on the MI50 (`bench/mmq/`), F32 GEMM and F32 row matvecs,
  `solve_tri` up to k=64, batched repacked matvecs for 2-8 concurrent slots.
- **FATTN**: native `q8_0`/`q4_0` K/V tile on GCN (no F16 shadow), `kv_rows` lists on the tile and
  vector kernels, softmax-pipelined KQ loop, `GGML_CUDA_FATTN_PATH` (`auto`/`force_convert`/`force_native`)
  and `GGML_CUDA_FATTN_TILE_GQA` A/B switches.
- **Decode fusions**: GDN gate `ADD -> UNARY -> MUL` + beta sigmoid, fused recurrent conv step,
  GDN q/k norm pair, fused gate/up GLU matvec, MoE down-projection -> weighted reduction, ranked
  top-k for 256/512 experts.
- **Fixes**: `FILL`/`TRI`/`DIAG` `supports_op` gate, HIP graph kernel-set guard, `ssm_conv` OOB
  read, FATTN mask row stride, `-fgpu-flush-denormals-to-zero` removed (MMQ MXFP4 memory ordering).
- **GDN prologue**: upstream's fused q/k-norm + beta + gate instance of `gated_delta_net_cuda` is
  2.2x the plain kernel on gfx906, so the fork keeps it off the multi-token path (prefill +17% on the
  0.8B, +6.5% on the 9B) and only uses it for single-token decode.

## Measurements on an MI50 (gfx906)

`llama-bench -m <model>` with default flags, 5 reps, one Radeon Pro VII, ROCm 7.2.4. The baseline
is the upstream commit this branch is rebased onto, built with the same script. Two rounds were run
for each cell; the numbers below are the best of the two.

| Model | Quant | Test | upstream `9aeaa889c` | this fork | Delta |
|-------|-------|------|---------------------:|----------:|------:|
| Qwen3.5-9B | UD-Q4_K_XL | pp512 | 774.24 | 1008.87 | +30.3% |
| Qwen3.5-9B | UD-Q4_K_XL | tg128 | 76.64 | 97.62 | +27.4% |
| Qwen3.5-9B | UD-Q2_K_XL | pp512 | 637.90 | 915.75 | +43.6% |
| Qwen3.5-9B | UD-Q2_K_XL | tg128 | 79.35 | 94.59 | +19.6% |
| Qwen3.5-0.8B | BF16 | pp512 | 4055.45 | 6819.11 | +68.1% |
| Qwen3.5-0.8B | BF16 | tg128 | 222.29 | 227.80 | +2.5% |
| Spark-X2.6-4B | Q8_0 | pp512 | 1656.74 | 2205.01 | +33.1% |
| Spark-X2.6-4B | Q8_0 | tg128 | 116.08 | 125.17 | +7.8% |

Tokens per second, all layers offloaded. Both rounds of every row, plus the batched runs below,
are in [FORK_TRACKING.md](FORK_TRACKING.md#benchmark-vs-upstream-master-2026-12-10).

### Batched decode, 1-12 requests

`llama-batched-bench -ngl 99 -fa 1 -c 12288 -npp 128 -ntg 128 -npl 1,2,4,8,12`, same two builds and
session as above. S_PP / S_TG are the aggregate t/s over the batch; every row holds the KV cache at
the same 256 tokens per slot, so the rows are comparable.

**Qwen3.5-0.8B BF16**

| B | S_PP upstream | S_PP fork | Delta | S_TG upstream | S_TG fork | Delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 373.65 | 2693.21 | +620.8% | 221.60 | 225.02 | +1.5% |
| 2 | 3734.83 | 5427.64 | +45.3% | 372.05 | 379.58 | +2.0% |
| 4 | 4282.83 | 6907.16 | +61.3% | 461.07 | 472.05 | +2.4% |
| 8 | 4489.00 | 6782.27 | +51.1% | 446.71 | 458.26 | +2.6% |
| 12 | 4276.96 | 6833.62 | +59.8% | 366.90 | 625.74 | +70.5% |

**Qwen3.5-9B UD-Q2_K_XL**

| B | S_PP upstream | S_PP fork | Delta | S_TG upstream | S_TG fork | Delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 589.72 | 699.52 | +18.6% | 79.08 | 92.43 | +16.9% |
| 2 | 653.54 | 850.68 | +30.2% | 126.36 | 133.89 | +5.9% |
| 4 | 648.69 | 914.22 | +40.9% | 169.29 | 167.64 | -1.0% |
| 8 | 656.40 | 911.53 | +38.9% | 225.21 | 194.66 | -13.6% |
| 12 | 641.65 | 873.64 | +36.2% | 245.83 | 238.58 | -2.9% |

**Spark-X2.6-4B Q8_0**

| B | S_PP upstream | S_PP fork | Delta | S_TG upstream | S_TG fork | Delta |
|--:|--------------:|----------:|------:|--------------:|----------:|------:|
| 1 | 1505.01 | 1700.79 | +13.0% | 115.62 | 121.30 | +4.9% |
| 2 | 1670.10 | 2095.44 | +25.5% | 202.79 | 205.99 | +1.6% |
| 4 | 1714.05 | 2306.04 | +34.5% | 310.44 | 305.17 | -1.7% |
| 8 | 1700.77 | 2292.89 | +34.8% | 263.10 | 328.22 | +24.8% |
| 12 | 1675.88 | 2122.84 | +26.7% | 395.14 | 310.38 | -21.5% |

Prefill leads by 45-62% (0.8B, B >= 2) and 13-35% (4B). Ignore the B=1 prefill delta (+620%): it is a
first-batch one-time cost in the upstream build (0.34 s vs 0.05 s for 128 tokens), almost certainly a
bug there rather than throughput, so it is not representative. Decode leads by 1.5-2.6% at
B <= 8 on the 0.8B and 1.6-25% on the 4B, and the 0.8B keeps scaling to 12 slots (225 -> 626 t/s,
2.8x). The 9B Q2_K is the case where the fork's batched decode loses (+17% at B=1, +6% at B=2, then -1% /
-14% / -3% at B=4/8/12) while its prefill keeps +19-41%: the Q2 matvec is the one repacked kernel
without a batched `ncols` variant, so with several slots the weights are streamed per slot instead of
once per batch - single-stream decode is +19.6%, so the loss is concurrency-only. The 4B B=12 row is
the other cell where upstream wins (395 vs 310 t/s): with the KV per slot
held at 256 tokens this is a column-count effect, upstream's mmvq still gains from 12 slots while the
fork's per-slot repacked decode kernels flatten after B=8.

## Build on gfx906

```bash
./build-llamacpp-rocm.sh   # ROCm 7.2.4 from /opt, -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGPU_TARGETS=gfx906
```

[build.md](docs/build.md) covers the other backends and toolchains. Useful runtime switches:
`GGML_CUDA_REPACK=0` (canonical weights), `GGML_CUDA_FATTN_PATH=force_convert` (FATTN without the
native quantized-KV tile), `GGML_CUDA_NO_F32_MULTI=1`, `GGML_CUDA_DISABLE_FUSION=1`.

---

## Upstream llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
