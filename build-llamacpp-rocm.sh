#!/usr/bin/env bash
set -euo pipefail

# Build against the full ROCm 7.2.4 stack in /opt exclusively.
# Ubuntu's HIP 5.x headers/libs in /usr must not leak into the build.
# -isystem includes /opt headers before Ubuntu's /usr/include/hip.
# -L /opt libs before Ubuntu's /usr libs, or the driver's -lamdhip64 resolves
#   to Ubuntu's libamdhip64.so.5 and both HIP runtimes get loaded (comgr crash).

# -U GGML_CUDA_FA_QUANTS: the FA kernel instance list is a CACHE variable, so a value cached by an
# older configure would survive a change of the default in ggml/CMakeLists.txt. Unbinding it makes
# the CMakeLists default authoritative on every configure.

# ccache via the compiler launcher variables, as GGML_CCACHE only sets
# RULE_LAUNCH_COMPILE (Makefiles generator), which Ninja ignores.
CCACHE_LAUNCHER=
if command -v ccache &>/dev/null; then
    CCACHE_LAUNCHER=ccache
fi

HIPCXX=/opt/rocm-7.2.4/lib/llvm/bin/clang
HIP_PATH=/opt/rocm-7.2.4

HIPCXX="$HIPCXX" HIP_PATH="$HIP_PATH" \
    cmake -S . -B build \
        -DCMAKE_PREFIX_PATH=/opt/rocm-7.2.4 \
        -DCMAKE_IGNORE_PATH=/usr/lib/x86_64-linux-gnu/cmake \
        -DCMAKE_HIP_FLAGS="-isystem /opt/rocm-7.2.4/include" \
        -DCMAKE_SHARED_LINKER_FLAGS="-L/opt/rocm-7.2.4/lib" \
        -DCMAKE_EXE_LINKER_FLAGS="-L/opt/rocm-7.2.4/lib" \
        -DCMAKE_C_COMPILER_LAUNCHER="$CCACHE_LAUNCHER" \
        -DCMAKE_CXX_COMPILER_LAUNCHER="$CCACHE_LAUNCHER" \
        -DCMAKE_HIP_COMPILER_LAUNCHER="$CCACHE_LAUNCHER" \
        -U GGML_CUDA_FA_QUANTS \
        -DGGML_HIP=ON \
        -DGGML_HIP_GRAPHS=ON \
        -DGPU_TARGETS=gfx906 \
        -DCMAKE_BUILD_TYPE=Release

cmake --build build -j"$(nproc)"
