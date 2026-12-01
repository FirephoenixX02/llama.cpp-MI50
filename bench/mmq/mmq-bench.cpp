// MMQ tile-config bench: times one MUL_MAT of a given quant type on plain (not repacked)
// weights, so the launch goes through the upstream MMQ kernel and the gfx906 config rows
// in ggml-cuda/mmq-config-gcn.cuh. Used to sweep those rows; see RESULTS.md.
//
// build: clang++ -O2 -std=c++17 -I ggml/include mmq-bench.cpp -L build/bin -lggml -lggml-base -Wl,-rpath,$PWD/build/bin
// run:   ./a.out [repeat]

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

struct shape {
    ggml_type type;
    int64_t   k;  // src0->ne[0]
    int64_t   m;  // src0->ne[1]
    int64_t   n;  // src1->ne[1]
};

// Shapes worth measuring: the two ffn GEMMs of a 4096-wide model at ubatch 512, a
// 4096x4096 attention projection, a small-batch (verify / MTP) case, and the synthetic
// shape test-backend-ops uses (k=14336) so numbers can be cross-checked against it.
// Every other instantiable MMQ type gets one n=512 shape and one n=64 shape per cell.
static const shape SHAPES[] = {
    { GGML_TYPE_Q4_K,  4096, 12288, 512 },
    { GGML_TYPE_Q4_K,  4096,  4096, 512 },
    { GGML_TYPE_Q4_K,  4096, 12288,  64 },
    { GGML_TYPE_Q4_K, 14336,  4096, 512 },
    { GGML_TYPE_Q6_K,  4096,  4096, 512 },
    { GGML_TYPE_Q8_0,  4096,  4096, 512 },
    { GGML_TYPE_Q4_0,  4096,  4096, 512 },
    { GGML_TYPE_Q5_K,  4096,  4096, 512 },
    { GGML_TYPE_Q4_0,  4096, 12288,  64 },
    { GGML_TYPE_Q8_0,  4096, 12288,  64 },
    { GGML_TYPE_Q5_K,  4096, 12288,  64 },
    { GGML_TYPE_Q6_K,  4096, 12288,  64 },
    { GGML_TYPE_Q1_0,  4096,  4096, 512 },
    { GGML_TYPE_Q1_0,  4096, 12288,  64 },
    { GGML_TYPE_Q2_0,  4096,  4096, 512 },
    { GGML_TYPE_Q2_0,  4096, 12288,  64 },
    { GGML_TYPE_Q2_K,  4096,  4096, 512 },
    { GGML_TYPE_Q2_K,  4096, 12288,  64 },
    { GGML_TYPE_Q3_K,  4096,  4096, 512 },
    { GGML_TYPE_Q3_K,  4096, 12288,  64 },
    { GGML_TYPE_Q4_1,  4096,  4096, 512 },
    { GGML_TYPE_Q4_1,  4096, 12288,  64 },
    { GGML_TYPE_Q5_0,  4096,  4096, 512 },
    { GGML_TYPE_Q5_0,  4096, 12288,  64 },
    { GGML_TYPE_Q5_1,  4096,  4096, 512 },
    { GGML_TYPE_Q5_1,  4096, 12288,  64 },
    { GGML_TYPE_IQ1_S,  4096,  4096, 512 },
    { GGML_TYPE_IQ1_S,  4096, 12288,  64 },
    { GGML_TYPE_IQ2_XXS, 4096,  4096, 512 },
    { GGML_TYPE_IQ2_XXS, 4096, 12288,  64 },
    { GGML_TYPE_IQ2_XS, 4096,  4096, 512 },
    { GGML_TYPE_IQ2_XS, 4096, 12288,  64 },
    { GGML_TYPE_IQ2_S, 4096,  4096, 512 },
    { GGML_TYPE_IQ2_S, 4096, 12288,  64 },
    { GGML_TYPE_IQ3_XXS, 4096,  4096, 512 },
    { GGML_TYPE_IQ3_XXS, 4096, 12288,  64 },
    { GGML_TYPE_IQ3_S, 4096,  4096, 512 },
    { GGML_TYPE_IQ3_S, 4096, 12288,  64 },
    { GGML_TYPE_IQ4_NL, 4096,  4096, 512 },
    { GGML_TYPE_IQ4_NL, 4096, 12288,  64 },
    { GGML_TYPE_IQ4_XS, 4096,  4096, 512 },
    { GGML_TYPE_IQ4_XS, 4096, 12288,  64 },
    { GGML_TYPE_MXFP4, 4096,  4096, 512 },
    { GGML_TYPE_MXFP4, 4096, 12288,  64 },
    // NVFP4 left out: the NVFP4 kernel path is only reached on Blackwell MMQ
};

// repack-path shapes: every type that repacks on GCN. ne11 = 512 and 64 both take the
// dense tile kernel (TN comes from MMQ_RP_TN for ne11 > 48); bf16 is a control (its
// repacked kernel does not use the MMQ_RP_* knobs).
static const shape RP_SHAPES[] = {
    { GGML_TYPE_Q4_K,   4096,  4096, 512 }, { GGML_TYPE_Q4_K,  4096,  4096,  64 },
    { GGML_TYPE_Q5_K,   4096,  4096, 512 }, { GGML_TYPE_Q5_K,  4096,  4096,  64 },
    { GGML_TYPE_Q6_K,   4096,  4096, 512 }, { GGML_TYPE_Q6_K,  4096,  4096,  64 },
    { GGML_TYPE_Q3_K,   4096,  4096, 512 }, { GGML_TYPE_Q3_K,  4096,  4096,  64 },
    { GGML_TYPE_Q8_0,   4096,  4096, 512 }, { GGML_TYPE_Q8_0,  4096,  4096,  64 },
    { GGML_TYPE_Q5_1,   4096,  4096, 512 }, { GGML_TYPE_Q5_1,  4096,  4096,  64 },
    { GGML_TYPE_Q4_0,   4096,  4096, 512 }, { GGML_TYPE_Q4_0,  4096,  4096,  64 },
    { GGML_TYPE_IQ4_NL, 4096,  4096, 512 }, { GGML_TYPE_IQ4_NL, 4096, 4096,  64 },
    { GGML_TYPE_IQ4_XS, 4096,  4096, 512 }, { GGML_TYPE_IQ4_XS, 4096, 4096,  64 },
    { GGML_TYPE_IQ3_S,  4096,  4096, 512 }, { GGML_TYPE_IQ3_S, 4096,  4096,  64 },
    { GGML_TYPE_Q2_K,   4096,  4096, 512 }, { GGML_TYPE_Q2_K,  4096,  4096,  64 },
    { GGML_TYPE_Q2_0,   4096,  4096, 512 }, { GGML_TYPE_Q2_0,  4096,  4096,  64 },
    { GGML_TYPE_BF16,   4096,  4096, 512 }, { GGML_TYPE_BF16,  4096,  4096,  64 },
};

static const char * short_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q1_0:    return "q1_0";
        case GGML_TYPE_Q2_0:    return "q2_0";
        case GGML_TYPE_Q2_K:    return "q2_K";
        case GGML_TYPE_Q3_K:    return "q3_K";
        case GGML_TYPE_Q4_0:    return "q4_0";
        case GGML_TYPE_Q4_1:    return "q4_1";
        case GGML_TYPE_Q5_0:    return "q5_0";
        case GGML_TYPE_Q5_1:    return "q5_1";
        case GGML_TYPE_Q4_K:    return "q4_K";
        case GGML_TYPE_Q5_K:    return "q5_K";
        case GGML_TYPE_Q6_K:    return "q6_K";
        case GGML_TYPE_Q8_0:    return "q8_0";
        case GGML_TYPE_IQ1_S:   return "iq1_s";
        case GGML_TYPE_IQ2_XXS: return "iq2_xxs";
        case GGML_TYPE_IQ2_XS:  return "iq2_xs";
        case GGML_TYPE_IQ2_S:   return "iq2_s";
        case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
        case GGML_TYPE_IQ3_S:   return "iq3_s";
        case GGML_TYPE_IQ4_NL:  return "iq4_nl";
        case GGML_TYPE_IQ4_XS:  return "iq4_xs";
        case GGML_TYPE_MXFP4:   return "mxfp4";
        case GGML_TYPE_BF16:    return "bf16";
        case GGML_TYPE_NVFP4:   return "nvfp4";
        default:                return "?";
    }
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 20;
    // optional single-type run: cells where some types exceed the 64 KiB LDS limit abort
    // in J_best, so the sweep drives one type at a time and lets those fail alone
    const char * want = argc > 2 ? argv[2] : nullptr;
    // argv[3] 'rp': weights in the CUDA repack buft, so mul_mat dispatches to
    // ggml_cuda_mul_mat_repacked and the sweep can patch the MMQ_RP_* knobs
    const bool repack = argc > 3 && strcmp(argv[3], "rp") == 0;
    const shape * shapes = repack ? RP_SHAPES : SHAPES;
    const int n_shapes = repack ? (int)(sizeof(RP_SHAPES) / sizeof(RP_SHAPES[0]))
                                : (int)(sizeof(SHAPES) / sizeof(SHAPES[0]));

    // quantized weights cached across runs, so sweep cells skip the CPU quantization
    const char * cache_env = getenv("MMQ_BENCH_CACHE");
    std::string cache_dir = cache_env ? cache_env : "/tmp/mmq-bench-cache";
    mkdir(cache_dir.c_str(), 0755);

    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            dev = d;
            break;
        }
    }
    if (!dev) {
        fprintf(stderr, "no GPU backend\n");
        return 1;
    }
    std::string dev_name = ggml_backend_dev_name(dev);
    if (dev_name.rfind("ROCm", 0) != 0) {
        fprintf(stderr, "expected a ROCm device, got %s\n", dev_name.c_str());
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    ggml_backend_buffer_type_t rp_buft = nullptr;
    if (repack) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        if (!get_extra) {
            fprintf(stderr, "backend exposes no extra buffer types\n");
            return 1;
        }
        ggml_backend_buffer_type_t * bufts = get_extra(dev);
        for (int i = 0; bufts && bufts[i]; i++) {
            rp_buft = bufts[i];
        }
        if (!rp_buft) {
            fprintf(stderr, "no repack buffer type (GGML_CUDA_REPACK=0 or non-GCN device)\n");
            return 1;
        }
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    printf("# %s, reps %d\n", dev_name.c_str(), reps);
    printf("%-6s %6s %6s %4s %10s %8s\n", "type", "k", "m", "n", "us/run", "TFLOPS");

    for (int si = 0; si < n_shapes; si++) {
        const shape & s = shapes[si];
        if (want && *want && strcmp(short_name(s.type), want) != 0) {
            continue;
        }
        ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        // src0 in its own context so that in repack mode it can sit in the repack buft
        ggml_context * ctx_w = nullptr;
        ggml_init_params ip_w = { 4u*1024u*1024u, nullptr, true };
        ggml_tensor * src0;
        if (repack) {
            ctx_w = ggml_init(ip_w);
            src0 = ggml_new_tensor_2d(ctx_w, s.type, s.k, s.m);
        } else {
            src0 = ggml_new_tensor_2d(ctx, s.type, s.k, s.m);
        }
        ggml_tensor * src1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.k, s.n);
        ggml_tensor * dst  = ggml_mul_mat(ctx, src0, src1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_t wbuf = nullptr;
        if (repack) { // the set_tensor below does the CPU-side repack upload
            wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, rp_buft);
        }

        std::vector<float> x(s.k);
        std::vector<float> act((size_t) s.k * s.n);
        for (auto & v : act) {
            v = dist(rng);
        }
        // real quantized weights, so a config that skips K work shows up in the checksum
        // same weights each run (rng(42)), so the tensor round-trips through a cache file
        const std::string cachefile = cache_dir + "/" + short_name(s.type)
                                    + "_" + std::to_string(s.k) + "x" + std::to_string(s.m) + ".bin";
        std::vector<char> qw(ggml_nbytes(src0));
        bool cache_hit = false;
        {
            std::ifstream f(cachefile, std::ios::binary);
            if (f) {
                f.read(qw.data(), qw.size());
                if ((size_t) f.gcount() == qw.size()) {
                    cache_hit = true;
                }
            }
        }
        if (!cache_hit) {
            std::mt19937 wrng(42);
            std::uniform_real_distribution<float> wdist(-1.0f, 1.0f);
            std::vector<float> w((size_t) s.k * s.m);
            for (auto & v : w) {
                v = wdist(wrng);
            }
            std::vector<float> imat;
            const float * imatrix = nullptr;
            if (ggml_quantize_requires_imatrix(s.type)) { // IQ2_XXS/IQ2_XS/IQ1_S; dummy ones are fine for a timing bench
                imat.assign((size_t) s.k * s.m, 1.0f);
                imatrix = imat.data();
            }
            ggml_quantize_chunk(s.type, w.data(), qw.data(), 0, s.m, s.k, imatrix);
            std::ofstream f(cachefile, std::ios::binary);
            f.write(qw.data(), qw.size());
        }
        ggml_backend_tensor_set(src0, qw.data(), 0, qw.size());
        ggml_backend_tensor_set(src1, act.data(), 0, ggml_nbytes(src1));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        // warm up, then time reps graph computes (one node each) after a sync
        ggml_backend_synchronize(backend);
        for (int i = 0; i < 3; i++) {
            ggml_backend_graph_compute(backend, gf);
        }
        ggml_backend_synchronize(backend);

        const double t0 = ggml_time_us();
        for (int i = 0; i < reps; i++) {
            ggml_backend_graph_compute(backend, gf);
        }
        ggml_backend_synchronize(backend);
        const double us = (ggml_time_us() - t0) / (double) reps;
        const double flop = 2.0 * (double) s.k * (double) s.m * (double) s.n;
        std::vector<float> out((size_t) s.m * s.n);
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
        double ck = 0.0;
        if (getenv("MMQ_BENCH_DUMP")) {
            for (int i = 0; i < 4 && i < (int) out.size(); i++) {
                printf("  out[%d] = %g\n", i, out[i]);
            }
            // find the first bad element: NaN/inf, report row (=dst row, 0..m-1)
            long nbad = 0;
            long first_bad = -1;
            for (size_t i = 0; i < out.size(); i++) {
                float v = out[i];
                if (!(v == v) || v > 1e30f || v < -1e30f) {
                    nbad++;
                    if (first_bad < 0) {
                        first_bad = (long) i;
                    }
                }
            }
            if (nbad) {
                printf("  bad %ld / %zu, first bad idx %ld (row %ld, col %ld), val %g\n",
                       nbad, out.size(), first_bad, first_bad % s.m, first_bad / s.m, out[first_bad]);
            }
            // per-64-row energy: a bad row tile shows up as flat/zero energy for its rows
            for (long r0 = 0; r0 < s.m; r0 += 128) {
                double ckr = 0.0;
                for (long r = r0; r < r0 + 128 && r < s.m; r++) {
                    for (long c = 0; c < s.n; c++) {
                        float v = out[c * s.m + r];
                        ckr += (double) v * v;
                    }
                }
                printf("  ckrows[%ld] = %.6e\n", r0, ckr);
            }
        }
        for (float v : out) {
            ck += (double) v * (double) v;
        }
        printf("%-6s %6lld %6lld %4lld %10.1f %8.2f  ck %.6e\n", short_name(s.type),
               (long long) s.k, (long long) s.m, (long long) s.n, us, flop / us * 1e-6, ck);

        ggml_backend_buffer_free(buf);
        if (wbuf) {
            ggml_backend_buffer_free(wbuf);
        }
        ggml_free(ctx);
        if (ctx_w) {
            ggml_free(ctx_w);
        }
    }

    ggml_backend_free(backend);
    return 0;
}
