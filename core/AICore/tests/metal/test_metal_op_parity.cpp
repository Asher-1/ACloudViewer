// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Op-level CPU-vs-Metal parity probe for the sam3d Metal additions:
//   - GGML_OP_IM2COL_3D  (F32 and F16 destinations)
//   - GGML_OP_SAM3D_SPARSE_SCATTER_MEAN (F16 partial sums, CPU-ordered)
// Each op runs the same deterministic graph on the CPU reference backend and
// on every Metal device in the registry, then compares the outputs bitwise.
//
// Exit codes: 0 pass, 1 parity failure, 2 usage.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

namespace {

uint32_t lcg_state = 0x12345678u;
float lcg_f32() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / (float)(1u << 24) * 2.0f - 1.0f;
}

struct Backend {
    std::string name;
    ggml_backend_t handle = nullptr;
};

std::vector<Backend> collect_backends(const char* lib_dir) {
    // Register AICore's dynamic ggml backends (Metal/CPU ISA variants) from
    // the deployed library directory before querying the registry.
    ggml_backend_load_all_from_path(lib_dir);
    std::vector<Backend> out;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        Backend b;
        b.name = ggml_backend_dev_name(dev);
        std::fprintf(stderr, "[probe] device %zu: name='%s' type=%d\n", i,
                     b.name.c_str(), (int)ggml_backend_dev_type(dev));
        b.handle = ggml_backend_dev_init(dev, nullptr);
        if (b.handle) out.push_back(std::move(b));
    }
    return out;
}

struct RunResult {
    std::vector<float> f32_data;
    std::vector<uint16_t> f16_data;
    bool ok = false;
};

// Builds and computes one im2col_3d graph on \p be. Output written into \p
// out as raw destination bytes.
bool run_im2col_3d(ggml_backend_t be,
                   int64_t iw,
                   int64_t ih,
                   int64_t id,
                   int64_t ic,
                   ggml_type dst_type,
                   RunResult* out) {
    const int64_t kw = 3, kh = 3, kd = 3;
    const int64_t od = id, oh = ih, ow = iw;  // s=1 p=1 d=1, KD=KH=KW=3

    ggml_init_params ip{};
    ip.mem_size = 8 * 1024 * 1024;
    ip.no_alloc = true;  // tensors allocated by the backend buffer below
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    // a: kernel-shape proxy [KW, KH, KD, 1] — its data is never read.
    ggml_tensor* a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kw, kh, kd, 1);
    ggml_tensor* b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, iw, ih, id, ic);
    ggml_tensor* dst =
            ggml_im2col_3d(ctx, a, b, ic, 1, 1, 1, 1, 1, 1, 1, 1, 1, dst_type);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    // Allocate every tensor of the context on this backend.
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx, ggml_backend_get_default_buffer_type(be));
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    // Deterministic activation fill.
    {
        lcg_state = 0x12345678u;  // identical input for every backend run
        const size_t n_elems = static_cast<size_t>(iw * ih * id * ic);
        std::vector<float> host(n_elems);
        for (auto& v : host) v = lcg_f32();
        ggml_backend_tensor_set(b, host.data(), 0, host.size() * sizeof(float));
    }

    const ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const size_t bytes = ggml_nbytes(dst);
    std::vector<uint8_t> raw(bytes);
    ggml_backend_tensor_get(dst, raw.data(), 0, bytes);
    if (dst_type == GGML_TYPE_F32) {
        out->f32_data.resize(bytes / 4);
        std::memcpy(out->f32_data.data(), raw.data(), bytes);
    } else {
        out->f16_data.resize(bytes / 2);
        std::memcpy(out->f16_data.data(), raw.data(), bytes);
    }
    out->ok = true;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

bool run_scatter_mean(ggml_backend_t be,
                      int64_t c,
                      int64_t fine,
                      int64_t coarse,
                      RunResult* out) {
    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.no_alloc = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor* features = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c, fine);
    ggml_tensor* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, fine);
    ggml_tensor* counts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, coarse);
    ggml_tensor* dst =
            ggml_sam3d_sparse_scatter_mean(ctx, features, rows, counts);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx, ggml_backend_get_default_buffer_type(be));
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    // Deterministic fill: features F16 via f32 LCG, rows round-robin, counts
    // in [0.5, 4].
    {
        lcg_state = 0x12345678u;  // identical input for every backend run
        std::vector<uint16_t> host(size_t(c * fine));
        for (auto& v : host) v = ggml_fp32_to_fp16(lcg_f32());
        ggml_backend_tensor_set(features, host.data(), 0,
                                host.size() * sizeof(uint16_t));

        const size_t n_rows = static_cast<size_t>(fine);
        std::vector<int32_t> r(n_rows);
        for (int64_t i = 0; i < fine; ++i)
            r[static_cast<size_t>(i)] = int32_t(i % coarse);
        ggml_backend_tensor_set(rows, r.data(), 0, r.size() * sizeof(int32_t));

        const size_t n_counts = static_cast<size_t>(coarse);
        std::vector<float> cnt(n_counts);
        for (int64_t i = 0; i < coarse; ++i)
            cnt[static_cast<size_t>(i)] = 0.5f + float(i % 4);
        ggml_backend_tensor_set(counts, cnt.data(), 0,
                                cnt.size() * sizeof(float));
    }

    const ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const size_t bytes = ggml_nbytes(dst);
    std::vector<uint8_t> raw(bytes);
    ggml_backend_tensor_get(dst, raw.data(), 0, bytes);
    out->f16_data.resize(bytes / 2);
    std::memcpy(out->f16_data.data(), raw.data(), bytes);
    out->ok = true;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

bool run_cpy_q4k(ggml_backend_t be,
                 int64_t rows,
                 int64_t row_elems,
                 RunResult* out) {
    ggml_init_params ip{};
    ip.mem_size = 8 * 1024 * 1024;
    ip.no_alloc = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    // q4_K block = 256 elements; row_elems must be a multiple of 256.
    ggml_tensor* src = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, row_elems, rows);
    ggml_tensor* dst = ggml_cast(ctx, src, GGML_TYPE_F32);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx, ggml_backend_get_default_buffer_type(be));
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    // Deterministic raw q4_K payload: every block is 144 bytes
    // (d:2, dmin:2, scales:12, qs:128). CPU and Metal decode the identical
    // bytes, so the dequantized outputs must match bit-for-bit.
    {
        const size_t n_blocks = static_cast<size_t>(rows) *
                                static_cast<size_t>(row_elems) / 256;
        std::vector<uint8_t> qbuf(n_blocks * 144);
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            uint8_t* b = qbuf.data() + blk * 144;
            for (size_t i = 0; i < 144; ++i) {
                b[i] = static_cast<uint8_t>((blk * 37 + i * 11) & 0xff);
            }
            b[0] = 0x00;  // d    = 1.0 (f16, little-endian 0x3C00)
            b[1] = 0x3c;
            b[2] = 0x00;  // dmin = 0.5 (f16, little-endian 0x3800)
            b[3] = 0x38;
        }
        ggml_backend_tensor_set(src, qbuf.data(), 0, qbuf.size());
    }

    const ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const size_t bytes = ggml_nbytes(dst);
    std::vector<uint8_t> raw(bytes);
    ggml_backend_tensor_get(dst, raw.data(), 0, bytes);
    out->f32_data.resize(bytes / 4);
    std::memcpy(out->f32_data.data(), raw.data(), bytes);
    out->ok = true;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

// ACV 0034 regression: f32 x f32 MUL_MAT marked GGML_PREC_F32 must keep both
// operands in float on Metal (the stock mul_mm kernel rounds them to half).
// F32 accumulation order still differs across backends, so this case uses a
// tight relative-RMSE band instead of bitwise equality.
bool run_mul_mat_prec_f32(
        ggml_backend_t be, int64_t k, int64_t m, int64_t n, RunResult* out) {
    ggml_init_params ip{};
    ip.mem_size = 16 * 1024 * 1024;
    ip.no_alloc = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor* dst = ggml_mul_mat(ctx, a, b);
    ggml_mul_mat_set_prec(dst, GGML_PREC_F32);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx, ggml_backend_get_default_buffer_type(be));
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    {
        lcg_state = 0x12345678u;  // identical input for every backend run
        std::vector<float> ha(static_cast<size_t>(k * m));
        std::vector<float> hb(static_cast<size_t>(k * n));
        for (auto& v : ha) v = lcg_f32();
        for (auto& v : hb) v = lcg_f32();
        ggml_backend_tensor_set(a, ha.data(), 0, ha.size() * sizeof(float));
        ggml_backend_tensor_set(b, hb.data(), 0, hb.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const size_t bytes = ggml_nbytes(dst);
    out->f32_data.resize(bytes / 4);
    ggml_backend_tensor_get(dst, out->f32_data.data(), 0, bytes);
    out->ok = true;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

// SS DiT modulate chain: norm -> mul(row-broadcast scale) -> add(x) ->
// add(row-broadcast shift), all F32 elementwise. Every op is deterministic
// per element, so CPU and Metal must agree bit-for-bit. The wide case
// (1024 x 4096) exercises the flat bin dispatch; the narrow pose case
// (1024 x 4) is the control that stayed bit-exact in the tap ladder.
bool run_modulate_chain(ggml_backend_t be,
                        int64_t c,
                        int64_t n,
                        RunResult* out,
                        int stage = 3) {
    ggml_init_params ip{};
    ip.mem_size = 64 * 1024 * 1024;
    ip.no_alloc = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c, n);
    ggml_tensor* scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c, 1);
    ggml_tensor* shift = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c, 1);
    ggml_tensor* h = ggml_norm(ctx, x, 1e-6f);
    ggml_tensor* dst = h;
    if (stage >= 1) dst = ggml_mul(ctx, h, scale);
    if (stage >= 2) dst = ggml_add(ctx, dst, h);
    if (stage >= 3) dst = ggml_add(ctx, dst, shift);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx, ggml_backend_get_default_buffer_type(be));
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    {
        lcg_state = 0x12345678u;  // identical input for every backend run
        std::vector<float> hx(static_cast<size_t>(c * n));
        std::vector<float> hs(static_cast<size_t>(c));
        std::vector<float> ht(static_cast<size_t>(c));
        for (auto& v : hx) v = lcg_f32();
        for (auto& v : hs) v = lcg_f32();
        for (auto& v : ht) v = lcg_f32();
        ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
        ggml_backend_tensor_set(scale, hs.data(), 0, hs.size() * sizeof(float));
        ggml_backend_tensor_set(shift, ht.data(), 0, ht.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const size_t bytes = ggml_nbytes(dst);
    out->f32_data.resize(bytes / 4);
    ggml_backend_tensor_get(dst, out->f32_data.data(), 0, bytes);
    out->ok = true;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

int compare_f32_band(const std::vector<float>& ref,
                     const std::vector<float>& got,
                     const char* label,
                     const char* backend_name,
                     double max_rel_rmse) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "[fail] %s/%s: size %zu vs %zu\n", label,
                     backend_name, ref.size(), got.size());
        return 1;
    }
    double se = 0.0, sa = 0.0;
    size_t nan_b = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i];
        const double b = got[i];
        if (b != b) ++nan_b;
        const double d = a - b;
        se += d * d;
        sa += a * a;
    }
    const double rr = sa > 0.0 ? std::sqrt(se / sa) : 0.0;
    if (nan_b || rr > max_rel_rmse) {
        std::fprintf(stderr,
                     "[fail] %s/%s: rel_rmse=%.6g (band %.6g) got_nan=%zu\n",
                     label, backend_name, rr, max_rel_rmse, nan_b);
        return 1;
    }
    std::printf("[pass] %s/%s: %zu elements rel_rmse=%.6g (band %.6g)\n", label,
                backend_name, ref.size(), rr, max_rel_rmse);
    return 0;
}

template <typename T>
int compare(const std::vector<T>& ref,
            const std::vector<T>& got,
            const char* label,
            const char* backend_name) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "[fail] %s/%s: size %zu vs %zu\n", label,
                     backend_name, ref.size(), got.size());
        return 1;
    }
    size_t mismatch = 0, nan_a = 0, nan_b = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = sizeof(T) == 4
                                ? reinterpret_cast<const float*>(ref.data())[i]
                                : ggml_fp16_to_fp32(ref[i]);
        const float b = sizeof(T) == 4
                                ? reinterpret_cast<const float*>(got.data())[i]
                                : ggml_fp16_to_fp32(got[i]);
        if (a != a) ++nan_a;
        if (b != b) ++nan_b;
        if (a != b) {
            if (mismatch < 5) {
                std::fprintf(stderr, "  [%zu] ref=%g got=%g\n", i, a, b);
            }
            ++mismatch;
        }
    }
    if (mismatch || nan_b) {
        std::fprintf(stderr,
                     "[fail] %s/%s: mismatches=%zu ref_nan=%zu got_nan=%zu "
                     "(of %zu)\n",
                     label, backend_name, mismatch, nan_a, nan_b, ref.size());
        // Dump the first two voxels (patches) for layout forensics.
        {
            char dump_path[160];
            snprintf(dump_path, sizeof(dump_path), "/tmp/parity_dump_%s.txt",
                     label);
            for (char* p = dump_path; *p; ++p) {
                if (*p == ' ' || *p == '=') *p = '_';
            }
            FILE* f = std::fopen(dump_path, "w");
            if (f) {
                const size_t dump_n = ref.size() < 8192 ? ref.size() : 8192;
                for (size_t i = 0; i < dump_n; ++i) {
                    const float a = sizeof(T) == 4
                                            ? reinterpret_cast<const float*>(
                                                      ref.data())[i]
                                            : ggml_fp16_to_fp32(ref[i]);
                    const float b = sizeof(T) == 4
                                            ? reinterpret_cast<const float*>(
                                                      got.data())[i]
                                            : ggml_fp16_to_fp32(got[i]);
                    std::fprintf(f, "%zu %.9g %.9g\n", i, a, b);
                }
                std::fclose(f);
                std::fprintf(stderr, "  dump -> %s (%zu)\n", dump_path, dump_n);
            }
        }
        // Shift detection: does got[i] equal ref[i+k] for one constant k?
        const size_t n = ref.size() < got.size() ? ref.size() : got.size();
        for (size_t k = 1; k < 64 && k < n; ++k) {
            size_t ok = 0;
            for (size_t i = 0; i + k < n; ++i) {
                if (got[i] == ref[i + k]) ++ok;
            }
            if (ok > n * 9 / 10) {
                std::fprintf(stderr,
                             "  shift detected: got[i] == ref[i+%zu] "
                             "for %zu/%zu\n",
                             k, ok, n - k);
                break;
            }
        }
        return 1;
    }
    std::printf("[pass] %s/%s: %zu elements bit-exact\n", label, backend_name,
                ref.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string lib_dir = "build_app/bin";
    if (argc > 1) lib_dir = argv[1];

    const std::vector<Backend> backends = collect_backends(lib_dir.c_str());
    const Backend* cpu = nullptr;
    for (const auto& b : backends) {
        if (b.name.find("CPU") != std::string::npos) {
            cpu = &b;
            break;
        }
    }
    if (!cpu) {
        std::fprintf(stderr, "[fail] no CPU reference backend\n");
        return 2;
    }
    size_t n_metal = 0;
    for (const auto& b : backends) {
        if (b.name.find("Metal") == std::string::npos &&
            b.name.find("MTL") == std::string::npos)
            continue;
        ++n_metal;
        int rc = 0;

        RunResult ref32, got32;
        if (!run_im2col_3d(cpu->handle, 8, 6, 5, 4, GGML_TYPE_F32, &ref32)) {
            std::fprintf(stderr, "[fail] im2col_3d f32 cpu run\n");
            return 1;
        }
        if (!run_im2col_3d(b.handle, 8, 6, 5, 4, GGML_TYPE_F32, &got32)) {
            std::fprintf(stderr, "[fail] im2col_3d f32 metal run\n");
            return 1;
        }
        rc |= compare(ref32.f32_data, got32.f32_data, "im2col_3d f32",
                      b.name.c_str());

        RunResult ref16, got16;
        if (!run_im2col_3d(cpu->handle, 7, 5, 4, 4, GGML_TYPE_F16, &ref16)) {
            std::fprintf(stderr, "[fail] im2col_3d f16 cpu run\n");
            return 1;
        }
        if (!run_im2col_3d(b.handle, 7, 5, 4, 4, GGML_TYPE_F16, &got16)) {
            std::fprintf(stderr, "[fail] im2col_3d f16 metal run\n");
            return 1;
        }
        rc |= compare(ref16.f16_data, got16.f16_data, "im2col_3d f16",
                      b.name.c_str());
        // Decoder-shaped case: 8^3 voxels, IC=64, CHW=1728 -> nth=256, 512
        // threadgroups (reproduces the NaN pattern seen in the SS-decoder
        // bisect dump).
        RunResult refdec, gotdec;
        if (!run_im2col_3d(cpu->handle, 8, 8, 8, 64, GGML_TYPE_F32, &refdec)) {
            std::fprintf(stderr, "[fail] im2col_3d dec-shape cpu run\n");
            return 1;
        }
        if (!run_im2col_3d(b.handle, 8, 8, 8, 64, GGML_TYPE_F32, &gotdec)) {
            std::fprintf(stderr, "[fail] im2col_3d dec-shape metal run\n");
            return 1;
        }
        rc |= compare(refdec.f32_data, gotdec.f32_data, "im2col_3d dec-shape",
                      b.name.c_str());

        RunResult refsc, gotsc;
        if (!run_scatter_mean(cpu->handle, 48, 30, 6, &refsc)) {
            std::fprintf(stderr, "[fail] scatter_mean cpu run\n");
            return 1;
        }
        if (!run_scatter_mean(b.handle, 48, 30, 6, &gotsc)) {
            std::fprintf(stderr, "[fail] scatter_mean metal run\n");
            return 1;
        }
        rc |= compare(refsc.f16_data, gotsc.f16_data, "scatter_mean",
                      b.name.c_str());
        RunResult refcpy, gotcpy;
        if (!run_cpy_q4k(cpu->handle, 64, 256, &refcpy)) {
            std::fprintf(stderr, "[fail] cpy_q4_K cpu run\n");
            return 1;
        }
        if (!run_cpy_q4k(b.handle, 64, 256, &gotcpy)) {
            std::fprintf(stderr, "[fail] cpy_q4_K metal run\n");
            return 1;
        }
        rc |= compare(refcpy.f32_data, gotcpy.f32_data, "cpy q4_K->f32",
                      b.name.c_str());

        // SS DiT modulate chain (tap ladder b0_attn_in_s first-jump repro).
        // Stages: 0=norm 1=+mul(bcast) 2=+add(h) 3=+add(shift bcast).
        const int64_t mod_shapes[][2] = {
                {1024, 4096},  // shape stream: wide flat-bin dispatch
                {1024, 4},     // pose stream control
        };
        for (const auto& sh : mod_shapes) {
            for (int stage = 0; stage <= 3; ++stage) {
                RunResult refmod, gotmod;
                char label[96];
                snprintf(label, sizeof(label),
                         "modulate c=%lld n=%lld stage=%d", (long long)sh[0],
                         (long long)sh[1], stage);
                if (!run_modulate_chain(cpu->handle, sh[0], sh[1], &refmod,
                                        stage)) {
                    std::fprintf(stderr, "[fail] %s cpu run\n", label);
                    return 1;
                }
                if (!run_modulate_chain(b.handle, sh[0], sh[1], &gotmod,
                                        stage)) {
                    std::fprintf(stderr, "[fail] %s metal run\n", label);
                    return 1;
                }
                // norm reduces in a backend-specific order (~1e-7 rounding);
                // the elementwise steps must not amplify it. A real layout
                // or dispatch bug lands orders of magnitude above this band.
                rc |= compare_f32_band(refmod.f32_data, gotmod.f32_data, label,
                                       b.name.c_str(), 2e-6);
            }
        }

        // ACV 0034: PREC_F32 f32 GEMM must stay in the F32 accumulation-order
        // band (half-operand rounding would land near 2.6e-4 instead).
        // Shape matrix mirrors the sam3d SS DiT consumers: the pose stream
        // projects/scores only 4 tokens (partial N tile), the shape stream
        // 4096, and the manual-attention scores GEMM is batched over heads.
        const int64_t mm_shapes[][3] = {
                {1024, 64, 128},     // original band case
                {1024, 1024, 4},     // pose to_out / to_qkv (N=4)
                {64, 4100, 4},       // pose self-attn scores (K=Hd, batched)
                {64, 4, 4100},       // pose self-attn values^T x probs
                {1024, 4096, 4096},  // shape MLP up-projection
                {1024, 1024, 31},    // partial N tile below the 32 block
                {1024, 1024, 33},    // partial N tile above the 32 block
        };
        for (const auto& sh : mm_shapes) {
            RunResult refmm, gotmm;
            char label[96];
            snprintf(label, sizeof(label),
                     "mul_mat f32 PREC_F32 k=%lld m=%lld n=%lld",
                     (long long)sh[0], (long long)sh[1], (long long)sh[2]);
            if (!run_mul_mat_prec_f32(cpu->handle, sh[0], sh[1], sh[2],
                                      &refmm)) {
                std::fprintf(stderr, "[fail] %s cpu run\n", label);
                return 1;
            }
            if (!run_mul_mat_prec_f32(b.handle, sh[0], sh[1], sh[2], &gotmm)) {
                std::fprintf(stderr, "[fail] %s metal run\n", label);
                return 1;
            }
            rc |= compare_f32_band(refmm.f32_data, gotmm.f32_data, label,
                                   b.name.c_str(), 5e-5);
        }

        if (rc) return 1;
    }
    if (n_metal == 0) {
        std::fprintf(stderr, "[skip] no Metal backend registered\n");
        return 77;
    }
    std::puts("metal op parity: PASS");
    return 0;
}
