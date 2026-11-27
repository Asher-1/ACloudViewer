// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// White-box probe for the SLat mesh decoder graph build. Reproduces the
// run_mesh_decoder graph-construction sequence with synthetic sparse coords so
// the GraphContext memory-pool sizing can be measured without running the full
// SS/SLat flow. Reports object count, pool usage, and whether the 65536-node
// cgraph allocation succeeds.
//
// usage: sam3d_mesh_graph_probe <models_dir> [n_tokens] [reserve_mb] [backend]
//            [coords_mode: dense|scatter]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tasks/sam3d/backend.hpp"
#include "tasks/sam3d/gguf_loader.hpp"
#include "tasks/sam3d/graph_builder.hpp"
#include "tasks/sam3d/mesh_decoder_graph.hpp"
#include "tasks/sam3d/mesh_decoder_runner.hpp"
#include "tasks/sam3d/sparse_ops.hpp"

namespace {

// Mirror of the ggml_context layout (ggml.c) for white-box pool telemetry.
struct ContextMirror {
    size_t mem_size;
    void* mem_buffer;
    bool mem_buffer_owned;
    bool no_alloc;
    int n_objects;
    void* objects_begin;
    void* objects_end;
};

struct ObjectMirror {
    size_t offs;
    size_t size;
    void* next;
    int type;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <models_dir> [n_tokens] [reserve_mb] [backend]\n",
                     argv[0]);
        return 1;
    }
    const std::string models_dir = argv[1];
    const int64_t n_tokens = argc > 2 ? std::atoll(argv[2]) : 28440;
    const size_t reserve_mb = argc > 3 ? std::atoll(argv[3]) : 32;
    const std::string backend_name = argc > 4 ? argv[4] : "metal";
    const std::string coords_mode = argc > 5 ? argv[5] : "dense";
    const bool full_run = argc > 6 && std::strcmp(argv[6], "run") == 0;

    if (full_run) {
        // Exercise the production run_mesh_decoder end to end (graph build +
        // alloc + Metal compute + readback) on synthetic finite features.
        std::vector<float> feats(static_cast<size_t>(n_tokens) * 8);
        for (size_t i = 0; i < feats.size(); ++i)
            feats[i] = static_cast<float>((i % 1000) - 500) / 500.0f;
        std::vector<int32_t> run_coords(static_cast<size_t>(n_tokens) * 4);
        const int64_t stride = 100003;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int64_t cell =
                    coords_mode == "scatter" ? (i * stride) % 262144 : i;
            run_coords[i * 4 + 0] = static_cast<int32_t>(cell % 64);
            run_coords[i * 4 + 1] = static_cast<int32_t>((cell / 64) % 64);
            run_coords[i * 4 + 2] = static_cast<int32_t>(cell / 4096);
            run_coords[i * 4 + 3] = 0;
        }
        sam3d::MeshDecoderRunOptions mo;
        mo.model_path = models_dir + "/slat_decoder_mesh-q4_k.gguf";
        mo.backend = backend_name;
        mo.threads = 8;
        sam3d::MeshDecoderRunResult mr;
        std::string err;
        const bool ok = sam3d::run_mesh_decoder(feats.data(), run_coords.data(),
                                                n_tokens, mo, mr, err);
        std::printf("run_mesh_decoder: %s err=%s tokens=%lld channels=%lld\n",
                    ok ? "OK" : "FAIL", err.c_str(),
                    static_cast<long long>(mr.token_count),
                    static_cast<long long>(mr.channels));
        return ok ? 0 : 3;
    }

    auto backend = sam3d::Backend::create(backend_name, 8);
    if (!backend) {
        std::fprintf(stderr, "backend create failed\n");
        return 1;
    }
    sam3d::GGUFModel model;
    const std::string model_path =
            models_dir + "/slat_decoder_mesh-q4_k.gguf";
    if (!model.load(model_path, backend->weights_buffer_type())) {
        std::fprintf(stderr, "model load failed: %s\n", model_path.c_str());
        return 1;
    }

    // Synthetic unique coords in a 64^3 grid: [4, N] int32 (x, y, z, batch).
    // "dense" fills a compact block (few full swin windows); "scatter" spreads
    // points across the whole grid via a coprime stride so most windows are
    // partial, reproducing the many-bucket attention graph of a real surface.
    std::vector<int32_t> coords(static_cast<size_t>(n_tokens) * 4);
    const int64_t stride = 100003;  // coprime with 262144 -> full-cycle perm
    if (coords_mode == "shell") {
        // A thick spherical shell mimics a real 2D surface manifold: window
        // fill fractions vary widely, maximising distinct swin bucket lengths.
        int64_t placed = 0;
        for (int64_t cell = 0; cell < 262144 && placed < n_tokens; ++cell) {
            const int64_t x = cell % 64, y = (cell / 64) % 64, z = cell / 4096;
            const int64_t dx = x - 32, dy = y - 32, dz = z - 32;
            const int64_t r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= 20 * 20 && r2 <= 26 * 26) {
                coords[placed * 4 + 0] = static_cast<int32_t>(x);
                coords[placed * 4 + 1] = static_cast<int32_t>(y);
                coords[placed * 4 + 2] = static_cast<int32_t>(z);
                coords[placed * 4 + 3] = 0;
                ++placed;
            }
        }
        std::printf("shell placed %lld of %lld requested\n",
                    static_cast<long long>(placed),
                    static_cast<long long>(n_tokens));
    } else {
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int64_t cell =
                    coords_mode == "scatter" ? (i * stride) % 262144 : i;
            coords[i * 4 + 0] = static_cast<int32_t>(cell % 64);
            coords[i * 4 + 1] = static_cast<int32_t>((cell / 64) % 64);
            coords[i * 4 + 2] = static_cast<int32_t>(cell / 4096);
            coords[i * 4 + 3] = 0;
        }
    }
    sam3d::MeshTables tables;
    if (!tables.build(coords.data(), n_tokens, 64)) {
        std::fprintf(stderr, "tables build failed\n");
        return 1;
    }
    std::printf("tokens: L0=%lld L1=%lld L2=%lld\n",
                static_cast<long long>(tables.levels[0].n),
                static_cast<long long>(tables.levels[1].n),
                static_cast<long long>(tables.levels[2].n));
    std::printf("swin buckets: shift0=%zu shift1=%zu\n",
                tables.swin.shifts[0].buckets.size(),
                tables.swin.shifts[1].buckets.size());

    sam3d::GraphContext context(reserve_mb * 1024 * 1024);
    sam3d::MeshDecoderGraph graph_builder;
    graph_builder.g = &context;
    graph_builder.m = &model;
    graph_builder.tb = &tables;
    ggml_tensor* input =
            context.input_f32("mesh_decoder_input", {8, n_tokens});
    graph_builder.x = input;
    graph_builder.inputs.push_back(input);
    graph_builder.table_data.push_back(nullptr);
    const std::vector<ggml_tensor*> outputs = graph_builder.build();
    if (outputs.size() != 1) {
        std::fprintf(stderr, "graph build returned %zu outputs\n",
                     outputs.size());
        return 1;
    }

    const auto* mirror =
            reinterpret_cast<const ContextMirror*>(context.ctx());
    const auto* end =
            reinterpret_cast<const ObjectMirror*>(mirror->objects_end);
    const size_t used = end ? end->offs + end->size : 0;
    std::printf("reserve=%zuMB objects=%d used=%.2fMB output=[%lld,%lld]\n",
                reserve_mb, mirror->n_objects,
                static_cast<double>(used) / (1024.0 * 1024.0),
                static_cast<long long>(outputs.front()->ne[0]),
                static_cast<long long>(outputs.front()->ne[1]));

    ggml_cgraph* graph = ggml_new_graph_custom(context.ctx(), 65536, false);
    if (graph == nullptr) {
        std::printf("cgraph alloc: NULL (pool exhausted)\n");
        return 2;
    }
    ggml_set_output(outputs.front());
    ggml_build_forward_expand(graph, outputs.front());
    std::printf("cgraph alloc: OK\n");
    return 0;
}