// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Graph-builder registry: one IGraphBuilder implementation per model
// architecture, routed by the GGUF general.architecture key.
//
// Adding an architecture (touch points — see FEATURE_PARITY_AUDIT.md for
// the full audit and AGENTS.md §2 for the ten-step checklist):
//   1. implement IGraphBuilder (usually by extending VGGTRuntime::Impl or
//      Pi3Impl to reuse the shared encoder/rope/decoder/DPT components);
//   2. register it with RegisterBuilder("<arch>", ...);
//   3. have the converter write general.architecture="<arch>" plus that
//      branch's key space (parse_meta in gguf_loader.cpp is dispatched per
//      architecture — a missing key must fail the builder, not fall back
//      to another architecture's defaults);
//   4. dispatch the output contract in cli.cpp — three families exist:
//      vggt (pose_enc+depth+depth_conf[+text_embedding]), pi3 (c2w 4x4 +
//      local_points/conf/depth/points[+mask/scale]), dust3r (no pose).
// Everything else (gate/bench/eval infra) is architecture-agnostic.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>

#include "tasks/multi_view_recon/multi_view_recon_backend.hpp"
#include "tasks/multi_view_recon/multi_view_recon_common.hpp"
#include "tasks/multi_view_recon/multi_view_recon_gguf_loader.hpp"
#include "tasks/multi_view_recon/multi_view_recon_graph.hpp"
#include "tasks/multi_view_recon/multi_view_recon_loopmap.hpp"

namespace multi_view_recon {

class IGraphBuilder {
public:
    virtual ~IGraphBuilder() = default;
    // Load-time: stage weights, build the compute graph(s), upload static
    // inputs. S/H/W come from the request (images or --bin); opts carries
    // the debug switches (dump_dir/dot_path — see RuntimeOptions).
    virtual bool init(const GGUFModel& model,
                      Backend be,
                      int s,
                      int h,
                      int w,
                      const RuntimeOptions& opts) = 0;
    // One inference: imgs is (S,3,H,W) C-order f32 in [0,1].
    virtual bool run(const float* imgs, VGGTOutputs& out) = 0;

    // LoopMap-only refinement-loop extension. Builders that do not implement
    // the loop return the defaults (unsupported / no-op).
    virtual bool loop_supported() const { return false; }
    virtual bool run_loop_state(const float* imgs,
                                LoopMapState* state,
                                VGGTOutputs& out) {
        (void)state;
        return run(imgs, out);
    }
    virtual void set_loop_max_steps(int max_steps) { (void)max_steps; }
    virtual void set_loop_decode_steps(const std::vector<int>& steps) {
        (void)steps;
    }
    virtual void set_loop_decode_all(bool decode_all) { (void)decode_all; }
    virtual void set_loop_progress_callback(LoopProgressCallback callback,
                                            void* user_data) {
        (void)callback;
        (void)user_data;
    }
    // Live memory facts of this built geometry (zeroed when unsupported).
    virtual MemoryInfo memory_info() const { return MemoryInfo{}; }
    // Failure reporting for the runtime facade (out-of-memory is a capacity
    // fact the caller may resolve by shrinking the view batch).
    virtual bool failed_out_of_memory() const { return false; }
    virtual const std::string& init_error_text() const {
        static const std::string empty;
        return empty;
    }
};

// Registry of architecture-keyed factories. Keys are the normalized
// general.architecture values.
using BuilderFactory = std::function<std::unique_ptr<IGraphBuilder>()>;

inline std::map<std::string, BuilderFactory>& builder_registry() {
    static std::map<std::string, BuilderFactory> registry;
    return registry;
}

// RAII registration helper (one static instance per builder translation
// unit).
struct RegisterBuilder {
    RegisterBuilder(const std::string& arch, BuilderFactory factory) {
        builder_registry()[arch] = std::move(factory);
    }
};

// Looks up the registry; returns nullptr (after logging the registered
// architectures) when the key is unknown.
std::unique_ptr<IGraphBuilder> create_builder(const std::string& arch);

}  // namespace multi_view_recon
