// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/multi_view_recon/multi_view_recon_gguf_loader.hpp"

#include <cstring>

#include "gguf.h"

namespace multi_view_recon {

namespace {

int get_i32(const gguf_context* g, const char* key, int def) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32:
            return (int)gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:
            return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64:
            return (int)gguf_get_val_u64(g, id);
        case GGUF_TYPE_INT64:
            return (int)gguf_get_val_i64(g, id);
        default:
            return def;
    }
}

bool get_bool(const gguf_context* g, const char* key, bool def) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_BOOL:
            return gguf_get_val_bool(g, id);
        case GGUF_TYPE_UINT32:
            return gguf_get_val_u32(g, id) != 0;
        case GGUF_TYPE_INT32:
            return gguf_get_val_i32(g, id) != 0;
        default:
            return def;
    }
}

std::string get_str(const gguf_context* g, const char* key, const char* def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? std::string(gguf_get_val_str(g, id)) : std::string(def);
}

// Reads an INT32/UINT32 array key; false when the key is absent, not an
// array, or empty (callers that require it fail instead of defaulting).
bool get_i32_array(const gguf_context* g,
                   const char* key,
                   std::vector<int>& out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) return false;
    const gguf_type at = gguf_get_arr_type(g, id);
    const size_t n = gguf_get_arr_n(g, id);
    const void* p = gguf_get_arr_data(g, id);
    if (n == 0 || p == nullptr) return false;
    out.resize(n);
    if (at == GGUF_TYPE_INT32) {
        const int32_t* v = (const int32_t*)p;
        for (size_t i = 0; i < n; i++) out[i] = v[i];
        return true;
    }
    if (at == GGUF_TYPE_UINT32) {
        const uint32_t* v = (const uint32_t*)p;
        for (size_t i = 0; i < n; i++) out[i] = (int)v[i];
        return true;
    }
    return false;
}

bool parse_meta(const gguf_context* g, VGGTMeta& m) {
    // Normalize the architecture key FIRST, then dispatch to a
    // self-contained per-architecture branch: each branch only reads its own
    // key space, so a new architecture cannot silently inherit another one's
    // defaults. Unknown keys surface at builder lookup with a clear error
    // listing the registered architectures.
    m.architecture = get_str(g, "general.architecture", "vggt_omega");
    if (m.architecture == "vggt") {
        // Historical ambiguity: old vggt-omega files wrote
        // general.architecture="vggt", which is now the ORIGINAL VGGT's
        // key. Disambiguate by a feature tensor name: the omega dense head
        // has dp.interlayer.*, the original VGGT DPT has dp.scratch.* and a
        // separate point head (pt.*).
        bool has_point = false;
        const int64_t n_t = gguf_get_n_tensors(g);
        for (int64_t t = 0; t < n_t && !has_point; t++) {
            std::string tn = gguf_get_tensor_name(g, t);
            if (tn.rfind("pt.", 0) == 0) has_point = true;
        }
        m.architecture = has_point ? "vggt" : "vggt_omega";
    }

    m.name = get_str(g, "general.name", m.architecture.c_str());

    auto read_img_norm = [&](const char* mean_key, const char* std_key) {
        if (int64_t id = gguf_find_key(g, mean_key); id >= 0) {
            const size_t n = gguf_get_arr_n(g, id);
            const float* p = (const float*)gguf_get_arr_data(g, id);
            for (int i = 0; i < 3 && (size_t)i < n; i++) m.img_mean[i] = p[i];
        }
        if (int64_t id = gguf_find_key(g, std_key); id >= 0) {
            const size_t n = gguf_get_arr_n(g, id);
            const float* p = (const float*)gguf_get_arr_data(g, id);
            for (int i = 0; i < 3 && (size_t)i < n; i++) m.img_std[i] = p[i];
        }
    };

    if (m.architecture == "pi3" || m.architecture == "pi3x") {
        // Pi3 / Pi3X (yyfz233): same shape as the vggt family, own key
        // space. The decoder register count is 5 while num_register_tokens
        // keeps the ENCODER's 4 DINOv2 registers (the shared init math uses
        // Ncr = 1+4, which equals the decoder's register count by
        // coincidence of the two architectures).
        const std::string p = m.architecture;
        m.dtype = get_str(g, (p + ".dtype").c_str(), "?");
        m.patch_size = get_i32(g, (p + ".patch_size").c_str(), 14);
        m.embed_dim = get_i32(g, (p + ".embed_dim").c_str(), 1024);
        m.depth = get_i32(g, (p + ".enc_depth").c_str(), 24);
        m.aa_depth = get_i32(g, (p + ".dec_depth").c_str(), 36);
        m.num_heads = get_i32(g, (p + ".num_heads").c_str(), 16);
        m.num_register_tokens = 4;  // encoder DINOv2 registers
        m.head_depth = get_i32(g, (p + ".head_depth").c_str(), 5);
        read_img_norm((p + ".img_mean").c_str(), (p + ".img_std").c_str());
    } else if (m.architecture == "mapanything") {
        // MapAnything (facebook): dim 1536, heads 24, AAT inter-frame
        // blocks (is.*). num_register_tokens stays 0 (Ncr = 1 = the CLS
        // per-view token); head_depth is unused. The DPT consumes enc
        // final + IFR[0] + IFR[1] + final, i.e. cached_layer_idx[0]/[1]
        // only — [2]/[3] keep their inert default placeholders.
        m.dtype = get_str(g, "mapanything.dtype", "?");
        m.patch_size = get_i32(g, "mapanything.patch_size", 14);
        m.embed_dim = get_i32(g, "mapanything.embed_dim", 1536);
        m.depth = get_i32(g, "mapanything.enc_depth", 24);
        m.aa_depth = get_i32(g, "mapanything.is_depth", 16);
        m.num_heads = get_i32(g, "mapanything.num_heads", 24);
        m.num_register_tokens = 0;  // no encoder registers; Ncr = 1 = cls
        if (int64_t id = gguf_find_key(g, "mapanything.ifr_index0"); id >= 0)
            m.cached_layer_idx[0] = gguf_get_val_u32(g, id);
        if (int64_t id = gguf_find_key(g, "mapanything.ifr_index1"); id >= 0)
            m.cached_layer_idx[1] = gguf_get_val_u32(g, id);
        read_img_norm("mapanything.img_mean", "mapanything.img_std");
    } else if (m.architecture == "dust3r") {
        // DUSt3R (naver, M5 pair-wise third branch): embed_dim/num_heads/
        // depth keep the ENCODER's (CroCo ViT-L/16, RoPE100); the decoder
        // runs its own dims (BaseDecoder 768/12) via the dec_* fields
        // (defaults 0 — Dust3rImpl::build_graph hard-fails on a GGUF that
        // lacks them instead of silently running 768/12).
        m.dtype = get_str(g, "dust3r.dtype", "?");
        m.patch_size = get_i32(g, "dust3r.patch_size", 16);
        m.embed_dim = get_i32(g, "dust3r.enc_embed_dim", 1024);
        m.depth = get_i32(g, "dust3r.enc_depth", 24);
        m.num_heads = get_i32(g, "dust3r.enc_num_heads", 16);
        m.aa_depth = get_i32(g, "dust3r.dec_depth", 12);
        m.dec_embed_dim = get_i32(g, "dust3r.dec_embed_dim", 0);
        m.dec_num_heads = get_i32(g, "dust3r.dec_num_heads", 0);
        m.num_register_tokens = 0;
        read_img_norm("dust3r.img_mean", "dust3r.img_std");
    } else if (m.architecture == "pi4") {
        // Pi4 (yyfz233): patch 16, embed 1024, 16 heads, 5 prefix tokens
        // (kPrefix in Pi4Impl), encoder blocks 11/17 concatenated into the
        // gdec projection (fixed in Pi4Impl). dec_steps is the number of
        // decoder iterations (TimeGates encoding rows); head_depth is the
        // camera-head block count (official model: 2). motion_steps is the
        // MotionDecoder iteration count (mdec.* gates); the tracking weights
        // (mdec/trk/mmask) are consumed by Pi4Impl under
        // RuntimeOptions::tracking.
        m.dtype = get_str(g, "pi4.dtype", "?");
        m.patch_size = get_i32(g, "pi4.patch_size", 16);
        m.embed_dim = get_i32(g, "pi4.embed_dim", 1024);
        m.depth = get_i32(g, "pi4.enc_depth", 18);
        m.aa_depth = get_i32(g, "pi4.dec_steps", 16);
        m.num_heads = get_i32(g, "pi4.num_heads", 16);
        m.num_register_tokens = 5;
        m.head_depth = get_i32(g, "pi4.head_depth", 2);
        m.motion_steps = get_i32(g, "pi4.motion_steps", 8);
        read_img_norm("pi4.img_mean", "pi4.img_std");
    } else if (m.architecture == "moge2" || m.architecture == "moge3") {
        // MoGe-2 / MoGe-3: single-view DINOv2 ViT-L/14 encoder plus
        // ConvStack neck/heads. The two share one key space -- moge3 differs
        // only by carrying the normal head (and, in a future stage, the
        // refiner) -- so the prefix is taken from the architecture instead
        // of being hard-coded. Self-contained: every structural constant
        // comes from the GGUF and a missing key fails the load instead of
        // inheriting another architecture's defaults.
        const std::string P = m.architecture + ".";
        const char* A = m.architecture.c_str();
        m.dtype = get_str(g, (P + "dtype").c_str(), "?");
        m.patch_size = get_i32(g, (P + "patch_size").c_str(), 0);
        m.embed_dim = get_i32(g, (P + "embed_dim").c_str(), 0);
        m.depth = get_i32(g, (P + "enc_depth").c_str(), 0);
        m.num_heads = get_i32(g, (P + "num_heads").c_str(), 0);
        m.num_register_tokens = 0;  // dinov2_vitl14 carries no registers
        m.moge_dim_out = get_i32(g, (P + "dim_out").c_str(), 0);
        m.moge_remap_output = get_str(g, (P + "remap_output").c_str(), "");
        m.moge_has_normal_head =
                get_bool(g, (P + "has_normal_head").c_str(), false);
        m.moge_refine_steps = get_i32(g, (P + "refine_steps").c_str(), 0);

        bool ok = get_i32_array(g, (P + "intermediate_layers").c_str(),
                                m.moge_intermediate_layers);
        ok = get_i32_array(g, (P + "scale_head.dims").c_str(),
                           m.moge_scale_dims) &&
             ok;
        ok = get_i32_array(g, (P + "num_tokens_range").c_str(),
                           m.moge_tokens_range) &&
             ok;
        auto read_stack = [&](const char* name, VGGTMeta::MoGeStack& s) {
            const std::string p = P + name;
            bool sok = get_i32_array(g, (p + ".dim_in").c_str(), s.dim_in);
            sok = get_i32_array(g, (p + ".dim_out").c_str(), s.dim_out) && sok;
            sok = get_i32_array(g, (p + ".dim_res_blocks").c_str(),
                                s.dim_res_blocks) &&
                  sok;
            sok = get_i32_array(g, (p + ".num_res_blocks").c_str(),
                                s.num_res_blocks) &&
                  sok;
            sok = get_i32_array(g, (p + ".resamplers").c_str(), s.resamplers) &&
                  sok;
            s.in_norm = get_i32(g, (p + ".in_norm").c_str(), -1);
            s.hidden_norm = get_i32(g, (p + ".hidden_norm").c_str(), -1);
            s.dim_times_hidden =
                    get_i32(g, (p + ".dim_times_res_block_hidden").c_str(), -1);
            s.activation = get_str(g, (p + ".activation").c_str(), "");
            if (!sok || s.in_norm < 0 || s.hidden_norm < 0 ||
                s.dim_times_hidden < 0 || s.activation.empty()) {
                log_error("%s: incomplete ConvStack metadata for %s", A, name);
                return false;
            }
            return true;
        };
        ok = read_stack("neck", m.moge_neck) && ok;
        ok = read_stack("points_head", m.moge_points_head) && ok;
        ok = read_stack("mask_head", m.moge_mask_head) && ok;
        if (m.moge_has_normal_head)
            ok = read_stack("normal_head", m.moge_normal_head) && ok;
        if (!ok || m.patch_size <= 0 || m.embed_dim <= 0 || m.depth <= 0 ||
            m.num_heads <= 0 || m.moge_dim_out <= 0 ||
            m.moge_intermediate_layers.empty() || m.moge_remap_output.empty() ||
            m.moge_tokens_range.size() != 2) {
            log_error("%s: incomplete architecture metadata", A);
            return false;
        }
        read_img_norm((P + "img_mean").c_str(), (P + "img_std").c_str());
    } else if (m.architecture == "loopmap") {
        // LoopMap: recurrent DINOv3 encoder + 24-block aggregator + camera
        // head + DPT dense head, exported by
        // loopmap-ggml/scripts/convert_loopmap_to_gguf.py. Every structural
        // constant is hard-required and validated: a missing key fails the
        // load instead of inheriting another architecture's defaults.
        m.dtype = get_str(g, "loopmap.dtype", "?");
        struct Req {
            const char* key;
            int* dst;
            int min_value;
        };
        const Req required[] = {
                {"loopmap.patch_size", &m.patch_size, 1},
                {"loopmap.embed_dim", &m.embed_dim, 1},
                {"loopmap.depth", &m.depth, 1},
                {"loopmap.aa_depth", &m.aa_depth, 1},
                {"loopmap.num_heads", &m.num_heads, 1},
                {"loopmap.bb_num_heads", &m.bb_num_heads, 1},
                {"loopmap.cam_num_heads", &m.cam_num_heads, 1},
                {"loopmap.num_register_tokens", &m.num_register_tokens, 0},
                {"loopmap.trunk_depth", &m.trunk_depth, 1},
                {"loopmap.dpt_features", &m.dpt_features, 4},
        };
        for (const Req& r : required) {
            if (gguf_find_key(g, r.key) < 0) {
                log_error("loopmap: missing required GGUF key %s", r.key);
                return false;
            }
            *r.dst = get_i32(g, r.key, 0);
            if (*r.dst < r.min_value) {
                log_error("loopmap: invalid GGUF value %s = %d (min %d)", r.key,
                          *r.dst, r.min_value);
                return false;
            }
        }
        if (m.embed_dim % m.num_heads != 0 ||
            m.embed_dim % m.bb_num_heads != 0 ||
            (2 * m.embed_dim) % m.cam_num_heads != 0) {
            log_error(
                    "loopmap: embed_dim %d is not divisible by the head "
                    "counts (bb=%d agg=%d cam=%d)",
                    m.embed_dim, m.bb_num_heads, m.num_heads, m.cam_num_heads);
            return false;
        }
        m.image_resolution = get_i32(g, "loopmap.image_resolution", 512);

        std::vector<int> taps;
        if (!get_i32_array(g, "loopmap.cached_layer_idx", taps) ||
            taps.size() != 4) {
            log_error(
                    "loopmap: loopmap.cached_layer_idx must be an array of 4 "
                    "indices");
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (taps[i] < 0 || taps[i] >= m.aa_depth) {
                log_error("loopmap: cached_layer_idx[%d] = %d outside [0, %d)",
                          i, taps[i], m.aa_depth);
                return false;
            }
            if (i > 0 && taps[i] <= taps[i - 1]) {
                log_error(
                        "loopmap: cached_layer_idx must be strictly "
                        "increasing");
                return false;
            }
            m.cached_layer_idx[i] = taps[i];
        }
        if (m.cached_layer_idx[3] != m.aa_depth - 1) {
            log_error(
                    "loopmap: the final aggregator layer (%d) must be cached "
                    "(got %d)",
                    m.aa_depth - 1, m.cached_layer_idx[3]);
            return false;
        }

        std::vector<int> reg;
        if (gguf_find_key(g, "loopmap.register_attn_block_idx") < 0) {
            log_error(
                    "loopmap: loopmap.register_attn_block_idx must be an int "
                    "array");
            return false;
        }
        {
            const int64_t id =
                    gguf_find_key(g, "loopmap.register_attn_block_idx");
            if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) {
                log_error(
                        "loopmap: loopmap.register_attn_block_idx must be an "
                        "int array");
                return false;
            }
            const gguf_type at = gguf_get_arr_type(g, id);
            if (at != GGUF_TYPE_INT32 && at != GGUF_TYPE_UINT32) {
                log_error(
                        "loopmap: loopmap.register_attn_block_idx must be an "
                        "int array");
                return false;
            }
            const size_t n = gguf_get_arr_n(g, id);
            const void* p = gguf_get_arr_data(g, id);
            reg.resize(n);
            for (size_t i = 0; i < n; ++i) {
                reg[i] = at == GGUF_TYPE_INT32 ? ((const int32_t*)p)[i]
                                               : (int)((const uint32_t*)p)[i];
            }
        }
        for (int idx : reg) {
            if (idx < 0 || idx >= m.aa_depth) {
                log_error("loopmap: register_attn_block_idx %d outside [0, %d)",
                          idx, m.aa_depth);
                return false;
            }
        }
        m.register_attn_block_idx = std::move(reg);
        read_img_norm("loopmap.img_mean", "loopmap.img_std");
    } else {
        // vggt-omega / original-VGGT (vggt.* key space; both keys were
        // written by convert_vggt_omega_to_gguf.py / convert_vggt_to_gguf.py
        // and the two builders share every vggt.* field except the point
        // head, which is detected by tensor presence, not metadata).
        m.dtype = get_str(g, "vggt.dtype", "?");
        m.patch_size = get_i32(g, "vggt.patch_size", 16);
        m.embed_dim = get_i32(g, "vggt.embed_dim", 1024);
        m.depth = get_i32(g, "vggt.depth", 24);
        m.aa_depth = get_i32(g, "vggt.aa_depth", 24);
        m.num_heads = get_i32(g, "vggt.num_heads", 16);
        m.num_register_tokens = get_i32(g, "vggt.num_register_tokens", 16);
        m.trunk_depth = get_i32(g, "vggt.trunk_depth", 4);
        m.dpt_features = get_i32(g, "vggt.dpt_features", 256);
        // omega text-alignment variant: the converter stores the flag next
        // to the text_alignment_head.* weights it keeps as f32/f16 extras
        m.enable_text_alignment =
                get_bool(g, "vggt.enable_text_alignment", false);

        if (int64_t id = gguf_find_key(g, "vggt.cached_layer_idx"); id >= 0) {
            const size_t n = gguf_get_arr_n(g, id);
            const int32_t* p = (const int32_t*)gguf_get_arr_data(g, id);
            for (size_t i = 0; i < n && i < 4; i++)
                m.cached_layer_idx[i] = p[i];
        }
        if (int64_t id = gguf_find_key(g, "vggt.register_attn_block_idx");
            id >= 0) {
            const size_t n = gguf_get_arr_n(g, id);
            const int32_t* p = (const int32_t*)gguf_get_arr_data(g, id);
            m.register_attn_block_idx.clear();
            for (size_t i = 0; i < n; i++)
                m.register_attn_block_idx.push_back(p[i]);
        }
        read_img_norm("vggt.img_mean", "vggt.img_std");
    }
    return true;
}

}  // namespace

std::unique_ptr<GGUFModel> load_gguf(const std::string& path) {
    ggml_context* weight_ctx = nullptr;
    gguf_init_params ip{};
    ip.no_alloc = false;  // map tensor data directly
    ip.ctx = &weight_ctx;

    gguf_context* g = gguf_init_from_file(path.c_str(), ip);
    if (!g) {
        log_error("failed to open GGUF: %s", path.c_str());
        return nullptr;
    }

    auto model = std::make_unique<GGUFModel>();
    if (!parse_meta(g, model->meta)) {
        gguf_free(g);
        ggml_free(weight_ctx);
        return nullptr;
    }

    const int64_t n_tensors = gguf_get_n_tensors(g);
    for (int64_t t = 0; t < n_tensors; t++) {
        const char* name = gguf_get_tensor_name(g, t);
        ggml_tensor* cur = ggml_get_tensor(weight_ctx, name);
        if (!cur) {
            log_error("tensor %s missing from ggml context", name);
            gguf_free(g);
            ggml_free(weight_ctx);
            return nullptr;
        }
        HostTensor ht;
        ht.name = name;
        ht.type = cur->type;
        for (int d = 0; d < 4; d++) ht.ne[d] = cur->ne[d];
        ht.data.resize(ggml_nbytes(cur));
        memcpy(ht.data.data(), cur->data, ggml_nbytes(cur));
        model->tensors[name] = std::move(ht);
    }

    log_info("loaded %s: %lld tensors, dtype=%s, patch=%d, dim=%d, depth=%d+%d",
             path.c_str(), (long long)n_tensors, model->meta.dtype.c_str(),
             model->meta.patch_size, model->meta.embed_dim, model->meta.depth,
             model->meta.aa_depth);
    // everything a normalization/metadata misconfiguration investigation
    // needs at first sight: the arch actually dispatched, the input norm
    // the graph will apply, and the dust3r-only decoder dims (0 = unused)
    log_info(
            "  arch=%s mean={%.3f,%.3f,%.3f} std={%.3f,%.3f,%.3f} "
            "dec_dim=%d dec_heads=%d",
            model->meta.architecture.c_str(), model->meta.img_mean[0],
            model->meta.img_mean[1], model->meta.img_mean[2],
            model->meta.img_std[0], model->meta.img_std[1],
            model->meta.img_std[2], model->meta.dec_embed_dim,
            model->meta.dec_num_heads);

    gguf_free(g);
    ggml_free(weight_ctx);
    return model;
}

}  // namespace multi_view_recon
