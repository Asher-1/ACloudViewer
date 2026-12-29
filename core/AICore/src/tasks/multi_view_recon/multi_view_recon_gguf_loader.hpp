// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// GGUF loader for VGGT-Omega weights + metadata (multi_view_recon).
// Loads every tensor onto the host (mmapped by gguf), exposes scalar/array
// metadata needed to drive the graph, and hands tensors to the model.
#pragma once

#include <memory>
#include <vector>

#include "tasks/multi_view_recon/multi_view_recon_common.hpp"

namespace multi_view_recon {

struct VGGTMeta {
    std::string name = "vggt-omega";
    std::string dtype = "?";
    // GGUF general.architecture, normalized to the builder-registry key
    // ("vggt" in older files maps to "vggt_omega"). New architectures add
    // their own registry entry — see src/graph_builder.hpp.
    std::string architecture = "vggt_omega";

    int patch_size = 16;
    int embed_dim = 1024;
    int depth = 24;     // backbone blocks (DINOv3-style ViT-L)
    int aa_depth = 24;  // frame & inter-frame block pairs
    int num_heads = 16;
    int num_register_tokens = 16;
    int trunk_depth = 4;
    int dpt_features = 256;
    // vggt-omega text-alignment variant: build the TextAlignmentHead branch
    // (weights travel in the GGUF as f32/f16 extras alongside the flag)
    bool enable_text_alignment = false;
    int head_depth = 5;    // pi3 family TransformerDecoder blocks
    int motion_steps = 8;  // pi4 MotionDecoder iterations (mdec.* gates)
    // DUSt3R pair-wise branch: the decoder dims differ from the encoder's
    // (ViT-L/16 encoder 1024/16, BaseDecoder 768/12). Default 0 so a GGUF
    // without the dust3r.dec_* keys hard-fails in Dust3rImpl::build_graph
    // instead of silently running someone else's dims.
    int dec_embed_dim = 0;
    int dec_num_heads = 0;
    int cached_layer_idx[4] = {4, 11, 17, 23};
    std::vector<int> register_attn_block_idx = {2, 6, 9, 14, 20};
    // LoopMap: per-module head counts (the DINOv3 encoder and the camera
    // trunk hardcode 16 heads while the aggregator takes the checkpoint's
    // num_heads) and the checkpoint's nominal input resolution.
    int bb_num_heads = 16;
    int cam_num_heads = 16;
    int image_resolution = 0;

    float img_mean[3] = {0.485f, 0.456f, 0.406f};
    float img_std[3] = {0.229f, 0.224f, 0.225f};

    // MoGe-2 / MoGe-3 (single-view DINOv2 ViT-L/14 encoder plus ConvStack
    // neck / heads). Every structural constant is read from the GGUF (the
    // converter writes the whole model_config); parse_meta fails a moge file
    // that misses one instead of inheriting another architecture's defaults.
    struct MoGeStack {
        std::vector<int> dim_in, dim_out, dim_res_blocks, num_res_blocks;
        // 0 conv_transpose, 1 bilinear, 2 nearest, 3 pixel_shuffle,
        // 4 pixel_unshuffle, 5 avg_pool, 6 max_pool
        std::vector<int> resamplers;
        // 0 none, 1 layer_norm (GroupNorm(1,C)), 2 group_norm
        // (GroupNorm(C//32,C)), 3 instance_norm
        int in_norm = -1;
        int hidden_norm = -1;
        int dim_times_hidden = -1;
        std::string activation;
    };
    std::vector<int>
            moge_intermediate_layers;    // encoder taps, e.g. {5,11,17,23}
    int moge_dim_out = 0;                // encoder projection width
    std::vector<int> moge_scale_dims;    // scale-head MLP dims
    std::vector<int> moge_tokens_range;  // {min,max} num_tokens
    std::string moge_remap_output;       // linear|sinh|exp|sinh_exp
    bool moge_has_normal_head = false;
    // Refine steps the GGUF was converted for. 0 = the Stage-A tier (no
    // Sparse3DUNet refiner; moge2 GGUFs carry no refiner, so 0 is right for
    // them too).
    int moge_refine_steps = 0;
    MoGeStack moge_neck, moge_points_head, moge_mask_head, moge_normal_head;
};

struct GGUFModel {
    VGGTMeta meta;
    std::map<std::string, HostTensor> tensors;

    const HostTensor* tensor(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

// Loads the whole GGUF (tensors staged on host). Returns nullptr on failure.
std::unique_ptr<GGUFModel> load_gguf(const std::string& path);

}  // namespace multi_view_recon
