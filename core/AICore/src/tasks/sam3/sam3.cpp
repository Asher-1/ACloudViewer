// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#include "tasks/sam3/sam3.h"

#include <QLocale>
#include <QRegularExpression>

#include "FileSystem.h"
#include "Helper.h"

/* AICore common runtime (shared dynamic-backend discovery) */
#include "aicore/runtime_capi.h"
#include "common/ggml_backend_registry.hpp"
#include "common/ggml_backend_utils.hpp"
#include "common/ggml_extend.hpp"
#include "common/gguf_file_io.hpp"
#include "common/image_utils.hpp"
#include "common/source_math.hpp"

/* ggml */
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef GGML_USE_VULKAN
#include "ggml-vulkan.h"
#endif

/* C++ standard library */
#include <algorithm>
#include <cassert>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

/* Logging: 0=silent, 1=summary timing, 2=verbose progress. Routes through the
   AICore log layer (AICORE_LOG_*) so messages reach the ACloudViewer console.
   Level filtering keeps the upstream semantics: 1=summary timing, 2=verbose. */
#ifndef SAM3_LOG_LEVEL
#define SAM3_LOG_LEVEL 1
#endif
#include "common/aicore_log.hpp"

#define SAM3_LOG(level, ...)                          \
    do {                                              \
        if ((level) <= SAM3_LOG_LEVEL)                \
            AICORE_LOG_PRINT("[sam3] ", __VA_ARGS__); \
    } while (0)

/*****************************************************************************
** Constants
*****************************************************************************/

/*****************************************************************************
** Internal Data Types -- Hyperparameters
*****************************************************************************/

struct sam3_hparams {
    // ── Model type ───────────────────────────────────────────────────────
    sam3_model_type model_type = SAM3_MODEL_SAM3;

    // ── SAM3 fields (unchanged) ─────────────────────────────────────────
    int32_t img_size = 1008;
    int32_t patch_size = 14;
    int32_t vit_embed_dim = 1024;
    int32_t vit_depth = 32;
    int32_t vit_num_heads = 16;
    int32_t vit_mlp_dim = 4736;  // 1024 * 4.625
    int32_t vit_window_size = 24;
    int32_t efficientvit_variant = 0;
    bool tiny_vit = false;
    bool vit_fused_norm = false;
    int32_t n_global_attn = 4;
    int32_t global_attn_idx[4] = {7, 15, 23, 31};

    int32_t text_width = 1024;
    int32_t text_heads = 16;
    int32_t text_layers = 24;
    int32_t text_ctx_len = 32;
    int32_t text_vocab_size = 49408;
    int32_t text_out_dim = 256;

    int32_t neck_dim = 256;

    int32_t fenc_layers = 6;
    int32_t fenc_heads = 8;
    int32_t fenc_ffn_dim = 2048;

    int32_t ddec_layers = 6;
    int32_t ddec_heads = 8;
    int32_t ddec_ffn_dim = 2048;
    int32_t ddec_num_queries = 200;

    int32_t geom_layers = 3;
    int32_t n_presence_tokens = 1;
    int32_t n_geom_queries = 4;

    int32_t sam_embed_dim = 256;
    int32_t sam_dec_depth = 2;
    int32_t sam_n_multimask = 3;
    int32_t sam_iou_head_depth = 3;

    int32_t mem_out_dim = 64;
    int32_t mem_attn_layers = 4;
    int32_t num_maskmem = 7;
    int32_t max_obj_ptrs = 16;
    // Official select_closest_cond_frames cap (SAM3 tracker: 4; SAM2 video
    // predictor keeps every conditioning frame = -1).
    int32_t max_cond_frames_in_attn = -1;
    // Official memory selection (apply_temporal_disambiguation): when 1, the
    // non-conditioning memory/pointer frames are chosen via the official
    // frame_filter (eff_iou_score > mf_threshold + must-include adjacent
    // frame). SAM3 enables it by default, SAM2 does not.
    int32_t use_memory_selection = 0;
    int32_t mf_threshold_x100 = 1;  // 0.01

    int32_t n_amb_experts = 2;

    int32_t visual_only = 0;  // 1 = no text encoder / detector path

    // ── SAM2-specific Hiera backbone fields ─────────────────────────────
    int32_t hiera_embed_dim = 144;
    int32_t hiera_num_heads = 2;
    int32_t hiera_num_stages = 4;
    int32_t hiera_stages[4] = {2, 6, 36, 4};
    int32_t hiera_q_pool = 3;
    int32_t hiera_window_spec[4] = {8, 4, 16, 8};
    int32_t hiera_global_n = 3;
    int32_t hiera_global_idx[8] = {23, 33, 43, 0, 0, 0, 0, 0};
    int32_t hiera_pos_embed_bkg_h = 7;
    int32_t hiera_pos_embed_bkg_w = 7;

    int32_t fpn_top_down_n = 2;
    int32_t fpn_top_down_levels[4] = {2, 3, 0, 0};
    int32_t scalp = 1;

    // ── SAM2-specific memory/tracking flags ─────────────────────────────
    int32_t sigmoid_scale_x100 = 2000;
    int32_t sigmoid_bias_x100 = -1000;
    int32_t use_high_res_features = 1;
    int32_t use_obj_ptrs_in_encoder = 1;
    int32_t pred_obj_scores = 1;
    int32_t use_multimask_token_for_obj_ptr = 1;
    int32_t directly_add_no_mem_embed = 1;
    int32_t non_overlap_masks_for_mem_enc = 1;
    int32_t binarize_mask_from_pts = 0;
    int32_t multimask_output_for_tracking = 1;
    int32_t multimask_min_pt_num = 0;
    int32_t multimask_max_pt_num = 1;
    int32_t fixed_no_obj_ptr = 1;
    int32_t iou_prediction_use_sigmoid = 1;
    int32_t use_mask_input_as_output = 1;
    int32_t multimask_output_in_sam = 1;
    int32_t is_sam2_1 = 1;  // 0 = SAM2.0, 1 = SAM2.1

    int32_t backbone_type = 1;  // SAM2 Hiera

    // ── SAM3 derived helpers ────────────────────────────────────────────
    int32_t n_img_embd() const { return img_size / patch_size; }  // 72
    int32_t n_img_tokens() const {
        return n_img_embd() * n_img_embd();
    }  // 5184
    int32_t vit_head_dim() const {
        return vit_embed_dim / vit_num_heads;
    }  // 64

    bool is_global_attn(int layer) const {
        for (int i = 0; i < n_global_attn; ++i) {
            if (global_attn_idx[i] == layer) return true;
        }
        return false;
    }

    // ── SAM2 derived helpers ────────────────────────────────────────────
    bool is_sam2() const { return model_type == SAM3_MODEL_SAM2; }
    bool is_samhq() const { return model_type == SAM3_MODEL_SAM_HQ; }
    bool is_geco() const { return model_type == SAM3_MODEL_GECO; }
    bool is_med2d() const { return model_type == SAM3_MODEL_SAM_MED2D; }
    bool is_edge_sam() const { return model_type == SAM3_MODEL_EDGE_SAM; }
    bool is_efficientvit() const {
        return model_type == SAM3_MODEL_EFFICIENTVIT_SAM;
    }
    bool is_sam_vit() const {
        return model_type == SAM3_MODEL_SAM || is_samhq() || is_med2d() ||
               is_edge_sam() || is_efficientvit() || is_geco();
    }

    int32_t hiera_total_blocks() const {
        int s = 0;
        for (int i = 0; i < hiera_num_stages; ++i) s += hiera_stages[i];
        return s;
    }

    int32_t hiera_feat_size() const {
        int s = img_size / 4;
        int n_pools = (hiera_q_pool < hiera_num_stages) ? hiera_q_pool
                                                        : hiera_num_stages - 1;
        for (int i = 0; i < n_pools; ++i) s /= 2;
        for (int i = 0; i < scalp; ++i) s *= 2;
        return s;
    }

    int32_t hiera_stage_dim(int stage) const {
        int d = hiera_embed_dim;
        for (int i = 0; i < stage; ++i) d *= 2;
        return d;
    }

    int32_t hiera_stage_heads(int stage) const {
        int h = hiera_num_heads;
        for (int i = 0; i < stage; ++i) h *= 2;
        return h;
    }

    int32_t hiera_stage_spatial(int stage) const {
        int s = img_size / 4;
        for (int i = 1; i <= stage && i <= hiera_q_pool; ++i) s /= 2;
        return s;
    }

    float sigmoid_scale() const { return sigmoid_scale_x100 / 100.0f; }
    float sigmoid_bias() const { return sigmoid_bias_x100 / 100.0f; }

    // Feature size for the active backbone
    int32_t feat_size() const {
        if (is_sam2()) return hiera_feat_size();
        return n_img_embd();
    }

    bool is_hiera_global_attn(int block_idx) const {
        for (int i = 0; i < hiera_global_n; ++i) {
            if (hiera_global_idx[i] == block_idx) return true;
        }
        return false;
    }
};

// Compute feat_size for an arbitrary img_size.
static int sam3_effective_feat_size(const sam3_hparams& hp, int img_size) {
    if (hp.is_sam2()) {
        int s = img_size / 4;
        int n_pools = std::min(hp.hiera_q_pool, hp.hiera_num_stages - 1);
        for (int i = 0; i < n_pools; ++i) s /= 2;
        for (int i = 0; i < hp.scalp; ++i) s *= 2;
        return s;
    }
    return img_size / hp.patch_size;
}

/*****************************************************************************
** Internal Data Types -- Layer Weight Structs
*****************************************************************************/

/*
** ── ViT Backbone ─────────────────────────────────────────────────────────
*/

struct sam3_vit_block {
    struct ggml_tensor* norm1_w = nullptr;
    struct ggml_tensor* norm1_b = nullptr;
    struct ggml_tensor* qkv_w = nullptr;
    struct ggml_tensor* qkv_b = nullptr;
    struct ggml_tensor* proj_w = nullptr;
    struct ggml_tensor* proj_b = nullptr;
    struct ggml_tensor* norm2_w = nullptr;
    struct ggml_tensor* norm2_b = nullptr;
    struct ggml_tensor* mlp_fc1_w = nullptr;
    struct ggml_tensor* mlp_fc1_b = nullptr;
    struct ggml_tensor* mlp_fc2_w = nullptr;
    struct ggml_tensor* mlp_fc2_b = nullptr;
    struct ggml_tensor* freqs_cis = nullptr;  // [N, 32, 2] RoPE
};

struct sam3_vit {
    struct ggml_tensor* patch_embed_w = nullptr;  // [patch, patch, 3, embed]
    struct ggml_tensor* pos_embed = nullptr;      // [embed, 24, 24, 1]
    struct ggml_tensor* ln_pre_w = nullptr;
    struct ggml_tensor* ln_pre_b = nullptr;
    std::vector<sam3_vit_block> blocks;
};

/*
** ── Neck (SimpleFPN) ─────────────────────────────────────────────────────
*/

struct sam3_neck_scale {
    struct ggml_tensor* deconv1_w = nullptr;
    struct ggml_tensor* deconv1_b = nullptr;
    struct ggml_tensor* deconv2_w = nullptr;  // only for 4x scale
    struct ggml_tensor* deconv2_b = nullptr;
    struct ggml_tensor* conv1x1_w = nullptr;
    struct ggml_tensor* conv1x1_b = nullptr;
    struct ggml_tensor* conv3x3_w = nullptr;
    struct ggml_tensor* conv3x3_b = nullptr;
};

struct sam3_neck {
    sam3_neck_scale scales[4];
    struct ggml_tensor* norms_w[4] = {};
    struct ggml_tensor* norms_b[4] = {};
};

/*
** ── Text Encoder ─────────────────────────────────────────────────────────
*/

struct sam3_text_block {
    struct ggml_tensor* attn_in_proj_w = nullptr;
    struct ggml_tensor* attn_in_proj_b = nullptr;
    struct ggml_tensor* attn_out_proj_w = nullptr;
    struct ggml_tensor* attn_out_proj_b = nullptr;
    struct ggml_tensor* ln1_w = nullptr;
    struct ggml_tensor* ln1_b = nullptr;
    struct ggml_tensor* ln2_w = nullptr;
    struct ggml_tensor* ln2_b = nullptr;
    struct ggml_tensor* mlp_fc1_w = nullptr;
    struct ggml_tensor* mlp_fc1_b = nullptr;
    struct ggml_tensor* mlp_fc2_w = nullptr;
    struct ggml_tensor* mlp_fc2_b = nullptr;
    struct ggml_tensor* ls1 = nullptr;  // LayerScale
    struct ggml_tensor* ls2 = nullptr;
};

struct sam3_text_encoder {
    struct ggml_tensor* token_embed_w = nullptr;  // [vocab, width]
    struct ggml_tensor* pos_embed = nullptr;      // [ctx_len, width]
    struct ggml_tensor* ln_final_w = nullptr;
    struct ggml_tensor* ln_final_b = nullptr;
    struct ggml_tensor* resizer_w = nullptr;  // [out_dim, width]
    struct ggml_tensor* resizer_b = nullptr;
    // Note: text_projection ([width, proj_dim]) exists in the checkpoint but is
    // intentionally not loaded. In SAM3, VETextEncoder discards the pooled
    // output that text_projection operates on — only the full token sequence
    // (through resizer) is used for downstream fusion/decoding.
    std::vector<sam3_text_block> blocks;
};

/*
** ── Fusion Encoder ───────────────────────────────────────────────────────
*/

struct sam3_fenc_layer {
    // self-attention
    struct ggml_tensor* sa_in_proj_w = nullptr;
    struct ggml_tensor* sa_in_proj_b = nullptr;
    struct ggml_tensor* sa_out_proj_w = nullptr;
    struct ggml_tensor* sa_out_proj_b = nullptr;
    struct ggml_tensor* norm1_w = nullptr;
    struct ggml_tensor* norm1_b = nullptr;
    // cross-attention to prompt tokens
    struct ggml_tensor* ca_q_w = nullptr;
    struct ggml_tensor* ca_q_b = nullptr;
    struct ggml_tensor* ca_kv_w = nullptr;
    struct ggml_tensor* ca_kv_b = nullptr;
    struct ggml_tensor* ca_out_w = nullptr;
    struct ggml_tensor* ca_out_b = nullptr;
    struct ggml_tensor* norm2_w = nullptr;
    struct ggml_tensor* norm2_b = nullptr;
    // FFN
    struct ggml_tensor* ffn_fc1_w = nullptr;
    struct ggml_tensor* ffn_fc1_b = nullptr;
    struct ggml_tensor* ffn_fc2_w = nullptr;
    struct ggml_tensor* ffn_fc2_b = nullptr;
    struct ggml_tensor* norm3_w = nullptr;
    struct ggml_tensor* norm3_b = nullptr;
};

struct sam3_fusion_encoder {
    std::vector<sam3_fenc_layer> layers;
};

/*
** ── DETR Decoder ─────────────────────────────────────────────────────────
*/

struct sam3_ddec_layer {
    // self-attention
    struct ggml_tensor* sa_in_proj_w = nullptr;
    struct ggml_tensor* sa_in_proj_b = nullptr;
    struct ggml_tensor* sa_out_proj_w = nullptr;
    struct ggml_tensor* sa_out_proj_b = nullptr;
    struct ggml_tensor* norm1_w = nullptr;
    struct ggml_tensor* norm1_b = nullptr;
    // cross-attention to image
    struct ggml_tensor* ca_q_w = nullptr;
    struct ggml_tensor* ca_q_b = nullptr;
    struct ggml_tensor* ca_kv_w = nullptr;
    struct ggml_tensor* ca_kv_b = nullptr;
    struct ggml_tensor* ca_out_w = nullptr;
    struct ggml_tensor* ca_out_b = nullptr;
    struct ggml_tensor* norm2_w = nullptr;
    struct ggml_tensor* norm2_b = nullptr;
    // cross-attention to text
    struct ggml_tensor* ca_text_q_w = nullptr;
    struct ggml_tensor* ca_text_q_b = nullptr;
    struct ggml_tensor* ca_text_kv_w = nullptr;
    struct ggml_tensor* ca_text_kv_b = nullptr;
    struct ggml_tensor* ca_text_out_w = nullptr;
    struct ggml_tensor* ca_text_out_b = nullptr;
    struct ggml_tensor* norm3_w = nullptr;
    struct ggml_tensor* norm3_b = nullptr;
    // FFN
    struct ggml_tensor* ffn_fc1_w = nullptr;
    struct ggml_tensor* ffn_fc1_b = nullptr;
    struct ggml_tensor* ffn_fc2_w = nullptr;
    struct ggml_tensor* ffn_fc2_b = nullptr;
    struct ggml_tensor* norm4_w = nullptr;
    struct ggml_tensor* norm4_b = nullptr;
    // box refinement MLP (3 layers)
    struct ggml_tensor* bbox_w[3] = {};
    struct ggml_tensor* bbox_b[3] = {};
};

struct sam3_detr_decoder {
    struct ggml_tensor* query_embed = nullptr;     // [num_queries, 512]
    struct ggml_tensor* presence_token = nullptr;  // [1, 256]
    // DotProductScoring MLP
    struct ggml_tensor* score_mlp_w[2] = {};
    struct ggml_tensor* score_mlp_b[2] = {};
    struct ggml_tensor* score_ln_w = nullptr;
    struct ggml_tensor* score_ln_b = nullptr;
    // Presence head
    struct ggml_tensor* presence_head_w[2] = {};
    struct ggml_tensor* presence_head_b[2] = {};
    std::vector<sam3_ddec_layer> layers;
};

/*
** ── Geometry / Exemplar Encoder ──────────────────────────────────────────
*/

struct sam3_geom_layer {
    struct ggml_tensor* sa_in_proj_w = nullptr;
    struct ggml_tensor* sa_in_proj_b = nullptr;
    struct ggml_tensor* sa_out_proj_w = nullptr;
    struct ggml_tensor* sa_out_proj_b = nullptr;
    struct ggml_tensor* norm1_w = nullptr;
    struct ggml_tensor* norm1_b = nullptr;
    struct ggml_tensor* ca_q_w = nullptr;
    struct ggml_tensor* ca_q_b = nullptr;
    struct ggml_tensor* ca_kv_w = nullptr;
    struct ggml_tensor* ca_kv_b = nullptr;
    struct ggml_tensor* ca_out_w = nullptr;
    struct ggml_tensor* ca_out_b = nullptr;
    struct ggml_tensor* norm2_w = nullptr;
    struct ggml_tensor* norm2_b = nullptr;
    struct ggml_tensor* ffn_fc1_w = nullptr;
    struct ggml_tensor* ffn_fc1_b = nullptr;
    struct ggml_tensor* ffn_fc2_w = nullptr;
    struct ggml_tensor* ffn_fc2_b = nullptr;
    struct ggml_tensor* norm3_w = nullptr;
    struct ggml_tensor* norm3_b = nullptr;
};

struct sam3_geom_encoder {
    // Direct projections
    struct ggml_tensor* point_proj_w = nullptr;  // Linear(2, D)
    struct ggml_tensor* point_proj_b = nullptr;
    struct ggml_tensor* box_proj_w = nullptr;  // Linear(4, D)
    struct ggml_tensor* box_proj_b = nullptr;
    // Pooling projections
    struct ggml_tensor* point_pool_proj_w = nullptr;  // Linear(D, D)
    struct ggml_tensor* point_pool_proj_b = nullptr;
    struct ggml_tensor* box_pool_proj_w = nullptr;  // Conv2d(D, D, 7)
    struct ggml_tensor* box_pool_proj_b = nullptr;
    // Positional encoding projections
    struct ggml_tensor* point_pos_proj_w = nullptr;  // Linear(D, D)
    struct ggml_tensor* point_pos_proj_b = nullptr;
    struct ggml_tensor* box_pos_proj_w = nullptr;  // Linear(258, 256)
    struct ggml_tensor* box_pos_proj_b = nullptr;
    // Label and CLS embeddings
    struct ggml_tensor* type_embed = nullptr;  // Embedding(2, D)
    struct ggml_tensor* cls_token = nullptr;   // Embedding(1, D)
    // Final projection + norms
    struct ggml_tensor* post_proj_w = nullptr;  // Linear(D, D)
    struct ggml_tensor* post_proj_b = nullptr;
    struct ggml_tensor* norm_w = nullptr;  // LayerNorm final_proj
    struct ggml_tensor* norm_b = nullptr;
    struct ggml_tensor* encode_norm_w = nullptr;  // LayerNorm after xfmr
    struct ggml_tensor* encode_norm_b = nullptr;
    struct ggml_tensor* img_pre_norm_w = nullptr;  // LayerNorm before pool
    struct ggml_tensor* img_pre_norm_b = nullptr;
    std::vector<sam3_geom_layer> layers;
};

/*
** ── Segmentation Head (MaskFormer) ───────────────────────────────────────
*/

struct sam3_seg_head {
    struct ggml_tensor* up_conv_w[3] = {};
    struct ggml_tensor* up_conv_b[3] = {};
    struct ggml_tensor* up_norm_w[3] = {};
    struct ggml_tensor* up_norm_b[3] = {};
    struct ggml_tensor* ca_prompt_q_w = nullptr;
    struct ggml_tensor* ca_prompt_q_b = nullptr;
    struct ggml_tensor* ca_prompt_kv_w = nullptr;
    struct ggml_tensor* ca_prompt_kv_b = nullptr;
    struct ggml_tensor* ca_prompt_out_w = nullptr;
    struct ggml_tensor* ca_prompt_out_b = nullptr;
    struct ggml_tensor* mask_embed_w = nullptr;
    struct ggml_tensor* mask_embed_b = nullptr;
};

/*
** ── SAM Prompt Encoder (Tracker Path) ────────────────────────────────────
*/

struct sam3_sam_prompt_enc {
    struct ggml_tensor* pe_gaussian = nullptr;  // [2, 128]
    struct ggml_tensor* point_embed[4] = {};    // neg, pos, box_tl, box_br
    struct ggml_tensor* not_a_point_embed = nullptr;  // [256]
    struct ggml_tensor* no_mask_embed = nullptr;      // [256]
    struct ggml_tensor* mask_ds_conv_w[3] = {};
    struct ggml_tensor* mask_ds_conv_b[3] = {};
    struct ggml_tensor* mask_ds_norm_w[2] = {};
    struct ggml_tensor* mask_ds_norm_b[2] = {};
};

/*
** ── SAM Mask Decoder (Tracker Path) ──────────────────────────────────────
*/

struct sam3_sam_attn {
    struct ggml_tensor* q_w = nullptr;
    struct ggml_tensor* q_b = nullptr;
    struct ggml_tensor* k_w = nullptr;
    struct ggml_tensor* k_b = nullptr;
    struct ggml_tensor* v_w = nullptr;
    struct ggml_tensor* v_b = nullptr;
    struct ggml_tensor* out_w = nullptr;
    struct ggml_tensor* out_b = nullptr;
};

struct sam3_twoway_block {
    sam3_sam_attn self_attn;
    sam3_sam_attn ca_tok2img;
    sam3_sam_attn ca_img2tok;
    struct ggml_tensor* norm1_w = nullptr;
    struct ggml_tensor* norm1_b = nullptr;
    struct ggml_tensor* norm2_w = nullptr;
    struct ggml_tensor* norm2_b = nullptr;
    struct ggml_tensor* norm3_w = nullptr;
    struct ggml_tensor* norm3_b = nullptr;
    struct ggml_tensor* norm4_w = nullptr;
    struct ggml_tensor* norm4_b = nullptr;
    struct ggml_tensor* mlp_fc1_w = nullptr;
    struct ggml_tensor* mlp_fc1_b = nullptr;
    struct ggml_tensor* mlp_fc2_w = nullptr;
    struct ggml_tensor* mlp_fc2_b = nullptr;
};

struct sam3_sam_mask_dec {
    struct ggml_tensor* iou_token = nullptr;        // [1, 256]
    struct ggml_tensor* mask_tokens = nullptr;      // [4, 256]
    struct ggml_tensor* obj_score_token = nullptr;  // [1, 256]

    std::vector<sam3_twoway_block> twoway_blocks;  // [2]

    sam3_sam_attn final_attn;
    struct ggml_tensor* final_norm_w = nullptr;
    struct ggml_tensor* final_norm_b = nullptr;

    // upscaling
    struct ggml_tensor* up1_w = nullptr;
    struct ggml_tensor* up1_b = nullptr;
    struct ggml_tensor* up1_norm_w = nullptr;
    struct ggml_tensor* up1_norm_b = nullptr;
    struct ggml_tensor* up2_w = nullptr;
    struct ggml_tensor* up2_b = nullptr;

    // high-res feature convolutions
    struct ggml_tensor* conv_s0_w = nullptr;
    struct ggml_tensor* conv_s0_b = nullptr;
    struct ggml_tensor* conv_s1_w = nullptr;
    struct ggml_tensor* conv_s1_b = nullptr;

    // hypernetwork MLPs: 4 masks x 3 layers
    struct ggml_tensor* hyper_w[4][3] = {};
    struct ggml_tensor* hyper_b[4][3] = {};

    // IoU prediction head (3 layers)
    struct ggml_tensor* iou_head_w[3] = {};
    struct ggml_tensor* iou_head_b[3] = {};

    // object score head (3 layers)
    struct ggml_tensor* obj_head_w[3] = {};
    struct ggml_tensor* obj_head_b[3] = {};
};

/*
** ── Memory Encoder ───────────────────────────────────────────────────────
*/

struct sam3_mem_enc {
    // mask downsampler (4 conv stages + final 1x1)
    struct ggml_tensor* ds_conv_w[5] = {};
    struct ggml_tensor* ds_conv_b[5] = {};
    struct ggml_tensor* ds_norm_w[4] = {};
    struct ggml_tensor* ds_norm_b[4] = {};
    // pixel feature projection
    struct ggml_tensor* pix_proj_w = nullptr;
    struct ggml_tensor* pix_proj_b = nullptr;
    // fuser (2 CXBlock layers)
    struct ggml_tensor* fuser_dw_w[2] = {};
    struct ggml_tensor* fuser_dw_b[2] = {};
    struct ggml_tensor* fuser_norm_w[2] = {};
    struct ggml_tensor* fuser_norm_b[2] = {};
    struct ggml_tensor* fuser_fc1_w[2] = {};
    struct ggml_tensor* fuser_fc1_b[2] = {};
    struct ggml_tensor* fuser_fc2_w[2] = {};
    struct ggml_tensor* fuser_fc2_b[2] = {};
    struct ggml_tensor* fuser_gamma[2] = {};
    // output projection
    struct ggml_tensor* out_proj_w = nullptr;
    struct ggml_tensor* out_proj_b = nullptr;
    // temporal pos encodings
    struct ggml_tensor* tpos[7] = {};
};

/*
** ── Memory Attention (Tracker Transformer) ───────────────────────────────
*/

struct sam3_mem_attn_layer {
    // self-attention (RoPE, 1 head, 256-dim)
    struct ggml_tensor* sa_q_w = nullptr;
    struct ggml_tensor* sa_q_b = nullptr;
    struct ggml_tensor* sa_k_w = nullptr;
    struct ggml_tensor* sa_k_b = nullptr;
    struct ggml_tensor* sa_v_w = nullptr;
    struct ggml_tensor* sa_v_b = nullptr;
    struct ggml_tensor* sa_out_w = nullptr;
    struct ggml_tensor* sa_out_b = nullptr;
    struct ggml_tensor* norm1_w = nullptr;
    struct ggml_tensor* norm1_b = nullptr;
    // cross-attention (RoPE, kv_dim=64)
    struct ggml_tensor* ca_q_w = nullptr;
    struct ggml_tensor* ca_q_b = nullptr;
    struct ggml_tensor* ca_k_w = nullptr;  // [256, 64]
    struct ggml_tensor* ca_k_b = nullptr;
    struct ggml_tensor* ca_v_w = nullptr;  // [256, 64]
    struct ggml_tensor* ca_v_b = nullptr;
    struct ggml_tensor* ca_out_w = nullptr;
    struct ggml_tensor* ca_out_b = nullptr;
    struct ggml_tensor* norm2_w = nullptr;
    struct ggml_tensor* norm2_b = nullptr;
    // FFN
    struct ggml_tensor* ffn_fc1_w = nullptr;
    struct ggml_tensor* ffn_fc1_b = nullptr;
    struct ggml_tensor* ffn_fc2_w = nullptr;
    struct ggml_tensor* ffn_fc2_b = nullptr;
    struct ggml_tensor* norm3_w = nullptr;
    struct ggml_tensor* norm3_b = nullptr;
};

struct sam3_mem_attn {
    std::vector<sam3_mem_attn_layer> layers;
};

/*
** ── BPE Tokenizer ────────────────────────────────────────────────────────
*/

struct sam3_bpe_tokenizer {
    std::unordered_map<std::string, int> encoder;
    std::unordered_map<int, std::string> decoder;
    std::vector<std::pair<std::string, std::string>> merges;
    std::unordered_map<std::string, int> merge_ranks;  // "a\x1fb" → rank
    std::unordered_map<uint8_t, std::string>
            byte_encoder;  // byte → unicode UTF-8
    std::unordered_map<std::string, std::string> cache;
    int sot_token = 49406;
    int eot_token = 49407;
};

/*
** ── SAM2 Hiera Backbone ─────────────────────────────────────────────────
*/

struct sam2_hiera_block {
    struct ggml_tensor* norm1_w = nullptr;
    struct ggml_tensor* norm1_b = nullptr;
    struct ggml_tensor* qkv_w = nullptr;   // [3*dim_out, dim_in]
    struct ggml_tensor* qkv_b = nullptr;   // [3*dim_out]
    struct ggml_tensor* proj_w = nullptr;  // [dim_out, dim_out]
    struct ggml_tensor* proj_b = nullptr;  // [dim_out]
    struct ggml_tensor* norm2_w = nullptr;
    struct ggml_tensor* norm2_b = nullptr;
    struct ggml_tensor* mlp_fc1_w = nullptr;
    struct ggml_tensor* mlp_fc1_b = nullptr;
    struct ggml_tensor* mlp_fc2_w = nullptr;
    struct ggml_tensor* mlp_fc2_b = nullptr;
    struct ggml_tensor* dim_proj_w = nullptr;  // stage transition only
    struct ggml_tensor* dim_proj_b = nullptr;

    // metadata (set during loading)
    int stage_idx = -1;
    int dim_in = 0;
    int dim_out = 0;
    int num_heads = 0;
    int window_size = 0;  // 0 = global attention
    bool has_q_stride = false;
};

struct sam2_hiera {
    struct ggml_tensor* patch_embed_w = nullptr;  // [embed_dim, 3, 7, 7]
    struct ggml_tensor* patch_embed_b = nullptr;  // [embed_dim]
    struct ggml_tensor* pos_embed = nullptr;  // [1, embed_dim, bkg_H, bkg_W]
    struct ggml_tensor* pos_embed_window = nullptr;  // [1, embed_dim, W0, W0]

    std::vector<sam2_hiera_block> blocks;
    int stage_ends[4] = {};
};

struct sam2_fpn_level {
    struct ggml_tensor* conv_w = nullptr;  // Conv2d(backbone_ch, d_model, k=1)
    struct ggml_tensor* conv_b = nullptr;
};

struct sam2_fpn_neck {
    sam2_fpn_level levels[4];
};

/*****************************************************************************
** Top-Level Opaque Types (defined here, forward-declared in sam3.h)
*****************************************************************************/

struct sam3_model {
    sam3_hparams hparams;
    ggml_type weight_type = GGML_TYPE_F16;

    // Registry lease owning `backend` (the registry may share one handle
    // between models on the same device; the last released lease frees it).
    aicore::runtime::BackendLease backend_lease;
    aicore::runtime::BackendLease cpu_lease;

    // ── SAM3-specific (loaded only when model_type != SAM2) ──────────────
    sam3_vit vit;
    sam3_neck neck_det;
    sam3_neck neck_trk;
    sam3_text_encoder text_enc;
    sam3_fusion_encoder fenc;
    sam3_detr_decoder ddec;
    sam3_geom_encoder geom_enc;
    sam3_seg_head seg_head;

    // ── SAM2-specific (loaded only when model_type == SAM2) ──────────────
    sam2_hiera hiera;
    sam2_fpn_neck fpn_neck;

    // ── Shared (loaded for both SAM2 and SAM3) ──────────────────────────
    sam3_sam_prompt_enc sam_pe;
    sam3_sam_mask_dec sam_dec;
    sam3_mem_enc mem_enc;
    sam3_mem_attn mem_attn;

    // object pointer projection
    struct ggml_tensor* obj_ptr_proj_w[3] = {};
    struct ggml_tensor* obj_ptr_proj_b[3] = {};
    struct ggml_tensor* no_obj_ptr = nullptr;
    struct ggml_tensor* obj_ptr_tpos_w = nullptr;
    struct ggml_tensor* obj_ptr_tpos_b = nullptr;

    // standalone tracker/SAM2 top-level tensors
    struct ggml_tensor* no_mem_embed = nullptr;          // [1, 1, 256]
    struct ggml_tensor* no_mem_pos_enc = nullptr;        // [1, 1, 256]
    struct ggml_tensor* no_obj_embed_spatial = nullptr;  // [1, 64]
    struct ggml_tensor* mem_attn_norm_w = nullptr;
    struct ggml_tensor* mem_attn_norm_b = nullptr;

    // precomputed RoPE frequencies (SAM3 only)
    struct ggml_tensor* rope_freqs = nullptr;  // [n_img_tokens, head_dim]

    // ggml backend
    struct ggml_context* ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    // tensor lookup
    std::map<std::string, struct ggml_tensor*> tensors;

    // tokenizer
    sam3_bpe_tokenizer tokenizer;

    // Models are owned by shared_ptr in the C API. Keep ggml buffer/backend
    // lifetime coupled to that owner instead of relying on an external call.
    ~sam3_model();
};

struct sam3_state {
    // cached backbone outputs
    struct ggml_tensor* vit_output = nullptr;  // [1, embed, H, W]
    struct ggml_tensor* neck_det[4] = {};      // FPN levels (det path)
    struct ggml_tensor* neck_trk[4] = {};      // FPN levels (trk path)
    struct ggml_tensor* neck_det_pe[4] = {};   // sinusoidal PE
    struct ggml_tensor* neck_trk_pe[4] = {};

    aicore_pipeline_timings encoder_timings{};
    int orig_width = 0;
    int orig_height = 0;
    int n_threads = 4;

    int encode_img_size =
            0;  // effective img_size for encoding (0 = hp.img_size)
    int encode_feat_size = 0;  // effective feat_size for the active backbone
    aicore_sam2_profile sam2_profile = AICORE_SAM2_PROFILE_NATIVE;
    int original_sam_input_height = 684;

    struct ggml_context* ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    struct ggml_gallocr* galloc = nullptr;

    // PE buffer: holds sinusoidal PE tensors for neck outputs
    struct ggml_context* pe_ctx = nullptr;
    ggml_backend_buffer_t pe_buf = nullptr;

    // Cached SAM prompt encoder embeddings (read from GPU once, reused)
    bool pe_cache_valid = false;
    std::vector<float> pe_gauss_cache;  // [2 * num_pos_feats]
    float point_emb_cache[4][256] = {};
    float not_a_point_cache[256] = {};
    float no_mask_emb_cache[256] = {};
    std::vector<float> dense_pe_cache;      // [D * H * H] -- PE grid
    std::vector<float> dense_nomask_cache;  // [D * H * H] -- no-mask tiled

    // Cached Hiera encode graph: the graph topology is a pure function of
    // (model hparams, img_size), so rebuild it only when img_size changes and
    // reuse ctx/cgraph/gallocr across frames. Reuse also keeps tensor
    // addresses stable, which is what lets ggml-cuda's CUDA-graph capture
    // (GGML_CUDA_GRAPHS=ON) actually hit instead of re-capturing every frame.
    // The graph references model weight tensors (model->ctx, persistent) and
    // its own input/output tensors (enc_ctx, owned here); it must be freed
    // before the model is. Do NOT read enc_fpn[i] after free.
    struct ggml_context* enc_ctx = nullptr;
    struct ggml_cgraph* enc_graph = nullptr;
    struct ggml_gallocr* enc_galloc = nullptr;
    ggml_backend_sched_t enc_scheduler = nullptr;
    int enc_img_size = 0;
    int enc_n_fpn = 0;
    struct ggml_tensor* enc_inp = nullptr;  // input image in enc_ctx
    struct ggml_tensor* enc_pe = nullptr;   // pos-embed input in enc_ctx
    struct ggml_tensor* enc_fpn[4] = {};

    // Cached SAM3 ViT encode graph: same rationale as enc_* above, but for
    // the SAM3 model type (which uses a different ViT architecture).  The two
    // cache sets are never active simultaneously because the model type is
    // fixed at load time, but they are kept separate for clarity.
    struct ggml_context* sam3_ctx = nullptr;
    struct ggml_cgraph* sam3_graph = nullptr;
    struct ggml_gallocr* sam3_galloc = nullptr;
    int sam3_img_size = 0;
    bool sam3_tracker_only = false;
};

/*
** ── Video Tracker State ──────────────────────────────────────────────────
*/

struct sam3_masklet {
    int instance_id = -1;
    int first_frame = -1;
    int last_seen = -1;
    float last_score = 0.0f;
    bool confirmed = false;
    int mds_sum = 0;
};

struct sam3_prop_output {
    std::vector<float> mask_logits;
    std::vector<float> iou_scores;
    float obj_score;
    std::vector<float> sam_token;
    int n_masks, mask_h, mask_w;
};

struct sam3_memory_slot {
    struct ggml_tensor* spatial_feats = nullptr;  // [64, 72, 72]
    int frame_index = -1;
    bool is_cond_frame = false;
    sam3_prop_output conditioning_output = {};
    // Official eff_iou_score (cal_mem_score): sigmoid(obj_logit) rescaled to
    // [0,1] and multiplied by the selected mask IoU — drives the
    // memory-selection frame_filter. < 0 marks "not scored" (cond frames,
    // mask-pinned seeds) so frame_filter skips them.
    float eff_iou_score = -1.0f;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>
            buffer{nullptr, ggml_backend_buffer_free};
};

// One stored object pointer. `is_cond` mirrors the official
// is_selected_cond_frame flag: prompt/seed frames keep the cond identity,
// every propagated frame is a non-conditioning pointer.
struct sam3_ptr_slot {
    int frame_index = -1;
    struct ggml_tensor* ptr = nullptr;  // [256]
    bool is_cond = false;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>
            buffer{nullptr, ggml_backend_buffer_free};
};

struct sam3_tracker {
    sam3_video_params params;
    int frame_index = 0;
    int next_inst_id = 1;
    // Optional total video length hint (sam3_video_params::total_frames);
    // <= 0 selects the bounded SAM2 camera output history.
    int total_frames = 0;

    std::vector<sam3_masklet> masklets;
    std::vector<sam3_masklet> pending;

    std::map<int, std::vector<sam3_memory_slot>> mem_banks;
    std::map<int, std::vector<sam3_ptr_slot>> ptr_banks;
    // Durable per-instance eff_iou_score history (full session), the scan
    // source of the official frame_filter (the memory bank is a sliding
    // window and would forget old frames).
    std::map<int, std::map<int, float>> eff_history;

    // Cached PE / RoPE data — pure functions of fixed hyperparameters, computed
    // once.
    bool pe_caches_valid = false;
    std::vector<float> cached_sinpe_256;  // sam3_sinusoidal_pe_2d(72, 72, 256)
    std::vector<float> cached_sinpe_64;   // sam3_sinusoidal_pe_2d(72, 72, 64)
    std::vector<float>
            cached_axial_cis_reord;  // reordered axial CIS for RoPE Q

    // Cached propagate graph: the graph topology is a function of M_total
    // (number of prompt tokens), which depends on the number of selected memory
    // frames.  We cache one graph and rebuild only when M_total changes.
    // This keeps tensor addresses stable across frames, enabling CUDA graph
    // capture and eliminating per-frame graph build + alloc overhead.
    struct ggml_context* prop_ctx = nullptr;
    struct ggml_cgraph* prop_graph = nullptr;
    struct ggml_gallocr* prop_galloc = nullptr;
    int prop_M_total = -1;
    // Saved input tensor pointers (the graph references these by address)
    struct ggml_tensor* prop_inp_curr = nullptr;
    struct ggml_tensor* prop_inp_src_pos = nullptr;
    struct ggml_tensor* prop_inp_prompt = nullptr;
    struct ggml_tensor* prop_inp_prompt_pos = nullptr;
    struct ggml_tensor* prop_inp_rope_q = nullptr;
    struct ggml_tensor* prop_inp_rope_k = nullptr;
    struct ggml_tensor* prop_inp_sparse = nullptr;
    struct ggml_tensor* prop_inp_image_pe = nullptr;
    struct ggml_tensor* prop_inp_dense_emb = nullptr;
    struct ggml_tensor* prop_inp_trk_s0 = nullptr;
    struct ggml_tensor* prop_inp_trk_s1 = nullptr;
    // Saved output tensor pointers
    struct ggml_tensor* prop_out_masks = nullptr;
    struct ggml_tensor* prop_out_iou = nullptr;
    struct ggml_tensor* prop_out_obj = nullptr;
    struct ggml_tensor* prop_out_sam_tok = nullptr;
    struct ggml_tensor* prop_out_mask_toks = nullptr;

    // Cached memory-encoder graph (mask downsampler + pixel fusion + output
    // projection).  Topology is a pure function of (hparams, H), so it is
    // rebuilt only when H changes; reuse keeps tensor addresses stable so the
    // CUDA-graph capture (GGML_CUDA_GRAPHS=ON) can hit instead of re-capturing
    // every frame.  Freed by sam3_tracker_reset.
    struct ggml_context* mem_ctx = nullptr;
    struct ggml_cgraph* mem_graph = nullptr;
    struct ggml_gallocr* mem_galloc = nullptr;
    int mem_H = -1;
    struct ggml_tensor* mem_inp_mask = nullptr;  // [INTERPOL, INTERPOL, 1, 1]
    struct ggml_tensor* mem_inp_pix = nullptr;   // [D, H, H, 1]
    struct ggml_tensor* mem_out = nullptr;       // [MD, H, H, 1]

    // Cached memory-encoder weight reads — the tensors are immutable model
    // weights, so read them once instead of every frame.
    bool mem_w_cache_valid = false;
    std::vector<float> mem_tpos_enc;    // [MD * num_maskmem]
    std::vector<float> mem_ptr_tpos_w;  // [D * MD]
    std::vector<float> mem_ptr_tpos_b;  // [MD]

    // Frame-invariant inputs of the cached propagate graph (rope_q/rope_k,
    // src_pos, sparse prompt, image_pe, dense_emb) are uploaded once after
    // each graph rebuild and reused afterwards.
    bool prop_consts_uploaded = false;
};

// Resolve effective img_size / feat_size from state (which may override hp
// defaults).
static int sam3_eff_img_size(const sam3_state& s, const sam3_hparams& hp) {
    return (s.encode_img_size > 0) ? s.encode_img_size : hp.img_size;
}
static int sam3_eff_feat_size(const sam3_state& s, const sam3_hparams& hp) {
    return (s.encode_feat_size > 0) ? s.encode_feat_size : hp.feat_size();
}

/*****************************************************************************
** Internal Helper Declarations
*****************************************************************************/

// graph execution
static bool sam3_graph_compute(ggml_backend_t backend,
                               struct ggml_cgraph* graph,
                               int n_threads);

// ggml building blocks
static struct ggml_tensor* sam3_layer_norm(struct ggml_context* ctx,
                                           struct ggml_tensor* x,
                                           struct ggml_tensor* w,
                                           struct ggml_tensor* b,
                                           bool onnx_f32 = false,
                                           bool onnx_skip = false);

static struct ggml_tensor* sam3_layer_norm_2d(struct ggml_context* ctx,
                                              struct ggml_tensor* x,
                                              struct ggml_tensor* w,
                                              struct ggml_tensor* b);

static bool sam3_copy_tensor_to_f32(struct ggml_tensor* t,
                                    std::vector<float>& output);

/*****************************************************************************
** Internal Helper Implementations
*****************************************************************************/

// Set the backend's thread count via the runtime registry. Replaces the direct
// `ggml_backend_is_cpu` + `ggml_backend_cpu_set_n_threads` pair: those symbols
// are not link-time available when ggml is built with GGML_BACKEND_DL=ON
// (backends are MODULE libs with no import library, reachable only through the
// registry). For backends that don't expose set_n_threads (CUDA, Vulkan, Metal)
// this is a silent no-op — matching the previous `if (is_cpu)` guard.
static void sam3_backend_set_n_threads(ggml_backend_t backend, int n_threads) {
    if (!backend) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return;
    }
    auto fn = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_set_n_threads");
    if (fn) {
        fn(backend, n_threads);
    }
}

// Backend recorded by sam3_backend_init() on the loading thread. Historical
// probe source; kept as a fallback only. Thread-local because the C API
// permits independent contexts on worker threads, so a process-global pointer
// would let one model reload change another context's graph decisions. The
// backend lifetime remains owned by the corresponding SAM3 context.
//
// DO NOT read this from graph-build code: the plugin worker loads the model
// on one thread and encodes on another (every SAM3Worker::start() is a fresh
// QThread), so this is nullptr there. Graph topology decided from a null
// probe put native WIN_PART/WIN_UNPART nodes into graphs that Metal (and
// every other GPU backend) rejects with a fatal "unsupported op" abort.
// Graph-build probes must use sam3_probe_backend(), which prefers the
// model-scoped backend installed by sam3_probe_backend_scope.
static thread_local ggml_backend_t g_sam3_backend = nullptr;

// Lease handoff from sam3_backend_init() to the model load path on the same
// thread (the registry may share an existing handle for the same device —
// the model must keep the lease alive instead of freeing the raw handle).
static thread_local aicore::runtime::BackendLease g_sam3_backend_lease;

// Backend used by graph-build capability probes (win_part expansion,
// mean-dim0 routing, CUDA fused ops, flash-attention selection). Every
// top-level graph-build entry scopes the model's OWN backend for the build,
// so the probes resolve the same value on any thread and reflect the backend
// that will actually execute the graph. Unset outside a build.
static thread_local ggml_backend_t g_sam3_probe_backend = nullptr;

class sam3_probe_backend_scope {
public:
    explicit sam3_probe_backend_scope(const sam3_model& model)
        : m_prev(g_sam3_probe_backend) {
        g_sam3_probe_backend = model.backend;
    }
    ~sam3_probe_backend_scope() { g_sam3_probe_backend = m_prev; }
    sam3_probe_backend_scope(const sam3_probe_backend_scope&) = delete;
    sam3_probe_backend_scope& operator=(const sam3_probe_backend_scope&) =
            delete;

private:
    ggml_backend_t m_prev;
};

// Probe backend for graph-build decisions: the scoped model backend when a
// build is active, else the loading thread's backend (legacy single-thread
// paths), else nullptr — probes must fail safe on nullptr.
static inline ggml_backend_t sam3_probe_backend() {
    if (g_sam3_probe_backend) {
        return g_sam3_probe_backend;
    }
    return g_sam3_backend;
}

static bool sam3_backend_is_cuda() {
    ggml_backend_t backend = sam3_probe_backend();
    if (!backend) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    // Canonical family id — same normalizer as sam3_find_dev_by_name.
    const char* reg =
            dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))
                : nullptr;
    return reg && ggml_common::registry_backend_id(reg) == "cuda";
}

// Initialise a backend via the runtime registry. Device selection mirrors the
// other AICore tasks: explicit sam3_device (Metal/CUDA/Vulkan/CPU) or AUTO
// which follows the platform auto order — Metal -> CPU on macOS, CUDA -> CPU
// on Linux/Windows — and uses the first one that initialises.
// Works with both GGML_BACKEND_DL=ON shared-DLL builds and statically-linked
// ggml builds — load_backends_once() is a no-op repeat call in the latter and
// a one-shot discovery scan in the former.
static ggml_backend_dev_t sam3_find_dev_by_name(const char* prefix) {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        // Canonical family id via the shared normalizer: this ggml names the
        // Metal backend AND its devices "MTL"/"MTL0" (GGML_METAL_NAME), so
        // raw-name prefix matching silently misses Metal. Every other AICore
        // probe (find_gpu_backend, backend_capi build_devices) maps through
        // the same registry_backend_id() ("MTL" → "metal").
        const char* reg =
                ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        if (reg && ggml_common::registry_backend_id(reg) == prefix) {
            return dev;
        }
    }
    return nullptr;
}

static ggml_backend_t sam3_backend_init(sam3_device device, bool use_gpu) {
    // Shared process-wide discovery (dladdr-locates libAICore and loads the
    // ggml backend modules next to it) — same mechanism every other task
    // uses; a bare ggml_backend_load_all() only scans the executable
    // directory + cwd, which breaks installed layouts where libAICore lives
    // elsewhere.
    ggml_common::load_backends_once();
    if (device == SAM3_DEVICE_AUTO && !use_gpu) {
        device = SAM3_DEVICE_CPU;
    }

    ggml_backend_dev_t dev = nullptr;
    switch (device) {
        case SAM3_DEVICE_AUTO:
            // Probe Metal first (registered only on macOS), then CUDA, then
            // CPU. The non-Mac order matches the platform auto order in
            // ggml_common::auto_backend_ids().
            // NOTE: ggml v0.18.1 Vulkan backend crashes all SAM/SAM2 models
            // with VK_ERROR_DEVICE_LOST during graph compute on NVIDIA driver
            // 550.144.03 (and likely other versions). Skip Vulkan in AUTO and
            // let the explicit SAM3_DEVICE_VULKAN path below handle users who
            // knowingly opt in.
            dev = sam3_find_dev_by_name("metal");
            if (!dev) dev = sam3_find_dev_by_name("cuda");
            break;
        case SAM3_DEVICE_METAL:
            dev = sam3_find_dev_by_name("metal");
            break;
        case SAM3_DEVICE_CUDA:
            dev = sam3_find_dev_by_name("cuda");
            break;
        case SAM3_DEVICE_VULKAN:
            dev = sam3_find_dev_by_name("vulkan");
            break;
        case SAM3_DEVICE_CPU:
            break;
    }
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (dev) {
            if (device == SAM3_DEVICE_AUTO) {
                // Auto on a GPU-less host (or backend set) is a normal CPU
                // outcome, not an error — keep it at INFO.
                AICORE_LOG_PRINT("[sam3] ",
                                 "%s: no GPU backend found; using CPU "
                                 "backend\n",
                                 __func__);
            } else {
                AICORE_LOG_ERROR("[sam3] ",
                                 "%s: requested device unavailable; using CPU "
                                 "backend\n",
                                 __func__);
            }
        }
    }
    if (!dev) {
        AICORE_LOG_ERROR("[sam3] ", "%s: no CPU backend registered\n",
                         __func__);
        return nullptr;
    }
    AICORE_LOG_PRINT("[sam3] ", "%s: using %s backend\n", __func__,
                     ggml_backend_dev_name(dev));
    g_sam3_backend_lease.reset();
    const char* reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    const std::string family =
            reg ? ggml_common::registry_backend_id(reg) : std::string();
    std::string lease_error;
    g_sam3_backend_lease = aicore::runtime::acquire_backend_lease(
            family.empty() ? "cpu" : family.c_str(), 0, &lease_error);
    if (!g_sam3_backend_lease.handle()) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: backend lease acquisition failed: %s\n", __func__,
                         lease_error.c_str());
        return nullptr;
    }
    g_sam3_backend = g_sam3_backend_lease.handle();
    return g_sam3_backend;
}

static bool sam3_graph_compute(ggml_backend_t backend,
                               struct ggml_cgraph* graph,
                               int n_threads) {
    sam3_backend_set_n_threads(backend, n_threads);
    const enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        AICORE_LOG_ERROR("[sam3] ", "%s: graph compute failed: %s\n", __func__,
                         ggml_status_to_string(status));
        return false;
    }
    return true;
}

static void sam3_name_tensorf(struct ggml_tensor* t,
                              const char* fmt,
                              int index) {
    if (!t) {
        return;
    }
    char name[64];
    snprintf(name, sizeof(name), fmt, index);
    ggml_set_name(t, name);
}

static struct ggml_tensor* sam3_layer_norm(struct ggml_context* ctx,
                                           struct ggml_tensor* x,
                                           struct ggml_tensor* w,
                                           struct ggml_tensor* b,
                                           bool onnx_f32,
                                           bool onnx_skip) {
    x = ggml_norm(ctx, x, 1e-5f);
    if (onnx_f32) {
        ggml_norm_set_hint(
                x, onnx_skip ? GGML_HINT_ONNX_SKIP_F32 : GGML_HINT_ONNX_F32);
    }
    // Keep ONNX affine nodes fusible to preserve the source rounding order.
    x = onnx_f32 ? ggml_mul(ctx, x, w) : ggml_mul_inplace(ctx, x, w);
    if (b) {
        x = onnx_f32 ? ggml_add(ctx, x, b) : ggml_add_inplace(ctx, x, b);
    }
    return x;
}

static struct ggml_tensor* sam3_layer_norm_2d(struct ggml_context* ctx,
                                              struct ggml_tensor* x,
                                              struct ggml_tensor* w,
                                              struct ggml_tensor* b) {
    // x is [C, H, W, B] in ggml layout — norm over C dimension (dim 0)
    x = ggml_norm(ctx, x, 1e-6f);
    // w, b are [C, 1, 1] — broadcast multiply/add
    x = ggml_mul_inplace(ctx, x, w);
    if (b) {
        x = ggml_add_inplace(ctx, x, b);
    }
    return x;
}

// Read tensor data from backend into a float buffer, handling F32, F16, and
// quantized types.  n = number of float elements to produce.
static void sam3_read_f32(struct ggml_tensor* t, float* dst, int64_t n) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst, 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), dst, (int)n);
    } else if (ggml_is_quantized(t->type)) {
        const size_t nbytes = ggml_nbytes(t);
        std::vector<uint8_t> raw(nbytes);
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
        const auto* traits = ggml_get_type_traits(t->type);
        traits->to_float(raw.data(), dst, n);
    } else {
        AICORE_LOG_ERROR("[sam3] ", "%s: unsupported tensor type %d\n",
                         __func__, (int)t->type);
    }
}

static struct ggml_tensor* sam3_conv_transpose_weight(struct ggml_context* ctx,
                                                      struct ggml_tensor* w) {
    return w->type == GGML_TYPE_F16 ? w : ggml_cast(ctx, w, GGML_TYPE_F16);
}

/*****************************************************************************
** BPE Tokenizer — CLIP-style byte-level BPE
*****************************************************************************/

/*
** ── UTF-8 helpers ────────────────────────────────────────────────────────────
*/

static int sam3_utf8_len(uint8_t c) {
    if (c < 0x80) return 1;
    if (c < 0xC0) return 1;  // continuation (shouldn't start here)
    if (c < 0xE0) return 2;
    if (c < 0xF0) return 3;
    return 4;
}

static std::string sam3_codepoint_to_utf8(int cp) {
    std::string s;
    if (cp < 0x80) {
        s += (char)cp;
    } else if (cp < 0x800) {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    } else {
        s += (char)(0xF0 | (cp >> 18));
        s += (char)(0x80 | ((cp >> 12) & 0x3F));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    }
    return s;
}

/*
** ── Byte-to-unicode mapping (CLIP / GPT-2 style) ────────────────────────────
*/

// Maps each byte 0-255 to a unique unicode character (as UTF-8 string).
// Printable bytes map to themselves; non-printable bytes map to U+0100..U+0143.
static void sam3_init_byte_encoder(
        std::unordered_map<uint8_t, std::string>& enc) {
    // Collect printable byte values
    std::vector<int> bs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);

    // Corresponding codepoints (printable → identity)
    std::vector<int> cs(bs.begin(), bs.end());

    // Non-printable bytes get codepoints starting at 256
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }

    enc.clear();
    for (size_t i = 0; i < bs.size(); ++i) {
        enc[(uint8_t)bs[i]] = sam3_codepoint_to_utf8(cs[i]);
    }
}

/*
** ── Merge key helper ─────────────────────────────────────────────────────────
*/

// Unit separator (0x1F) cannot appear in byte-encoded BPE tokens.
static inline std::string sam3_merge_key(const std::string& a,
                                         const std::string& b) {
    std::string k;
    k.reserve(a.size() + 1 + b.size());
    k += a;
    k += '\x1f';
    k += b;
    return k;
}

/*
** ── GGUF KV readers ─────────────────────────────────────────────────────────
*/

// Tolerant GGUF KV access — same interface as the other ggml-based projects
// (free-splatter.cpp, OpenPCDet-GGML): batch reads through one `gguf_kv`
// object; errors accumulate in `err` and are checked once by the caller.
// `required` keys that are absent set err; hparams keys are read with
// required=false and keep their defaults, exactly like the old loader.
struct gguf_kv {
    const struct gguf_context* g;
    std::string& err;

    int64_t find(const char* key, bool required) const {
        int64_t id = gguf_find_key(g, key);
        if (id < 0 && required && err.empty()) {
            err = std::string("missing GGUF key: ") + key;
        }
        return id;
    }
    void u32(const char* key, int32_t& out, bool required = true) const {
        int64_t id = find(key, required);
        if (id >= 0) out = (int32_t)gguf_get_val_u32(g, id);
    }
    void i32(const char* key, int32_t& out, bool required = true) const {
        int64_t id = find(key, required);
        if (id >= 0) out = gguf_get_val_i32(g, id);
    }
    void f32(const char* key, float& out, bool required = true) const {
        int64_t id = find(key, required);
        if (id >= 0) out = gguf_get_val_f32(g, id);
    }
    void boolean(const char* key, bool& out, bool required = true) const {
        int64_t id = find(key, required);
        if (id >= 0) out = gguf_get_val_bool(g, id);
    }
    std::string str(const char* key, bool required = true) const {
        int64_t id = find(key, required);
        return id >= 0 ? gguf_get_val_str(g, id) : "";
    }
    void str_arr(const char* key,
                 std::vector<std::string>& out,
                 bool required = true) const {
        int64_t id = find(key, required);
        if (id < 0) return;
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(g, id) != GGUF_TYPE_STRING) {
            if (err.empty())
                err = std::string("expected string GGUF array: ") + key;
            return;
        }
        const size_t count = (size_t)gguf_get_arr_n(g, id);
        out.resize(count);
        for (size_t i = 0; i < count; ++i) out[i] = gguf_get_arr_str(g, id, i);
    }
    void i32_arr(const char* key,
                 std::vector<int32_t>& out,
                 bool required = true) const {
        int64_t id = find(key, required);
        if (id < 0) return;
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(g, id) != GGUF_TYPE_INT32) {
            if (err.empty())
                err = std::string("expected int32 GGUF array: ") + key;
            return;
        }
        const size_t count = (size_t)gguf_get_arr_n(g, id);
        out.resize(count);
        const int32_t* a = (const int32_t*)gguf_get_arr_data(g, id);
        std::copy(a, a + count, out.begin());
    }
};

/*
** ── Load embedded BPE tokenizer from GGUF ───────────────────────────────────
*/

// The vocab is stored as a string array indexed by token id
// (sam3.tokenizer.vocab), the merges as "a b" strings in rank order
// (sam3.tokenizer.merges).
static bool sam3_load_bpe_vocab_from_gguf(const gguf_kv& r,
                                          sam3_bpe_tokenizer& tok) {
    std::vector<std::string> vocab, merges;
    r.str_arr("sam3.tokenizer.vocab", vocab, true);
    r.str_arr("sam3.tokenizer.merges", merges, true);
    if (!r.err.empty()) {
        AICORE_LOG_PRINT("[sam3] ", "%s: %s\n", __func__, r.err.c_str());
        return false;
    }
    if (vocab.empty() || merges.empty()) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: tokenizer KV missing (sam3.tokenizer.vocab/merges)\n",
                __func__);
        return false;
    }

    tok.encoder.clear();
    tok.decoder.clear();
    tok.cache.clear();
    tok.encoder.reserve(vocab.size());
    tok.decoder.reserve(vocab.size());
    for (size_t i = 0; i < vocab.size(); ++i) {
        tok.encoder[vocab[i]] = (int)i;
        tok.decoder[(int)i] = vocab[i];
    }

    tok.merges.clear();
    tok.merge_ranks.clear();
    tok.merges.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        const char* line = merges[i].c_str();
        const char* sep = strchr(line, ' ');
        if (!sep) {
            AICORE_LOG_ERROR("[sam3] ", "%s: malformed merge '%s'\n", __func__,
                             line);
            return false;
        }
        std::string a(line, sep);
        std::string b(sep + 1);
        tok.merge_ranks[sam3_merge_key(a, b)] = (int)tok.merges.size();
        tok.merges.push_back({std::move(a), std::move(b)});
    }

    // Init byte encoder and special tokens
    sam3_init_byte_encoder(tok.byte_encoder);
    tok.sot_token = 49406;
    tok.eot_token = 49407;
    tok.cache["<|startoftext|>"] = "<|startoftext|>";
    tok.cache["<|endoftext|>"] = "<|endoftext|>";

    AICORE_LOG_PRINT("[sam3] ", "%s: loaded %zu vocab entries, %zu merges\n",
                     __func__, tok.encoder.size(), tok.merges.size());
    return true;
}

/*
** ── BPE encode a single word ─────────────────────────────────────────────────
*/

// Split a UTF-8 string into individual unicode characters.
static std::vector<std::string> sam3_utf8_chars(const std::string& s) {
    std::vector<std::string> chars;
    size_t i = 0;
    while (i < s.size()) {
        int len = sam3_utf8_len((uint8_t)s[i]);
        chars.push_back(s.substr(i, len));
        i += len;
    }
    return chars;
}

// Apply BPE merges to a byte-encoded word string.
// Returns space-separated BPE tokens (e.g. "he llo</w>").
static std::string sam3_bpe_encode(sam3_bpe_tokenizer& tok,
                                   const std::string& token) {
    auto cit = tok.cache.find(token);
    if (cit != tok.cache.end()) return cit->second;

    // Split into unicode chars, append </w> to last
    std::vector<std::string> word = sam3_utf8_chars(token);
    if (word.empty()) return "";
    word.back() += "</w>";

    if (word.size() == 1) {
        tok.cache[token] = word[0];
        return word[0];
    }

    while (true) {
        // Find pair with lowest merge rank
        int best_rank = INT_MAX;
        std::string best_first, best_second;

        for (size_t i = 0; i + 1 < word.size(); ++i) {
            auto it =
                    tok.merge_ranks.find(sam3_merge_key(word[i], word[i + 1]));
            if (it != tok.merge_ranks.end() && it->second < best_rank) {
                best_rank = it->second;
                best_first = word[i];
                best_second = word[i + 1];
            }
        }

        if (best_rank == INT_MAX) break;

        // Merge all occurrences of this pair
        std::string merged = best_first + best_second;
        std::vector<std::string> new_word;
        for (size_t i = 0; i < word.size();) {
            if (i + 1 < word.size() && word[i] == best_first &&
                word[i + 1] == best_second) {
                new_word.push_back(merged);
                i += 2;
            } else {
                new_word.push_back(word[i]);
                i++;
            }
        }
        word = std::move(new_word);
        if (word.size() == 1) break;
    }

    // Join with spaces
    std::string result;
    for (size_t i = 0; i < word.size(); ++i) {
        if (i > 0) result += ' ';
        result += word[i];
    }
    tok.cache[token] = result;
    return result;
}

/*
** Pre-tokenizer: frozen SAM3 uses Python re, whose Unicode word class is
** letters, numbers, and underscore (not the separate CLIP letter/digit
*pattern).
*****************************************************************************/
static std::vector<std::string> sam3_pretokenize(const std::string& text) {
    static const QRegularExpression pattern(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|"
            "[\\p{L}\\p{N}_]+|[^\\s\\p{L}\\p{N}_]+",
            QRegularExpression::UseUnicodePropertiesOption |
                    QRegularExpression::CaseInsensitiveOption);
    const auto input = QString::fromUtf8(text.data(), int(text.size()));
    auto matches = pattern.globalMatch(input);
    std::vector<std::string> tokens;
    while (matches.hasNext())
        tokens.push_back(matches.next().captured().toUtf8().toStdString());
    return tokens;
}

/*
** ── sam3_tokenize — full pipeline ────────────────────────────────────────────
*/

// Tokenize text into a fixed-length token ID vector [ctx_len].
// Format: [SOT, bpe_tokens..., EOT, 0, 0, ..., 0]
static std::vector<int32_t> sam3_tokenize(sam3_bpe_tokenizer& tok,
                                          const std::string& text,
                                          int ctx_len) {
    // Match frozen basic_clean -> whitespace_clean -> Unicode lower; SAM3
    // deliberately does not use CLIP's ftfy/NFC normalization.
    const auto unescaped = cloudViewer::utility::StringUnescapeHtml(
            cloudViewer::utility::StringUnescapeHtml(text));
    static const QRegularExpression whitespace(
            "[\\s\\x{001c}-\\x{001f}]+",
            QRegularExpression::UseUnicodePropertiesOption);
    auto clean = QString::fromUtf8(unescaped.data(), int(unescaped.size()));
    clean.replace(whitespace, " ");
    clean = QLocale::c().toLower(clean.trimmed());
    auto words = sam3_pretokenize(clean.toUtf8().toStdString());

    std::vector<int32_t> ids;
    ids.push_back(tok.sot_token);

    for (const auto& word : words) {
        std::string encoded;
        for (uint8_t b : word) {
            auto it = tok.byte_encoder.find(b);
            if (it != tok.byte_encoder.end()) {
                encoded += it->second;
            }
        }

        std::string bpe_result = sam3_bpe_encode(tok, encoded);

        size_t start = 0;
        while (start < bpe_result.size()) {
            size_t end = bpe_result.find(' ', start);
            if (end == std::string::npos) end = bpe_result.size();
            std::string bpe_tok = bpe_result.substr(start, end - start);

            auto eit = tok.encoder.find(bpe_tok);
            if (eit != tok.encoder.end()) {
                ids.push_back(eit->second);
            }
            // Unknown tokens are silently dropped (matches CLIP behavior
            // where all byte sequences are in the vocab)

            start = end + 1;
        }
    }

    ids.push_back(tok.eot_token);

    if ((int)ids.size() > ctx_len) {
        throw std::invalid_argument("SAM3 text prompt exceeds context length " +
                                    std::to_string(ctx_len));
    }

    ids.resize(ctx_len, 0);

    return ids;
}

/*****************************************************************************
** Model loading — internal helpers
*****************************************************************************/

// Overwrite an int32 array field of hp from KV when present (tolerant:
// absent arrays keep the hparams default). The gguf_kv reader itself lives
// above, next to the tokenizer.
#define SAM3_KV_HP_ARR(hp, field, n)                              \
    do {                                                          \
        std::vector<int32_t> _a;                                  \
        r.i32_arr("sam3.hparams." #field, _a, false);             \
        for (int _i = 0; _i < (n) && _i < (int)_a.size(); ++_i) { \
            (hp).field[_i] = _a[_i];                              \
        }                                                         \
    } while (0)

static bool sam3_load_hparams(const gguf_kv& r, sam3_hparams& hp) {
    auto rd = [&](const char* name, int32_t def) {
        int32_t v = def;
        r.i32(name, v, false);
        return v;
    };
    hp.img_size = rd("sam3.hparams.img_size", hp.img_size);
    hp.patch_size = rd("sam3.hparams.patch_size", hp.patch_size);
    hp.vit_embed_dim = rd("sam3.hparams.vit_embed_dim", hp.vit_embed_dim);
    hp.vit_depth = rd("sam3.hparams.vit_depth", hp.vit_depth);
    hp.vit_num_heads = rd("sam3.hparams.vit_num_heads", hp.vit_num_heads);
    const int32_t mlp_ratio_x1000 =
            rd("sam3.hparams.vit_mlp_ratio_x1000", 4625);
    hp.vit_mlp_dim = static_cast<int32_t>(hp.vit_embed_dim *
                                          (mlp_ratio_x1000 / 1000.0f));
    hp.vit_window_size = rd("sam3.hparams.vit_window_size", hp.vit_window_size);
    hp.n_global_attn = rd("sam3.hparams.n_global_attn", hp.n_global_attn);
    SAM3_KV_HP_ARR(hp, global_attn_idx, 4);
    hp.text_width = rd("sam3.hparams.text_width", hp.text_width);
    hp.text_heads = rd("sam3.hparams.text_heads", hp.text_heads);
    hp.text_layers = rd("sam3.hparams.text_layers", hp.text_layers);
    hp.text_ctx_len = rd("sam3.hparams.text_ctx_len", hp.text_ctx_len);
    hp.text_vocab_size = rd("sam3.hparams.text_vocab_size", hp.text_vocab_size);
    hp.text_out_dim = rd("sam3.hparams.text_out_dim", hp.text_out_dim);
    hp.neck_dim = rd("sam3.hparams.neck_dim", hp.neck_dim);
    hp.fenc_layers = rd("sam3.hparams.fenc_layers", hp.fenc_layers);
    hp.fenc_heads = rd("sam3.hparams.fenc_heads", hp.fenc_heads);
    hp.fenc_ffn_dim = rd("sam3.hparams.fenc_ffn_dim", hp.fenc_ffn_dim);
    hp.ddec_layers = rd("sam3.hparams.ddec_layers", hp.ddec_layers);
    hp.ddec_heads = rd("sam3.hparams.ddec_heads", hp.ddec_heads);
    hp.ddec_ffn_dim = rd("sam3.hparams.ddec_ffn_dim", hp.ddec_ffn_dim);
    hp.ddec_num_queries =
            rd("sam3.hparams.ddec_num_queries", hp.ddec_num_queries);
    hp.geom_layers = rd("sam3.hparams.geom_layers", hp.geom_layers);
    hp.n_presence_tokens =
            rd("sam3.hparams.n_presence_tokens", hp.n_presence_tokens);
    hp.n_geom_queries = rd("sam3.hparams.n_geom_queries", hp.n_geom_queries);
    hp.sam_embed_dim = rd("sam3.hparams.sam_embed_dim", hp.sam_embed_dim);
    hp.sam_dec_depth = rd("sam3.hparams.sam_dec_depth", hp.sam_dec_depth);
    hp.sam_n_multimask = rd("sam3.hparams.sam_n_multimask", hp.sam_n_multimask);
    hp.sam_iou_head_depth =
            rd("sam3.hparams.sam_iou_head_depth", hp.sam_iou_head_depth);
    hp.mem_out_dim = rd("sam3.hparams.mem_out_dim", hp.mem_out_dim);
    hp.mem_attn_layers = rd("sam3.hparams.mem_attn_layers", hp.mem_attn_layers);
    hp.num_maskmem = rd("sam3.hparams.num_maskmem", hp.num_maskmem);
    hp.max_obj_ptrs = rd("sam3.hparams.max_obj_ptrs", hp.max_obj_ptrs);
    hp.max_cond_frames_in_attn = rd("sam3.hparams.max_cond_frames_in_attn",
                                    hp.max_cond_frames_in_attn);
    hp.use_memory_selection =
            rd("sam3.hparams.use_memory_selection", hp.use_memory_selection);
    hp.mf_threshold_x100 =
            rd("sam3.hparams.mf_threshold_x100", hp.mf_threshold_x100);
    hp.n_amb_experts = rd("sam3.hparams.n_amb_experts", hp.n_amb_experts);
    hp.visual_only = rd("sam3.hparams.visual_only", hp.visual_only);
    return r.err.empty();
}

// ── SAM2-specific loading ─────────────────────────────────────────────────

static bool sam2_load_hparams(const gguf_kv& r, sam3_hparams& hp) {
    auto rd = [&](const char* name, int32_t def) {
        int32_t v = def;
        r.i32(name, v, false);
        return v;
    };

    hp.img_size = rd("sam3.hparams.img_size", hp.img_size);
    hp.backbone_type = rd("sam3.hparams.backbone_type", 1);  // 1 = hiera

    hp.hiera_embed_dim = rd("sam3.hparams.hiera_embed_dim", hp.hiera_embed_dim);
    hp.hiera_num_heads = rd("sam3.hparams.hiera_num_heads", hp.hiera_num_heads);
    hp.hiera_num_stages =
            rd("sam3.hparams.hiera_num_stages", hp.hiera_num_stages);
    SAM3_KV_HP_ARR(hp, hiera_stages, 4);
    hp.hiera_global_n = rd("sam3.hparams.hiera_global_n", hp.hiera_global_n);
    SAM3_KV_HP_ARR(hp, hiera_global_idx, 8);
    hp.hiera_q_pool = rd("sam3.hparams.hiera_q_pool", hp.hiera_q_pool);
    SAM3_KV_HP_ARR(hp, hiera_window_spec, 4);
    hp.hiera_pos_embed_bkg_h =
            rd("sam3.hparams.hiera_pos_embed_bkg_h", hp.hiera_pos_embed_bkg_h);
    hp.hiera_pos_embed_bkg_w =
            rd("sam3.hparams.hiera_pos_embed_bkg_w", hp.hiera_pos_embed_bkg_w);
    hp.scalp = rd("sam3.hparams.scalp", hp.scalp);

    hp.neck_dim = rd("sam3.hparams.neck_dim", hp.neck_dim);
    hp.fpn_top_down_n = rd("sam3.hparams.fpn_top_down_n", hp.fpn_top_down_n);
    SAM3_KV_HP_ARR(hp, fpn_top_down_levels, 4);

    hp.sam_embed_dim = rd("sam3.hparams.sam_embed_dim", hp.sam_embed_dim);
    hp.sam_dec_depth = rd("sam3.hparams.sam_dec_depth", hp.sam_dec_depth);
    hp.sam_n_multimask = rd("sam3.hparams.sam_n_multimask", hp.sam_n_multimask);
    hp.sam_iou_head_depth =
            rd("sam3.hparams.sam_iou_head_depth", hp.sam_iou_head_depth);

    hp.mem_out_dim = rd("sam3.hparams.mem_out_dim", hp.mem_out_dim);
    hp.mem_attn_layers = rd("sam3.hparams.mem_attn_layers", hp.mem_attn_layers);
    hp.num_maskmem = rd("sam3.hparams.num_maskmem", hp.num_maskmem);
    hp.max_obj_ptrs = rd("sam3.hparams.max_obj_ptrs", hp.max_obj_ptrs);

    hp.sigmoid_scale_x100 =
            rd("sam3.hparams.sigmoid_scale_x100", hp.sigmoid_scale_x100);
    hp.sigmoid_bias_x100 =
            rd("sam3.hparams.sigmoid_bias_x100", hp.sigmoid_bias_x100);

    hp.use_high_res_features =
            rd("sam3.hparams.use_high_res_features", hp.use_high_res_features);
    hp.use_obj_ptrs_in_encoder = rd("sam3.hparams.use_obj_ptrs_in_encoder",
                                    hp.use_obj_ptrs_in_encoder);
    hp.pred_obj_scores = rd("sam3.hparams.pred_obj_scores", hp.pred_obj_scores);
    hp.use_multimask_token_for_obj_ptr =
            rd("sam3.hparams.use_multimask_token_for_obj_ptr",
               hp.use_multimask_token_for_obj_ptr);
    hp.directly_add_no_mem_embed = rd("sam3.hparams.directly_add_no_mem_embed",
                                      hp.directly_add_no_mem_embed);
    hp.non_overlap_masks_for_mem_enc =
            rd("sam3.hparams.non_overlap_masks_for_mem_enc",
               hp.non_overlap_masks_for_mem_enc);
    hp.binarize_mask_from_pts = rd("sam3.hparams.binarize_mask_from_pts",
                                   hp.binarize_mask_from_pts);
    hp.multimask_output_for_tracking =
            rd("sam3.hparams.multimask_output_for_tracking",
               hp.multimask_output_for_tracking);
    hp.multimask_min_pt_num =
            rd("sam3.hparams.multimask_min_pt_num", hp.multimask_min_pt_num);
    hp.multimask_max_pt_num =
            rd("sam3.hparams.multimask_max_pt_num", hp.multimask_max_pt_num);
    hp.fixed_no_obj_ptr =
            rd("sam3.hparams.fixed_no_obj_ptr", hp.fixed_no_obj_ptr);
    hp.iou_prediction_use_sigmoid =
            rd("sam3.hparams.iou_prediction_use_sigmoid",
               hp.iou_prediction_use_sigmoid);
    hp.use_mask_input_as_output = rd("sam3.hparams.use_mask_input_as_output",
                                     hp.use_mask_input_as_output);
    hp.multimask_output_in_sam = rd("sam3.hparams.multimask_output_in_sam",
                                    hp.multimask_output_in_sam);
    hp.is_sam2_1 = rd("sam3.hparams.is_sam2_1", hp.is_sam2_1);

    if (hp.backbone_type != 1) {
        return false;
    }
    hp.model_type = SAM3_MODEL_SAM2;

    return r.err.empty();
}

// Set per-block metadata: stage_idx, dim_in/out, window_size, has_q_stride
static void sam2_precompute_hiera_metadata(sam3_model& model) {
    auto& hp = model.hparams;
    auto& hiera = model.hiera;

    const int total = hp.hiera_total_blocks();
    hiera.blocks.resize(total);

    // Compute stage end indices (cumulative sum - 1)
    int cum = 0;
    for (int s = 0; s < hp.hiera_num_stages; ++s) {
        cum += hp.hiera_stages[s];
        hiera.stage_ends[s] = cum - 1;
    }

    // Compute q_pool block indices: first block of stages 1..q_pool
    // q_pool_blocks = [stage_ends[i]+1 for i in 0..num_stages-2][:q_pool]
    std::vector<int> q_pool_blocks;
    for (int s = 0; s < hp.hiera_num_stages - 1 &&
                    (int)q_pool_blocks.size() < hp.hiera_q_pool;
         ++s) {
        q_pool_blocks.push_back(hiera.stage_ends[s] + 1);
    }

    // Assign per-block metadata matching Python's Hiera.__init__ exactly.
    // Key: window_size "lags by a block" — the first block of a new stage
    // uses the PREVIOUS stage's window_spec, then cur_stage increments.
    int cur_stage =
            0;  // Python starts at 1, but we use 0-indexed with same logic
    int embed_dim = hp.hiera_embed_dim;
    int num_heads_cur = hp.hiera_num_heads;

    for (int i = 0; i < total; ++i) {
        auto& blk = hiera.blocks[i];

        // Window size lags: uses cur_stage (before increment)
        int ws = hp.hiera_window_spec[cur_stage];
        if (hp.is_hiera_global_attn(i)) ws = 0;
        blk.window_size = ws;

        int dim_out = embed_dim;

        // Stage transition: if previous block was a stage end, update dims
        if (i > 0 && i - 1 == hiera.stage_ends[cur_stage]) {
            dim_out = embed_dim * 2;
            num_heads_cur *= 2;
            cur_stage++;
        }

        blk.stage_idx = cur_stage;
        blk.dim_in = embed_dim;
        blk.dim_out = dim_out;
        blk.num_heads = num_heads_cur;

        // Q-pooling at designated blocks
        blk.has_q_stride = false;
        for (int qb : q_pool_blocks) {
            if (i == qb) {
                blk.has_q_stride = true;
                break;
            }
        }

        embed_dim = dim_out;
    }
}

// Register all SAM2 tensors (Hiera backbone + FPN neck + shared)
static void sam2_register_tensors(sam3_model& model, ggml_context* file_ctx) {
    const auto& hp = model.hparams;
    auto& tensors = model.tensors;
    auto ctx = model.ctx;
    const ggml_type WTYPE = model.weight_type;
    const int64_t WBLK = ggml_blck_size(WTYPE);

    auto T1f = [&](const std::string& name, int64_t d0) -> ggml_tensor* {
        auto* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d0);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T2 = [&](const std::string& name, int64_t d0,
                  int64_t d1) -> ggml_tensor* {
        // Mixed-precision exports retain sensitive weights in floating point.
        // The file-wide ftype describes the quantization, not every tensor.
        const auto* source = ggml_get_tensor(file_ctx, name.c_str());
        const ggml_type type = ggml_is_quantized(WTYPE) && source &&
                                               (source->type == GGML_TYPE_F16 ||
                                                source->type == GGML_TYPE_F32)
                                       ? source->type
                               : (d0 % WBLK == 0) ? WTYPE
                                                  : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_2d(ctx, type, d0, d1);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T2f = [&](const std::string& name, int64_t d0,
                   int64_t d1) -> ggml_tensor* {
        auto* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d0, d1);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T3f = [&](const std::string& name, int64_t d0, int64_t d1,
                   int64_t d2) -> ggml_tensor* {
        auto* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d0, d1, d2);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T4 = [&](const std::string& name, int64_t d0, int64_t d1, int64_t d2,
                  int64_t d3) -> ggml_tensor* {
        const ggml_type type = (d0 % WBLK == 0) ? WTYPE : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_4d(ctx, type, d0, d1, d2, d3);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T4f = [&](const std::string& name, int64_t d0, int64_t d1, int64_t d2,
                   int64_t d3) -> ggml_tensor* {
        auto* t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d0, d1, d2, d3);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };

    const int D = hp.neck_dim;      // 256
    const int MD = hp.mem_out_dim;  // 64
    const int FFN = 2048;           // SAM/memory MLP hidden dim
    const int E0 = hp.hiera_embed_dim;

    // ── Hiera backbone ───────────────────────────────────────────────────
    // PatchEmbed: Conv2d(3, embed_dim, k=7, s=4, p=3)
    // ggml conv2d kernel: [kW, kH, Cin, Cout]
    model.hiera.patch_embed_w = T4("hiera.patch_embed.weight", 7, 7, 3, E0);
    model.hiera.patch_embed_b = T1f("hiera.patch_embed.bias", E0);

    // Positional embeddings
    // PyTorch pos_embed [1, E, bkg_h, bkg_w] → ggml reversed [bkg_w, bkg_h, E,
    // 1]
    model.hiera.pos_embed = T4f("hiera.pos_embed", hp.hiera_pos_embed_bkg_w,
                                hp.hiera_pos_embed_bkg_h, E0, 1);
    // PyTorch pos_embed_window [1, E, ws, ws] → ggml reversed [ws, ws, E, 1]
    model.hiera.pos_embed_window =
            T4f("hiera.pos_embed_window", hp.hiera_window_spec[0],
                hp.hiera_window_spec[0], E0, 1);

    // Hiera blocks
    const int total_blocks = hp.hiera_total_blocks();
    for (int i = 0; i < total_blocks; ++i) {
        auto& blk = model.hiera.blocks[i];
        auto p = "hiera.blocks." + std::to_string(i);
        int din = blk.dim_in;
        int dout = blk.dim_out;

        blk.norm1_w = T1f(p + ".norm1.weight", din);
        blk.norm1_b = T1f(p + ".norm1.bias", din);
        blk.qkv_w = T2(p + ".attn.qkv.weight", din, 3 * dout);
        blk.qkv_b = T1f(p + ".attn.qkv.bias", 3 * dout);
        blk.proj_w = T2(p + ".attn.proj.weight", dout, dout);
        blk.proj_b = T1f(p + ".attn.proj.bias", dout);
        blk.norm2_w = T1f(p + ".norm2.weight", dout);
        blk.norm2_b = T1f(p + ".norm2.bias", dout);
        blk.mlp_fc1_w = T2(p + ".mlp.fc1.weight", dout, dout * 4);
        blk.mlp_fc1_b = T1f(p + ".mlp.fc1.bias", dout * 4);
        blk.mlp_fc2_w = T2(p + ".mlp.fc2.weight", dout * 4, dout);
        blk.mlp_fc2_b = T1f(p + ".mlp.fc2.bias", dout);

        // Dimension projection at stage transitions
        if (din != dout) {
            blk.dim_proj_w = T2(p + ".proj.weight", din, dout);
            blk.dim_proj_b = T1f(p + ".proj.bias", dout);
        }
    }

    // ── FPN neck (4 lateral 1×1 convs) ───────────────────────────────────
    // backbone_channel_list = [stage3_dim, stage2_dim, stage1_dim, stage0_dim]
    // (reversed) convs[0] maps the highest-dim (stage 3), convs[3] maps the
    // lowest-dim (stage 0)
    for (int i = 0; i < 4; ++i) {
        int stage = hp.hiera_num_stages - 1 - i;
        int ch = hp.hiera_stage_dim(stage);
        auto p = "fpn.convs." + std::to_string(i);
        model.fpn_neck.levels[i].conv_w = T4(p + ".weight", 1, 1, ch, D);
        model.fpn_neck.levels[i].conv_b = T1f(p + ".bias", D);
    }

    // ── SAM prompt encoder (shared) ──────────────────────────────────────
    model.sam_pe.pe_gaussian = T2f("sam_pe.pe_gaussian", 2, 128);
    for (int i = 0; i < 4; ++i)
        model.sam_pe.point_embed[i] =
                T2f("sam_pe.point_embeddings." + std::to_string(i) + ".weight",
                    D, 1);
    model.sam_pe.not_a_point_embed =
            T2f("sam_pe.not_a_point_embed.weight", D, 1);
    model.sam_pe.no_mask_embed = T2f("sam_pe.no_mask_embed.weight", D, 1);

    model.sam_pe.mask_ds_conv_w[0] = T4("sam_pe.mask_ds.0.weight", 2, 2, 1, 4);
    model.sam_pe.mask_ds_conv_b[0] = T1f("sam_pe.mask_ds.0.bias", 4);
    model.sam_pe.mask_ds_norm_w[0] = T1f("sam_pe.mask_ds.1.weight", 4);
    model.sam_pe.mask_ds_norm_b[0] = T1f("sam_pe.mask_ds.1.bias", 4);
    model.sam_pe.mask_ds_conv_w[1] = T4("sam_pe.mask_ds.3.weight", 2, 2, 4, 16);
    model.sam_pe.mask_ds_conv_b[1] = T1f("sam_pe.mask_ds.3.bias", 16);
    model.sam_pe.mask_ds_norm_w[1] = T1f("sam_pe.mask_ds.4.weight", 16);
    model.sam_pe.mask_ds_norm_b[1] = T1f("sam_pe.mask_ds.4.bias", 16);
    model.sam_pe.mask_ds_conv_w[2] = T4("sam_pe.mask_ds.6.weight", 1, 1, 16, D);
    model.sam_pe.mask_ds_conv_b[2] = T1f("sam_pe.mask_ds.6.bias", D);

    // ── SAM mask decoder (shared) ────────────────────────────────────────
    model.sam_dec.iou_token = T2f("sam_dec.iou_token.weight", D, 1);
    model.sam_dec.mask_tokens = T2f("sam_dec.mask_tokens.weight", D, 4);
    if (hp.pred_obj_scores) {
        model.sam_dec.obj_score_token =
                T2f("sam_dec.obj_score_token.weight", D, 1);
    }

    model.sam_dec.twoway_blocks.resize(hp.sam_dec_depth);
    for (int i = 0; i < hp.sam_dec_depth; ++i) {
        auto& blk = model.sam_dec.twoway_blocks[i];
        auto p = "sam_dec.twoway." + std::to_string(i);

        auto reg_attn = [&](sam3_sam_attn& a, const std::string& pfx,
                            int in_dim, int out_dim) {
            a.q_w = T2(pfx + ".q_proj.weight", in_dim, out_dim);
            a.q_b = T1f(pfx + ".q_proj.bias", out_dim);
            a.k_w = T2(pfx + ".k_proj.weight", in_dim, out_dim);
            a.k_b = T1f(pfx + ".k_proj.bias", out_dim);
            a.v_w = T2(pfx + ".v_proj.weight", in_dim, out_dim);
            a.v_b = T1f(pfx + ".v_proj.bias", out_dim);
            a.out_w = T2(pfx + ".out_proj.weight", out_dim, in_dim);
            a.out_b = T1f(pfx + ".out_proj.bias", in_dim);
        };

        reg_attn(blk.self_attn, p + ".sa", D, D);
        reg_attn(blk.ca_tok2img, p + ".cross_attn_token_to_image", D, 128);
        reg_attn(blk.ca_img2tok, p + ".cross_attn_image_to_token", D, 128);

        blk.norm1_w = T1f(p + ".norm1.weight", D);
        blk.norm1_b = T1f(p + ".norm1.bias", D);
        blk.norm2_w = T1f(p + ".norm2.weight", D);
        blk.norm2_b = T1f(p + ".norm2.bias", D);
        blk.norm3_w = T1f(p + ".norm3.weight", D);
        blk.norm3_b = T1f(p + ".norm3.bias", D);
        blk.norm4_w = T1f(p + ".norm4.weight", D);
        blk.norm4_b = T1f(p + ".norm4.bias", D);

        blk.mlp_fc1_w = T2(p + ".mlp.lin1.weight", D, FFN);
        blk.mlp_fc1_b = T1f(p + ".mlp.lin1.bias", FFN);
        blk.mlp_fc2_w = T2(p + ".mlp.lin2.weight", FFN, D);
        blk.mlp_fc2_b = T1f(p + ".mlp.lin2.bias", D);
    }

    // Final attention
    {
        auto reg_attn = [&](sam3_sam_attn& a, const std::string& pfx,
                            int in_dim, int out_dim) {
            a.q_w = T2(pfx + ".q_proj.weight", in_dim, out_dim);
            a.q_b = T1f(pfx + ".q_proj.bias", out_dim);
            a.k_w = T2(pfx + ".k_proj.weight", in_dim, out_dim);
            a.k_b = T1f(pfx + ".k_proj.bias", out_dim);
            a.v_w = T2(pfx + ".v_proj.weight", in_dim, out_dim);
            a.v_b = T1f(pfx + ".v_proj.bias", out_dim);
            a.out_w = T2(pfx + ".out_proj.weight", out_dim, in_dim);
            a.out_b = T1f(pfx + ".out_proj.bias", in_dim);
        };
        reg_attn(model.sam_dec.final_attn, "sam_dec.final_attn", D, 128);
    }
    model.sam_dec.final_norm_w = T1f("sam_dec.final_norm.weight", D);
    model.sam_dec.final_norm_b = T1f("sam_dec.final_norm.bias", D);

    // Upscaling
    model.sam_dec.up1_w = T4("sam_dec.upscale.0.weight", 2, 2, 64, D);
    model.sam_dec.up1_b = T1f("sam_dec.upscale.0.bias", 64);
    model.sam_dec.up1_norm_w = T1f("sam_dec.upscale.1.weight", 64);
    model.sam_dec.up1_norm_b = T1f("sam_dec.upscale.1.bias", 64);
    model.sam_dec.up2_w = T4("sam_dec.upscale.3.weight", 2, 2, 32, 64);
    model.sam_dec.up2_b = T1f("sam_dec.upscale.3.bias", 32);

    // High-res feature convolutions
    model.sam_dec.conv_s0_w = T4("sam_dec.conv_s0.weight", 1, 1, D, 32);
    model.sam_dec.conv_s0_b = T1f("sam_dec.conv_s0.bias", 32);
    model.sam_dec.conv_s1_w = T4("sam_dec.conv_s1.weight", 1, 1, D, 64);
    model.sam_dec.conv_s1_b = T1f("sam_dec.conv_s1.bias", 64);

    // Hypernetwork MLPs (4 × 3 layers: 256→256→256→32)
    for (int m = 0; m < 4; ++m) {
        for (int j = 0; j < 3; ++j) {
            int in_d = D, out_d = (j == 2) ? 32 : D;
            auto bp = "sam_dec.hyper." + std::to_string(m) + ".layers." +
                      std::to_string(j);
            model.sam_dec.hyper_w[m][j] = T2(bp + ".weight", in_d, out_d);
            model.sam_dec.hyper_b[m][j] = T1f(bp + ".bias", out_d);
        }
    }

    // IoU head (3 layers: 256→256→256→4)
    for (int j = 0; j < 3; ++j) {
        int out_d = (j == 2) ? 4 : D;
        auto bp = "sam_dec.iou_prediction_head.layers." + std::to_string(j);
        model.sam_dec.iou_head_w[j] = T2(bp + ".weight", D, out_d);
        model.sam_dec.iou_head_b[j] = T1f(bp + ".bias", out_d);
    }

    // Object score head
    if (hp.pred_obj_scores) {
        for (int j = 0; j < 3; ++j) {
            int out_d = (j == 2) ? 1 : D;
            auto bp = "sam_dec.pred_obj_score_head.layers." + std::to_string(j);
            model.sam_dec.obj_head_w[j] = T2(bp + ".weight", D, out_d);
            model.sam_dec.obj_head_b[j] = T1f(bp + ".bias", out_d);
        }
    }

    // ── Memory encoder (shared) ──────────────────────────────────────────
    int ds_channels[] = {1, 4, 16, 64, 256};
    int ds_indices[] = {0, 3, 6, 9, 12};
    int norm_indices[] = {1, 4, 7, 10};
    for (int s = 0; s < 4; ++s) {
        auto si = std::to_string(ds_indices[s]);
        model.mem_enc.ds_conv_w[s] = T4("mem_enc.ds." + si + ".weight", 3, 3,
                                        ds_channels[s], ds_channels[s + 1]);
        model.mem_enc.ds_conv_b[s] =
                T1f("mem_enc.ds." + si + ".bias", ds_channels[s + 1]);
        auto ni = std::to_string(norm_indices[s]);
        model.mem_enc.ds_norm_w[s] =
                T1f("mem_enc.ds." + ni + ".weight", ds_channels[s + 1]);
        model.mem_enc.ds_norm_b[s] =
                T1f("mem_enc.ds." + ni + ".bias", ds_channels[s + 1]);
    }
    model.mem_enc.ds_conv_w[4] = T4("mem_enc.ds.12.weight", 1, 1, D, D);
    model.mem_enc.ds_conv_b[4] = T1f("mem_enc.ds.12.bias", D);

    model.mem_enc.pix_proj_w = T4("mem_enc.pix_feat_proj.weight", 1, 1, D, D);
    model.mem_enc.pix_proj_b = T1f("mem_enc.pix_feat_proj.bias", D);

    for (int i = 0; i < 2; ++i) {
        auto p = "mem_enc.fuser." + std::to_string(i);
        model.mem_enc.fuser_dw_w[i] = T4(p + ".dwconv.weight", 7, 7, 1, D);
        model.mem_enc.fuser_dw_b[i] = T1f(p + ".dwconv.bias", D);
        model.mem_enc.fuser_norm_w[i] = T1f(p + ".norm.weight", D);
        model.mem_enc.fuser_norm_b[i] = T1f(p + ".norm.bias", D);
        model.mem_enc.fuser_fc1_w[i] = T2(p + ".pwconv1.weight", D, 1024);
        model.mem_enc.fuser_fc1_b[i] = T1f(p + ".pwconv1.bias", 1024);
        model.mem_enc.fuser_fc2_w[i] = T2(p + ".pwconv2.weight", 1024, D);
        model.mem_enc.fuser_fc2_b[i] = T1f(p + ".pwconv2.bias", D);
        model.mem_enc.fuser_gamma[i] = T1f(p + ".gamma", D);
    }

    model.mem_enc.out_proj_w = T4("mem_enc.out_proj.weight", 1, 1, D, MD);
    model.mem_enc.out_proj_b = T1f("mem_enc.out_proj.bias", MD);
    model.mem_enc.tpos[0] = T4f("mem_enc.tpos_enc", MD, 1, 1, hp.num_maskmem);

    // ── Memory attention (shared) ────────────────────────────────────────
    model.mem_attn.layers.resize(hp.mem_attn_layers);
    model.mem_attn_norm_w = T1f("mem_attn.norm.weight", D);
    model.mem_attn_norm_b = T1f("mem_attn.norm.bias", D);

    for (int i = 0; i < hp.mem_attn_layers; ++i) {
        auto& ly = model.mem_attn.layers[i];
        auto p = "mem_attn.layers." + std::to_string(i);
        ly.sa_q_w = T2(p + ".sa.q_proj.weight", D, D);
        ly.sa_q_b = T1f(p + ".sa.q_proj.bias", D);
        ly.sa_k_w = T2(p + ".sa.k_proj.weight", D, D);
        ly.sa_k_b = T1f(p + ".sa.k_proj.bias", D);
        ly.sa_v_w = T2(p + ".sa.v_proj.weight", D, D);
        ly.sa_v_b = T1f(p + ".sa.v_proj.bias", D);
        ly.sa_out_w = T2(p + ".sa.out_proj.weight", D, D);
        ly.sa_out_b = T1f(p + ".sa.out_proj.bias", D);
        ly.norm1_w = T1f(p + ".norm1.weight", D);
        ly.norm1_b = T1f(p + ".norm1.bias", D);
        ly.ca_q_w = T2(p + ".ca.q_proj.weight", D, D);
        ly.ca_q_b = T1f(p + ".ca.q_proj.bias", D);
        ly.ca_k_w = T2(p + ".ca.k_proj.weight", MD, D);
        ly.ca_k_b = T1f(p + ".ca.k_proj.bias", D);
        ly.ca_v_w = T2(p + ".ca.v_proj.weight", MD, D);
        ly.ca_v_b = T1f(p + ".ca.v_proj.bias", D);
        ly.ca_out_w = T2(p + ".ca.out_proj.weight", D, D);
        ly.ca_out_b = T1f(p + ".ca.out_proj.bias", D);
        ly.norm2_w = T1f(p + ".norm2.weight", D);
        ly.norm2_b = T1f(p + ".norm2.bias", D);
        ly.ffn_fc1_w = T2(p + ".linear1.weight", D, FFN);
        ly.ffn_fc1_b = T1f(p + ".linear1.bias", FFN);
        ly.ffn_fc2_w = T2(p + ".linear2.weight", FFN, D);
        ly.ffn_fc2_b = T1f(p + ".linear2.bias", D);
        ly.norm3_w = T1f(p + ".norm3.weight", D);
        ly.norm3_b = T1f(p + ".norm3.bias", D);
    }

    // ── Object pointer projection (shared) ───────────────────────────────
    for (int j = 0; j < 3; ++j) {
        auto bp = "obj_ptr_proj.layers." + std::to_string(j);
        model.obj_ptr_proj_w[j] = T2(bp + ".weight", D, D);
        model.obj_ptr_proj_b[j] = T1f(bp + ".bias", D);
    }
    model.no_obj_ptr = T2f("no_obj_ptr", D, 1);
    if (hp.is_sam2_1) {
        model.obj_ptr_tpos_w = T2("obj_ptr_tpos_proj.weight", D, MD);
        model.obj_ptr_tpos_b = T1f("obj_ptr_tpos_proj.bias", MD);
    }

    // ── SAM2 top-level tensors ───────────────────────────────────────────
    model.no_mem_embed = T3f("no_mem_embed", D, 1, 1);
    model.no_mem_pos_enc = T3f("no_mem_pos_enc", D, 1, 1);
    if (hp.is_sam2_1) {
        model.no_obj_embed_spatial = T2f("no_obj_embed_spatial", MD, 1);
    }
    T4f("trk_mask_ds.weight", 4, 4, 1, 1);
    T1f("trk_mask_ds.bias", 1);
}

// Register all tensor names in the model struct so we can look them up by name
// when loading from the binary file. This creates ggml tensors with no_alloc
// (metadata only) and populates model.tensors.
static void sam3_register_tensors(sam3_model& model) {
    const auto& hp = model.hparams;
    auto& tensors = model.tensors;
    auto ctx = model.ctx;

    auto T1 = [&](const std::string& name, int64_t d0) -> ggml_tensor* {
        auto* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d0);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    const ggml_type WTYPE = model.weight_type;
    const int64_t WBLK = ggml_blck_size(WTYPE);  // 1 for F32/F16, 32 for Q4/Q8

    auto T2 = [&](const std::string& name, int64_t d0,
                  int64_t d1) -> ggml_tensor* {
        const ggml_type type = (d0 % WBLK == 0) ? WTYPE : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_2d(ctx, type, d0, d1);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T3 = [&](const std::string& name, int64_t d0, int64_t d1,
                  int64_t d2) -> ggml_tensor* {
        const ggml_type type = (d0 % WBLK == 0) ? WTYPE : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_3d(ctx, type, d0, d1, d2);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T4 = [&](const std::string& name, int64_t d0, int64_t d1, int64_t d2,
                  int64_t d3) -> ggml_tensor* {
        const ggml_type type = (d0 % WBLK == 0) ? WTYPE : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_4d(ctx, type, d0, d1, d2, d3);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T1f = T1;
    auto T2f = [&](const std::string& name, int64_t d0,
                   int64_t d1) -> ggml_tensor* {
        auto* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d0, d1);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T3f = [&](const std::string& name, int64_t d0, int64_t d1,
                   int64_t d2) -> ggml_tensor* {
        auto* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d0, d1, d2);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };
    auto T4f = [&](const std::string& name, int64_t d0, int64_t d1, int64_t d2,
                   int64_t d3) -> ggml_tensor* {
        auto* t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d0, d1, d2, d3);
        ggml_set_name(t, name.c_str());
        tensors[name] = t;
        return t;
    };

    const int E = hp.vit_embed_dim;      // 1024
    const int D = hp.neck_dim;           // 256
    const int TW = hp.text_width;        // 1024
    const int MLP = hp.vit_mlp_dim;      // 4736
    const int FFN = hp.fenc_ffn_dim;     // 2048
    const int NQ = hp.ddec_num_queries;  // 200
    const int MD = hp.mem_out_dim;       // 64
    const int H = hp.n_img_embd();       // 72

    // ── ViT backbone ─────────────────────────────────────────────────────
    model.vit.blocks.resize(hp.vit_depth);

    model.vit.patch_embed_w = T4("vit.patch_embed.proj.weight", hp.patch_size,
                                 hp.patch_size, 3, E);
    // pos_embed: Hiera stores [1, 24, 24, 1024] at pretrained resolution (no
    // cls token). Conversion script writes reversed dims → ggml [E, 24, 24, 1].
    // Tiled 3x at runtime to [E, 72, 72, 1].
    {
        const int pretrained_grid =
                hp.img_size / hp.patch_size / 3;  // 1008/14/3 = 24
        model.vit.pos_embed =
                T4f("vit.pos_embed", E, pretrained_grid, pretrained_grid, 1);
    }
    model.vit.ln_pre_w = T1f("vit.ln_pre.weight", E);
    model.vit.ln_pre_b = T1f("vit.ln_pre.bias", E);

    for (int i = 0; i < hp.vit_depth; ++i) {
        auto& blk = model.vit.blocks[i];
        auto p = "vit.blocks." + std::to_string(i);
        blk.norm1_w = T1f(p + ".norm1.weight", E);
        blk.norm1_b = T1f(p + ".norm1.bias", E);
        blk.qkv_w = T2(p + ".attn.qkv.weight", E, 3 * E);
        blk.qkv_b = T1f(p + ".attn.qkv.bias", 3 * E);
        blk.proj_w = T2(p + ".attn.proj.weight", E, E);
        blk.proj_b = T1f(p + ".attn.proj.bias", E);
        blk.norm2_w = T1f(p + ".norm2.weight", E);
        blk.norm2_b = T1f(p + ".norm2.bias", E);
        blk.mlp_fc1_w = T2(p + ".mlp.lin1.weight", E, MLP);
        blk.mlp_fc1_b = T1f(p + ".mlp.lin1.bias", MLP);
        blk.mlp_fc2_w = T2(p + ".mlp.lin2.weight", MLP, E);
        blk.mlp_fc2_b = T1f(p + ".mlp.lin2.bias", E);

        // RoPE freqs_cis: [N, 32, 2] where N=5184 for global, 576 for window
        int64_t rope_n = hp.is_global_attn(i)
                                 ? hp.n_img_tokens()
                                 : (hp.vit_window_size * hp.vit_window_size);
        blk.freqs_cis = T3f(p + ".attn.freqs_cis", 2, 32, rope_n);
    }

    // ── Neck (detector + tracker) ────────────────────────────────────────
    // ggml weight layout: conv2d [kW, kH, Cin, Cout], conv_transpose [kW, kH,
    // Cout, Cin]
    auto register_neck = [&](sam3_neck& neck, const std::string& prefix) {
        // scale 0 (4x): ConvTranspose(E→512, k=2, s=2), GELU,
        // ConvTranspose(512→D, k=2, s=2), Conv1x1(D→D), Conv3x3(D→D)
        neck.scales[0].deconv1_w = T4(prefix + "0.dconv_2x2_0.weight", 2, 2,
                                      512, E);  // [kW, kH, Cout=512, Cin=E]
        neck.scales[0].deconv1_b = T1f(prefix + "0.dconv_2x2_0.bias", 512);
        neck.scales[0].deconv2_w = T4(prefix + "0.dconv_2x2_1.weight", 2, 2, D,
                                      512);  // [kW, kH, Cout=D, Cin=512]
        neck.scales[0].deconv2_b = T1f(prefix + "0.dconv_2x2_1.bias", D);
        neck.scales[0].conv1x1_w =
                T4(prefix + "0.conv_1x1.weight", 1, 1, D, D);  // Conv2d(D→D)
        neck.scales[0].conv1x1_b = T1f(prefix + "0.conv_1x1.bias", D);
        neck.scales[0].conv3x3_w =
                T4(prefix + "0.conv_3x3.weight", 3, 3, D, D);  // Conv2d(D→D)
        neck.scales[0].conv3x3_b = T1f(prefix + "0.conv_3x3.bias", D);

        // scale 1 (2x): ConvTranspose(E→512, k=2, s=2), Conv1x1(512→D),
        // Conv3x3(D→D)
        neck.scales[1].deconv1_w = T4(prefix + "1.dconv_2x2.weight", 2, 2, 512,
                                      E);  // ConvTranspose
        neck.scales[1].deconv1_b = T1f(prefix + "1.dconv_2x2.bias", 512);
        neck.scales[1].conv1x1_w = T4(prefix + "1.conv_1x1.weight", 1, 1, 512,
                                      D);  // Conv2d(512→D): Cin=512, Cout=D
        neck.scales[1].conv1x1_b = T1f(prefix + "1.conv_1x1.bias", D);
        neck.scales[1].conv3x3_w = T4(prefix + "1.conv_3x3.weight", 3, 3, D, D);
        neck.scales[1].conv3x3_b = T1f(prefix + "1.conv_3x3.bias", D);

        // scale 2 (1x): Conv1x1(E→D), Conv3x3(D→D)
        neck.scales[2].conv1x1_w = T4(prefix + "2.conv_1x1.weight", 1, 1, E,
                                      D);  // Conv2d(E→D): Cin=E, Cout=D
        neck.scales[2].conv1x1_b = T1f(prefix + "2.conv_1x1.bias", D);
        neck.scales[2].conv3x3_w = T4(prefix + "2.conv_3x3.weight", 3, 3, D, D);
        neck.scales[2].conv3x3_b = T1f(prefix + "2.conv_3x3.bias", D);

        // scale 3 (0.5x): MaxPool(k=2, s=2), Conv1x1(E→D), Conv3x3(D→D)
        neck.scales[3].conv1x1_w = T4(prefix + "3.conv_1x1.weight", 1, 1, E, D);
        neck.scales[3].conv1x1_b = T1f(prefix + "3.conv_1x1.bias", D);
        neck.scales[3].conv3x3_w = T4(prefix + "3.conv_3x3.weight", 3, 3, D, D);
        neck.scales[3].conv3x3_b = T1f(prefix + "3.conv_3x3.bias", D);
    };
    if (!hp.visual_only) {
        register_neck(model.neck_det, "neck.det.");
    }
    register_neck(model.neck_trk, "neck.trk.");

    // Helper lambdas used by multiple sections (detector + tracker)
    auto reg = [&](const std::string& n, int64_t d0, int64_t d1,
                   bool is_f32 = false) {
        const ggml_type rtype =
                (is_f32 || d0 % WBLK != 0) ? GGML_TYPE_F32 : WTYPE;
        auto* t = ggml_new_tensor_2d(ctx, rtype, d0, d1);
        ggml_set_name(t, n.c_str());
        tensors[n] = t;
        return t;
    };
    auto reg1 = [&](const std::string& n, int64_t d0) {
        auto* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d0);
        ggml_set_name(t, n.c_str());
        tensors[n] = t;
        return t;
    };
    auto reg4 = [&](const std::string& n, int64_t d0, int64_t d1, int64_t d2,
                    int64_t d3) {
        const ggml_type rtype = (d0 % WBLK == 0) ? WTYPE : GGML_TYPE_F32;
        auto* t = ggml_new_tensor_4d(ctx, rtype, d0, d1, d2, d3);
        ggml_set_name(t, n.c_str());
        tensors[n] = t;
        return t;
    };

    // ── Detector-only tensors (skipped for visual-only models) ──────────
    if (!hp.visual_only) {
        // ── Text encoder ─────────────────────────────────────────────────────
        model.text_enc.blocks.resize(hp.text_layers);
        model.text_enc.token_embed_w =
                T2f("text.token_embed.weight", TW, hp.text_vocab_size);
        model.text_enc.pos_embed = T2f("text.pos_embed", TW, hp.text_ctx_len);
        model.text_enc.ln_final_w = T1f("text.ln_final.weight", TW);
        model.text_enc.ln_final_b = T1f("text.ln_final.bias", TW);
        model.text_enc.resizer_w =
                T2("text.resizer.weight", TW, hp.text_out_dim);
        model.text_enc.resizer_b = T1f("text.resizer.bias", hp.text_out_dim);
        // text.text_projection is intentionally not registered — the conversion
        // script skips it and the loader rejects unknown tensors. See struct
        // comment.

        for (int i = 0; i < hp.text_layers; ++i) {
            auto& blk = model.text_enc.blocks[i];
            auto p = "text.blocks." + std::to_string(i);
            blk.attn_in_proj_w = T2(p + ".attn.in_proj.weight", TW, 3 * TW);
            blk.attn_in_proj_b = T1f(p + ".attn.in_proj.bias", 3 * TW);
            blk.attn_out_proj_w = T2(p + ".attn.out_proj.weight", TW, TW);
            blk.attn_out_proj_b = T1f(p + ".attn.out_proj.bias", TW);
            blk.ln1_w = T1f(p + ".ln_1.weight", TW);
            blk.ln1_b = T1f(p + ".ln_1.bias", TW);
            blk.ln2_w = T1f(p + ".ln_2.weight", TW);
            blk.ln2_b = T1f(p + ".ln_2.bias", TW);
            blk.mlp_fc1_w = T2(p + ".mlp.fc1.weight", TW, TW * 4);
            blk.mlp_fc1_b = T1f(p + ".mlp.fc1.bias", TW * 4);
            blk.mlp_fc2_w = T2(p + ".mlp.fc2.weight", TW * 4, TW);
            blk.mlp_fc2_b = T1f(p + ".mlp.fc2.bias", TW);
        }

        // ── Fusion encoder ───────────────────────────────────────────────────
        model.fenc.layers.resize(hp.fenc_layers);
        for (int i = 0; i < hp.fenc_layers; ++i) {
            auto& ly = model.fenc.layers[i];
            auto p = "fenc.layers." + std::to_string(i);
            // self-attention
            ly.sa_in_proj_w = T2(p + ".sa.in_proj_weight", D, 3 * D);
            ly.sa_in_proj_b = T1f(p + ".sa.in_proj_bias", 3 * D);
            ly.sa_out_proj_w = T2(p + ".sa.out_proj.weight", D, D);
            ly.sa_out_proj_b = T1f(p + ".sa.out_proj.bias", D);
            ly.norm1_w = T1f(p + ".norm1.weight", D);
            ly.norm1_b = T1f(p + ".norm1.bias", D);
            // cross-attention
            ly.ca_q_w = T2(p + ".ca.in_proj_weight", D, 3 * D);
            ly.ca_q_b = T1f(p + ".ca.in_proj_bias", 3 * D);
            ly.ca_kv_w = nullptr;  // fused in_proj for MHA
            ly.ca_out_w = T2(p + ".ca.out_proj.weight", D, D);
            ly.ca_out_b = T1f(p + ".ca.out_proj.bias", D);
            ly.norm2_w = T1f(p + ".norm2.weight", D);
            ly.norm2_b = T1f(p + ".norm2.bias", D);
            // FFN
            ly.ffn_fc1_w = T2(p + ".linear1.weight", D, FFN);
            ly.ffn_fc1_b = T1f(p + ".linear1.bias", FFN);
            ly.ffn_fc2_w = T2(p + ".linear2.weight", FFN, D);
            ly.ffn_fc2_b = T1f(p + ".linear2.bias", D);
            ly.norm3_w = T1f(p + ".norm3.weight", D);
            ly.norm3_b = T1f(p + ".norm3.bias", D);
        }

        // ── DETR decoder ─────────────────────────────────────────────────────
        model.ddec.layers.resize(hp.ddec_layers);
        model.ddec.query_embed = T2f("ddec.query_embed.weight", D, NQ);
        model.ddec.presence_token = T2f("ddec.presence_token.weight", D, 1);

        // Reference points, norms, bbox embed, ref_point_head, boxRPB,
        // presence_head These use the exact checkpoint names after renaming
        tensors["ddec.reference_points.weight"] =
                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, NQ);
        ggml_set_name(tensors["ddec.reference_points.weight"],
                      "ddec.reference_points.weight");
        tensors["ddec.norm.weight"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_set_name(tensors["ddec.norm.weight"], "ddec.norm.weight");
        tensors["ddec.norm.bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_set_name(tensors["ddec.norm.bias"], "ddec.norm.bias");

        // bbox_embed MLP (3 layers: 256→256→256→4)
        for (int j = 0; j < 3; ++j) {
            int out = (j == 2) ? 4 : D;
            auto bp = "ddec.bbox_embed.layers." + std::to_string(j);
            tensors[bp + ".weight"] = ggml_new_tensor_2d(ctx, WTYPE, D, out);
            ggml_set_name(tensors[bp + ".weight"], (bp + ".weight").c_str());
            tensors[bp + ".bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
            ggml_set_name(tensors[bp + ".bias"], (bp + ".bias").c_str());
        }

        // ref_point_head MLP (2 layers: 512→256→256)
        tensors["ddec.ref_point_head.layers.0.weight"] =
                ggml_new_tensor_2d(ctx, WTYPE, 512, D);
        tensors["ddec.ref_point_head.layers.0.bias"] =
                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        tensors["ddec.ref_point_head.layers.1.weight"] =
                ggml_new_tensor_2d(ctx, WTYPE, D, D);
        tensors["ddec.ref_point_head.layers.1.bias"] =
                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        for (auto& kv :
             std::vector<std::string>{"ddec.ref_point_head.layers.0.weight",
                                      "ddec.ref_point_head.layers.0.bias",
                                      "ddec.ref_point_head.layers.1.weight",
                                      "ddec.ref_point_head.layers.1.bias"})
            ggml_set_name(tensors[kv], kv.c_str());

        // boxRPB MLPs (x and y, each 2 layers)
        for (const auto& axis : {"x", "y"}) {
            auto bp = std::string("ddec.boxRPB_embed_") + axis;
            tensors[bp + ".layers.0.weight"] = ggml_new_tensor_2d(
                    ctx, (2 % WBLK == 0) ? WTYPE : GGML_TYPE_F32, 2, D);
            tensors[bp + ".layers.0.bias"] =
                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            tensors[bp + ".layers.1.weight"] =
                    ggml_new_tensor_2d(ctx, WTYPE, D, hp.ddec_heads);
            tensors[bp + ".layers.1.bias"] =
                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.ddec_heads);
            for (int j = 0; j < 2; ++j) {
                auto l = bp + ".layers." + std::to_string(j);
                ggml_set_name(tensors[l + ".weight"], (l + ".weight").c_str());
                ggml_set_name(tensors[l + ".bias"], (l + ".bias").c_str());
            }
        }

        // presence_token_head MLP (3 layers: 256→256→256→1)
        for (int j = 0; j < 3; ++j) {
            int out = (j == 2) ? 1 : D;
            auto bp = "ddec.presence_token_head.layers." + std::to_string(j);
            tensors[bp + ".weight"] = ggml_new_tensor_2d(ctx, WTYPE, D, out);
            ggml_set_name(tensors[bp + ".weight"], (bp + ".weight").c_str());
            tensors[bp + ".bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
            ggml_set_name(tensors[bp + ".bias"], (bp + ".bias").c_str());
        }
        tensors["ddec.presence_token_out_norm.weight"] =
                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        tensors["ddec.presence_token_out_norm.bias"] =
                ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_set_name(tensors["ddec.presence_token_out_norm.weight"],
                      "ddec.presence_token_out_norm.weight");
        ggml_set_name(tensors["ddec.presence_token_out_norm.bias"],
                      "ddec.presence_token_out_norm.bias");

        // DETR decoder layers
        for (int i = 0; i < hp.ddec_layers; ++i) {
            auto& ly = model.ddec.layers[i];
            auto p = "ddec.layers." + std::to_string(i);
            ly.sa_in_proj_w = T2(p + ".sa.in_proj_weight", D, 3 * D);
            ly.sa_in_proj_b = T1f(p + ".sa.in_proj_bias", 3 * D);
            ly.sa_out_proj_w = T2(p + ".sa.out_proj.weight", D, D);
            ly.sa_out_proj_b = T1f(p + ".sa.out_proj.bias", D);
            ly.norm1_w = T1f(p + ".norm1.weight", D);
            ly.norm1_b = T1f(p + ".norm1.bias", D);

            ly.ca_q_w = T2(p + ".ca.in_proj_weight", D, 3 * D);
            ly.ca_q_b = T1f(p + ".ca.in_proj_bias", 3 * D);
            ly.ca_out_w = T2(p + ".ca.out_proj.weight", D, D);
            ly.ca_out_b = T1f(p + ".ca.out_proj.bias", D);
            ly.norm2_w = T1f(p + ".norm2.weight", D);
            ly.norm2_b = T1f(p + ".norm2.bias", D);

            ly.ca_text_q_w = T2(p + ".ca_text.in_proj_weight", D, 3 * D);
            ly.ca_text_q_b = T1f(p + ".ca_text.in_proj_bias", 3 * D);
            ly.ca_text_out_w = T2(p + ".ca_text.out_proj.weight", D, D);
            ly.ca_text_out_b = T1f(p + ".ca_text.out_proj.bias", D);
            ly.norm3_w = T1f(p + ".norm_ca_text.weight", D);
            ly.norm3_b = T1f(p + ".norm_ca_text.bias", D);

            ly.ffn_fc1_w = T2(p + ".linear1.weight", D, FFN);
            ly.ffn_fc1_b = T1f(p + ".linear1.bias", FFN);
            ly.ffn_fc2_w = T2(p + ".linear2.weight", FFN, D);
            ly.ffn_fc2_b = T1f(p + ".linear2.bias", D);
            ly.norm4_w = T1f(p + ".norm3.weight", D);
            ly.norm4_b = T1f(p + ".norm3.bias", D);
        }

        // ── DotProductScoring ────────────────────────────────────────────────
        reg("scoring.prompt_proj.weight", D, D);
        reg1("scoring.prompt_proj.bias", D);
        reg("scoring.hs_proj.weight", D, D);
        reg1("scoring.hs_proj.bias", D);
        reg("scoring.prompt_mlp.layers.0.weight", D, FFN);
        reg1("scoring.prompt_mlp.layers.0.bias", FFN);
        reg("scoring.prompt_mlp.layers.1.weight", FFN, D);
        reg1("scoring.prompt_mlp.layers.1.bias", D);
        reg1("scoring.prompt_mlp.out_norm.weight", D);
        reg1("scoring.prompt_mlp.out_norm.bias", D);

        // ── Geometry encoder
        // ───────────────────────────────────────────────────
        model.geom_enc.layers.resize(hp.geom_layers);

        // Direct projections
        model.geom_enc.point_proj_w =
                T2("geom.points_direct_project.weight", 2, D);
        model.geom_enc.point_proj_b = T1f("geom.points_direct_project.bias", D);
        model.geom_enc.box_proj_w =
                T2("geom.boxes_direct_project.weight", 4, D);
        model.geom_enc.box_proj_b = T1f("geom.boxes_direct_project.bias", D);
        // Pooling projections
        model.geom_enc.point_pool_proj_w =
                T2("geom.points_pool_project.weight", D, D);
        model.geom_enc.point_pool_proj_b =
                T1f("geom.points_pool_project.bias", D);
        model.geom_enc.box_pool_proj_w =
                T4("geom.boxes_pool_project.weight", 7, 7, D, D);
        model.geom_enc.box_pool_proj_b = T1f("geom.boxes_pool_project.bias", D);
        // Positional encoding projections
        model.geom_enc.point_pos_proj_w =
                T2("geom.points_pos_enc_project.weight", D, D);
        model.geom_enc.point_pos_proj_b =
                T1f("geom.points_pos_enc_project.bias", D);
        model.geom_enc.box_pos_proj_w =
                T2("geom.boxes_pos_enc_project.weight", 258, D);
        model.geom_enc.box_pos_proj_b =
                T1f("geom.boxes_pos_enc_project.bias", D);
        // Label and CLS
        model.geom_enc.type_embed = T2f("geom.label_embed.weight", D, 2);
        model.geom_enc.cls_token = T2f("geom.cls_embed.weight", D, 1);
        // Final projection + norms
        model.geom_enc.post_proj_w = T2("geom.final_proj.weight", D, D);
        model.geom_enc.post_proj_b = T1f("geom.final_proj.bias", D);
        model.geom_enc.norm_w = T1f("geom.norm.weight", D);
        model.geom_enc.norm_b = T1f("geom.norm.bias", D);
        model.geom_enc.encode_norm_w = T1f("geom.encode_norm.weight", D);
        model.geom_enc.encode_norm_b = T1f("geom.encode_norm.bias", D);
        model.geom_enc.img_pre_norm_w = T1f("geom.img_pre_norm.weight", D);
        model.geom_enc.img_pre_norm_b = T1f("geom.img_pre_norm.bias", D);

        for (int i = 0; i < hp.geom_layers; ++i) {
            auto& ly = model.geom_enc.layers[i];
            auto p = "geom.layers." + std::to_string(i);
            ly.sa_in_proj_w = T2(p + ".sa.in_proj_weight", D, 3 * D);
            ly.sa_in_proj_b = T1f(p + ".sa.in_proj_bias", 3 * D);
            ly.sa_out_proj_w = T2(p + ".sa.out_proj.weight", D, D);
            ly.sa_out_proj_b = T1f(p + ".sa.out_proj.bias", D);
            ly.norm1_w = T1f(p + ".norm1.weight", D);
            ly.norm1_b = T1f(p + ".norm1.bias", D);
            ly.ca_q_w = T2(p + ".ca.in_proj_weight", D, 3 * D);
            ly.ca_q_b = T1f(p + ".ca.in_proj_bias", 3 * D);
            ly.ca_out_w = T2(p + ".ca.out_proj.weight", D, D);
            ly.ca_out_b = T1f(p + ".ca.out_proj.bias", D);
            ly.norm2_w = T1f(p + ".norm2.weight", D);
            ly.norm2_b = T1f(p + ".norm2.bias", D);
            ly.ffn_fc1_w = T2(p + ".linear1.weight", D, FFN);
            ly.ffn_fc1_b = T1f(p + ".linear1.bias", FFN);
            ly.ffn_fc2_w = T2(p + ".linear2.weight", FFN, D);
            ly.ffn_fc2_b = T1f(p + ".linear2.bias", D);
            ly.norm3_w = T1f(p + ".norm3.weight", D);
            ly.norm3_b = T1f(p + ".norm3.bias", D);
        }

        // ── Segmentation head ────────────────────────────────────────────────
        // Pixel decoder (3 conv layers + norms)
        for (int i = 0; i < 3; ++i) {
            auto si = std::to_string(i);
            model.seg_head.up_conv_w[i] =
                    T4("seg.pixel_decoder.conv_layers." + si + ".weight", 3, 3,
                       D, D);
            model.seg_head.up_conv_b[i] =
                    T1f("seg.pixel_decoder.conv_layers." + si + ".bias", D);
            model.seg_head.up_norm_w[i] =
                    T1f("seg.pixel_decoder.norms." + si + ".weight", D);
            model.seg_head.up_norm_b[i] =
                    T1f("seg.pixel_decoder.norms." + si + ".bias", D);
        }

        // Mask predictor (3-layer MLP: 256→256→256→256)
        for (int j = 0; j < 3; ++j) {
            auto bp =
                    "seg.mask_predictor.mask_embed.layers." + std::to_string(j);
            model.seg_head.mask_embed_w =
                    T2(bp + ".weight", D, D);  // overwritten but last one
            model.seg_head.mask_embed_b = T1f(bp + ".bias", D);
        }
        // Re-register properly: all 3 layers with unique names are already in
        // tensors map The struct only has one pointer — use the tensors map at
        // runtime For now, just ensure all 6 tensors are registered (they are
        // via the loop above — each T2/T1f call registers under unique names)

        // Cross-attention to prompt
        model.seg_head.ca_prompt_q_w =
                T2("seg.cross_attend_prompt.in_proj_weight", D, 3 * D);
        model.seg_head.ca_prompt_q_b =
                T1f("seg.cross_attend_prompt.in_proj_bias", 3 * D);
        model.seg_head.ca_prompt_out_w =
                T2("seg.cross_attend_prompt.out_proj.weight", D, D);
        model.seg_head.ca_prompt_out_b =
                T1f("seg.cross_attend_prompt.out_proj.bias", D);

        // Cross-attn norm
        reg1("seg.cross_attn_norm.weight", D);
        reg1("seg.cross_attn_norm.bias", D);

        // Instance and semantic seg heads (Conv 1x1)
        reg4("seg.instance_seg_head.weight", 1, 1, D, D);
        reg1("seg.instance_seg_head.bias", D);
        reg4("seg.semantic_seg_head.weight", 1, 1, D, 1);
        reg1("seg.semantic_seg_head.bias", 1);

    }  // end if (!hp.visual_only) — detector-only tensors

    // ── SAM prompt encoder ───────────────────────────────────────────────
    model.sam_pe.pe_gaussian = T2f("sam_pe.pe_gaussian", 2, 128);
    for (int i = 0; i < 4; ++i)
        model.sam_pe.point_embed[i] =
                T2f("sam_pe.point_embeddings." + std::to_string(i) + ".weight",
                    D, 1);
    model.sam_pe.not_a_point_embed =
            T2f("sam_pe.not_a_point_embed.weight", D, 1);
    model.sam_pe.no_mask_embed = T2f("sam_pe.no_mask_embed.weight", D, 1);

    // mask_downscaling: sequential with numeric indices
    model.sam_pe.mask_ds_conv_w[0] = T4("sam_pe.mask_ds.0.weight", 2, 2, 1, 4);
    model.sam_pe.mask_ds_conv_b[0] = T1f("sam_pe.mask_ds.0.bias", 4);
    model.sam_pe.mask_ds_norm_w[0] = T1f("sam_pe.mask_ds.1.weight", 4);
    model.sam_pe.mask_ds_norm_b[0] = T1f("sam_pe.mask_ds.1.bias", 4);
    model.sam_pe.mask_ds_conv_w[1] = T4("sam_pe.mask_ds.3.weight", 2, 2, 4, 16);
    model.sam_pe.mask_ds_conv_b[1] = T1f("sam_pe.mask_ds.3.bias", 16);
    model.sam_pe.mask_ds_norm_w[1] = T1f("sam_pe.mask_ds.4.weight", 16);
    model.sam_pe.mask_ds_norm_b[1] = T1f("sam_pe.mask_ds.4.bias", 16);
    model.sam_pe.mask_ds_conv_w[2] = T4("sam_pe.mask_ds.6.weight", 1, 1, 16, D);
    model.sam_pe.mask_ds_conv_b[2] = T1f("sam_pe.mask_ds.6.bias", D);

    // ── SAM mask decoder ─────────────────────────────────────────────────
    model.sam_dec.iou_token = T2f("sam_dec.iou_token.weight", D, 1);
    model.sam_dec.mask_tokens = T2f("sam_dec.mask_tokens.weight", D, 4);
    model.sam_dec.obj_score_token = T2f("sam_dec.obj_score_token.weight", D, 1);

    model.sam_dec.twoway_blocks.resize(hp.sam_dec_depth);
    for (int i = 0; i < hp.sam_dec_depth; ++i) {
        auto& blk = model.sam_dec.twoway_blocks[i];
        auto p = "sam_dec.twoway." + std::to_string(i);

        auto reg_attn = [&](sam3_sam_attn& a, const std::string& pfx,
                            int in_dim, int out_dim) {
            a.q_w = T2(pfx + ".q_proj.weight", in_dim, out_dim);
            a.q_b = T1f(pfx + ".q_proj.bias", out_dim);
            a.k_w = T2(pfx + ".k_proj.weight", in_dim, out_dim);
            a.k_b = T1f(pfx + ".k_proj.bias", out_dim);
            a.v_w = T2(pfx + ".v_proj.weight", in_dim, out_dim);
            a.v_b = T1f(pfx + ".v_proj.bias", out_dim);
            a.out_w = T2(pfx + ".out_proj.weight", out_dim, in_dim);
            a.out_b = T1f(pfx + ".out_proj.bias", in_dim);
        };

        reg_attn(blk.self_attn, p + ".sa", D, D);
        reg_attn(blk.ca_tok2img, p + ".cross_attn_token_to_image", D, 128);
        reg_attn(blk.ca_img2tok, p + ".cross_attn_image_to_token", D, 128);

        blk.norm1_w = T1f(p + ".norm1.weight", D);
        blk.norm1_b = T1f(p + ".norm1.bias", D);
        blk.norm2_w = T1f(p + ".norm2.weight", D);
        blk.norm2_b = T1f(p + ".norm2.bias", D);
        blk.norm3_w = T1f(p + ".norm3.weight", D);
        blk.norm3_b = T1f(p + ".norm3.bias", D);
        blk.norm4_w = T1f(p + ".norm4.weight", D);
        blk.norm4_b = T1f(p + ".norm4.bias", D);

        blk.mlp_fc1_w = T2(p + ".mlp.lin1.weight", D, FFN);
        blk.mlp_fc1_b = T1f(p + ".mlp.lin1.bias", FFN);
        blk.mlp_fc2_w = T2(p + ".mlp.lin2.weight", FFN, D);
        blk.mlp_fc2_b = T1f(p + ".mlp.lin2.bias", D);
    }

    // final attention
    auto reg_sam_attn = [&](sam3_sam_attn& a, const std::string& pfx,
                            int in_dim, int out_dim) {
        a.q_w = T2(pfx + ".q_proj.weight", in_dim, out_dim);
        a.q_b = T1f(pfx + ".q_proj.bias", out_dim);
        a.k_w = T2(pfx + ".k_proj.weight", in_dim, out_dim);
        a.k_b = T1f(pfx + ".k_proj.bias", out_dim);
        a.v_w = T2(pfx + ".v_proj.weight", in_dim, out_dim);
        a.v_b = T1f(pfx + ".v_proj.bias", out_dim);
        a.out_w = T2(pfx + ".out_proj.weight", out_dim, in_dim);
        a.out_b = T1f(pfx + ".out_proj.bias", in_dim);
    };
    reg_sam_attn(model.sam_dec.final_attn, "sam_dec.final_attn", D, 128);
    model.sam_dec.final_norm_w = T1f("sam_dec.final_norm.weight", D);
    model.sam_dec.final_norm_b = T1f("sam_dec.final_norm.bias", D);

    // upscaling
    model.sam_dec.up1_w = T4("sam_dec.upscale.0.weight", 2, 2, 64, D);
    model.sam_dec.up1_b = T1f("sam_dec.upscale.0.bias", 64);
    model.sam_dec.up1_norm_w = T1f("sam_dec.upscale.1.weight", 64);
    model.sam_dec.up1_norm_b = T1f("sam_dec.upscale.1.bias", 64);
    model.sam_dec.up2_w = T4("sam_dec.upscale.3.weight", 2, 2, 32, 64);
    model.sam_dec.up2_b = T1f("sam_dec.upscale.3.bias", 32);

    // high-res feature convolutions
    model.sam_dec.conv_s0_w = T4("sam_dec.conv_s0.weight", 1, 1, D, 32);
    model.sam_dec.conv_s0_b = T1f("sam_dec.conv_s0.bias", 32);
    model.sam_dec.conv_s1_w = T4("sam_dec.conv_s1.weight", 1, 1, D, 64);
    model.sam_dec.conv_s1_b = T1f("sam_dec.conv_s1.bias", 64);

    // hypernetwork MLPs (4 × 3 layers: 256→256→256→32)
    for (int m = 0; m < 4; ++m) {
        for (int j = 0; j < 3; ++j) {
            int in_d = D, out_d = (j == 2) ? 32 : D;
            auto bp = "sam_dec.hyper." + std::to_string(m) + ".layers." +
                      std::to_string(j);
            model.sam_dec.hyper_w[m][j] = T2(bp + ".weight", in_d, out_d);
            model.sam_dec.hyper_b[m][j] = T1f(bp + ".bias", out_d);
        }
    }

    // IoU prediction head (3 layers: 256→256→256→4)
    for (int j = 0; j < 3; ++j) {
        int out_d = (j == 2) ? 4 : D;
        auto bp = "sam_dec.iou_prediction_head.layers." + std::to_string(j);
        model.sam_dec.iou_head_w[j] = T2(bp + ".weight", D, out_d);
        model.sam_dec.iou_head_b[j] = T1f(bp + ".bias", out_d);
    }

    // object score head (3 layers: 256→256→256→1)
    for (int j = 0; j < 3; ++j) {
        int out_d = (j == 2) ? 1 : D;
        auto bp = "sam_dec.pred_obj_score_head.layers." + std::to_string(j);
        model.sam_dec.obj_head_w[j] = T2(bp + ".weight", D, out_d);
        model.sam_dec.obj_head_b[j] = T1f(bp + ".bias", out_d);
    }

    // ── Memory encoder ───────────────────────────────────────────────────
    // mask_downsampler: sequential encoder.{0,1,3,4,6,7,9,10,12}
    int ds_channels[] = {1, 4, 16, 64, 256};
    int ds_indices[] = {0, 3, 6, 9, 12};
    int norm_indices[] = {1, 4, 7, 10};
    for (int s = 0; s < 4; ++s) {
        auto si = std::to_string(ds_indices[s]);
        model.mem_enc.ds_conv_w[s] = T4("mem_enc.ds." + si + ".weight", 3, 3,
                                        ds_channels[s], ds_channels[s + 1]);
        model.mem_enc.ds_conv_b[s] =
                T1f("mem_enc.ds." + si + ".bias", ds_channels[s + 1]);
        auto ni = std::to_string(norm_indices[s]);
        model.mem_enc.ds_norm_w[s] =
                T1f("mem_enc.ds." + ni + ".weight", ds_channels[s + 1]);
        model.mem_enc.ds_norm_b[s] =
                T1f("mem_enc.ds." + ni + ".bias", ds_channels[s + 1]);
    }
    model.mem_enc.ds_conv_w[4] = T4("mem_enc.ds.12.weight", 1, 1, D, D);
    model.mem_enc.ds_conv_b[4] = T1f("mem_enc.ds.12.bias", D);

    model.mem_enc.pix_proj_w = T4("mem_enc.pix_feat_proj.weight", 1, 1, D, D);
    model.mem_enc.pix_proj_b = T1f("mem_enc.pix_feat_proj.bias", D);

    // fuser CXBlocks
    for (int i = 0; i < 2; ++i) {
        auto p = "mem_enc.fuser." + std::to_string(i);
        model.mem_enc.fuser_dw_w[i] =
                T4(p + ".dwconv.weight", 7, 7, 1, D);  // groups=256
        model.mem_enc.fuser_dw_b[i] = T1f(p + ".dwconv.bias", D);
        model.mem_enc.fuser_norm_w[i] = T1f(p + ".norm.weight", D);
        model.mem_enc.fuser_norm_b[i] = T1f(p + ".norm.bias", D);
        model.mem_enc.fuser_fc1_w[i] = T2(p + ".pwconv1.weight", D, 1024);
        model.mem_enc.fuser_fc1_b[i] = T1f(p + ".pwconv1.bias", 1024);
        model.mem_enc.fuser_fc2_w[i] = T2(p + ".pwconv2.weight", 1024, D);
        model.mem_enc.fuser_fc2_b[i] = T1f(p + ".pwconv2.bias", D);
        model.mem_enc.fuser_gamma[i] = T1f(p + ".gamma", D);
    }

    model.mem_enc.out_proj_w = T4("mem_enc.out_proj.weight", 1, 1, D, MD);
    model.mem_enc.out_proj_b = T1f("mem_enc.out_proj.bias", MD);

    // temporal pos encodings
    model.mem_enc.tpos[0] = T4f("mem_enc.tpos_enc", MD, 1, 1, hp.num_maskmem);

    // ── Memory attention ─────────────────────────────────────────────────
    model.mem_attn.layers.resize(hp.mem_attn_layers);
    model.mem_attn_norm_w = reg1("mem_attn.norm.weight", D);
    model.mem_attn_norm_b = reg1("mem_attn.norm.bias", D);

    for (int i = 0; i < hp.mem_attn_layers; ++i) {
        auto& ly = model.mem_attn.layers[i];
        auto p = "mem_attn.layers." + std::to_string(i);
        // self-attention (RoPE, 1 head, 256-dim)
        ly.sa_q_w = T2(p + ".sa.q_proj.weight", D, D);
        ly.sa_q_b = T1f(p + ".sa.q_proj.bias", D);
        ly.sa_k_w = T2(p + ".sa.k_proj.weight", D, D);
        ly.sa_k_b = T1f(p + ".sa.k_proj.bias", D);
        ly.sa_v_w = T2(p + ".sa.v_proj.weight", D, D);
        ly.sa_v_b = T1f(p + ".sa.v_proj.bias", D);
        ly.sa_out_w = T2(p + ".sa.out_proj.weight", D, D);
        ly.sa_out_b = T1f(p + ".sa.out_proj.bias", D);
        ly.norm1_w = T1f(p + ".norm1.weight", D);
        ly.norm1_b = T1f(p + ".norm1.bias", D);
        // cross-attention (kv_in_dim=64) — renamed from cross_attn_image → ca
        ly.ca_q_w = T2(p + ".ca.q_proj.weight", D, D);
        ly.ca_q_b = T1f(p + ".ca.q_proj.bias", D);
        ly.ca_k_w = T2(p + ".ca.k_proj.weight", MD, D);
        ly.ca_k_b = T1f(p + ".ca.k_proj.bias", D);
        ly.ca_v_w = T2(p + ".ca.v_proj.weight", MD, D);
        ly.ca_v_b = T1f(p + ".ca.v_proj.bias", D);
        ly.ca_out_w = T2(p + ".ca.out_proj.weight", D, D);
        ly.ca_out_b = T1f(p + ".ca.out_proj.bias", D);
        ly.norm2_w = T1f(p + ".norm2.weight", D);
        ly.norm2_b = T1f(p + ".norm2.bias", D);
        // FFN
        ly.ffn_fc1_w = T2(p + ".linear1.weight", D, FFN);
        ly.ffn_fc1_b = T1f(p + ".linear1.bias", FFN);
        ly.ffn_fc2_w = T2(p + ".linear2.weight", FFN, D);
        ly.ffn_fc2_b = T1f(p + ".linear2.bias", D);
        ly.norm3_w = T1f(p + ".norm3.weight", D);
        ly.norm3_b = T1f(p + ".norm3.bias", D);
    }

    // ── Object pointer projection ────────────────────────────────────────
    for (int j = 0; j < 3; ++j) {
        auto bp = "obj_ptr_proj.layers." + std::to_string(j);
        model.obj_ptr_proj_w[j] = T2(bp + ".weight", D, D);
        model.obj_ptr_proj_b[j] = T1f(bp + ".bias", D);
    }
    model.no_obj_ptr = T2f("no_obj_ptr", D, 1);
    model.obj_ptr_tpos_w = T2("obj_ptr_tpos_proj.weight", D, MD);
    model.obj_ptr_tpos_b = T1f("obj_ptr_tpos_proj.bias", MD);

    // standalone tracker parameters
    model.no_mem_embed = T3f("no_mem_embed", D, 1, 1);
    model.no_mem_pos_enc = T3f("no_mem_pos_enc", D, 1, 1);
    model.no_obj_embed_spatial = T2f("no_obj_embed_spatial", MD, 1);
    T4f("trk_mask_ds.weight", 4, 4, 1, 1);
    T1f("trk_mask_ds.bias", 1);
}

// SAM-HQ preserves each source encoder's floating or dynamic-quantized
// projections and reuses the shared SAM prompt/two-way decoder.
// RepViT-M1 feature indices in the pinned 2023-12-13 EdgeSAM export.
static bool edge_sam_downsample(int feature) {
    return feature == 4 || feature == 8 || feature == 24;
}

static bool edge_sam_squeeze_excite(int feature) {
    return feature == 1 || feature == 5 || feature == 25 ||
           (feature >= 9 && feature <= 21 && feature % 2);
}

static bool samhq_register_tensors(sam3_model& model, ggml_context* source) {
    for (auto* t = ggml_get_first_tensor(source); t;
         t = ggml_get_next_tensor(source, t)) {
        if (t->type != GGML_TYPE_F32) return false;
        auto* copy = ggml_dup_tensor(model.ctx, t);
        ggml_set_name(copy, t->name);
        model.tensors.emplace(t->name, copy);
    }
    bool valid = true;
    auto get = [&](const std::string& name,
                   std::initializer_list<int64_t> shape) -> ggml_tensor* {
        const auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            AICORE_LOG_ERROR("[sam3] ", "missing SAM ViT tensor: %s\n",
                             name.c_str());
            valid = false;
            return nullptr;
        }
        int axis = 0;
        for (auto n : shape) valid &= it->second->ne[axis++] == n;
        for (; axis < 4; ++axis) valid &= it->second->ne[axis] == 1;
        return it->second;
    };
    auto linear = [&](const std::string& base, int in, int out) {
        get(base + ".weight", {in, out});
        get(base + ".bias", {out});
    };
    auto norm = [&](const std::string& base, int width) {
        get(base + ".weight", {width});
        get(base + ".bias", {width});
    };
    const auto& hp = model.hparams;
    const int width = hp.vit_embed_dim, head_dim = hp.vit_head_dim();
    const bool quantized =
            model.tensors.count("image_encoder.patch_embed.proj.scale");
    const bool decoder_quantized = model.tensors.count(
            "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix."
            "scale");
    int encoder_scales = 0, decoder_scales = 0, prompt_scales = 0;
    for (const auto& entry : model.tensors)
        if (entry.first.size() >= 6 &&
            entry.first.compare(entry.first.size() - 6, 6, ".scale") == 0) {
            if (entry.first.compare(0, 14, "image_encoder.") == 0)
                ++encoder_scales;
            else if (entry.first.compare(0, 13, "mask_decoder.") == 0)
                ++decoder_scales;
            else
                ++prompt_scales;
        }
    valid &= encoder_scales == (quantized ? hp.vit_depth * 4 + 3 : 0);
    valid &= decoder_scales == (decoder_quantized ? 47 : 0);
    valid &= prompt_scales == (decoder_quantized ? 1 : 0);
    valid &= !decoder_quantized || hp.model_type == SAM3_MODEL_SAM;
    if (hp.is_efficientvit()) {
        int index = 0;
        auto conv = [&](int kernel, int in, int out, bool bias = true) {
            const auto base =
                    "image_encoder.efficientvit." + std::to_string(index++);
            get(base + ".weight", {kernel, kernel, in, out});
            if (bias) get(base + ".bias", {out});
        };
        auto mbconv = [&](int in, int expanded, int out) {
            conv(1, in, expanded);
            conv(3, 1, expanded);
            conv(1, expanded, out);
        };
        conv(3, 3, 32);
        conv(3, 32, 32);
        conv(3, 32, 32);
        for (int in : {32, 64}) {
            conv(3, in, in * 16);
            conv(1, in * 16, in * 2);
            conv(3, in * 2, in * 8);
            conv(1, in * 8, in * 2);
        }
        mbconv(128, 2048, 256);
        const int depth = 4 + hp.efficientvit_variant * 2;
        for (int block = 0; block < depth; ++block) mbconv(256, 1024, 256);
        mbconv(256, 6144, 512);
        for (int block = 0; block < depth; ++block) {
            conv(1, 512, 1536, false);
            conv(5, 1, 1536, false);
            conv(1, 32, 1536, false);
            conv(1, 1024, 512);
            mbconv(512, 3072, 512);
        }
        for (int in : {512, 256, 128}) conv(1, in, 256);
        for (int block = 0; block < 4 + hp.efficientvit_variant * 4; ++block) {
            conv(3, 256, 256);
            conv(1, 256, 256);
        }
        conv(1, 256, 256);
        norm("image_encoder.efficientvit.norm", 256);
        valid &= index == (hp.efficientvit_variant ? 97 : 69);
    } else if (hp.is_edge_sam()) {
        int index = 0;
        auto conv = [&](int kernel, int in, int out) {
            const auto base = "image_encoder.repvit." + std::to_string(index++);
            get(base + ".weight", {kernel, kernel, in, out});
            if (index <= 126) get(base + ".bias", {out});
        };
        conv(3, 3, 24);
        conv(3, 24, 48);
        int channels = 48;
        for (int feature = 1; feature <= 26; ++feature) {
            conv(3, 1, channels);
            if (edge_sam_downsample(feature)) {
                conv(1, channels, channels * 2);
                channels *= 2;
            } else {
                conv(1, 1, channels);
                if (edge_sam_squeeze_excite(feature)) {
                    const int squeeze = feature == 1 ? 16 : channels / 4;
                    conv(1, channels, squeeze);
                    conv(1, squeeze, channels);
                }
            }
            conv(1, channels, channels * 2);
            conv(1, channels * 2, channels);
        }
        conv(1, 192, 256);
        conv(1, 384, 256);
        valid &= index == 128;
    } else if (hp.tiny_vit) {
        auto conv = [&](const std::string& base, int kernel, int in, int out) {
            get(base + ".weight", {kernel, kernel, in, out});
            get(base + ".bias", {out});
        };
        conv("image_encoder.patch_embed.seq.0", 3, 3, 32);
        conv("image_encoder.patch_embed.seq.2", 3, 32, 64);
        for (int block = 0; block < 2; ++block) {
            const auto base =
                    "image_encoder.layers.0.blocks." + std::to_string(block);
            conv(base + ".conv1", 1, 64, 256);
            conv(base + ".conv2", 3, 1, 256);
            conv(base + ".conv3", 1, 256, 64);
        }
        const int widths[] = {64, 128, 160, 320};
        const int depths[] = {2, 2, 6, 2};
        for (int stage = 0; stage < 4; ++stage) {
            const auto layer = "image_encoder.layers." + std::to_string(stage);
            const int channels = widths[stage];
            if (stage) {
                const int window = stage == 2 ? 14 : 7;
                for (int block = 0; block < depths[stage]; ++block) {
                    const auto base =
                            layer + ".blocks." + std::to_string(block);
                    norm(base + ".attn.norm", channels);
                    linear(base + ".attn.qkv", channels, channels * 3);
                    linear(base + ".attn.proj", channels, channels);
                    get(base + ".attn.bias",
                        {window * window, window * window, channels / 32});
                    conv(base + ".local_conv", 3, 1, channels);
                    norm(base + ".mlp.norm", channels);
                    linear(base + ".mlp.fc1", channels, channels * 4);
                    linear(base + ".mlp.fc2", channels * 4, channels);
                }
            }
            if (stage < 3) {
                conv(layer + ".downsample.conv1", 1, channels,
                     widths[stage + 1]);
                conv(layer + ".downsample.conv2", 3, 1, widths[stage + 1]);
                conv(layer + ".downsample.conv3", 1, widths[stage + 1],
                     widths[stage + 1]);
            }
        }
    } else {
        get("image_encoder.patch_embed.proj.weight", {16, 16, 3, width});
        get("image_encoder.patch_embed.proj.bias", {width});
        if (quantized) get("image_encoder.patch_embed.proj.scale", {1});
        get("image_encoder.pos_embed", {width, hp.feat_size(), hp.feat_size()});
        for (int i = 0; i < hp.vit_depth; ++i) {
            const std::string base =
                    "image_encoder.blocks." + std::to_string(i);
            norm(base + ".norm1", width);
            norm(base + ".norm2", width);
            linear(base + ".attn.qkv", width, width * 3);
            linear(base + ".attn.proj", width, width);
            linear(base + ".mlp.lin1", width, hp.vit_mlp_dim);
            linear(base + ".mlp.lin2", hp.vit_mlp_dim, width);
            if (quantized)
                for (const char* name :
                     {"attn.qkv", "attn.proj", "mlp.lin1", "mlp.lin2"})
                    get(base + "." + name + ".scale", {1});
            const int n = hp.is_global_attn(i) ? hp.feat_size() * 2 - 1 : 27;
            get(base + ".attn.rel_pos_h", {head_dim, n});
            get(base + ".attn.rel_pos_w", {head_dim, n});
            if (hp.is_med2d()) {
                norm(base + ".Adapter.norm", width);
                get(base + ".Adapter.channel.0.weight", {width, width / 4});
                get(base + ".Adapter.channel.2.weight", {width / 4, width});
                get(base + ".Adapter.spatial.0.weight", {3, 3, width, width});
                get(base + ".Adapter.spatial.2.weight", {4, 4, width, width});
            }
        }
    }
    if (!hp.is_efficientvit()) {
        get("image_encoder.neck.0.weight", {1, 1, width, 256});
        get("image_encoder.neck.2.weight", {3, 3, 256, 256});
        if (quantized)
            for (int i : {0, 2})
                get("image_encoder.neck." + std::to_string(i) + ".scale", {1});
        for (int i : {1, 3})
            norm("image_encoder.neck." + std::to_string(i), 256);
    }

    if (hp.is_geco()) {
        for (const auto& head :
             {std::pair<const char*, int>{"embedding_encoder", 64},
              {"compress_vit_feat", 256}}) {
            const auto base = std::string("mask_decoder.") + head.first;
            const int in = head.second == 64 ? 256 : 1280;
            get(base + ".0.weight", {2, 2, head.second, in});
            get(base + ".0.bias", {head.second});
            norm(base + ".1", head.second);
            get(base + ".3.weight", {2, 2, 32, head.second});
            get(base + ".3.bias", {32});
        }
        const std::string base = "count_decoder.";
        get(base + "prompt_encoder.pe_layer.positional_encoding_gaussian_"
                   "matrix",
            {128, 2});
        linear(base + "shape_or_objectness.0", 2, 64);
        linear(base + "shape_or_objectness.2", 64, 256);
        linear(base + "shape_or_objectness.4", 256, 256);
        auto attention = [&](const std::string& name) {
            for (const char* projection :
                 {"q_proj", "k_proj", "v_proj", "out_proj"})
                linear(name + "." + projection, 256, 256);
        };
        for (int i = 0; i < 3; ++i) {
            const auto name = base + "adapt_features.prototype_attention." +
                              std::to_string(i);
            attention(name + ".cross_attention");
            norm(name + ".norm", 256);
        }
        for (int i = 0; i < 2; ++i) {
            const auto name = base + "adapt_features.image_attention." +
                              std::to_string(i);
            attention(name + ".self_attention");
            attention(name + ".cross_attention");
            norm(name + ".norm1", 256);
            norm(name + ".norm2", 256);
        }
        for (const char* layer : {"upscale.0", "upscale.1", "upscale_hq"}) {
            const auto name = base + "adapt_features." + layer + ".layer.0";
            get(name + ".weight",
                {3, 3, std::string(layer) == "upscale_hq" ? 288 : 256, 256});
            get(name + ".bias", {256});
        }
        linear(base + "class_embed.0", 256, 1);
        for (int i = 0; i < 3; ++i)
            linear(base + "bbox_embed.layers." + std::to_string(i), 256,
                   i == 2 ? 4 : 256);
        return valid;
    }

    auto& pe = model.sam_pe;
    pe.pe_gaussian =
            get("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
                {128, 2});
    if (decoder_quantized) {
        get("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix.scale",
            {1});
        get("prompt_encoder.dense_pe", {256, 64, 64});
    }
    for (int i = 0; i < 4; ++i)
        pe.point_embed[i] = get("prompt_encoder.point_embeddings." +
                                        std::to_string(i) + ".weight",
                                {256});
    pe.not_a_point_embed =
            get("prompt_encoder.not_a_point_embed.weight", {256});
    pe.no_mask_embed = get("prompt_encoder.no_mask_embed.weight", {256});

    auto& dec = model.sam_dec;
    dec.iou_token = get("mask_decoder.iou_token.weight", {256});
    dec.mask_tokens = get("mask_decoder.mask_tokens.weight", {256, 4});
    if (hp.is_samhq()) get("mask_decoder.hf_token.weight", {256});
    auto attn = [&](sam3_sam_attn& a, const std::string& base, int width) {
        a.q_w = get(base + ".q_proj.weight", {256, width});
        a.q_b = get(base + ".q_proj.bias", {width});
        a.k_w = get(base + ".k_proj.weight", {256, width});
        a.k_b = get(base + ".k_proj.bias", {width});
        a.v_w = get(base + ".v_proj.weight", {256, width});
        a.v_b = get(base + ".v_proj.bias", {width});
        a.out_w = get(base + ".out_proj.weight", {width, 256});
        a.out_b = get(base + ".out_proj.bias", {256});
        if (decoder_quantized)
            for (const char* name : {"q_proj", "k_proj", "v_proj", "out_proj"})
                get(base + "." + name + ".scale", {1});
    };
    dec.twoway_blocks.resize(2);
    for (int i = 0; i < 2; ++i) {
        auto& b = dec.twoway_blocks[i];
        const auto base =
                "mask_decoder.transformer.layers." + std::to_string(i);
        attn(b.self_attn, base + ".self_attn", 256);
        attn(b.ca_tok2img, base + ".cross_attn_token_to_image", 128);
        attn(b.ca_img2tok, base + ".cross_attn_image_to_token", 128);
        ggml_tensor** nw[] = {&b.norm1_w, &b.norm2_w, &b.norm3_w, &b.norm4_w};
        ggml_tensor** nb[] = {&b.norm1_b, &b.norm2_b, &b.norm3_b, &b.norm4_b};
        for (int j = 0; j < 4; ++j) {
            const auto n = base + ".norm" + std::to_string(j + 1);
            *nw[j] = get(n + ".weight", {256});
            *nb[j] = get(n + ".bias", {256});
        }
        b.mlp_fc1_w = get(base + ".mlp.lin1.weight", {256, 2048});
        b.mlp_fc1_b = get(base + ".mlp.lin1.bias", {2048});
        b.mlp_fc2_w = get(base + ".mlp.lin2.weight", {2048, 256});
        b.mlp_fc2_b = get(base + ".mlp.lin2.bias", {256});
        if (decoder_quantized)
            for (int j : {1, 2})
                get(base + ".mlp.lin" + std::to_string(j) + ".scale", {1});
    }
    attn(dec.final_attn, "mask_decoder.transformer.final_attn_token_to_image",
         128);
    dec.final_norm_w =
            get("mask_decoder.transformer.norm_final_attn.weight", {256});
    dec.final_norm_b =
            get("mask_decoder.transformer.norm_final_attn.bias", {256});
    dec.up1_w = get("mask_decoder.output_upscaling.0.weight", {2, 2, 64, 256});
    dec.up1_b = get("mask_decoder.output_upscaling.0.bias", {64});
    dec.up1_norm_w = get("mask_decoder.output_upscaling.1.weight", {64});
    dec.up1_norm_b = get("mask_decoder.output_upscaling.1.bias", {64});
    dec.up2_w = get("mask_decoder.output_upscaling.3.weight", {2, 2, 32, 64});
    dec.up2_b = get("mask_decoder.output_upscaling.3.bias", {32});
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j) {
            const auto base = "mask_decoder.output_hypernetworks_mlps." +
                              std::to_string(i) + ".layers." +
                              std::to_string(j);
            const int out = j == 2 ? 32 : 256;
            dec.hyper_w[i][j] = get(base + ".weight", {256, out});
            dec.hyper_b[i][j] = get(base + ".bias", {out});
            if (decoder_quantized) get(base + ".scale", {1});
        }
    for (int j = 0; j < 3; ++j) {
        const auto base =
                "mask_decoder.iou_prediction_head.layers." + std::to_string(j);
        const int out = j == 2 ? 4 : 256;
        dec.iou_head_w[j] = get(base + ".weight", {256, out});
        dec.iou_head_b[j] = get(base + ".bias", {out});
        if (decoder_quantized) get(base + ".scale", {1});
        if (hp.is_samhq())
            linear("mask_decoder.hf_mlp.layers." + std::to_string(j), 256,
                   j == 2 ? 32 : 256);
    }
    if (!hp.is_samhq()) return valid;
    for (const char* name : {"embedding_encoder", "compress_vit_feat"}) {
        const bool vit = std::string(name) == "compress_vit_feat";
        const std::string base = std::string("mask_decoder.") + name;
        const int in = vit ? width : 256, mid = vit ? 256 : 64;
        get(base + ".0.weight", {2, 2, mid, in});
        get(base + ".0.bias", {mid});
        norm(base + ".1", mid);
        get(base + ".3.weight", {2, 2, 32, mid});
        get(base + ".3.bias", {32});
    }
    get("mask_decoder.embedding_maskfeature.0.weight", {3, 3, 32, 64});
    get("mask_decoder.embedding_maskfeature.0.bias", {64});
    norm("mask_decoder.embedding_maskfeature.1", 64);
    get("mask_decoder.embedding_maskfeature.3.weight", {3, 3, 64, 32});
    get("mask_decoder.embedding_maskfeature.3.bias", {32});
    return valid;
}

// Stream tensor data into the registered tensors, converting storage types
// when required. A tensor with no supported conversion path is a hard error.
static bool sam3_load_tensors_from_gguf(const char* path,
                                        struct gguf_context* gguf,
                                        struct ggml_context* gguf_ctx,
                                        sam3_model& model) {
    const int64_t n_tensors = gguf_get_n_tensors(gguf);
    if (n_tensors != (int64_t)model.tensors.size()) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: tensor count mismatch: file has %lld, model "
                         "registered %zu\n",
                         __func__, (long long)n_tensors, model.tensors.size());
        return false;
    }

    FILE* f = ggml_fopen(path, "rb");
    if (!f) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: failed to reopen '%s' for tensor data\n",
                         __func__, path);
        return false;
    }
    const size_t data_offset = gguf_get_data_offset(gguf);

    int n_loaded = 0;
    for (auto& kv : model.tensors) {
        const std::string& name = kv.first;
        auto* tensor = kv.second;

        // Look up the file tensor — every registered tensor must exist in the
        // file
        struct ggml_tensor* src = ggml_get_tensor(gguf_ctx, name.c_str());
        if (!src) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: tensor '%s' not found in GGUF file\n",
                             __func__, name.c_str());
            fclose(f);
            return false;
        }
        // Resolve the tensor's offset within the GGUF data section.
        const int64_t src_id = gguf_find_tensor(gguf, name.c_str());
        if (src_id < 0) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: tensor '%s' not found in GGUF info\n",
                             __func__, name.c_str());
            fclose(f);
            return false;
        }
        const size_t src_offset = gguf_get_tensor_offset(gguf, src_id);
        // Element-count check: legacy .ggml files never validated per-dim
        // shapes (e.g. sam_pe.pe_gaussian is stored [128,2] while registered
        // as [2,128] — same element count, same flattened layout), so enforce
        // element-count equality, not per-dim equality.
        int64_t src_n_el = 1, dst_n_el = 1;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            src_n_el *= src->ne[i];
            dst_n_el *= tensor->ne[i];
        }
        if (src_n_el != dst_n_el) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: element-count mismatch for '%s' (file=%lld, "
                             "registered=%lld)\n",
                             __func__, name.c_str(), (long long)src_n_el,
                             (long long)dst_n_el);
            fclose(f);
            return false;
        }

        // Read the blob at data_offset + tensor->offset and upload to backend.
        // Convert when the file type differs from the registered type
        // (registered type wins), otherwise copy verbatim.
        const size_t nbytes = ggml_nbytes(src);
        int64_t n_el = 1;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) n_el *= src->ne[i];
        std::vector<char> buf(nbytes);
        if (!cloudViewer::utility::filesystem::FSeek(
                    f, data_offset + src_offset) ||
            fread(buf.data(), 1, nbytes, f) != nbytes) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: failed to read tensor '%s' at offset %zu\n",
                             __func__, name.c_str(), data_offset + src_offset);
            fclose(f);
            return false;
        }

        if (src->type == tensor->type) {
            ggml_backend_tensor_set(tensor, buf.data(), 0, nbytes);
        } else if (src->type == GGML_TYPE_F16 &&
                   tensor->type == GGML_TYPE_F32) {
            std::vector<float> f32_buf(n_el);
            ggml_fp16_to_fp32_row(
                    reinterpret_cast<const ggml_fp16_t*>(buf.data()),
                    f32_buf.data(), n_el);
            ggml_backend_tensor_set(tensor, f32_buf.data(), 0,
                                    n_el * sizeof(float));
        } else if (src->type == GGML_TYPE_F32 &&
                   tensor->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> f16_buf(n_el);
            ggml_fp32_to_fp16_row(reinterpret_cast<const float*>(buf.data()),
                                  f16_buf.data(), n_el);
            ggml_backend_tensor_set(tensor, f16_buf.data(), 0,
                                    n_el * sizeof(ggml_fp16_t));
        } else if (ggml_is_quantized(src->type) &&
                   tensor->type == GGML_TYPE_F32) {
            const auto* traits = ggml_get_type_traits(src->type);
            if (!traits->to_float) {
                AICORE_LOG_ERROR(
                        "[sam3] ",
                        "%s: no dequantize function for '%s' (type=%s)\n",
                        __func__, name.c_str(), ggml_type_name(src->type));
                fclose(f);
                return false;
            }
            std::vector<float> f32_buf(n_el);
            traits->to_float(buf.data(), f32_buf.data(), n_el);
            ggml_backend_tensor_set(tensor, f32_buf.data(), 0,
                                    n_el * sizeof(float));
        } else {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: unsupported type conversion for '%s' "
                             "(file=%s, registered=%s)\n",
                             __func__, name.c_str(), ggml_type_name(src->type),
                             ggml_type_name(tensor->type));
            fclose(f);
            return false;
        }
        n_loaded++;
    }

    fclose(f);
    AICORE_LOG_PRINT("[sam3] ", "%s: loaded %d tensors (registered %zu)\n",
                     __func__, n_loaded, model.tensors.size());
    return n_loaded == (int)model.tensors.size();
}

/*****************************************************************************
** Model loading — public API
*****************************************************************************/

std::shared_ptr<sam3_model> sam3_load_model(const sam3_params& params) {
    AICORE_LOG_PRINT("[sam3] ", "%s: loading model from '%s'\n", __func__,
                     params.model_path.c_str());

    // ── Parse GGUF metadata (tensor data is streamed later) ──────────────
    // no_alloc=true: gguf_init only builds the tensor objects (names, shapes,
    // types, data offsets); we stream each blob into the backend buffer
    // ourselves so a 5 GB model never sits twice in RAM.
    struct ggml_context* gguf_ctx = nullptr;
    std::string open_error;
    struct gguf_context* gguf =
            ggml_common::open_gguf_file(params.model_path, /*no_alloc=*/true,
                                        &gguf_ctx, "sam3", &open_error);
    if (!gguf) {
        AICORE_LOG_ERROR("[sam3] ", "%s: %s\n", __func__, open_error.c_str());
        return nullptr;
    }

    // ── Arch + ftype ─────────────────────────────────────────────────────
    // Architecture comes from the standard `general.architecture` key (same
    // as free-splatter.cpp / OpenPCDet-GGML), falling back to the legacy
    // `sam3.arch` key written by older converters.
    std::string kv_err;
    gguf_kv r{gguf, kv_err};

    std::string arch = r.str("general.architecture", false);
    if (arch.empty()) arch = r.str("sam3.arch", false);
    if (arch.empty()) arch = "sam3";
    int32_t ftype = 1;
    r.i32("sam3.ftype", ftype, false);

    bool is_sam2 = false;
    if (arch == "sam3") {
        // plain SAM3
    } else if (arch == "sam2") {
        is_sam2 = true;
    } else if (arch == "sam-hq" || arch == "sam" || arch == "sam_med2d" ||
               arch == "edge_sam" || arch == "efficientvit_sam" ||
               arch == "geco") {
        // Original SAM or SAM-HQ ViT image-only export.
    } else {
        AICORE_LOG_PRINT("[sam3] ", "%s: unknown architecture '%s'\n", __func__,
                         arch.c_str());
        gguf_free(gguf);
        ggml_free(gguf_ctx);
        return nullptr;
    }
    AICORE_LOG_PRINT("[sam3] ", "%s: GGUF %s (ftype %d, %lld tensors)\n",
                     __func__, arch.c_str(), ftype,
                     (long long)gguf_get_n_tensors(gguf));

    auto model = std::make_shared<sam3_model>();
    {
        ggml_type wtype;
        switch (ftype) {
            case 0:
                wtype = GGML_TYPE_F32;
                break;
            case 1:
                wtype = GGML_TYPE_F16;
                break;
            case 2:
                wtype = GGML_TYPE_Q4_0;
                break;
            case 3:
                wtype = GGML_TYPE_Q4_1;
                break;
            case 8:
                wtype = GGML_TYPE_Q8_0;
                break;
            default:
                AICORE_LOG_ERROR("[sam3] ", "%s: unsupported ftype: %d\n",
                                 __func__, ftype);
                gguf_free(gguf);
                ggml_free(gguf_ctx);
                return nullptr;
        }
        model->weight_type = wtype;
    }

    // ── Read hyperparameters from KV ─────────────────────────────────────
    if (arch == "sam-hq" || arch == "sam" || arch == "sam_med2d" ||
        arch == "edge_sam" || arch == "efficientvit_sam" || arch == "geco") {
        auto& hp = model->hparams;
        hp.model_type = arch == "geco" ? SAM3_MODEL_GECO
                        : arch == "efficientvit_sam"
                                ? SAM3_MODEL_EFFICIENTVIT_SAM
                        : arch == "edge_sam"  ? SAM3_MODEL_EDGE_SAM
                        : arch == "sam"       ? SAM3_MODEL_SAM
                        : arch == "sam_med2d" ? SAM3_MODEL_SAM_MED2D
                                              : SAM3_MODEL_SAM_HQ;
        hp.img_size = hp.is_med2d() ? 256 : 1024;
        hp.patch_size = 16;
        const auto* patch = ggml_get_tensor(
                gguf_ctx, "image_encoder.patch_embed.proj.weight");
        hp.tiny_vit = arch == "sam" &&
                      ggml_get_tensor(gguf_ctx,
                                      "image_encoder.patch_embed.seq.0.weight");
        const int width = hp.is_edge_sam() || hp.is_efficientvit() ? 256
                          : hp.tiny_vit                            ? 320
                          : patch ? static_cast<int>(patch->ne[3])
                                  : 0;
        if ((hp.is_med2d() && width != 768) ||
            (!hp.is_edge_sam() && !hp.is_efficientvit() && !hp.tiny_vit &&
             width != 768 && width != 1024 && width != 1280)) {
            AICORE_LOG_ERROR("[sam3] ",
                             "unsupported SAM ViT encoder width: %d\n", width);
            gguf_free(gguf);
            ggml_free(gguf_ctx);
            return nullptr;
        }
        if (hp.is_efficientvit()) {
            int32_t stage3 = 0, attention = 0, neck = 0, height = 0,
                    input_width = 0, crop = 0;
            r.i32("efficientvit_sam.variant_id", hp.efficientvit_variant);
            r.i32("efficientvit_sam.stage3_depth", stage3);
            r.i32("efficientvit_sam.attention_depth", attention);
            r.i32("efficientvit_sam.neck_depth", neck);
            r.i32("efficientvit_sam.input_height", height);
            r.i32("efficientvit_sam.input_width", input_width);
            r.i32("efficientvit_sam.mask_crop_height", crop);
            if (!kv_err.empty() || hp.efficientvit_variant < 0 ||
                hp.efficientvit_variant > 1 ||
                stage3 != 4 + hp.efficientvit_variant * 2 ||
                attention != stage3 ||
                neck != 4 + hp.efficientvit_variant * 4 || height != 384 ||
                input_width != 512 || crop != 768) {
                gguf_free(gguf);
                ggml_free(gguf_ctx);
                return nullptr;
            }
        }
        hp.vit_embed_dim = width;
        r.boolean(arch == "sam"   ? "sam.encoder_fused_norm"
                  : hp.is_geco()  ? "geco.encoder_fused_norm"
                  : hp.is_med2d() ? "sam_med2d.encoder_fused_norm"
                                  : "samhq.encoder_fused_norm",
                  hp.vit_fused_norm, false);
        hp.vit_depth = hp.tiny_vit || hp.is_edge_sam() || hp.is_efficientvit()
                               ? 0
                       : width == 768  ? 12
                       : width == 1024 ? 24
                                       : 32;
        hp.vit_num_heads = hp.tiny_vit ? 10 : width == 768 ? 12 : 16;
        hp.vit_mlp_dim = width * 4;
        hp.vit_window_size = 14;
        for (int i = 0; i < 4; ++i)
            hp.global_attn_idx[i] = (i + 1) * (hp.vit_depth / 4) - 1;
        hp.visual_only = 1;
        hp.pred_obj_scores = 0;
        hp.iou_prediction_use_sigmoid = 0;
    } else if (is_sam2) {
        if (!sam2_load_hparams(r, model->hparams)) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: failed to read SAM2 hyperparameters\n",
                             __func__);
            gguf_free(gguf);
            ggml_free(gguf_ctx);
            return nullptr;
        }
    } else {
        if (!sam3_load_hparams(r, model->hparams)) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: failed to read SAM3 hyperparameters\n",
                             __func__);
            gguf_free(gguf);
            ggml_free(gguf_ctx);
            return nullptr;
        }
    }

    // ── Init backend ─────────────────────────────────────────────────────
    // Backend discovery goes through ggml's runtime registry (see
    // sam3_backend_init). Direct `ggml_backend_*_init()` calls don't link
    // against a GGML_BACKEND_DL build because each backend is a CMake MODULE
    // library — DLL exists, no import library — reachable only via the
    // registry's `ggml_backend_dev_init`.
    model->backend = sam3_backend_init(params.device, params.use_gpu);
    // Transfer the thread-local lease handoff into the model: the handle
    // lives exactly as long as the model (registry frees on last lease).
    model->backend_lease = std::move(g_sam3_backend_lease);
    if (!model->backend) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to init backend\n", __func__);
        gguf_free(gguf);
        ggml_free(gguf_ctx);
        return nullptr;
    }

    if (model->hparams.is_sam_vit()) {
        std::string error;
        model->cpu_lease =
                aicore::runtime::acquire_backend_lease("cpu", 0, &error);
        if (!model->cpu_lease) {
            gguf_free(gguf);
            ggml_free(gguf_ctx);
            return nullptr;
        }
    }

    // ── Create ggml context (no_alloc — we use backend_alloc_ctx_tensors)
    // Estimate: ~3000 tensors, generous overhead
    size_t ctx_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead();
    struct ggml_init_params ctx_params = {
            /*.mem_size   =*/ctx_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };
    model->ctx = ggml_init(ctx_params);
    if (!model->ctx) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to init ggml context\n",
                         __func__);
        gguf_free(gguf);
        ggml_free(gguf_ctx);
        return nullptr;
    }

    // ── Register all tensor shapes ───────────────────────────────────────
    if (model->hparams.is_sam_vit()) {
        if (!samhq_register_tensors(*model, gguf_ctx)) {
            AICORE_LOG_ERROR("[sam3] ", "invalid SAM ViT tensor shapes\n");
            gguf_free(gguf);
            ggml_free(gguf_ctx);
            return nullptr;
        }
    } else if (is_sam2) {
        sam2_precompute_hiera_metadata(*model);
        sam2_register_tensors(*model, gguf_ctx);
    } else {
        sam3_register_tensors(*model);
    }
    AICORE_LOG_PRINT("[sam3] ", "%s: registered %zu tensors\n", __func__,
                     model->tensors.size());

    // ── Allocate backend buffer for all tensors ──────────────────────────
    model->buffer = ggml_backend_alloc_ctx_tensors(model->ctx, model->backend);
    if (model->buffer) {
        // WEIGHTS usage tag: sched offload routing requires it (sam3d loader
        // precedent); without it ops silently stay on the CPU secondary.
        ggml_backend_buffer_set_usage(model->buffer,
                                      GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    if (!model->buffer) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate tensor buffer\n",
                         __func__);
        gguf_free(gguf);
        ggml_free(gguf_ctx);
        return nullptr;
    }
    AICORE_LOG_PRINT(
            "[sam3] ", "%s: buffer size = %.2f MB\n", __func__,
            ggml_backend_buffer_get_size(model->buffer) / (1024.0 * 1024.0));

    // ── Stream tensor data from the GGUF data section ────────────────────
    if (!sam3_load_tensors_from_gguf(params.model_path.c_str(), gguf, gguf_ctx,
                                     *model)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to load tensors\n", __func__);
        gguf_free(gguf);
        ggml_free(gguf_ctx);
        return nullptr;
    }

    // ── Load embedded BPE tokenizer (SAM3 only) ───────────────────────
    if (!is_sam2 && !model->hparams.visual_only) {
        if (!sam3_load_bpe_vocab_from_gguf(r, model->tokenizer)) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: failed to load embedded tokenizer\n",
                             __func__);
            gguf_free(gguf);
            ggml_free(gguf_ctx);
            return nullptr;
        }
    } else if (is_sam2) {
        AICORE_LOG_ERROR("[sam3] ", "%s: SAM2 model — no tokenizer\n",
                         __func__);
    } else {
        AICORE_LOG_PRINT("[sam3] ",
                         "%s: visual-only model — skipping tokenizer\n",
                         __func__);
    }

    // GGUF metadata no longer needed — tensor blobs were streamed out
    gguf_free(gguf);
    ggml_free(gguf_ctx);

    AICORE_LOG_PRINT("[sam3] ", "%s: model loaded successfully\n", __func__);
    return model;
}

void sam3_free_model(sam3_model& model) {
    if (model.buffer) {
        ggml_backend_buffer_free(model.buffer);
        model.buffer = nullptr;
    }
    if (model.ctx) {
        ggml_free(model.ctx);
        model.ctx = nullptr;
    }
    if (model.backend) {
        if (g_sam3_backend == model.backend) {
            // Avoid leaving the thread-local probe cache pointing at a
            // handle that is about to be released with the lease.
            g_sam3_backend = nullptr;
        }
        // Handle ownership lives in the registry lease; releasing it frees
        // the backend exactly once (shared handles: last user frees).
        model.backend = nullptr;
    }
    model.backend_lease.reset();
}

sam3_model::~sam3_model() { sam3_free_model(*this); }

bool sam3_is_visual_only(const sam3_model& model) {
    return model.hparams.visual_only != 0 || model.hparams.is_sam2();
}

const char* sam3_backend_name(const sam3_model& model) {
    if (!model.backend) {
        return "none";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(model.backend);
    if (!dev) {
        return "unknown";
    }
    // Canonical family id via the shared normalizer: reg_name here is
    // "MTL" for Metal (GGML_METAL_NAME), not "metal". CPU / CUDA / Vulkan
    // keep their familiar dev_name display ("CPU", "CUDA0", "Vulkan0");
    // Metal's dev_name "MTL0" is meaningless to users.
    const char* reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    if (!reg || !reg[0]) {
        return "unknown";
    }
    if (ggml_common::registry_backend_id(reg) == "metal") {
        return "Metal";
    }
    return ggml_backend_dev_name(dev);
}

sam3_model_type sam3_get_model_type(const sam3_model& model) {
    return model.hparams.model_type;
}

/*****************************************************************************
** Inference state
*****************************************************************************/

// Deleter implementations for opaque types
void sam3_state_deleter::operator()(sam3_state* p) const {
    if (p) {
        sam3_free_state(*p);
        delete p;
    }
}

void sam3_tracker_deleter::operator()(sam3_tracker* p) const {
    if (p) {
        sam3_tracker_reset(*p);
        delete p;
    }
}

sam3_state_ptr sam3_create_state(const sam3_model& model,
                                 const sam3_params& params) {
    sam3_state_ptr state(new sam3_state());
    state->backend = model.backend;
    state->n_threads =
            (params.n_threads > 0)
                    ? params.n_threads
                    : std::max(1u, std::thread::hardware_concurrency());

    const auto& hp = model.hparams;
    int eis =
            (params.encode_img_size > 0) ? params.encode_img_size : hp.img_size;
    state->encode_img_size = eis;
    state->encode_feat_size = sam3_effective_feat_size(hp, eis);
    state->sam2_profile = params.sam2_profile;
    state->original_sam_input_height = params.original_sam_input_height;
    if (eis != hp.img_size) {
        AICORE_LOG_PRINT("[sam3] ",
                         "%s: encode_img_size=%d (model native=%d), "
                         "feat_size=%d (native=%d)\n",
                         __func__, eis, hp.img_size, state->encode_feat_size,
                         hp.feat_size());
    }

    return state;
}

void sam3_state_set_orig_dims(sam3_state& state, int w, int h) {
    state.orig_width = w;
    state.orig_height = h;
}

void sam3_free_state(sam3_state& state) {
    if (state.enc_scheduler) {
        ggml_backend_sched_free(state.enc_scheduler);
        state.enc_scheduler = nullptr;
    }
    if (state.enc_galloc) {
        ggml_gallocr_free(state.enc_galloc);
        state.enc_galloc = nullptr;
    }
    if (state.enc_ctx) {
        ggml_free(state.enc_ctx);
        state.enc_ctx = nullptr;
    }
    if (state.galloc) {
        ggml_gallocr_free(state.galloc);
        state.galloc = nullptr;
    }
    // sam3_galloc and sam3_ctx may share pointers with galloc/ctx; NULL them
    // before freeing so double-free is impossible regardless of the order.
    state.sam3_galloc = nullptr;
    state.sam3_graph = nullptr;
    state.sam3_ctx = nullptr;
    state.sam3_img_size = 0;
    state.sam3_tracker_only = false;
    if (state.buffer) {
        ggml_backend_buffer_free(state.buffer);
        state.buffer = nullptr;
    }
    if (state.pe_buf) {
        ggml_backend_buffer_free(state.pe_buf);
        state.pe_buf = nullptr;
    }
    if (state.pe_ctx) {
        ggml_free(state.pe_ctx);
        state.pe_ctx = nullptr;
    }
    if (state.ctx) {
        ggml_free(state.ctx);
        state.ctx = nullptr;
    }
}

// Cross-DLL allocator pairing (see sam3.h for the full rationale): move-assign
// each inner std::vector to a fresh empty one. Move-assign calls into this TU's
// std::vector::operator= which runs the old buffer's deallocate via the DLL's
// CRT — matching how it was originally allocated. The resulting empty vectors
// leave ~sam3_result a no-op when it eventually fires on the caller side.
void sam3_free_result(sam3_result& result) noexcept {
    result.detections = std::vector<sam3_detection>();
}

/*****************************************************************************
** Image preprocessing
*****************************************************************************/

// Bilinear resize of a [H, W, 3] uint8 image to [dst_h, dst_w, 3].
static void sam3_resize_bilinear(const uint8_t* src,
                                 int src_w,
                                 int src_h,
                                 uint8_t* dst,
                                 int dst_w,
                                 int dst_h) {
    // Bilinear resize matching torch.nn.functional.interpolate(bilinear,
    // align_corners=False). ALL arithmetic is in double to get an exact result
    // for uint8 inputs (0-255), ensuring the bilinear result is independent of
    // FMA/SIMD/compiler behavior. The exact double result is then rounded to
    // uint8, matching torch's round().
    const double sx = (double)src_w / dst_w;
    const double sy = (double)src_h / dst_h;
    for (int y = 0; y < dst_h; ++y) {
        double fy = (y + 0.5) * sy - 0.5;
        if (fy < 0.0) fy = 0.0;
        const int y0 = (int)fy;
        const int y1 = (y0 < src_h - 1) ? y0 + 1 : y0;
        const double wy = fy - y0;
        const double wy0 = 1.0 - wy;
        for (int x = 0; x < dst_w; ++x) {
            double fx = (x + 0.5) * sx - 0.5;
            if (fx < 0.0) fx = 0.0;
            const int x0 = (int)fx;
            const int x1 = (x0 < src_w - 1) ? x0 + 1 : x0;
            const double wx = fx - x0;
            const double wx0 = 1.0 - wx;
            for (int c = 0; c < 3; ++c) {
                const double p00 = src[(y0 * src_w + x0) * 3 + c];
                const double p01 = src[(y0 * src_w + x1) * 3 + c];
                const double p10 = src[(y1 * src_w + x0) * 3 + c];
                const double p11 = src[(y1 * src_w + x1) * 3 + c];
                double v = wy0 * (wx0 * p00 + wx * p01) +
                           wy * (wx0 * p10 + wx * p11);
                // Round to nearest integer, matching torch's round().to(uint8).
                // For exact half-values (v = N.5), torch uses banker's rounding
                // (round-half-to-even), but bilinear with double precision on
                // uint8 inputs virtually never hits exact halves.
                int iv = (int)(v + 0.5);
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                dst[(y * dst_w + x) * 3 + c] = (uint8_t)iv;
            }
        }
    }
}

// Preprocess an image: resize to img_size × img_size, convert to float,
// normalize. Returns a float tensor in [C, H, W] layout (channel-first), range
// normalized with mean=0.5, std=0.5 → pixel values in [-1, 1].
static std::vector<float> sam3_preprocess_image(const sam3_image& image,
                                                int img_size) {
    const int C = 3;
    std::vector<float> result(C * img_size * img_size);

    // The source ONNX wrapper resizes uint8 RGB with cv2.INTER_LINEAR.
    std::vector<uint8_t> resized;
    const uint8_t* pixels = image.data.data();
    int w = image.width, h = image.height;

    if (w != img_size || h != img_size) {
        resized.resize(img_size * img_size * 3);
        aicore::img::Image source;
        source.width = w;
        source.height = h;
        source.borrowed_data = pixels;
        aicore::img::cv_resize_linear_u8(source, resized.data(), img_size,
                                         img_size, C);
        pixels = resized.data();
    }

    // Match the ONNX float32 reciprocal multiply before mean/std normalization.
    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < img_size; ++y) {
            for (int x = 0; x < img_size; ++x) {
                float v = pixels[(y * img_size + x) * 3 + c] * (1.0f / 255.0f);
                result[c * img_size * img_size + y * img_size + x] =
                        (v - 0.5f) / 0.5f;
            }
        }
    }

    return result;
}

// SAM2 preprocessing: resize + ImageNet normalization.
// Returns [C, H, W] float, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224,
// 0.225].
static std::vector<float> sam2_preprocess_image(const sam3_image& image,
                                                int img_size,
                                                aicore_sam2_profile profile) {
    static const float mean[3] = {0.485f, 0.456f, 0.406f};
    static const float std_d[3] = {0.229f, 0.224f, 0.225f};
    const int C = 3;
    std::vector<float> result(C * img_size * img_size);

    if (profile == AICORE_SAM2_PROFILE_XANYLABELING) {
        std::vector<float> unit(size_t(image.width) * image.height * C);
        for (int c = 0; c < C; ++c)
            for (size_t i = 0; i < size_t(image.width) * image.height; ++i)
                unit[size_t(c) * image.width * image.height + i] =
                        image.data[i * C + c] / 255.f;
        result = aicore::img::resize_f32_pil(
                unit.data(), image.width, image.height, C, img_size, img_size);
        for (int c = 0; c < C; ++c)
            for (size_t i = 0; i < size_t(img_size) * img_size; ++i) {
                float& value = result[size_t(c) * img_size * img_size + i];
                value = (value - mean[c]) / std_d[c];
            }
        return result;
    }

    std::vector<uint8_t> resized;
    const uint8_t* pixels = image.data.data();
    int w = image.width, h = image.height;

    if (w != img_size || h != img_size) {
        resized.resize(img_size * img_size * 3);
        if (profile == AICORE_SAM2_PROFILE_CAMERA) {
            aicore::img::Image source;
            source.width = w;
            source.height = h;
            source.borrowed_data = pixels;
            aicore::img::cv_resize_linear_u8(source, resized.data(), img_size,
                                             img_size, C);
        } else {
            sam3_resize_bilinear(pixels, w, h, resized.data(), img_size,
                                 img_size);
        }
        pixels = resized.data();
    }

    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < img_size; ++y) {
            for (int x = 0; x < img_size; ++x) {
                const uint8_t pixel = pixels[(y * img_size + x) * 3 + c];
                float v = profile == AICORE_SAM2_PROFILE_CAMERA
                                  ? float(double(pixel) / 255.0)
                                  : pixel / 255.0f;
                result[c * img_size * img_size + y * img_size + x] =
                        (v - mean[c]) / std_d[c];
            }
        }
    }

    return result;
}

/*****************************************************************************
** RoPE — 2D axial rotary positional embeddings
*****************************************************************************/

// Precompute RoPE frequencies as [N, head_dim/2, 2] (cos, sin pairs).
// This matches compute_axial_cis() from vitdet.py stored as real (cos, sin)
// instead of complex numbers.
// The conversion script already stores freqs_cis per block, so this function
// is only needed if we want to recompute them from scratch.
static void sam3_compute_axial_cis(float* out,
                                   int dim,
                                   int end_x,
                                   int end_y,
                                   float theta,
                                   float scale_pos) {
    const int half_dim = dim / 4;  // 16 for dim=64

    // Compute frequency bases: 1.0 / (theta ^ (arange(0,dim,4)[:dim//4] / dim))
    std::vector<float> freqs(half_dim);
    for (int i = 0; i < half_dim; ++i) {
        freqs[i] = 1.0f / powf(theta, (float)(i * 4) / (float)dim);
    }

    // For each spatial position, compute axial frequencies
    const int N = end_x * end_y;
    for (int idx = 0; idx < N; ++idx) {
        float t_x = (float)(idx % end_x) * scale_pos;
        int row =
                idx / end_x;  // intentional integer floor division (row index)
        float t_y = (float)row * scale_pos;

        // X frequencies → first 16 complex values (stored as cos, sin)
        for (int i = 0; i < half_dim; ++i) {
            float angle_x = t_x * freqs[i];
            out[idx * dim + i * 2 + 0] = cosf(angle_x);
            out[idx * dim + i * 2 + 1] = sinf(angle_x);
        }
        // Y frequencies → next 16 complex values
        for (int i = 0; i < half_dim; ++i) {
            float angle_y = t_y * freqs[i];
            out[idx * dim + half_dim * 2 + i * 2 + 0] = cosf(angle_y);
            out[idx * dim + half_dim * 2 + i * 2 + 1] = sinf(angle_y);
        }
    }
}

/*****************************************************************************
** Sinusoidal 2D positional encoding (for FPN neck outputs)
*****************************************************************************/

// Generates sinusoidal PE matching PositionEmbeddingSine from Python.
// num_pos_feats = d_model / 2 = 128, temperature = 10000, normalize = true,
// scale = 2pi. Returns data in ggml column-major layout for a tensor with ne =
// {d_model, W, H, 1}, i.e. element (c, w, h) at flat index c + w*d_model +
// h*d_model*W. First half channels (0..half-1) encode y, second half
// (half..d_model-1) encode x.
static std::vector<float> sam3_sinusoidal_pe_2d(int H, int W, int d_model) {
    const int half = d_model / 2;  // 128
    const float scale = 2.0f * (float)M_PI;
    const float temperature = 10000.0f;

    std::vector<float> pe(d_model * H * W);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            // Normalized positions: (pos+1) / (max_pos+1) * scale
            float pos_y = ((float)(y + 1) / (float)(H)) * scale;
            float pos_x = ((float)(x + 1) / (float)(W)) * scale;

            for (int i = 0; i < half; ++i) {
                int paired = i & ~1;  // 0,0,2,2,4,4,… (pairs sin/cos channels,
                                      // matches Python // 2)
                float dim_t = powf(temperature, (float)paired / (float)half);

                float val_x, val_y;
                if (i % 2 == 0) {
                    val_x = sinf(pos_x / dim_t);
                    val_y = sinf(pos_y / dim_t);
                } else {
                    val_x = cosf(pos_x / dim_t);
                    val_y = cosf(pos_y / dim_t);
                }

                // ggml layout: ne = {d_model, W, H, 1}
                // element (c, x, y, 0) at flat index: c + x*d_model +
                // y*d_model*W First half channels are y, second half are x.
                pe[(i) + x * d_model + y * d_model * W] = val_y;
                pe[(i + half) + x * d_model + y * d_model * W] = val_x;
            }
        }
    }

    return pe;
}

// 1-D sinusoidal PE matching Python get_1d_sine_pe(pos_inds, dim, temperature).
// Output: [dim] floats — first dim/2 are sin, second dim/2 are cos.
static void sam3_get_1d_sine_pe(float* out,
                                float pos_ind,
                                int dim,
                                float temperature = 10000.0f) {
    const int pe_dim = dim / 2;
    for (int i = 0; i < pe_dim; ++i) {
        int paired = i & ~1;  // 0,0,2,2,4,4,...
        float dim_t = powf(temperature, (float)paired / (float)pe_dim);
        float val = pos_ind / dim_t;
        out[i] = sinf(val);
        out[pe_dim + i] = cosf(val);
    }
}

/*****************************************************************************
** ViT forward pass — graph building
*****************************************************************************/

// All ViT graph functions use the sam.cpp convention:
//   ne[0] = embed_dim (E=1024), ne[1] = spatial W, ne[2] = spatial H, ne[3] =
//   batch

// Apply RoPE to Q and K tensors using complex multiplication.
// x shape: [head_dim, N, num_heads*B] in ggml layout
// freqs_cis shape: [2, 32, N] in ggml layout — stored as (cos,sin) interleaved
// pairs
//
// Python's apply_rotary_enc does:
//   xq_ = view_as_complex(xq.reshape(..., -1, 2))  # pairs consecutive dims
//   xq_out = view_as_real(xq_ * freqs_cis).flatten(3)
//
// In real arithmetic: for each pair (x[2i], x[2i+1]) and freq (cos, sin):
//   out[2i]   = x[2i]*cos - x[2i+1]*sin
//   out[2i+1] = x[2i]*sin + x[2i+1]*cos
static struct ggml_tensor* sam3_apply_rope(struct ggml_context* ctx,
                                           struct ggml_tensor* x,
                                           struct ggml_tensor* freqs_cis,
                                           bool output_f32 = false,
                                           bool onnx_f32 = false) {
    if (!onnx_f32 && sam3_backend_is_cuda() &&
        freqs_cis->type == GGML_TYPE_F32) {
        auto* fused = output_f32 && x->type == GGML_TYPE_F16
                              ? ggml_rope_custom_freqs_cast(ctx, x, freqs_cis,
                                                            GGML_TYPE_F32)
                              : ggml_rope_custom_freqs(ctx, x, freqs_cis);
        if (ggml_backend_supports_op(sam3_probe_backend(), fused)) {
            return fused;
        }
    }
    if (x->type == GGML_TYPE_F16 && freqs_cis->type == GGML_TYPE_F32) {
        freqs_cis = ggml_cast(ctx, freqs_cis, GGML_TYPE_F16);
    }

    // freqs_cis: [2, 32, N] — dim0=2 (cos,sin), dim1=32 (half_head=head_dim/2),
    // dim2=N x: [head_dim, N, num_heads*B] — dim0=64, dim1=N, dim2=batch*heads

    const int64_t head_dim = x->ne[0];  // 64
    const int64_t N = x->ne[1];         // number of tokens
    const int64_t nheads_B = x->ne[2];  // num_heads * batch
    const int64_t half = head_dim / 2;  // 32

    // Reshape x to [2, half, N, nheads_B] to expose (real, imag) pairs
    auto* x_pairs = ggml_reshape_4d(ctx, x, 2, half, N, nheads_B);

    // freqs_cis: [2, 32, N] → [2, half, N, 1] for broadcast
    auto* fc = ggml_reshape_4d(ctx, freqs_cis, 2, half, N, 1);

    // Extract cos (offset 0) and sin (offset 1) from dim0.
    // fc is [2, half, N, 1] — to slice dim0 we keep strides of dims 1,2,3
    // as nb1,nb2,nb3 of the view, so the view walks over (half, N, 1)
    // correctly.
    auto* cos_f = ggml_view_4d(ctx, fc, 1, half, N, 1, fc->nb[1], fc->nb[2],
                               fc->nb[3], 0);
    auto* sin_f = ggml_view_4d(ctx, fc, 1, half, N, 1, fc->nb[1], fc->nb[2],
                               fc->nb[3], fc->nb[0]);

    // Extract x_re (offset 0) and x_im (offset 1) from dim0.
    // x_pairs is [2, half, N, nheads_B] — same slicing logic.
    auto* x_re =
            ggml_view_4d(ctx, x_pairs, 1, half, N, nheads_B, x_pairs->nb[1],
                         x_pairs->nb[2], x_pairs->nb[3], 0);
    auto* x_im =
            ggml_view_4d(ctx, x_pairs, 1, half, N, nheads_B, x_pairs->nb[1],
                         x_pairs->nb[2], x_pairs->nb[3], x_pairs->nb[0]);

    // Complex multiply: (x_re + j*x_im) * (cos + j*sin)
    auto* out_re = ggml_sub(ctx, ggml_mul(ctx, x_re, cos_f),
                            ggml_mul(ctx, x_im, sin_f));
    auto* out_im = ggml_add(ctx, ggml_mul(ctx, x_re, sin_f),
                            ggml_mul(ctx, x_im, cos_f));

    // Interleave back: [2, half, N, nheads_B]
    auto* out = ggml_concat(ctx, out_re, out_im, 0);
    return ggml_reshape_3d(ctx, ggml_cont(ctx, out), head_dim, N, nheads_B);
}

// CUDA's cuBLAS path computes F16-weight GEMMs in F16 and normally converts
// every result to F32. The ViT immediately consumes QKV/MLP intermediates in
// operations that support F16, so keep those results in F16 and only promote
// Q for flash attention. Residuals and layer norms remain F32.
static struct ggml_tensor* sam3_vit_mul_mat(struct ggml_context* ctx,
                                            struct ggml_tensor* weight,
                                            struct ggml_tensor* input,
                                            bool onnx_f32 = false,
                                            bool projection = false) {
    if (onnx_f32) {
        const int64_t width = input->ne[1];
        const int64_t height = input->ne[2];
        const int64_t batch = input->ne[3];
        GGML_ASSERT(weight->type == GGML_TYPE_F32 && weight->ne[2] == 1 &&
                    weight->ne[3] == 1);
        input = ggml_reshape_2d(ctx, ggml_cont(ctx, input), input->ne[0],
                                width * height * batch);
        auto* result = ggml_mul_mat(ctx, weight, input);
        ggml_prec_set_acc(result, GGML_PREC_F32);
        ggml_mul_mat_set_hint(
                result, projection ? GGML_HINT_ONNX_F32 : GGML_HINT_STRICT_F32);
        return ggml_reshape_4d(ctx, result, weight->ne[1], width, height,
                               batch);
    }
    if (sam3_backend_is_cuda() && weight->type == GGML_TYPE_F16) {
        auto* result = ggml_mul_mat_cast(ctx, weight, input, GGML_TYPE_F16);
        if (ggml_backend_supports_op(sam3_probe_backend(), result)) {
            return result;
        }
    }
    return ggml_mul_mat(ctx, weight, input);
}

// The generic convolution stages inputs in F16 even with F32 weights.
// Camera compatibility keeps the original F32 samples through im2col.
static ggml_tensor* sam2_conv_2d(ggml_context* ctx,
                                 ggml_tensor* kernel,
                                 ggml_tensor* input,
                                 int stride,
                                 int padding,
                                 bool full_precision,
                                 bool serial_f32 = false) {
    if (!full_precision)
        return ggml_conv_2d(ctx, kernel, input, stride, stride, padding,
                            padding, 1, 1);
    auto* columns = ggml_im2col(ctx, kernel, input, stride, stride, padding,
                                padding, 1, 1, true, GGML_TYPE_F32);
    auto* result = ggml_mul_mat(
            ctx,
            ggml_reshape_2d(ctx, columns, columns->ne[0],
                            columns->ne[1] * columns->ne[2] * columns->ne[3]),
            ggml_reshape_2d(ctx, kernel,
                            kernel->ne[0] * kernel->ne[1] * kernel->ne[2],
                            kernel->ne[3]));
    if (serial_f32) ggml_mul_mat_set_hint(result, GGML_HINT_SERIAL_F32);
    result = ggml_reshape_4d(ctx, result, columns->ne[1], columns->ne[2],
                             columns->ne[3], kernel->ne[3]);
    return ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));
}

// Source-framework compatibility is a property of this context's graph, not
// of the shared backend. F32 accumulation alone still permits F16 operand
// staging on CUDA/Vulkan and activation quantization for quantized weights.
// Promote operands and use the runtime's
// strict-F32 route for original SAM and compatible SAM2 graphs.
// Model storage and the native SAM2 profile remain unchanged.
static void sam_source_precision(struct ggml_context* ctx,
                                 struct ggml_cgraph* graph) {
    std::vector<ggml_tensor*> nodes;
    const int count = ggml_graph_n_nodes(graph);
    nodes.reserve(count);
    for (int i = 0; i < count; ++i) {
        auto* node = ggml_graph_node(graph, i);
        nodes.push_back(node);
        if (node->op != GGML_OP_MUL_MAT) continue;
        for (int source = 0; source < 2; ++source) {
            if (node->src[source]->type == GGML_TYPE_F16 ||
                ggml_is_quantized(node->src[source]->type)) {
                node->src[source] =
                        ggml_cast(ctx, node->src[source], GGML_TYPE_F32);
            }
        }
        ggml_prec_set_acc(node, GGML_PREC_F32);
        const auto hint = ggml_mul_mat_get_hint(node);
        if (hint != GGML_HINT_SERIAL_F32 && hint != GGML_HINT_ONNX_F32)
            ggml_mul_mat_set_hint(node, GGML_HINT_STRICT_F32);
    }
    // Rebuild dependency order to include casts, retaining every original
    // node (the encoder and decoder both export multiple tensors).
    ggml_graph_clear(graph);
    for (auto* node : nodes) ggml_build_forward_expand(graph, node);
}

/*****************************************************************************
** Flash-attention wrapper with manual-SDPA fallback
**
** ggml's flash-attention kernels only implement a fixed set of head
** dimensions, and the exact set differs per backend (CUDA: 40/64/72/80/
** 96/112/128/256/576; Metal: 16/32/40/48/56/64/72/80/96/112/128/192/256/
** 320/512/576 after the ggml-patches head-dim addition; Vulkan: shader
** driven). SAM2's mask decoder uses HD=32 (sam_embed_dim=256 / 8 heads)
** and the Hiera backbone uses HD=56, so calling ggml_flash_attn_ext
** directly aborts inside backends that don't implement the head size.
** Route every fattn call through this wrapper instead — we ask the active
** backend whether it supports the op (probe, cached), go through the fast
** path when it does, and otherwise fall back to a manual K^T·Q → softmax
** → V composition that produces the same [HD, NH, N_q, B] output layout.
*****************************************************************************/

// Ask the active backend whether it can execute flash_attn_ext with this
// head dimension. The backend's supports_op is the single source of truth
// (it owns the head-dim whitelist), so this stays correct when ggml or the
// patch set changes the supported set. Results are cached per backend.
static bool sam3_fattn_hd_supported(ggml_backend_t backend, int64_t hd) {
    if (hd <= 0 || hd > 4096 || !backend) {
        return false;
    }

    // CUDA flash-attention offers only the generic TILE kernel for head_dim=32
    // (MMA/VEC kernels exclude it), which is pathologically slow for the small
    // query counts used here (geometry/fusion encoders). Route it to manual
    // SDPA, which is an order of magnitude faster in practice.
    if (hd == 32) {
        return false;
    }

    struct probe_cache {
        ggml_backend_t backend;
        bool tested[4097];
        bool supported[4097];
    };
    static probe_cache cache = {nullptr, {}};

    if (cache.backend != backend) {
        cache.backend = backend;
        memset(cache.tested, 0, sizeof(cache.tested));
    }
    if (cache.tested[hd]) {
        return cache.supported[hd];
    }

    // Minimal flash_attn_ext op in a throwaway context — Q F32 (as the real
    // graph produces it), K/V F16 (model weight type), no mask. no_alloc
    // means tensor data is never allocated (only object headers), so a few
    // KB of context memory covers the probe and the whole thing costs
    // microseconds.
    struct ggml_init_params ip = {4096, /*mem_buffer*/ nullptr,
                                  /*no_alloc*/ true};
    struct ggml_context* pctx = ggml_init(ip);
    struct ggml_tensor* q =
            ggml_new_tensor_4d(pctx, GGML_TYPE_F32, hd, 1, 1, 1);
    struct ggml_tensor* k =
            ggml_new_tensor_4d(pctx, GGML_TYPE_F16, hd, 1, 1, 1);
    struct ggml_tensor* v =
            ggml_new_tensor_4d(pctx, GGML_TYPE_F16, hd, 1, 1, 1);
    struct ggml_tensor* op =
            ggml_flash_attn_ext(pctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    const bool supported = ggml_backend_supports_op(backend, op);
    ggml_free(pctx);

    cache.tested[hd] = true;
    cache.supported[hd] = supported;
    if (!supported) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: head_dim=%lld unsupported on this backend; using "
                         "manual SDPA\n",
                         __func__, (long long)hd);
    }
    return supported;
}

static struct ggml_tensor* sam3_attn_ext(
        struct ggml_context* ctx,
        struct ggml_tensor* Q,  // [HD, N_q,  NH, B]
        struct ggml_tensor* K,  // [HD, N_kv, NH, B]
        struct ggml_tensor*
                V,  // [HD, N_kv, NH, B]  (may be permuted/non-contig)
        struct ggml_tensor* mask,  // nullable, F16 additive mask
        float scale,
        float max_bias,
        float logit_softcap,
        bool full_precision = false,
        bool onnx_f32 = false) {
    // ggml's CUDA flash-attention kernel selection only accepts masks with
    // ne[2] == 1, and the Vulkan shader path has the same per-head bias
    // restriction; the DETR cross-attention box-RPB bias carries a per-head
    // dimension (mask ne[2] = NH). Route such masks through the manual path
    // below — ggml_soft_max_ext handles 4D masks on every backend.
    // F32 accumulation in CUDA flash attention still casts K/V to F16.
    // Explicit SAM2 source compatibility and SAM-HQ retain F32 operands.
    // The shared strict hint also prevents Vulkan from staging F32 as F16.
    if (!full_precision && !onnx_f32 &&
        sam3_fattn_hd_supported(sam3_probe_backend(), Q->ne[0]) &&
        (mask == nullptr || mask->ne[2] == 1)) {
        return ggml_flash_attn_ext(ctx, Q, K, V, mask, scale, max_bias,
                                   logit_softcap);
    }

    // Manual path doesn't implement ALiBi / logit-softcap; every SAM2/SAM3 call
    // site passes 0 for both, so just assert rather than emulate.
    GGML_ASSERT(max_bias == 0.0f &&
                "sam3_attn_ext manual path: ALiBi not supported");
    GGML_ASSERT(logit_softcap == 0.0f &&
                "sam3_attn_ext manual path: logit_softcap not supported");

    // ggml_mul_mat needs ne0 as the shared dim, and the V-permute below needs
    // contiguous storage. Force a copy for permuted views.
    auto* Kc = ggml_is_contiguous(K) ? K : ggml_cont(ctx, K);
    auto* Vc = ggml_is_contiguous(V) ? V : ggml_cont(ctx, V);

    // K^T·Q via ggml_mul_mat(K, Q): A^T·B with shared dim = ne0 = HD → [N_kv,
    // N_q, NH, B].
    auto* scores = ggml_mul_mat(ctx, Kc, Q);
    if (full_precision || onnx_f32) {
        ggml_prec_set_acc(scores, GGML_PREC_F32);
        ggml_mul_mat_set_hint(scores, GGML_HINT_STRICT_F32);
    }

    // Original ONNX exports round the scale before the softmax reduction.
    if (onnx_f32) {
        scores = ggml_scale(ctx, scores, scale);
        if (mask) {
            scores = ggml_add(ctx, scores, ggml_cast(ctx, mask, GGML_TYPE_F32));
            mask = nullptr;
        }
        scale = 1.0f;
    }
    scores = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
    if (onnx_f32) ggml_soft_max_set_hint(scores, GGML_HINT_ONNX_F32);

    // V·softmax: want out[hd, q] = Σ_k V[hd, k] · scores[k, q].
    // ggml_mul_mat(VT, scores) with VT=V^T [N_kv, HD] gives [HD, N_q].
    auto* VT = ggml_cont(
            ctx, ggml_permute(ctx, Vc, 1, 0, 2, 3));  // [N_kv, HD, NH, B]
    auto* out = ggml_mul_mat(ctx, VT, scores);        // [HD, N_q, NH, B]
    if (full_precision || onnx_f32) {
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_mul_mat_set_hint(out, GGML_HINT_STRICT_F32);
    }

    // flash_attn_ext returns [HD, NH, N_q, B] — swap dims 1↔2 to match.
    return ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
}

/*****************************************************************************
** Windowed-attention partition / unpartition (CUDA/Vulkan-compatible variant)
**
** ggml's GGML_OP_WIN_PART / GGML_OP_WIN_UNPART only ship with CPU and Metal
** backend implementations. When we build for CUDA or Vulkan, calling them
** aborts inside the backend ("op not supported"). We sidestep the gap by
** expressing the same op as a sequence of pad + reshape + permute + cont,
** all of which the CUDA and Vulkan backends implement.
**
** Forward (sam3_win_part): a[E, W, H, 1] → [E, w, w, npx*npy]
**   1. Zero-pad W → W' = npx*w and H → H' = npy*w via ggml_pad.
**   2. Reinterpret [E, W', H', 1] as [E*w, npx, w, npy]. We merge E with the
**      within-window x-axis to keep the whole thing 4D (ggml has no native
**      5D reshape). The math:
**         W' = w*npx, so dim-1 at position px*w + i1 lives at offset
**         (px*w + i1) * E in the source. Splitting that across the new
**         dims [E*w, npx] gives stride E for i1 (inside E*w) and stride
**         E*w for px — exactly what reshape produces.
**   3. Permute (0, 2, 1, 3) to put the two within-window axes adjacent.
**   4. ggml_cont to materialize the non-contig permute, then reshape to
**      [E, w, w, npx*npy]. The (npx, npy) → np merge follows row-major
**      conventions, so np = py*npx + px — matching the native op.
**
** Reverse (sam3_win_unpart) just runs the inverse, finishing with a view
** crop back to (w0, h0) when padding was added.
**
** Dispatch is a RUNTIME probe (mirrors sam3_backend_needs_mean_dim0): the
** compile-time GGML_USE_VULKAN guard never fires because AICore links every
** ggml backend into one library and picks the device at runtime. ggml-vulkan
** (and ggml-cuda) have no WIN_PART/WIN_UNPART kernel and silently skip such
** nodes in graph compute (ggml_vk_build_graph returns false; the output
** tensor is left unwritten), which corrupts every windowed attention block.
*****************************************************************************/

// Runtime variant: pad + reshape + permute + cont (Vulkan/CUDA compatible).
static struct ggml_tensor* sam3_win_part_compat(
        struct ggml_context* ctx,
        struct ggml_tensor* a,  // [E, W, H, 1] F32
        int w) {
    GGML_ASSERT(a->ne[3] == 1);
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    const int64_t E = a->ne[0];
    const int64_t W = a->ne[1];
    const int64_t H = a->ne[2];
    const int64_t px = (w - W % w) % w;
    const int64_t py = (w - H % w) % w;
    const int64_t npx = (W + px) / w;
    const int64_t npy = (H + py) / w;

    struct ggml_tensor* p = (px == 0 && py == 0)
                                    ? a
                                    : ggml_pad(ctx, a, 0, (int)px, (int)py,
                                               0);  // [E, W', H', 1]

    p = ggml_reshape_4d(ctx, p, E * w, npx, w, npy);  // 4D split, see header
    p = ggml_permute(ctx, p, 0, 2, 1, 3);  // [E*w, w, npx, npy] non-contig
    p = ggml_cont(ctx, p);                 // materialize
    p = ggml_reshape_4d(ctx, p, E, w, w, npx * npy);  // [E, w, w, np]
    return p;
}

static struct ggml_tensor* sam3_win_unpart_compat(
        struct ggml_context* ctx,
        struct ggml_tensor* a,  // [E, w, w, npx*npy] F32
        int w0,
        int h0,
        int w) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16);

    const int64_t E = a->ne[0];
    const int64_t px = (w - w0 % w) % w;
    const int64_t py = (w - h0 % w) % w;
    const int64_t Wp = w0 + px;
    const int64_t Hp = h0 + py;
    const int64_t npx = Wp / w;
    const int64_t npy = Hp / w;
    GGML_ASSERT(a->ne[3] == npx * npy);

    auto* p = ggml_reshape_4d(ctx, a, E * w, w, npx,
                              npy);        // split np → (npx, npy)
    p = ggml_permute(ctx, p, 0, 2, 1, 3);  // [E*w, npx, w, npy]
    p = ggml_cont(ctx, p);
    p = ggml_reshape_4d(ctx, p, E, Wp, Hp, 1);  // [E, W', H', 1]

    if (px == 0 && py == 0) {
        return p;
    }
    // Crop the zero-padded rows/cols added by win_part.
    auto* view =
            ggml_view_4d(ctx, p, E, w0, h0, 1, p->nb[1], p->nb[2], p->nb[3], 0);
    return ggml_cont(ctx, view);
}

// Only ggml-cpu ships a native WIN_PART/WIN_UNPART kernel — ggml-cuda,
// ggml-vulkan AND ggml-metal all lack it, and this fork's backends ABORT on
// unsupported ops ("unsupported op 'WIN_PART'", ggml-metal-ops.cpp) instead
// of failing gracefully. (The old "CPU and Metal keep the native form"
// assumption was never executed: Metal was unreachable until device
// resolution was fixed.) Fail-safe default: every non-CPU backend gets the
// pad + reshape + permute + cont expansion, built entirely from ops the
// Metal op table confirms are supported.
//
// The decision must come from the model's own backend via
// sam3_probe_backend(): the plugin worker builds graphs on a thread where
// the load-time g_sam3_backend is not set, and a null probe previously
// selected the native form — the root cause of the Metal encode abort.
static inline bool sam3_backend_needs_win_part_compat() {
    ggml_backend_t backend = sam3_probe_backend();
    if (!backend) {
        // No resolvable backend: the expansion runs correctly on every
        // backend including CPU, so build it rather than risking a native
        // op the executing backend may not ship.
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    // Canonical family id — same normalizer as sam3_find_dev_by_name.
    const char* reg =
            dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))
                : nullptr;
    if (!reg) {
        return true;
    }
    // Fail-safe: only ggml-cpu is known to ship WIN_PART/WIN_UNPART; every
    // GPU backend — current or future — takes the standard-op expansion.
    return ggml_common::registry_backend_id(reg) != "cpu";
}

static inline struct ggml_tensor* sam3_win_part(struct ggml_context* ctx,
                                                struct ggml_tensor* a,
                                                int w) {
    if (sam3_backend_needs_win_part_compat()) {
        return sam3_win_part_compat(ctx, a, w);
    }
    return ggml_win_part(ctx, a, w);
}

static inline struct ggml_tensor* sam3_win_unpart(struct ggml_context* ctx,
                                                  struct ggml_tensor* a,
                                                  int w0,
                                                  int h0,
                                                  int w) {
    if (sam3_backend_needs_win_part_compat()) {
        return sam3_win_unpart_compat(ctx, a, w0, h0, w);
    }
    return ggml_win_unpart(ctx, a, w0, h0, w);
}

/*****************************************************************************
** Global mean along dim 0  (CUDA/Vulkan-compatible variant)
**
** Original sites use ggml_pool_1d(POOL_AVG, T, T, 0) — kernel == stride == T,
** which is exactly a global average along dim 0. Neither ggml-cuda nor
** ggml-vulkan ship a POOL_1D kernel yet (only POOL_2D), so on those builds
** we route through ggml_mean instead — the canonical "mean along dim 0" op,
** implemented on every backend.
**
** NOTE for upstream: ggml_mean works on CPU and Metal too, so the #ifdef
** could be dropped and the pool_1d path retired entirely — keeping it gated
** here so the maintainer can decide what they prefer to land.
*****************************************************************************/

#if defined(GGML_USE_CUDA) || defined(GGML_USE_VULKAN)

static inline struct ggml_tensor* sam3_global_mean_dim0(
        struct ggml_context* ctx, struct ggml_tensor* a, int /*len_dim0*/) {
    return ggml_mean(ctx, a);
}

#else

// AICore links every ggml backend into one library and picks the device at
// runtime, so the compile-time GPU guard above never fires. ggml-cuda and
// ggml-vulkan ship no POOL_1D kernel (only POOL_2D), so on those backends we
// route through ggml_mean — the canonical "mean along dim 0" op — while CPU
// and Metal keep the native pool_1d form.
static inline bool sam3_backend_needs_mean_dim0() {
    ggml_backend_t backend = sam3_probe_backend();
    if (!backend) {
        // Fail safe: ggml_mean is implemented on every backend while pool_1d
        // is missing from CUDA/Vulkan (they abort on unsupported ops).
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    // Canonical family id — same normalizer as
    // sam3_backend_needs_win_part_compat().
    const char* reg =
            dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))
                : nullptr;
    if (!reg) return true;
    const std::string fam = ggml_common::registry_backend_id(reg);
    return fam == "cuda" || fam == "vulkan";
}

static inline struct ggml_tensor* sam3_global_mean_dim0(
        struct ggml_context* ctx, struct ggml_tensor* a, int len_dim0) {
    if (sam3_backend_needs_mean_dim0()) {
        return ggml_mean(ctx, a);
    }
    return ggml_pool_1d(ctx, a, GGML_OP_POOL_AVG, len_dim0, len_dim0, 0);
}

#endif  // GGML_USE_CUDA || GGML_USE_VULKAN

// Single ViT block forward: pre-norm → attn (window or global, with RoPE) →
// residual → pre-norm → MLP → residual x: [E, W, H, B] in ggml layout
// (following sam.cpp convention)
static struct ggml_tensor* sam3_vit_block_forward(struct ggml_context* ctx,
                                                  struct ggml_tensor* x,
                                                  const sam3_vit_block& blk,
                                                  const sam3_hparams& hp,
                                                  int block_idx) {
    const int E = hp.vit_embed_dim;     // 1024
    const int NH = hp.vit_num_heads;    // 16
    const int HD = hp.vit_head_dim();   // 64
    const int WS = hp.vit_window_size;  // 24
    const bool is_global = hp.is_global_attn(block_idx);
    const bool onnx_f32 =
            sam3_backend_is_cuda() && blk.qkv_w->type == GGML_TYPE_F32;
    GGML_ASSERT(!onnx_f32 || HD == 64);

    auto* shortcut = x;

    x = sam3_layer_norm(ctx, x, blk.norm1_w, blk.norm1_b, onnx_f32);

    const int64_t w0 = x->ne[1];
    const int64_t h0 = x->ne[2];

    if (!is_global) {
        // Window partition: [E, W, H, B] → [E, WS, WS, B*num_windows]
        x = sam3_win_part(ctx, x, WS);
    }

    const int64_t W_cur = x->ne[1];
    const int64_t H_cur = x->ne[2];
    const int64_t B_cur = x->ne[3];

    {
        auto* cur = sam3_vit_mul_mat(ctx, blk.qkv_w, x, onnx_f32);
        auto* qkv_bias = cur->type == GGML_TYPE_F16
                                 ? ggml_cast(ctx, blk.qkv_b, GGML_TYPE_F16)
                                 : blk.qkv_b;
        cur = ggml_add(ctx, cur, qkv_bias);
        // cur: [3*E, W_cur, H_cur, B_cur]

        struct ggml_tensor* Q = nullptr;
        struct ggml_tensor* K = nullptr;
        struct ggml_tensor* V = nullptr;

        // On CUDA, fuse QKV de-interleave, head layout, and Q/K RoPE into one
        // pass. The output is [HD, N, NH*B, 3], so all three views are already
        // contiguous in the layout consumed by flash attention.
        struct ggml_tensor* packed = nullptr;
        if (sam3_backend_is_cuda() && cur->type == GGML_TYPE_F16 &&
            blk.freqs_cis) {
            auto* candidate =
                    ggml_rope_custom_qkv(ctx, cur, blk.freqs_cis, HD, NH);
            if (ggml_backend_supports_op(sam3_probe_backend(), candidate)) {
                packed = candidate;
            }
        }

        if (packed) {
            const int64_t N = W_cur * H_cur;
            Q = ggml_view_3d(ctx, packed, HD, N, NH * B_cur, packed->nb[1],
                             packed->nb[2], 0);
            K = ggml_view_3d(ctx, packed, HD, N, NH * B_cur, packed->nb[1],
                             packed->nb[2], packed->nb[3]);
            V = ggml_view_3d(ctx, packed, HD, N, NH * B_cur, packed->nb[1],
                             packed->nb[2], 2 * packed->nb[3]);
            V = ggml_reshape_4d(ctx, V, HD, N, NH, B_cur);
        } else {
            // [3*E, W*H, B] -> [E, W*H, B, 3]
            cur = ggml_reshape_4d(ctx, cur, E, 3, W_cur * H_cur, B_cur);
            cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 3, 1, 2));

            Q = ggml_view_3d(ctx, cur, E, W_cur * H_cur, B_cur, cur->nb[1],
                             cur->nb[2], 0);
            K = ggml_view_3d(ctx, cur, E, W_cur * H_cur, B_cur, cur->nb[1],
                             cur->nb[2], cur->nb[3]);
            V = ggml_view_3d(ctx, cur, E, W_cur * H_cur, B_cur, cur->nb[1],
                             cur->nb[2], 2 * cur->nb[3]);

            Q = ggml_reshape_4d(ctx, Q, HD, NH, W_cur * H_cur, B_cur);
            Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
            Q = ggml_reshape_3d(ctx, Q, HD, W_cur * H_cur, NH * B_cur);

            K = ggml_reshape_4d(ctx, K, HD, NH, W_cur * H_cur, B_cur);
            K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
            K = ggml_reshape_3d(ctx, K, HD, W_cur * H_cur, NH * B_cur);

            V = ggml_reshape_4d(ctx, V, HD, NH, W_cur * H_cur, B_cur);
            V = ggml_permute(ctx, V, 0, 2, 1, 3);

            if (blk.freqs_cis) {
                Q = sam3_apply_rope(ctx, Q, blk.freqs_cis, true, onnx_f32);
                K = sam3_apply_rope(ctx, K, blk.freqs_cis, false, onnx_f32);
            }
        }

        // ggml's CUDA flash-attention kernel requires F32 Q, while K and V
        // natively accept F16. This is the only promotion in the QKV path.
        if (Q->type == GGML_TYPE_F16) {
            Q = ggml_cast(ctx, Q, GGML_TYPE_F32);
        }

        Q = ggml_reshape_4d(ctx, Q, HD, W_cur * H_cur, NH, B_cur);
        K = ggml_reshape_4d(ctx, K, HD, W_cur * H_cur, NH, B_cur);

        // The original F32 export multiplies the two Q/K fourth-root
        // scales, giving the float immediately below 1/sqrt(64).
        const float scale = onnx_f32 ? 0x1.fffffep-4f : 1.0f / sqrtf((float)HD);
        auto* attn_out = sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f,
                                       onnx_f32, onnx_f32);
        // flash_attn_ext returns [HD, NH, N, B_cur] — HD and NH adjacent,
        // so reshaping directly to [E, W, H, B] is correct.
        x = ggml_reshape_4d(ctx, attn_out, E, W_cur, H_cur, B_cur);

        x = onnx_f32 ? sam3_vit_mul_mat(ctx, blk.proj_w, x, true, true)
                     : ggml_mul_mat(ctx, blk.proj_w, x);
        x = ggml_add(ctx, x, blk.proj_b);
    }

    if (!is_global) {
        x = sam3_win_unpart(ctx, x, w0, h0, WS);
    }

    x = ggml_add(ctx, shortcut, x);

    shortcut = x;
    x = sam3_layer_norm(ctx, x, blk.norm2_w, blk.norm2_b, onnx_f32);

    x = sam3_vit_mul_mat(ctx, blk.mlp_fc1_w, x, onnx_f32);
    auto* fc1_bias = x->type == GGML_TYPE_F16
                             ? ggml_cast(ctx, blk.mlp_fc1_b, GGML_TYPE_F16)
                             : blk.mlp_fc1_b;
    x = ggml_add(ctx, x, fc1_bias);
    x = ggml_gelu_erf(ctx, x);
    if (onnx_f32) ggml_elementwise_set_hint(x, GGML_HINT_ONNX_F32);
    x = onnx_f32 ? sam3_vit_mul_mat(ctx, blk.mlp_fc2_w, x, true)
                 : ggml_mul_mat(ctx, blk.mlp_fc2_w, x);
    x = ggml_add(ctx, x, blk.mlp_fc2_b);

    x = ggml_add(ctx, shortcut, x);

    return x;
}

// Build the full ViT graph.
// Input: [img_size, img_size, 3, 1] (ggml convention: [W, H, C, B])
// Output: [E, W, H, 1] where E=1024, W=H=72
static struct ggml_tensor* sam3_build_vit_prefix_graph(
        struct ggml_context* ctx,
        struct ggml_tensor* input,
        const sam3_model& model) {
    const auto& hp = model.hparams;
    const int E = hp.vit_embed_dim;  // 1024
    const int H = hp.n_img_embd();   // 72
    const int W = hp.n_img_embd();   // 72
    const bool onnx_f32 = sam3_backend_is_cuda() &&
                          model.vit.patch_embed_w->type == GGML_TYPE_F32;

    // Patch embedding: ggml conv outputs [W, H, E, 1], permute to [E, W, H, B]
    auto* x = onnx_f32
                      ? sam2_conv_2d(ctx, model.vit.patch_embed_w, input,
                                     model.vit.patch_embed_w->ne[0], 0, true,
                                     true)
                      : ggml_conv_2d_sk_p0(ctx, model.vit.patch_embed_w, input);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));

    // pos_embed [E, 24, 24] is Hiera pretrained resolution — tile 3x3 to [E,
    // 72, 72]
    auto* pos_2d = model.vit.pos_embed;
    auto* pos_target = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, E, W, H, 1);
    auto* pos_tiled = ggml_repeat(ctx, pos_2d, pos_target);

    x = ggml_add(ctx, x, pos_tiled);

    x = sam3_layer_norm(ctx, x, model.vit.ln_pre_w, model.vit.ln_pre_b,
                        onnx_f32);

    return x;
}

// Build the full ViT graph.
// Input: [img_size, img_size, 3, 1] (ggml convention: [W, H, C, B])
// Output: [E, W, H, 1] where E=1024, W=H=72
static struct ggml_tensor* sam3_build_vit_graph(struct ggml_context* ctx,
                                                struct ggml_tensor* input,
                                                const sam3_model& model) {
    const auto& hp = model.hparams;

    struct ggml_tensor* x = sam3_build_vit_prefix_graph(ctx, input, model);

    // ── 32 transformer blocks ─────────────────────────────────────────────
    for (int i = 0; i < hp.vit_depth; ++i) {
        x = sam3_vit_block_forward(ctx, x, model.vit.blocks[i], hp, i);
    }

    // Output: [E, W, H, 1] = [1024, 72, 72, 1]
    return x;
}

/*****************************************************************************
** Neck (SimpleFPN) — graph building
*****************************************************************************/

// Build the SimpleFPN neck graph for one path (detector or tracker).
// Input is the shared ViT output converted to conv layout [W, H, E, B].
// Output: 4 feature maps at different scales in [C, W, H, B] layout.
//   out[0]: [256, 288, 288, B]  (4× upsample)
//   out[1]: [256, 144, 144, B]  (2× upsample)
//   out[2]: [256,  72,  72, B]  (1×)
//   out[3]: [256,  36,  36, B]  (0.5× downsample)
static void sam3_build_neck_graph(struct ggml_context* ctx,
                                  struct ggml_tensor* x,
                                  const sam3_neck& neck,
                                  struct ggml_tensor* out[4]) {
    const bool onnx_f32 = sam3_backend_is_cuda() &&
                          neck.scales[0].deconv1_w->type == GGML_TYPE_F32;
    auto deconv = [&](ggml_tensor* input, ggml_tensor* weight) {
        if (!onnx_f32)
            return ggml_conv_transpose_2d_p0(
                    ctx, sam3_conv_transpose_weight(ctx, weight), input, 2);
        // Keep all four spatial phases in one F32 product. Splitting them
        // changes cuBLAS reduction order even with identical F32 operands.
        const int64_t width = input->ne[0], height = input->ne[1];
        const int64_t batch = input->ne[3], channels = weight->ne[2];
        GGML_ASSERT(weight->ne[0] == 2 && weight->ne[1] == 2 &&
                    weight->type == GGML_TYPE_F32);
        auto* matrix =
                ggml_reshape_2d(ctx, weight, 4 * channels, weight->ne[3]);
        matrix = ggml_cont(ctx, ggml_transpose(ctx, matrix));
        auto* pixels = ggml_reshape_3d(ctx, input, width * height, input->ne[2],
                                       batch);
        pixels = ggml_cont(ctx, ggml_permute(ctx, pixels, 1, 0, 2, 3));
        auto* result = ggml_mul_mat(ctx, matrix, pixels);
        ggml_prec_set_acc(result, GGML_PREC_F32);
        ggml_mul_mat_set_hint(result, GGML_HINT_STRICT_F32);
        result = ggml_reshape_4d(ctx, result, 4, channels, width * height,
                                 batch);
        result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
        result = ggml_reshape_4d(ctx, result, 2, 2, width,
                                 height * channels * batch);
        result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
        return ggml_reshape_4d(ctx, result, 2 * width, 2 * height, channels,
                               batch);
    };
    auto conv = [&](ggml_tensor* input, ggml_tensor* weight, int padding) {
        if (!onnx_f32)
            return sam2_conv_2d(ctx, weight, input, 1, padding, false);
        auto* columns = ggml_im2col(ctx, weight, input, 1, 1, padding, padding,
                                    1, 1, true, GGML_TYPE_F32);
        const int64_t width = columns->ne[1], height = columns->ne[2];
        const int64_t batch = columns->ne[3], inner = columns->ne[0];
        auto* result = ggml_mul_mat(
                ctx, ggml_reshape_2d(ctx, weight, inner, weight->ne[3]),
                ggml_reshape_2d(ctx, columns, inner, width * height * batch));
        ggml_prec_set_acc(result, GGML_PREC_F32);
        // Source F32 neck convolutions accumulate in increasing-K FMA order.
        // cuBLAS uses a different reduction even with F32 precision.
        ggml_mul_mat_set_hint(result, GGML_HINT_SERIAL_F32);
        result = ggml_reshape_4d(ctx, result, weight->ne[3], width, height,
                                 batch);
        return ggml_cont(ctx, ggml_permute(ctx, result, 2, 0, 1, 3));
    };
    // Helper: add bias to conv output.
    // Conv output is [W, H, C, B]. Bias is [C] (1D).
    // Reshape bias to [1, 1, C, 1] so ggml_repeat can broadcast.
    auto add_bias = [&](struct ggml_tensor * conv_out,
                        struct ggml_tensor * bias) -> struct ggml_tensor* {
        auto* b3d = ggml_reshape_3d(ctx, bias, 1, 1, bias->ne[0]);
        return ggml_add(ctx, conv_out, ggml_repeat(ctx, b3d, conv_out));
    };

    // Scale 0 (4× upsample)
    {
        auto* s0 = deconv(x, neck.scales[0].deconv1_w);
        s0 = add_bias(s0, neck.scales[0].deconv1_b);
        s0 = ggml_gelu_erf(ctx, s0);
        if (onnx_f32) ggml_elementwise_set_hint(s0, GGML_HINT_ONNX_F32);
        s0 = deconv(s0, neck.scales[0].deconv2_w);
        s0 = add_bias(s0, neck.scales[0].deconv2_b);
        s0 = conv(s0, neck.scales[0].conv1x1_w, 0);
        s0 = add_bias(s0, neck.scales[0].conv1x1_b);
        s0 = conv(s0, neck.scales[0].conv3x3_w, 1);
        s0 = add_bias(s0, neck.scales[0].conv3x3_b);
        out[0] = ggml_cont(ctx, ggml_permute(ctx, s0, 1, 2, 0, 3));
    }

    // Scale 1 (2× upsample)
    {
        auto* s1 = deconv(x, neck.scales[1].deconv1_w);
        s1 = add_bias(s1, neck.scales[1].deconv1_b);
        s1 = conv(s1, neck.scales[1].conv1x1_w, 0);
        s1 = add_bias(s1, neck.scales[1].conv1x1_b);
        s1 = conv(s1, neck.scales[1].conv3x3_w, 1);
        s1 = add_bias(s1, neck.scales[1].conv3x3_b);
        out[1] = ggml_cont(ctx, ggml_permute(ctx, s1, 1, 2, 0, 3));
    }

    // Scale 2 (1×)
    {
        auto* s2 = conv(x, neck.scales[2].conv1x1_w, 0);
        s2 = add_bias(s2, neck.scales[2].conv1x1_b);
        s2 = conv(s2, neck.scales[2].conv3x3_w, 1);
        s2 = add_bias(s2, neck.scales[2].conv3x3_b);
        out[2] = ggml_cont(ctx, ggml_permute(ctx, s2, 1, 2, 0, 3));
    }

    // Scale 3 (0.5× downsample)
    {
        auto* s3 = ggml_pool_2d(ctx, x, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
        s3 = conv(s3, neck.scales[3].conv1x1_w, 0);
        s3 = add_bias(s3, neck.scales[3].conv1x1_b);
        s3 = conv(s3, neck.scales[3].conv3x3_w, 1);
        s3 = add_bias(s3, neck.scales[3].conv3x3_b);
        out[3] = ggml_cont(ctx, ggml_permute(ctx, s3, 1, 2, 0, 3));
    }
}

/*****************************************************************************
** Text Encoder — graph building (Phase 4)
*****************************************************************************/

// Build a causal (lower-triangular) attention mask for the text encoder.
// Returns: [L, L] F16 tensor. mask[kv][q] = 0 if kv <= q, -inf otherwise.
// Marked as input — caller must upload data via ggml_backend_tensor_set after
// alloc.
static struct ggml_tensor* sam3_build_causal_mask(struct ggml_context* ctx,
                                                  int L) {
    auto* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, L, L);
    ggml_set_name(mask, "causal_mask");
    ggml_set_input(mask);
    return mask;
}

// Fill a pre-allocated causal mask buffer (host-side, F16).
// mask_data must hold L*L ggml_fp16_t values.
static void sam3_fill_causal_mask(ggml_fp16_t* mask_data, int L) {
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neginf = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < L; ++q) {
        for (int kv = 0; kv < L; ++kv) {
            mask_data[kv + q * L] = (kv <= q) ? zero : neginf;
        }
    }
}

// Single text encoder block forward pass.
// Input x: [E, L] where E=text_width=1024, L=seq_len (typically 32).
// causal_mask: [L, L] F16 additive mask for ggml_flash_attn_ext.
// Returns: [E, L]
static struct ggml_tensor* sam3_text_block_forward(
        struct ggml_context* ctx,
        struct ggml_tensor* x,
        const sam3_text_block& blk,
        const sam3_hparams& hp,
        struct ggml_tensor* causal_mask,
        int block_idx) {
    const int E = hp.text_width;   // 1024
    const int NH = hp.text_heads;  // 16
    const int HD = E / NH;         // 64
    const int64_t L = x->ne[1];    // sequence length
    const bool onnx_f32 =
            sam3_backend_is_cuda() && blk.attn_in_proj_w->type == GGML_TYPE_F32;

    auto* shortcut = x;
    x = sam3_layer_norm(ctx, x, blk.ln1_w, blk.ln1_b, onnx_f32);
    sam3_name_tensorf(x, "text_block_%02d_after_ln1", block_idx);

    auto* qkv = ggml_mul_mat(ctx, blk.attn_in_proj_w, x);
    if (onnx_f32) ggml_mul_mat_set_hint(qkv, GGML_HINT_ONNX_F32);
    qkv = ggml_add(ctx, qkv, blk.attn_in_proj_b);
    sam3_name_tensorf(qkv, "text_block_%02d_qkv", block_idx);

    // [3*E, L] → [E, 3, L] → permute → [E, L, 3]
    qkv = ggml_reshape_3d(ctx, qkv, E, 3, L);
    qkv = ggml_cont(ctx, ggml_permute(ctx, qkv, 0, 2, 1, 3));
    // qkv: [E, L, 3]

    auto* Q = ggml_view_2d(ctx, qkv, E, L, qkv->nb[1], 0);
    auto* K = ggml_view_2d(ctx, qkv, E, L, qkv->nb[1], 1 * qkv->nb[2]);
    auto* V = ggml_view_2d(ctx, qkv, E, L, qkv->nb[1], 2 * qkv->nb[2]);

    // [E, L] → [HD, NH, L] → permute → [HD, L, NH, 1]
    Q = ggml_reshape_3d(ctx, Q, HD, NH, L);
    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
    Q = ggml_reshape_4d(ctx, Q, HD, L, NH, 1);

    K = ggml_reshape_3d(ctx, K, HD, NH, L);
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
    K = ggml_reshape_4d(ctx, K, HD, L, NH, 1);

    V = ggml_reshape_3d(ctx, V, HD, NH, L);
    V = ggml_permute(ctx, V, 0, 2, 1,
                     3);  // non-contiguous; flash_attn uses strides

    float scale = 1.0f / sqrtf((float)HD);
    if (onnx_f32) {
        const float factor = sqrtf(scale);
        scale = factor * factor;
    }
    auto* attn_out = sam3_attn_ext(ctx, Q, K, V, causal_mask, scale, 0.0f, 0.0f,
                                   true, onnx_f32);
    x = ggml_reshape_2d(ctx, attn_out, E, L);

    x = ggml_mul_mat(ctx, blk.attn_out_proj_w, x);
    if (onnx_f32) ggml_mul_mat_set_hint(x, GGML_HINT_ONNX_F32);
    x = ggml_add(ctx, x, blk.attn_out_proj_b);

    if (blk.ls1) {
        x = ggml_mul(ctx, x, blk.ls1);
    }
    sam3_name_tensorf(x, "text_block_%02d_attn_out", block_idx);

    x = ggml_add(ctx, shortcut, x);
    sam3_name_tensorf(x, "text_block_%02d_after_attn_residual", block_idx);

    shortcut = x;
    x = sam3_layer_norm(ctx, x, blk.ln2_w, blk.ln2_b, onnx_f32);
    sam3_name_tensorf(x, "text_block_%02d_after_ln2", block_idx);

    x = ggml_mul_mat(ctx, blk.mlp_fc1_w, x);
    if (onnx_f32) ggml_mul_mat_set_hint(x, GGML_HINT_ONNX_F32);
    x = ggml_add(ctx, x, blk.mlp_fc1_b);
    sam3_name_tensorf(x, "text_block_%02d_mlp_fc1", block_idx);
    x = ggml_gelu_erf(ctx, x);
    if (onnx_f32) ggml_elementwise_set_hint(x, GGML_HINT_ONNX_F32);
    sam3_name_tensorf(x, "text_block_%02d_mlp_gelu", block_idx);
    x = ggml_mul_mat(ctx, blk.mlp_fc2_w, x);
    if (onnx_f32) ggml_mul_mat_set_hint(x, GGML_HINT_ONNX_F32);
    x = ggml_add(ctx, x, blk.mlp_fc2_b);

    if (blk.ls2) {
        x = ggml_mul(ctx, x, blk.ls2);
    }
    sam3_name_tensorf(x, "text_block_%02d_mlp_out", block_idx);

    x = ggml_add(ctx, shortcut, x);
    sam3_name_tensorf(x, "text_block_%02d_out", block_idx);

    return x;
}

// Build the full text encoder computation graph.
// token_ids: [L] int32 tensor (BPE token IDs, padded to ctx_len with 0s).
//            Must be marked as input by caller; data uploaded after alloc.
// Returns: text_features tensor [text_out_dim, L] = [256, L].
// Also creates the causal mask internally (marked as input).
static struct ggml_tensor* sam3_build_text_encoder_graph(
        struct ggml_context* ctx,
        struct ggml_tensor* token_ids,
        const sam3_model& model) {
    const auto& hp = model.hparams;
    const auto& enc = model.text_enc;
    const int L = hp.text_ctx_len;  // 32

    auto* x = ggml_get_rows(ctx, enc.token_embed_w, token_ids);
    ggml_set_name(x, "text_token_embed");

    x = ggml_add(ctx, x, enc.pos_embed);
    ggml_set_name(x, "text_after_pos_embed");

    auto* causal_mask = sam3_build_causal_mask(ctx, L);

    for (int i = 0; i < hp.text_layers; ++i) {
        x = sam3_text_block_forward(ctx, x, enc.blocks[i], hp, causal_mask, i);
    }

    const bool onnx_f32 =
            sam3_backend_is_cuda() && enc.ln_final_w->type == GGML_TYPE_F32;
    // The original terminal text node uses SkipLayerNorm, unlike block norms.
    x = sam3_layer_norm(ctx, x, enc.ln_final_w, enc.ln_final_b, onnx_f32,
                        onnx_f32);
    ggml_set_name(x, "text_final_ln");

    // Resizer: project 1024 → 256
    x = ggml_mul_mat(ctx, enc.resizer_w, x);
    if (sam3_backend_is_cuda() && enc.resizer_w->type == GGML_TYPE_F32) {
        ggml_mul_mat_set_hint(x, GGML_HINT_ONNX_F32);
    }
    x = ggml_add(ctx, x, enc.resizer_b);
    ggml_set_name(x, "text_features_2d");

    return x;
}

/*****************************************************************************
** SAM2 — Hiera Backbone Graph Building
*****************************************************************************/

// Bicubic interpolation of a [C, H_in, W_in] tensor on CPU to [C, H_out,
// W_out]. Used for background positional embedding interpolation.
static void sam2_bicubic_interpolate_cpu(const float* src,
                                         int C,
                                         int H_in,
                                         int W_in,
                                         float* dst,
                                         int H_out,
                                         int W_out) {
    // Keys cubic kernel with a = -0.75 (matching PyTorch's bicubic
    // interpolation) w(x) = (a+2)|x|^3 - (a+3)|x|^2 + 1,          |x| <= 1 w(x)
    // = a|x|^3 - 5a|x|^2 + 8a|x| - 4a,        1 < |x| < 2
    auto cubic = [](float x) -> float {
        x = fabsf(x);
        if (x < 1.0f) return (1.25f * x - 2.25f) * x * x + 1.0f;
        if (x < 2.0f) return ((-0.75f * x + 3.75f) * x - 6.0f) * x + 3.0f;
        return 0.0f;
    };

    // Precompute per-row and per-column interpolation weights: they depend only
    // on the output coordinate, not on the channel, so computing them once per
    // (y, x) instead of once per (c, y, x) removes C-1 redundant evaluations of
    // the cubic kernel (C = 768 for Hiera → ~768x fewer cubic() calls).
    std::vector<int> y_src(H_out * 4);
    std::vector<float> y_w(H_out * 4);
    for (int y = 0; y < H_out; ++y) {
        float fy = ((float)y + 0.5f) * (float)H_in / (float)H_out - 0.5f;
        int iy = (int)floorf(fy);
        float dy = fy - iy;
        for (int jj = -1; jj <= 2; ++jj) {
            y_src[y * 4 + (jj + 1)] = std::min(std::max(iy + jj, 0), H_in - 1);
            y_w[y * 4 + (jj + 1)] = cubic(dy - jj);
        }
    }
    std::vector<int> x_src(W_out * 4);
    std::vector<float> x_w(W_out * 4);
    for (int x = 0; x < W_out; ++x) {
        float fx = ((float)x + 0.5f) * (float)W_in / (float)W_out - 0.5f;
        int ix = (int)floorf(fx);
        float dx = fx - ix;
        for (int ii = -1; ii <= 2; ++ii) {
            x_src[x * 4 + (ii + 1)] = std::min(std::max(ix + ii, 0), W_in - 1);
            x_w[x * 4 + (ii + 1)] = cubic(dx - ii);
        }
    }

    const int H_outW_out = H_out * W_out;
    for (int c = 0; c < C; ++c) {
        const float* src_c = src + c * H_in * W_in;
        float* dst_c = dst + c * H_outW_out;
        for (int y = 0; y < H_out; ++y) {
            const int* ys = &y_src[y * 4];
            const float* wy = &y_w[y * 4];
            for (int x = 0; x < W_out; ++x) {
                const int* xs = &x_src[x * 4];
                const float* wx = &x_w[x * 4];
                float val = 0.0f;
                for (int jj = 0; jj < 4; ++jj) {
                    const float* row = src_c + ys[jj] * W_in;
                    const float wyj = wy[jj];
                    val += wyj * (wx[0] * row[xs[0]] + wx[1] * row[xs[1]] +
                                  wx[2] * row[xs[2]] + wx[3] * row[xs[3]]);
                }
                dst_c[y * W_out + x] = val;
            }
        }
    }
}

// Compute Hiera positional embedding on CPU.
// Returns [E, H, W] in ggml column-major layout: element (e, x, y) at flat
// index e + x*E + y*E*W. PE = bicubic_interp(pos_embed_bkg, (H, W)) +
// tile(pos_embed_window, (H/W0, W/W0))
static std::vector<float> sam2_compute_pos_embed(const sam3_model& model,
                                                 int H,
                                                 int W) {
    const auto& hp = model.hparams;
    const int E = hp.hiera_embed_dim;
    const int bkg_h = hp.hiera_pos_embed_bkg_h;
    const int bkg_w = hp.hiera_pos_embed_bkg_w;
    const int ws = hp.hiera_window_spec[0];

    // The PE depends only on the model weights + (H, W), so it is invariant
    // across encodes of the same model at the same resolution. Recomputing it
    // per frame costs hundreds of ms (bicubic over E*H*W) plus two GPU→CPU and
    // one CPU→GPU round-trip — cache it. Keyed on the hparams that shape the
    // output (not the model pointer) so a model reload with the same layout
    // still reuses the entry safely.
    struct pe_cache_key {
        int E, H, W, bkg_h, bkg_w, ws;
        bool operator==(const pe_cache_key& o) const {
            return E == o.E && H == o.H && W == o.W && bkg_h == o.bkg_h &&
                   bkg_w == o.bkg_w && ws == o.ws;
        }
    };
    static pe_cache_key cache_key = {0, 0, 0, 0, 0, 0};
    static std::vector<float> cache_pe;
    if (cache_key == pe_cache_key{E, H, W, bkg_h, bkg_w, ws} &&
        !cache_pe.empty()) {
        return cache_pe;
    }
    cache_key = pe_cache_key{E, H, W, bkg_h, bkg_w, ws};

    // Read background PE from GPU.
    // Registered as [bkg_w, bkg_h, E, 1] in ggml; raw bytes match PyTorch NCHW
    // [1,E,H,W]. ggml flat index for ne=[W,H,E,1]: w + h*W + e*W*H = same as
    // CHW[e,h,w] = e*H*W + h*W + w. So we can use the raw data directly as CHW
    // layout for bicubic interpolation.
    std::vector<float> bkg_chw(E * bkg_h * bkg_w);
    ggml_backend_tensor_get(model.hiera.pos_embed, bkg_chw.data(), 0,
                            bkg_chw.size() * sizeof(float));

    // Bicubic interpolate to [E, H, W]
    std::vector<float> bkg_interp(E * H * W);
    sam2_bicubic_interpolate_cpu(bkg_chw.data(), E, bkg_h, bkg_w,
                                 bkg_interp.data(), H, W);

    // Read window PE from GPU: registered [ws, ws, E, 1], raw bytes = CHW [E,
    // ws, ws]
    std::vector<float> win_chw(E * ws * ws);
    ggml_backend_tensor_get(model.hiera.pos_embed_window, win_chw.data(), 0,
                            win_chw.size() * sizeof(float));

    // Tile window PE to [E, H, W]
    std::vector<float> win_tiled(E * H * W);
    for (int e = 0; e < E; ++e)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                win_tiled[e * H * W + y * W + x] =
                        win_chw[e * ws * ws + (y % ws) * ws + (x % ws)];

    // Sum and convert to ggml layout [E, W, H, 1]
    std::vector<float> pe(E * H * W);
    for (int e = 0; e < E; ++e)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                pe[e + x * E + y * E * W] = bkg_interp[e * H * W + y * W + x] +
                                            win_tiled[e * H * W + y * W + x];

    cache_pe = pe;
    return cache_pe;
}

// Window partition: [B, H, W, C] -> [B*nW, ws, ws, C] with padding if needed.
// In ggml layout: input ne = {C, W, H, B}, output ne = {C, ws, ws, B*nW}.
// Pad H, W to be divisible by ws.  Returns (padded_H, padded_W) in pad_hw.
//
// The algorithm (4D ggml only):
//   1. Reshape [C, Wp, Hp, B] -> [C*ws, nW_w, Hp, B]    -- group W into windows
//   2. Permute (0,2,1,3)      -> [C*ws, Hp, nW_w, B]     -- move H before nW_w
//   3. Cont
//   4. Reshape                 -> [C*ws, ws, nW_h, nW_w*B] -- split H into
//   windows
//   5. Permute (0,2,1,3)      -> [C*ws, nW_h, ws, nW_w*B] -- move nW_h before
//   local-H
//      ... NO!  Step 5 swaps local-H with window-H-index, corrupting the data.
//      After step 4, ne[1]=ws is already local-H and ne[2]=nW_h is the window
//      index. Skipping step 5 gives the correct layout where each window
//      contains contiguous spatial data.  Reshape directly to the final shape.
//   5. Reshape                 -> [C, ws, ws, nW*B]        -- split C*ws -> (C,
//   ws)
//
// ── Window ordering: n = nw_h + nw_w*nW_h  (H-major, reversed from typical).
static struct ggml_tensor* sam2_window_partition(struct ggml_context* ctx,
                                                 struct ggml_tensor* x,
                                                 int ws,
                                                 int pad_hw[2]) {
    // ggml layout: ne = {C, W, H, B}
    const int64_t C = x->ne[0];
    const int64_t W = x->ne[1];
    const int64_t H = x->ne[2];
    const int64_t B = x->ne[3];

    // Pad to ws-divisible
    int64_t Hp = ((H + ws - 1) / ws) * ws;
    int64_t Wp = ((W + ws - 1) / ws) * ws;
    pad_hw[0] = (int)Hp;
    pad_hw[1] = (int)Wp;

    if (Hp != H || Wp != W) {
        x = ggml_pad(ctx, x, 0, (int)(Wp - W), (int)(Hp - H), 0);
    }

    int64_t nW_w = Wp / ws;
    int64_t nW_h = Hp / ws;
    int64_t nW = nW_w * nW_h;

    // Step 1: Reshape [C, Wp, Hp, B] -> [C*ws, nW_w, Hp, B]
    auto* r1 = ggml_reshape_4d(ctx, x, C * ws, nW_w, Hp, B);
    // Step 2: Permute to [C*ws, Hp, nW_w, B]
    auto* p1 = ggml_permute(ctx, r1, 0, 2, 1, 3);
    // Step 3: Cont
    auto* c1 = ggml_cont(ctx, p1);
    // Step 4: Reshape [C*ws, Hp, nW_w, B] -> [C*ws, ws, nW_h, nW_w*B]
    //   Splits dim 1 (Hp = ws*nW_h) into (ws=local_H, nW_h=window_H_index)
    auto* r2 = ggml_reshape_4d(ctx, c1, C * ws, ws, nW_h, nW_w * B);
    // Step 5 (direct reshape, no permute):
    //   [C*ws, ws, nW_h, nW_w*B] -> [C, ws, ws, nW*B]
    //   Splits dim 0 (C*ws) into (C, ws=local_W) and merges dims 2,3.
    auto* out = ggml_reshape_4d(ctx, r2, C, ws, ws, nW * B);

    return out;
}

// Window unpartition: reverse of sam2_window_partition.
// Input ne = {C, ws, ws, nW*B}, output ne = {C, orig_W, orig_H, B}.
//
// Reverses the partition steps:
//   1. Reshape [C, ws, ws, nW*B] -> [C*ws, ws, nW_h, nW_w*B]
//   2. Reshape [C*ws, ws, nW_h, nW_w*B] -> [C*ws, Hp, nW_w, B]  (merge local-H
//   with nW_h)
//   3. Permute (0,2,1,3) -> [C*ws, nW_w, Hp, B]
//   4. Cont
//   5. Reshape [C*ws, nW_w, Hp, B] -> [C, Wp, Hp, B]
//   6. Crop to (orig_W, orig_H)
static struct ggml_tensor* sam2_window_unpartition(struct ggml_context* ctx,
                                                   struct ggml_tensor* x,
                                                   int ws,
                                                   int pad_hw[2],
                                                   int orig_H,
                                                   int orig_W,
                                                   int B) {
    const int64_t C = x->ne[0];
    int64_t Hp = pad_hw[0];
    int64_t Wp = pad_hw[1];
    int64_t nW_h = Hp / ws;
    int64_t nW_w = Wp / ws;

    // Step 1: Reshape [C, ws, ws, nW*B] -> [C*ws, ws, nW_h, nW_w*B]
    //   Merges (C, local_W=ws) into C*ws; splits nW into (nW_h, nW_w*B).
    auto* r1 = ggml_reshape_4d(ctx, x, C * ws, ws, nW_h, nW_w * B);

    // Step 2: Reshape [C*ws, ws, nW_h, nW_w*B] -> [C*ws, Hp, nW_w, B]
    //   Merges (local_H=ws, nW_h) into Hp=ws*nW_h; splits nW_w*B into (nW_w,
    //   B).
    auto* r2 = ggml_reshape_4d(ctx, r1, C * ws, Hp, nW_w, B);

    // Step 3: Permute to [C*ws, nW_w, Hp, B]
    auto* p1 = ggml_permute(ctx, r2, 0, 2, 1, 3);

    // Step 4: Cont
    auto* c1 = ggml_cont(ctx, p1);

    // Step 5: Reshape [C*ws, nW_w, Hp, B] -> [C, Wp, Hp, B]
    //   Splits (C*ws) with nW_w to recover (C, Wp=ws*nW_w).
    auto* out = ggml_reshape_4d(ctx, c1, C, Wp, Hp, B);

    // Step 6: Crop if padded
    if (Hp != orig_H || Wp != orig_W) {
        out = ggml_view_4d(ctx, out, C, orig_W, orig_H, B, out->nb[1],
                           out->nb[2], out->nb[3], 0);
        out = ggml_cont(ctx, out);
    }

    return out;
}

// MaxPool2d with kernel=2, stride=2 on spatial dims (ne[1]=W, ne[2]=H).
// Input: [C, W, H, B] -> output: [C, W/2, H/2, B]
// ggml_pool_2d operates on ne[0] and ne[1], so we permute to [W, H, C, B],
// pool, then permute back to [C, W/2, H/2, B].
static struct ggml_tensor* sam2_maxpool_2d(struct ggml_context* ctx,
                                           struct ggml_tensor* x) {
    // [C, W, H, B] -> [W, H, C, B]   (permute(2,0,1,3))
    auto* perm = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
    // Pool on ne[0]=W, ne[1]=H -> [W/2, H/2, C, B]
    auto* pooled = ggml_pool_2d(ctx, perm, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
    // [W/2, H/2, C, B] -> [C, W/2, H/2, B]   (permute(1,2,0,3))
    auto* out = ggml_cont(ctx, ggml_permute(ctx, pooled, 1, 2, 0, 3));
    return out;
}

// Single Hiera MultiScaleBlock forward pass.
static struct ggml_tensor* sam2_hiera_block_forward(
        struct ggml_context* ctx,
        struct ggml_tensor* x,
        const sam2_hiera_block& blk,
        int spatial_H,
        int spatial_W,
        aicore_sam2_profile profile) {
    const bool source_compatibility = profile != AICORE_SAM2_PROFILE_NATIVE;
    const int64_t C_in = blk.dim_in;
    const int64_t C_out = blk.dim_out;
    const int B = 1;

    // ── 1. Pre-norm ──────────────────────────────────────────────────────
    // x: [C_in, W, H, B]
    auto* normed = ggml_norm(ctx, x, 1e-6f);
    normed = ggml_mul(
            ctx, normed,
            ggml_repeat(ctx, ggml_reshape_4d(ctx, blk.norm1_w, C_in, 1, 1, 1),
                        normed));
    normed = ggml_add(
            ctx, normed,
            ggml_repeat(ctx, ggml_reshape_4d(ctx, blk.norm1_b, C_in, 1, 1, 1),
                        normed));

    // ── 2. Shortcut with dimension projection and/or Q-stride pooling ──
    struct ggml_tensor* shortcut;
    if (C_in != C_out) {
        // Linear projection on normed input: [C_in, W, H, B] -> [C_out, W, H,
        // B]
        auto* flat =
                ggml_reshape_2d(ctx, normed, C_in, spatial_W * spatial_H * B);
        auto* proj = ggml_mul_mat(ctx, blk.dim_proj_w, flat);
        proj = ggml_add(ctx, proj, blk.dim_proj_b);
        shortcut = ggml_reshape_4d(ctx, proj, C_out, spatial_W, spatial_H, B);
        // MaxPool on shortcut only when Q-stride is active (spatial dims halve)
        if (blk.has_q_stride) {
            shortcut = sam2_maxpool_2d(ctx, shortcut);
        }
    } else if (blk.has_q_stride) {
        // Q-stride without dim change (unusual but possible for q_pool >
        // stages)
        shortcut = sam2_maxpool_2d(ctx, x);
    } else {
        shortcut = x;
    }

    // ── 3. Window partition (if not global) ──────────────────────────────
    int pad_hw[2] = {spatial_H, spatial_W};
    struct ggml_tensor* attn_input = normed;
    if (blk.window_size > 0) {
        attn_input =
                sam2_window_partition(ctx, normed, blk.window_size, pad_hw);
    }

    // ── 4. Multi-scale attention ─────────────────────────────────────────
    // Flatten spatial: [C_in, W_win, H_win, B_win] → [C_in, N, B_win]
    int64_t N_kv = attn_input->ne[1] * attn_input->ne[2];
    int64_t B_win = attn_input->ne[3];
    auto* flat = ggml_reshape_3d(ctx, attn_input, C_in, N_kv, B_win);

    // QKV projection: [C_in, N, B_win] → [3*C_out, N, B_win]
    auto* qkv = ggml_mul_mat(ctx, blk.qkv_w, flat);
    qkv = ggml_add(ctx, qkv, ggml_reshape_3d(ctx, blk.qkv_b, 3 * C_out, 1, 1));

    // Split Q, K, V
    int64_t head_dim = C_out / blk.num_heads;
    auto* q = ggml_view_3d(ctx, qkv, C_out, N_kv, B_win, qkv->nb[1], qkv->nb[2],
                           0);
    auto* k = ggml_view_3d(ctx, qkv, C_out, N_kv, B_win, qkv->nb[1], qkv->nb[2],
                           C_out * ggml_type_size(qkv->type));
    auto* v = ggml_view_3d(ctx, qkv, C_out, N_kv, B_win, qkv->nb[1], qkv->nb[2],
                           2 * C_out * ggml_type_size(qkv->type));
    q = ggml_cont(ctx, q);
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Q-pooling WITHIN each window: reshape Q to spatial, MaxPool, reshape back
    int64_t N_q = N_kv;
    int64_t out_W, out_H;
    if (blk.has_q_stride) {
        int64_t win_W = attn_input->ne[1];
        int64_t win_H = attn_input->ne[2];
        auto* q_spatial = ggml_reshape_4d(ctx, q, C_out, win_W, win_H, B_win);
        auto* q_pooled = sam2_maxpool_2d(ctx, q_spatial);
        out_W = q_pooled->ne[1];
        out_H = q_pooled->ne[2];
        N_q = out_W * out_H;
        q = ggml_reshape_3d(ctx, q_pooled, C_out, N_q, B_win);
    } else {
        out_W = attn_input->ne[1];
        out_H = attn_input->ne[2];
    }

    // Multi-head attention — follow SAM3 ViT pattern exactly:
    // Q: [C_out, N, B_win] → [HD, NH, N, B_win] → permute(0,2,1,3) → cont →
    // [HD, N, NH*B_win]
    //                       → reshape_4d [HD, N, NH, B_win]
    int64_t NH = blk.num_heads;
    auto* Q = ggml_reshape_4d(ctx, q, head_dim, NH, N_q, B_win);
    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
    Q = ggml_reshape_3d(ctx, Q, head_dim, N_q, NH * B_win);
    Q = ggml_reshape_4d(ctx, Q, head_dim, N_q, NH, B_win);

    auto* K = ggml_reshape_4d(ctx, k, head_dim, NH, N_kv, B_win);
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
    K = ggml_reshape_3d(ctx, K, head_dim, N_kv, NH * B_win);
    K = ggml_reshape_4d(ctx, K, head_dim, N_kv, NH, B_win);

    auto* V = ggml_reshape_4d(ctx, v, head_dim, NH, N_kv, B_win);
    V = ggml_permute(ctx, V, 0, 2, 1, 3);  // non-contiguous OK for flash_attn

    float scale = 1.0f / sqrtf((float)head_dim);
    auto* attn_out = sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0, 0,
                                   source_compatibility);

    // Recombine: flash_attn output is [HD, N_q, NH, B_win]
    // → reshape to [C_out, N_q, B_win]
    auto* recombined = ggml_reshape_3d(ctx, attn_out, C_out, N_q, B_win);

    // Output projection
    auto* attn_proj = ggml_mul_mat(ctx, blk.proj_w, recombined);
    attn_proj = ggml_add(ctx, attn_proj,
                         ggml_reshape_3d(ctx, blk.proj_b, C_out, 1, 1));

    // Reshape back to spatial
    auto* attn_spatial =
            ggml_reshape_4d(ctx, attn_proj, C_out, out_W, out_H, B_win);

    // ── 5. Window unpartition ────────────────────────────────────────────
    struct ggml_tensor* attn_result = attn_spatial;
    if (blk.window_size > 0) {
        int target_H = blk.has_q_stride ? spatial_H / 2 : spatial_H;
        int target_W = blk.has_q_stride ? spatial_W / 2 : spatial_W;

        int ws_out;
        int unpart_pad_hw[2];
        if (blk.has_q_stride) {
            // After Q-pool, effective window size changes.
            // Recompute padding from target dims (matching Python lines
            // 152-157).
            ws_out = blk.window_size / 2;  // integer division, e.g. 7//2=3
            int pad_h = (ws_out - target_H % ws_out) % ws_out;
            int pad_w = (ws_out - target_W % ws_out) % ws_out;
            unpart_pad_hw[0] = target_H + pad_h;
            unpart_pad_hw[1] = target_W + pad_w;
        } else {
            ws_out = blk.window_size;
            unpart_pad_hw[0] = pad_hw[0];
            unpart_pad_hw[1] = pad_hw[1];
        }
        attn_result =
                sam2_window_unpartition(ctx, attn_spatial, ws_out,
                                        unpart_pad_hw, target_H, target_W, B);
    }

    // ── 6. Residual ─────────────────────────────────────────────────────
    auto* res1 = ggml_add(ctx, shortcut, attn_result);

    // ── 7. MLP + residual ───────────────────────────────────────────────
    int64_t new_H = res1->ne[2];
    int64_t new_W = res1->ne[1];
    auto* normed2 = ggml_norm(ctx, res1, 1e-6f);
    normed2 = ggml_mul(
            ctx, normed2,
            ggml_repeat(ctx, ggml_reshape_4d(ctx, blk.norm2_w, C_out, 1, 1, 1),
                        normed2));
    normed2 = ggml_add(
            ctx, normed2,
            ggml_repeat(ctx, ggml_reshape_4d(ctx, blk.norm2_b, C_out, 1, 1, 1),
                        normed2));

    auto* flat_mlp = ggml_reshape_2d(ctx, normed2, C_out, new_W * new_H * B);
    auto* mlp1 = ggml_mul_mat(ctx, blk.mlp_fc1_w, flat_mlp);
    mlp1 = ggml_add(ctx, mlp1, blk.mlp_fc1_b);
    mlp1 = profile != AICORE_SAM2_PROFILE_NATIVE ? ggml_gelu_erf(ctx, mlp1)
                                                 : ggml_gelu(ctx, mlp1);
    auto* mlp2 = ggml_mul_mat(ctx, blk.mlp_fc2_w, mlp1);
    mlp2 = ggml_add(ctx, mlp2, blk.mlp_fc2_b);
    auto* mlp_out = ggml_reshape_4d(ctx, mlp2, C_out, new_W, new_H, B);

    auto* res2 = ggml_add(ctx, res1, mlp_out);

    return res2;
}

// Build full Hiera backbone graph.
// Input: [img_size, img_size, 3, 1] preprocessed image
// Output: 4 stage outputs in stage_outs[] as [stage_dim, W, H, 1]
static void sam2_build_hiera_graph(struct ggml_context* ctx,
                                   struct ggml_tensor* input,
                                   const sam3_model& model,
                                   struct ggml_tensor* stage_outs[4],
                                   aicore_sam2_profile profile) {
    const auto& hp = model.hparams;
    const auto& hiera = model.hiera;

    // ── PatchEmbed: Conv2d(3->E, k=7, s=4, p=3) ──────────────────────────
    auto* x = sam2_conv_2d(ctx, hiera.patch_embed_w, input, 4, 3,
                           profile == AICORE_SAM2_PROFILE_CAMERA);
    // Conv2d output is [OW, OH, E, 1] in ggml layout.
    // Add bias: reshape bias to [1, 1, E, 1] for conv2d output layout.
    x = ggml_add(ctx, x,
                 ggml_reshape_4d(ctx, hiera.patch_embed_b, 1, 1,
                                 hp.hiera_embed_dim, 1));
    // Permute from [OW, OH, E, 1] to [E, OW, OH, 1] (channel-first convention)
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));

    // ── Add positional embedding (precomputed on CPU, uploaded as input) ─
    // PE spatial dims match patch embed output (input_size / 4).
    int pe_spatial = (int)x->ne[1];  // derive from actual patch embed output
    auto* pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hp.hiera_embed_dim,
                                  pe_spatial, pe_spatial, 1);
    ggml_set_name(pe, "hiera_pos_embed");
    ggml_set_input(pe);
    // Uploaded once for this cached graph; prevent allocator reuse.
    ggml_set_output(pe);
    x = ggml_add(ctx, x, pe);

    // ── Process all blocks ───────────────────────────────────────────────
    int spatial_H = pe_spatial;
    int spatial_W = pe_spatial;
    int stage_idx = 0;

    for (int i = 0; i < hp.hiera_total_blocks(); ++i) {
        const auto& blk = hiera.blocks[i];

        x = sam2_hiera_block_forward(ctx, x, blk, spatial_H, spatial_W,
                                     profile);

        // Update spatial dims if Q-pooling happened
        if (blk.has_q_stride) {
            spatial_H /= 2;
            spatial_W /= 2;
        }

        // Collect stage output at stage end
        if (i == hiera.stage_ends[stage_idx]) {
            // Store as BCHW: permute [C, W, H, 1] → [C, W, H, 1] (already in
            // this format)
            char name[64];
            snprintf(name, sizeof(name), "hiera_stage_%d", stage_idx);
            ggml_set_name(x, name);
            ggml_set_output(x);
            stage_outs[stage_idx] = x;
            stage_idx++;
        }
    }
}

// Build FPN neck graph for SAM2.
// Input: 4 stage outputs from Hiera backbone
// Output: 3 FPN levels (after scalp=1) in fpn_outs[] as [D, W, H, 1]
static void sam2_build_fpn_neck_graph(struct ggml_context* ctx,
                                      struct ggml_tensor* stage_outs[4],
                                      const sam3_model& model,
                                      struct ggml_tensor* fpn_outs[4],
                                      bool full_precision) {
    const auto& hp = model.hparams;
    const int D = hp.neck_dim;

    // Lateral 1x1 convolutions: convs[n-i] maps stage i
    // convs[0] -> stage 3 (highest dim), convs[3] -> stage 0 (lowest dim)
    // Use ggml_conv_2d_sk_p0 (same as SAM3 neck) — operates on [W, H, C, B]
    // layout.
    struct ggml_tensor* laterals[4];
    for (int i = 0; i < 4; ++i) {
        int conv_idx = 3 - i;
        // Permute [C, W, H, 1] -> [W, H, C, 1] for conv
        auto* inp =
                ggml_cont(ctx, ggml_permute(ctx, stage_outs[i], 2, 0, 1, 3));
        auto* kernel = model.fpn_neck.levels[conv_idx].conv_w;
        auto* conv_out = sam2_conv_2d(ctx, kernel, inp, int(kernel->ne[0]), 0,
                                      full_precision);
        // Add bias: [C_out] → [1, 1, C_out, 1] → broadcasts over (W, H, B).
        auto* bias = ggml_reshape_3d(
                ctx, model.fpn_neck.levels[conv_idx].conv_b, 1, 1,
                model.fpn_neck.levels[conv_idx].conv_b->ne[0]);
        conv_out = ggml_add(ctx, conv_out, ggml_repeat(ctx, bias, conv_out));
        // Permute back to [D, W, H, 1]
        laterals[i] = ggml_cont(ctx, ggml_permute(ctx, conv_out, 1, 2, 0, 3));
    }

    // Top-down fusion: process in reverse order (high to low resolution)
    // fpn_top_down_levels specifies which levels get top-down fusion
    // ggml_upscale operates on ne[0] and ne[1], so we permute around it.
    struct ggml_tensor* fpn_raw[4];
    struct ggml_tensor* prev = nullptr;

    for (int ri = 0; ri < 4; ++ri) {
        int i = 3 - ri;  // Process from stage 3 down to stage 0

        // Check if this level gets top-down fusion
        bool is_top_down = false;
        for (int j = 0; j < hp.fpn_top_down_n; ++j) {
            if (hp.fpn_top_down_levels[j] == i) {
                is_top_down = true;
                break;
            }
        }

        if (is_top_down && prev != nullptr) {
            // Nearest 2x upsample prev and add to lateral.
            // ggml_upscale scales ne[0],ne[1]; we need to scale W,H
            // (ne[1],ne[2]). Permute [D, W, H, 1] -> [W, H, D, 1], upscale,
            // permute back.
            auto* prev_whcb =
                    ggml_cont(ctx, ggml_permute(ctx, prev, 2, 0, 1, 3));
            auto* upsampled =
                    ggml_upscale(ctx, prev_whcb, 2, GGML_SCALE_MODE_NEAREST);
            auto* upsampled_cwh =
                    ggml_cont(ctx, ggml_permute(ctx, upsampled, 1, 2, 0, 3));
            fpn_raw[i] = ggml_add(ctx, laterals[i], upsampled_cwh);
            prev = fpn_raw[i];
        } else {
            fpn_raw[i] = laterals[i];
            if (is_top_down || prev == nullptr) {
                prev = fpn_raw[i];
            }
        }
    }

    // Apply scalp: discard the last `scalp` levels (lowest resolution)
    int n_out = 4 - hp.scalp;
    for (int i = 0; i < 4; ++i) {
        if (i < n_out) {
            fpn_outs[i] = fpn_raw[i];
        } else {
            fpn_outs[i] = nullptr;
        }
    }
}

// Full SAM2 image encoding: preprocess → Hiera → FPN → state
static bool sam2_encode_image_hiera(sam3_state& state,
                                    const sam3_model& model,
                                    const sam3_image& image) {
    sam3_probe_backend_scope scope(model);
    auto t_start = std::chrono::high_resolution_clock::now();
    const auto& hp = model.hparams;
    const int img_size = sam3_eff_img_size(state, hp);

    state.orig_width = image.width;
    state.orig_height = image.height;

    // ── Preprocess ───────────────────────────────────────────────────────
    auto img_data = sam2_preprocess_image(image, img_size, state.sam2_profile);

    // ── Build graph ──────────────────────────────────────────────────────
    // ── Build or reuse the cached encode graph ───────────────────────────
    // The graph topology is a pure function of (model hparams, img_size), so
    // a state that already encoded at this resolution can skip rebuild +
    // realloc entirely (saves ~45 ms/frame) and, crucially, keeps all tensor
    // addresses stable across frames — the precondition for ggml-cuda's
    // CUDA-graph capture (GGML_CUDA_GRAPHS=ON) to hit instead of re-capturing.
    const size_t buf_size =
            ggml_tensor_overhead() * 16384 + ggml_graph_overhead() * 2;
    struct ggml_init_params gparams = {
            /*.mem_size   =*/buf_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };
    int n_fpn = 4 - hp.scalp;
    struct ggml_context* ctx0 = state.enc_ctx;
    struct ggml_cgraph* graph = state.enc_graph;
    struct ggml_gallocr* galloc = state.enc_galloc;
    struct ggml_tensor* inp = state.enc_inp;
    struct ggml_tensor* pe_tensor = state.enc_pe;
    struct ggml_tensor* fpn_outs[4];
    const bool graph_cached =
            (ctx0 != nullptr) && (state.enc_img_size == img_size);

    if (graph_cached) {
        for (int i = 0; i < 4; ++i) fpn_outs[i] = state.enc_fpn[i];
    } else {
        if (ctx0) {
            // img_size changed: drop the stale graph and rebuild.
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
        }
        ctx0 = ggml_init(gparams);

        inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img_size, img_size, 3, 1);
        ggml_set_name(inp, "input_image");
        ggml_set_input(inp);

        // Build Hiera backbone
        struct ggml_tensor* stage_outs[4] = {};
        sam2_build_hiera_graph(ctx0, inp, model, stage_outs,
                               state.sam2_profile);

        // Build FPN neck
        sam2_build_fpn_neck_graph(
                ctx0, stage_outs, model, fpn_outs,
                state.sam2_profile == AICORE_SAM2_PROFILE_CAMERA);

        // Mark FPN outputs
        for (int i = 0; i < n_fpn; ++i) {
            char name[64];
            snprintf(name, sizeof(name), "fpn_out_%d", i);
            ggml_set_name(fpn_outs[i], name);
            ggml_set_output(fpn_outs[i]);
        }

        // Build computation graph
        graph = ggml_new_graph_custom(ctx0, 32768, false);
        for (int i = 0; i < n_fpn; ++i) {
            ggml_build_forward_expand(graph, fpn_outs[i]);
        }

        // Allocate
        if (state.sam2_profile != AICORE_SAM2_PROFILE_NATIVE)
            sam_source_precision(ctx0, graph);
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(galloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: failed to reserve graph memory\n",
                             __func__);
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: failed to alloc graph\n",
                             __func__);
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }

        pe_tensor = ggml_graph_get_tensor(graph, "hiera_pos_embed");

        // Cache for the next encode at the same resolution.
        state.enc_ctx = ctx0;
        state.enc_graph = graph;
        state.enc_galloc = galloc;
        state.enc_img_size = img_size;
        state.enc_n_fpn = n_fpn;
        state.enc_inp = inp;
        state.enc_pe = pe_tensor;
        for (int i = 0; i < 4; ++i) state.enc_fpn[i] = fpn_outs[i];
    }

    // Set input image (must upload every frame — pixel data changes)
    ggml_backend_tensor_set(inp, img_data.data(), 0,
                            img_data.size() * sizeof(float));

    // Positional embedding: only upload when the graph was freshly built
    // (first encode or resolution change).  When the graph is cached the PE
    // data persists in the GPU buffer from the initial upload — re-uploading
    // the same constant data is a wasted H2D transfer (~1-2 ms).
    if (!graph_cached) {
        int pe_H = img_size / 4;
        int pe_W = img_size / 4;
        auto pe_data = sam2_compute_pos_embed(model, pe_H, pe_W);
        ggml_backend_tensor_set(pe_tensor, pe_data.data(), 0,
                                pe_data.size() * sizeof(float));
    }

    // Compute
    sam3_backend_set_n_threads(model.backend, state.n_threads);
    if (ggml_backend_graph_compute(model.backend, graph) !=
        GGML_STATUS_SUCCESS) {
        AICORE_LOG_ERROR("[sam3] ", "%s: graph compute failed\n", __func__);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return false;
    }

    // ── Copy results to state ────────────────────────────────────────────
    // Optimised path: when the FPN output sizes haven't changed (same image
    // resolution), reuse the existing state buffers and do a direct GPU→GPU
    // tensor copy instead of the expensive GPU→CPU→GPU round trip through
    // a host staging buffer.  This avoids per-frame cudaMalloc/cudaFree
    // (~100-200 ms) and host DMA transfers (~100 ms for 104 MB).
    bool sizes_changed = false;
    if (state.buffer) {
        for (int i = 0; i < n_fpn; ++i) {
            auto* src = fpn_outs[i];
            auto* dst = state.neck_trk[i];
            if (!dst || dst->ne[0] != src->ne[0] || dst->ne[1] != src->ne[1] ||
                dst->ne[2] != src->ne[2] || dst->ne[3] != src->ne[3]) {
                sizes_changed = true;
                break;
            }
        }
    } else {
        sizes_changed = true;
    }

    if (sizes_changed) {
        // First encode or resolution changed — full (re)allocation.
        if (state.buffer) {
            ggml_backend_buffer_free(state.buffer);
            state.buffer = nullptr;
        }
        if (state.pe_buf) {
            ggml_backend_buffer_free(state.pe_buf);
            state.pe_buf = nullptr;
        }
        if (state.pe_ctx) {
            ggml_free(state.pe_ctx);
            state.pe_ctx = nullptr;
        }
        if (state.ctx) {
            ggml_free(state.ctx);
            state.ctx = nullptr;
        }

        size_t state_ctx_size = ggml_tensor_overhead() * 32;
        struct ggml_init_params sparams = {state_ctx_size, nullptr, true};
        state.ctx = ggml_init(sparams);

        for (int i = 0; i < n_fpn; ++i) {
            auto* src = fpn_outs[i];
            state.neck_trk[i] =
                    ggml_new_tensor_4d(state.ctx, GGML_TYPE_F32, src->ne[0],
                                       src->ne[1], src->ne[2], src->ne[3]);
            char name[64];
            snprintf(name, sizeof(name), "neck_trk_%d", i);
            ggml_set_name(state.neck_trk[i], name);
        }
        for (int i = n_fpn; i < 4; ++i) {
            state.neck_trk[i] = nullptr;
        }

        state.buffer = ggml_backend_alloc_ctx_tensors(state.ctx, model.backend);
    }

    // GPU→GPU copy of FPN outputs into persistent state tensors.
    for (int i = 0; i < n_fpn; ++i) {
        ggml_backend_tensor_copy(fpn_outs[i], state.neck_trk[i]);
    }

    // Compute sinusoidal PE for each FPN level (only on first encode or
    // when resolution changes — the PE is resolution-dependent but
    // frame-invariant).
    if (sizes_changed) {
        if (state.pe_buf) {
            ggml_backend_buffer_free(state.pe_buf);
            state.pe_buf = nullptr;
        }
        if (state.pe_ctx) {
            ggml_free(state.pe_ctx);
            state.pe_ctx = nullptr;
        }

        size_t pe_ctx_size = ggml_tensor_overhead() * 16;
        struct ggml_init_params pe_params = {pe_ctx_size, nullptr, true};
        state.pe_ctx = ggml_init(pe_params);

        for (int i = 0; i < n_fpn; ++i) {
            int H = (int)state.neck_trk[i]->ne[2];
            int W = (int)state.neck_trk[i]->ne[1];
            state.neck_trk_pe[i] = ggml_new_tensor_4d(
                    state.pe_ctx, GGML_TYPE_F32, hp.neck_dim, W, H, 1);
            char name[64];
            snprintf(name, sizeof(name), "neck_trk_pe_%d", i);
            ggml_set_name(state.neck_trk_pe[i], name);
        }
        state.pe_buf =
                ggml_backend_alloc_ctx_tensors(state.pe_ctx, model.backend);
        for (int i = 0; i < n_fpn; ++i) {
            int H = (int)state.neck_trk[i]->ne[2];
            int W = (int)state.neck_trk[i]->ne[1];
            auto pe = sam3_sinusoidal_pe_2d(H, W, hp.neck_dim);
            ggml_backend_tensor_set(state.neck_trk_pe[i], pe.data(), 0,
                                    pe.size() * sizeof(float));
        }
    }

    // The encode graph is cached in state (state.enc_ctx/enc_galloc) for reuse
    // at the same img_size, so it must NOT be freed here — sam3_free_state owns
    // its lifetime. Early-exit paths above (reserve/alloc failures) free the
    // freshly-built graph before the cache pointers are set.

    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end -
                                                                    t_start)
                      .count();
    // std::chrono::milliseconds::rep is long long on macOS, long on Linux —
    // format the cast explicitly so -Wformat stays clean on both.
    SAM3_LOG(1, "%s: SAM2 image encoded in %lld ms\n", __func__,
             static_cast<long long>(ms));

    return true;
}

/*****************************************************************************
** Image backbone — public API
*****************************************************************************/

// OpenCV's INTER_LINEAR affine grid uses 1/32-pixel coordinates and a
// zero border. Keep that source image transform separate from SAM2 resizing.
static int samhq_affine_coord(int pixel, double scale) {
    return (static_cast<int>(std::nearbyint(pixel * scale * 1024.0)) + 16) >> 5;
}

static std::vector<float> samhq_preprocess(const sam3_image& image,
                                           int input_height) {
    const double scale =
            std::min(1024.0 / image.width, double(input_height) / image.height);
    const float mean[] = {123.675f, 116.28f, 103.53f};
    const float stddev[] = {58.395f, 57.12f, 57.375f};
    std::vector<float> output(3 * 1024 * 1024, 0.f);
    for (int y = 0; y < input_height; ++y) {
        const int qy = samhq_affine_coord(y, 1.0 / scale);
        const int sy = qy >> 5, fy = qy & 31;
        for (int x = 0; x < 1024; ++x) {
            const int qx = samhq_affine_coord(x, 1.0 / scale);
            const int sx = qx >> 5, fx = qx & 31;
            for (int c = 0; c < 3; ++c) {
                int value = 0;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        const int ix = sx + dx, iy = sy + dy;
                        if (ix < 0 || iy < 0 || ix >= image.width ||
                            iy >= image.height)
                            continue;
                        value += image.data[(iy * image.width + ix) * 3 + c] *
                                 (dx ? fx : 32 - fx) * (dy ? fy : 32 - fy);
                    }
                const float pixel = static_cast<float>((value + 512) >> 10);
                output[c * 1024 * 1024 + y * 1024 + x] =
                        (pixel - mean[c]) / stddev[c];
            }
        }
    }
    return output;
}

static std::vector<float> med2d_preprocess(const sam3_image& image) {
    // The frozen Python recipe normalizes in float64, then calls cv2.resize
    // with INTER_NEAREST in the positional dst slot: the executed interpolation
    // is INTER_LINEAR. OpenCV stores the half-pixel coefficients as float.
    const double mean[] = {123.675, 116.28, 103.53};
    const double stddev[] = {58.395, 57.12, 57.375};
    std::vector<float> result(3 * 256 * 256);
    for (int y = 0; y < 256; ++y) {
        const double fy = (y + .5) * image.height / 256.0 - .5;
        const int sy = static_cast<int>(std::floor(fy));
        const float ay = fy - sy;
        for (int x = 0; x < 256; ++x) {
            const double fx = (x + .5) * image.width / 256.0 - .5;
            const int sx = static_cast<int>(std::floor(fx));
            const float ax = fx - sx;
            for (int c = 0; c < 3; ++c) {
                double rows[2]{};
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        const int ix = std::clamp(sx + dx, 0, image.width - 1);
                        const int iy = std::clamp(sy + dy, 0, image.height - 1);
                        const double pixel =
                                image.data[(iy * image.width + ix) * 3 + c];
                        rows[dy] += (pixel - mean[c]) / stddev[c] *
                                    (dx ? ax : 1.f - ax);
                    }
                result[c * 256 * 256 + y * 256 + x] =
                        rows[0] * (1.f - ay) + rows[1] * ay;
            }
        }
    }
    return result;
}

static ggml_tensor* samhq_projection(ggml_context* ctx,
                                     const sam3_model& model,
                                     ggml_tensor* input,
                                     const std::string& base,
                                     int stride = 0,
                                     int padding = 0) {
    auto* kernel = model.tensors.at(base + ".weight");
    auto* source = ggml_cont(ctx, input);
    auto* projected = source;
    ggml_tensor* scale = nullptr;
    const auto quantization = model.tensors.find(base + ".scale");
    if (quantization != model.tensors.end()) {
        auto* params = ggml_map_custom2(
                ctx, ggml_view_1d(ctx, source, 2, 0), source,
                ggml_common::quantization_parameters, 1, nullptr);
        projected = ggml_map_custom2(ctx, source, params,
                                     ggml_common::quantize_activation,
                                     GGML_N_TASKS_MAX, nullptr);
        scale = ggml_mul(ctx, ggml_view_1d(ctx, params, 1, 0),
                         quantization->second);
    }
    ggml_tensor* result;
    if (stride) {
        auto* patches =
                ggml_im2col(ctx, kernel, projected, stride, stride, padding,
                            padding, 1, 1, true, GGML_TYPE_F32);
        const int w = patches->ne[1], h = patches->ne[2];
        auto* product = ggml_mul_mat(
                ctx,
                ggml_reshape_2d(ctx, kernel, patches->ne[0], kernel->ne[3]),
                ggml_reshape_2d(ctx, patches, patches->ne[0], w * h));
        ggml_prec_set_acc(product, GGML_PREC_F32);
        result = scale ? ggml_mul(ctx, product, scale) : product;
        const auto bias = model.tensors.find(base + ".bias");
        if (bias != model.tensors.end())
            result = ggml_add(ctx, result, bias->second);
        result = ggml_reshape_3d(ctx, result, kernel->ne[3], w, h);
    } else {
        // Flatten the independent token batches so Vulkan does not need to
        // broadcast the projection weights across the fourth dimension.
        result = ggml_mul_mat(
                ctx, kernel,
                ggml_reshape_2d(ctx, projected, projected->ne[0],
                                ggml_nelements(projected) / projected->ne[0]));
        ggml_prec_set_acc(result, GGML_PREC_F32);
        result = ggml_reshape_4d(ctx, result, kernel->ne[1], source->ne[1],
                                 source->ne[2], source->ne[3]);
        if (scale) result = ggml_mul(ctx, result, scale);
        const auto bias = model.tensors.find(base + ".bias");
        if (bias != model.tensors.end())
            result = ggml_add(ctx, result, bias->second);
    }
    return result;
}

static void samhq_normalize(ggml_tensor* dst,
                            const ggml_tensor* src,
                            int ith,
                            int nth,
                            void* centered) {
    const int columns = src->ne[0];
    const int64_t rows = ggml_nelements(src) / columns;
    const auto* input = static_cast<const float*>(src->data);
    auto* output = static_cast<float*>(dst->data);
    for (int64_t row = ith; row < rows; row += nth) {
        const auto* x = input + row * columns;
        auto* y = output + row * columns;
        if (centered) {
            // The complete source graph keeps a channel ReduceMean before
            // RMSNorm here; fusing it into LayerNorm changes quantized bytes.
            aicore::source_math::centered_normalize(
                    x, y, columns,
                    centered == reinterpret_cast<void*>(2) ? 1e-5f : 1e-6f);
        } else {
            ggml_common::welford_normalize(x, y, columns, 1e-6f);
        }
    }
}

static void sam_source_normalize(ggml_tensor* dst,
                                 const ggml_tensor* src,
                                 const ggml_tensor* scale,
                                 const ggml_tensor* bias,
                                 int ith,
                                 int nth,
                                 void*) {
    const int columns = src->ne[0];
    const int64_t rows = ggml_nelements(src) / columns;
    const auto* input = static_cast<const float*>(src->data);
    auto* output = static_cast<float*>(dst->data);
    const auto* gamma = static_cast<const float*>(scale->data);
    const auto* beta = static_cast<const float*>(bias->data);
    for (int64_t row = ith; row < rows; row += nth) {
        auto* values = output + row * columns;
        // The pinned decoder uses standalone LayerNormalization followed by
        // separate scale and bias operations before dynamic quantization.
        ggml_common::welford_normalize(input + row * columns, values, columns,
                                       1e-5f);
        for (int col = 0; col < columns; ++col)
            values[col] = values[col] * gamma[col] + beta[col];
    }
}

static ggml_tensor* mobile_sam_backbone(ggml_context* ctx,
                                        const sam3_model& model,
                                        ggml_tensor* input) {
    const auto& tensors = model.tensors;
    auto gelu = [&](ggml_tensor* x) {
        return ggml_map_custom1(ctx, x, ggml_common::source_gelu,
                                GGML_N_TASKS_MAX, nullptr);
    };
    // All intermediate features use CWHB; convolution inputs use WHCB.
    auto conv = [&](ggml_tensor* x, const std::string& base, int stride = 1,
                    bool depthwise = false) {
        auto* spatial = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        auto* kernel = tensors.at(base + ".weight");
        const int pad = static_cast<int>(kernel->ne[0]) / 2;
        if (!depthwise)
            return samhq_projection(ctx, model, spatial, base, stride, pad);
        auto* y = ggml_conv_2d_dw_direct(ctx, kernel, spatial, stride, stride,
                                         pad, pad, 1, 1);
        y = ggml_add(ctx, y,
                     ggml_reshape_4d(ctx, tensors.at(base + ".bias"), 1, 1,
                                     kernel->ne[3], 1));
        return ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));
    };
    auto norm = [&](ggml_tensor* x, const std::string& base) {
        return sam3_layer_norm(ctx, x, tensors.at(base + ".weight"),
                               tensors.at(base + ".bias"));
    };
    auto* x = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
    x = gelu(conv(x, "image_encoder.patch_embed.seq.0", 2));
    x = conv(x, "image_encoder.patch_embed.seq.2", 2);
    const int depths[] = {2, 2, 6, 2};
    for (int stage = 0; stage < 4; ++stage) {
        const auto layer = "image_encoder.layers." + std::to_string(stage);
        for (int block = 0; block < depths[stage]; ++block) {
            const auto base = layer + ".blocks." + std::to_string(block);
            auto* residual = x;
            if (!stage) {
                x = gelu(conv(x, base + ".conv1"));
                x = gelu(conv(x, base + ".conv2", 1, true));
                x = gelu(ggml_add(ctx, conv(x, base + ".conv3"), residual));
                continue;
            }
            const int width = x->ne[0], size = x->ne[1];
            const int heads = width / 32, window = stage == 2 ? 14 : 7;
            x = ggml_win_part(ctx, x, window);
            x = norm(x, base + ".attn.norm");
            x = samhq_projection(ctx, model, x, base + ".attn.qkv");
            const int n = window * window, batch = x->ne[3];
            x = ggml_reshape_4d(ctx, x, 96, heads, n, batch);
            ggml_tensor* qkv[3];
            for (int part = 0; part < 3; ++part) {
                auto* slice = ggml_view_4d(ctx, x, 32, heads, n, batch,
                                           x->nb[1], x->nb[2], x->nb[3],
                                           part * 32 * sizeof(float));
                qkv[part] = ggml_cont(
                        ctx, ggml_permute(ctx, slice, part == 2 ? 1 : 0, 2,
                                          part == 2 ? 0 : 1, 3));
            }
            // Window attention is O(pixels * window^2), with source bias
            // and Q/K/V head ordering retained from the pinned export.
            auto* scores = ggml_scale(
                    ctx, ggml_common::source_mul_mat(ctx, qkv[1], qkv[0]),
                    1.f / std::sqrt(32.f));
            scores = ggml_add(ctx, scores, tensors.at(base + ".attn.bias"));
            auto* value = ggml_common::source_mul_mat(
                    ctx, qkv[2],
                    ggml_map_custom1(ctx, scores, ggml_common::source_softmax,
                                     GGML_N_TASKS_MAX, nullptr));
            value = ggml_cont(ctx, ggml_permute(ctx, value, 0, 2, 1, 3));
            x = ggml_reshape_4d(ctx, value, width, window, window, batch);
            x = samhq_projection(ctx, model, x, base + ".attn.proj");
            x = ggml_win_unpart(ctx, x, size, size, window);
            x = ggml_add(ctx, x, residual);
            x = conv(x, base + ".local_conv", 1, true);
            residual = x;
            x = norm(x, base + ".mlp.norm");
            x = gelu(samhq_projection(ctx, model, x, base + ".mlp.fc1"));
            x = samhq_projection(ctx, model, x, base + ".mlp.fc2");
            x = ggml_add(ctx, x, residual);
        }
        if (stage < 3) {
            const auto base = layer + ".downsample";
            x = gelu(conv(x, base + ".conv1"));
            x = gelu(conv(x, base + ".conv2", stage == 2 ? 1 : 2, true));
            x = conv(x, base + ".conv3");
        }
    }
    return x;
}

static void med2d_fold_deconv(ggml_tensor* dst,
                              const ggml_tensor*,
                              const ggml_tensor* projections,
                              int ith,
                              int nth,
                              void*) {
    const int channels = dst->ne[0], width = dst->ne[1], height = dst->ne[2];
    const auto* source = static_cast<const float*>(projections->data);
    auto* output = static_cast<float*>(dst->data);
    for (int y = ith; y < height; y += nth)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < channels; ++c) {
                float value = 0.f;
                // 4x4, stride 2, padding 1: sum overlapping F32 projections.
                for (int ky = 0; ky < 4; ++ky)
                    for (int kx = 0; kx < 4; ++kx) {
                        const int ix = x + 1 - kx, iy = y + 1 - ky;
                        if (ix < 0 || iy < 0 || ix % 2 || iy % 2 ||
                            ix / 2 >= width / 2 || iy / 2 >= height / 2)
                            continue;
                        value += source[((iy / 2 * (width / 2) + ix / 2) * 16 +
                                         ky * 4 + kx) *
                                                channels +
                                        c];
                    }
                output[(y * width + x) * channels + c] = value;
            }
}

static ggml_tensor* med2d_adapter(ggml_context* ctx,
                                  const sam3_model& model,
                                  ggml_tensor* input,
                                  const std::string& base) {
    const int channels = input->ne[0], width = input->ne[1],
              height = input->ne[2];
    auto* planar = ggml_cont(ctx, ggml_permute(ctx, input, 2, 0, 1, 3));
    auto* pooled = ggml_mean(
            ctx, ggml_reshape_2d(ctx, planar, width * height, channels));
    pooled = ggml_cont(ctx, ggml_transpose(ctx, pooled));
    auto* gate = samhq_projection(ctx, model, pooled, base + ".channel.0");
    gate = ggml_relu(ctx, gate);
    gate = samhq_projection(ctx, model, gate, base + ".channel.2");
    gate = ggml_sigmoid(ctx, gate);
    auto* x = ggml_mul(ctx, input, gate);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
    x = samhq_projection(ctx, model, x, base + ".spatial.0", 2, 1);
    x = ggml_relu(ctx, x);
    auto* kernel = model.tensors.at(base + ".spatial.2.weight");
    kernel = ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
    kernel = ggml_reshape_2d(ctx, kernel, channels, channels * 16);
    auto* projections = ggml_mul_mat(
            ctx, kernel,
            ggml_reshape_2d(ctx, x, channels, (width / 2) * (height / 2)));
    ggml_prec_set_acc(projections, GGML_PREC_F32);
    auto* shape = ggml_view_3d(ctx, projections, channels, width, height,
                               channels * sizeof(float),
                               channels * width * sizeof(float), 0);
    x = ggml_map_custom2(ctx, shape, projections, med2d_fold_deconv,
                         GGML_N_TASKS_MAX, nullptr);
    x = ggml_add(ctx, ggml_relu(ctx, x), input);
    x = ggml_map_custom1(ctx, x, samhq_normalize, GGML_N_TASKS_MAX,
                         reinterpret_cast<void*>(2));
    return ggml_add(ctx,
                    ggml_mul(ctx, x, model.tensors.at(base + ".norm.weight")),
                    model.tensors.at(base + ".norm.bias"));
}

// EdgeSAM resizes uint8 RGB before its encoder-owned F32 normalization and
// bottom/right zero padding. Round each resized dimension half up.
static std::vector<float> edge_sam_preprocess(const sam3_image& image) {
    const double scale = 1024.0 / std::max(image.width, image.height);
    const int width = static_cast<int>(image.width * scale + .5);
    const int height = static_cast<int>(image.height * scale + .5);
    aicore::img::Image source;
    source.width = image.width;
    source.height = image.height;
    source.borrowed_data = image.data.data();
    std::vector<uint8_t> resized(width * height * 3);
    aicore::img::cv_resize_linear_u8(source, resized.data(), width, height, 3);
    const float mean[] = {123.675f, 116.28f, 103.53f};
    const float stddev[] = {58.395f, 57.12f, 57.375f};
    std::vector<float> result(3 * 1024 * 1024, 0.f);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c)
                result[c * 1024 * 1024 + y * 1024 + x] =
                        (float(resized[(y * width + x) * 3 + c]) - mean[c]) /
                        stddev[c];
    return result;
}

static ggml_tensor* edge_sam_backbone(ggml_context* ctx,
                                      const sam3_model& model,
                                      ggml_tensor* input) {
    int index = 0;
    // RepViT features use CWHB; ggml spatial operators use WHCB.
    auto conv = [&](ggml_tensor* x, int stride = 1, bool depthwise = false) {
        const auto base = "image_encoder.repvit." + std::to_string(index++);
        auto* spatial = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        auto* kernel = model.tensors.at(base + ".weight");
        const int pad = static_cast<int>(kernel->ne[0]) / 2;
        if (!depthwise)
            return samhq_projection(ctx, model, spatial, base, stride, pad);
        auto* y = ggml_conv_2d_dw_direct(ctx, kernel, spatial, stride, stride,
                                         pad, pad, 1, 1);
        y = ggml_add(ctx, y,
                     ggml_reshape_4d(ctx, model.tensors.at(base + ".bias"), 1,
                                     1, kernel->ne[3], 1));
        return ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));
    };
    auto* x = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
    x = ggml_gelu_erf(ctx, conv(x, 2));
    x = conv(x, 2);
    ggml_tensor* stage2 = nullptr;
    for (int feature = 1; feature <= 26; ++feature) {
        if (feature == 24) stage2 = x;
        if (edge_sam_downsample(feature)) {
            x = conv(x, 2, true);
            x = conv(x);
        } else {
            auto* branch3 = conv(x, 1, true);
            auto* branch1 = conv(x, 1, true);
            x = ggml_add(ctx, ggml_add(ctx, branch3, branch1), x);
            if (edge_sam_squeeze_excite(feature)) {
                auto* spatial =
                        ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
                auto* pooled = ggml_mean(
                        ctx, ggml_reshape_2d(ctx, spatial, x->ne[1] * x->ne[2],
                                             x->ne[0]));
                pooled = ggml_cont(ctx, ggml_transpose(ctx, pooled));
                auto* gate =
                        conv(ggml_reshape_4d(ctx, pooled, x->ne[0], 1, 1, 1));
                gate = conv(ggml_relu(ctx, gate));
                x = ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
            }
        }
        auto* residual = x;
        x = ggml_gelu_erf(ctx, conv(x));
        x = ggml_add(ctx, residual, conv(x));
    }
    stage2 = conv(stage2);
    x = conv(x);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
    x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_BICUBIC);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
    return ggml_add(ctx, stage2, x);
}

// These exports own a fixed 384x512 float resize, Round-to-even uint8 cast,
// ImageNet normalization and bottom padding to 512x512 (not longest-side).
static std::vector<float> efficientvit_preprocess(const sam3_image& image) {
    constexpr int width = 512, height = 384;
    const float mean[] = {.485f, .456f, .406f};
    const float stddev[] = {.229f, .224f, .225f};
    const float sx = float(width) / image.width;
    const float sy = float(height) / image.height;
    std::vector<float> result(3 * width * width, 0.f);
    for (int y = 0; y < height; ++y) {
        const float fy = std::max(0.f, (y + .5f) / sy - .5f);
        const int y0 = std::min(int(fy), image.height - 1);
        const int y1 = std::min(y0 + 1, image.height - 1);
        const float dy = fy - y0;
        for (int x = 0; x < width; ++x) {
            const float fx = std::max(0.f, (x + .5f) / sx - .5f);
            const int x0 = std::min(int(fx), image.width - 1);
            const int x1 = std::min(x0 + 1, image.width - 1);
            const float dx = fx - x0;
            for (int c = 0; c < 3; ++c) {
                auto at = [&](int ix, int iy) {
                    return float(image.data[(iy * image.width + ix) * 3 + c]);
                };
                const float value = (1.f - dy) * (1.f - dx) * at(x0, y0) +
                                    (1.f - dy) * dx * at(x1, y0) +
                                    dy * (1.f - dx) * at(x0, y1) +
                                    dy * dx * at(x1, y1);
                const float rounded = std::nearbyint(value);
                result[c * width * width + y * width + x] =
                        (rounded / 255.f - mean[c]) / stddev[c];
            }
        }
    }
    return result;
}

static ggml_tensor* efficientvit_backbone(ggml_context* ctx,
                                          const sam3_model& model,
                                          ggml_tensor* input) {
    int index = 0;
    // CWHB features, WHCB spatial kernels; all learned tensors remain F32.
    auto conv = [&](ggml_tensor* x, int stride = 1, int groups = 1) {
        const auto base =
                "image_encoder.efficientvit." + std::to_string(index++);
        auto* kernel = model.tensors.at(base + ".weight");
        const int pad = int(kernel->ne[0]) / 2;
        if (groups > 1 && groups != x->ne[0]) {
            // LiteMLA's grouped 1x1 aggregation: 48 independent 32x32 maps.
            const int64_t channels = x->ne[0] / groups;
            auto* grouped = ggml_cont(
                    ctx, ggml_permute(ctx,
                                      ggml_reshape_3d(ctx, x, channels, groups,
                                                      x->ne[1] * x->ne[2]),
                                      0, 2, 1, 3));
            auto* weights =
                    ggml_reshape_3d(ctx, kernel, channels, channels, groups);
            auto* y = ggml_mul_mat(ctx, weights, grouped);
            y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
            return ggml_reshape_4d(ctx, y, x->ne[0], x->ne[1], x->ne[2], 1);
        }
        auto* spatial = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        if (groups == 1)
            return samhq_projection(ctx, model, spatial, base, stride, pad);
        auto* y = ggml_conv_2d_dw_direct(ctx, kernel, spatial, stride, stride,
                                         pad, pad, 1, 1);
        const auto bias = model.tensors.find(base + ".bias");
        if (bias != model.tensors.end())
            y = ggml_add(
                    ctx, y,
                    ggml_reshape_4d(ctx, bias->second, 1, 1, kernel->ne[3], 1));
        return ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));
    };
    auto gelu = [&](ggml_tensor* x) {
        // Exact exported tanh GELU arithmetic, including multiplication order.
        auto* cube = ggml_mul(ctx, x, ggml_mul(ctx, x, x));
        auto* t = ggml_add(ctx, x, ggml_scale(ctx, cube, .044715f));
        t = ggml_tanh(ctx, ggml_scale(ctx, t, .7978845834732056f));
        return ggml_scale(
                ctx, ggml_mul(ctx, x, ggml_scale_bias(ctx, t, 1.f, 1.f)), .5f);
    };
    auto mbconv = [&](ggml_tensor* x, int stride) {
        x = gelu(conv(x));
        x = gelu(conv(x, stride, int(x->ne[0])));
        return conv(x);
    };
    auto* x = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
    x = gelu(conv(x, 2));
    auto* residual = x;
    x = gelu(conv(x));
    x = ggml_add(ctx, residual, conv(x));
    for (int stage = 0; stage < 2; ++stage) {
        x = gelu(conv(x, 2));
        x = conv(x);
        residual = x;
        x = gelu(conv(x));
        x = ggml_add(ctx, residual, conv(x));
    }
    auto* stage2 = x;
    x = mbconv(x, 2);
    const int depth = 4 + model.hparams.efficientvit_variant * 2;
    for (int block = 0; block < depth; ++block) {
        residual = x;
        x = ggml_add(ctx, residual, mbconv(x, 1));
    }
    auto* stage3 = x;
    x = mbconv(x, 2);
    for (int block = 0; block < depth; ++block) {
        residual = x;
        auto* qkv = conv(x);
        auto* aggregated = conv(qkv, 1, 1536);
        aggregated = conv(aggregated, 1, 48);
        auto* joined = ggml_concat(ctx, qkv, aggregated, 0);
        const int64_t n = x->ne[1] * x->ne[2];
        joined = ggml_cont(
                ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, joined, 96, 32, n),
                                  0, 2, 1, 3));
        ggml_tensor* parts[3];
        for (int part = 0; part < 3; ++part)
            parts[part] =
                    ggml_cont(ctx, ggml_view_3d(ctx, joined, 32, n, 32,
                                                joined->nb[1], joined->nb[2],
                                                part * 32 * sizeof(float)));
        auto* q = ggml_relu(ctx, parts[0]);
        auto* k = ggml_relu(ctx, parts[1]);
        auto* ones = ggml_fill(ctx,
                               ggml_cont(ctx, ggml_view_3d(ctx, parts[2], 1, n,
                                                           32, parts[2]->nb[1],
                                                           parts[2]->nb[2], 0)),
                               1.f);
        auto* v = ggml_concat(ctx, parts[2], ones, 0);
        k = ggml_cont(ctx, ggml_transpose(ctx, k));
        v = ggml_cont(ctx, ggml_transpose(ctx, v));
        auto* kv = ggml_mul_mat(ctx, k, v);
        auto* output = ggml_mul_mat(ctx, kv, q);
        auto* numerator =
                ggml_cont(ctx, ggml_view_3d(ctx, output, 32, n, 32,
                                            output->nb[1], output->nb[2], 0));
        auto* denominator = ggml_cont(
                ctx, ggml_view_3d(ctx, output, 1, n, 32, output->nb[1],
                                  output->nb[2], 32 * sizeof(float)));
        denominator = ggml_scale_bias(ctx, denominator, 1.f, 1e-15f);
        output = ggml_div(ctx, numerator,
                          ggml_repeat(ctx, denominator, numerator));
        output = ggml_cont(ctx, ggml_permute(ctx, output, 0, 2, 1, 3));
        output = ggml_reshape_4d(ctx, output, 1024, x->ne[1], x->ne[2], 1);
        x = ggml_add(ctx, residual, conv(output));
        residual = x;
        x = ggml_add(ctx, residual, mbconv(x, 1));
    }
    auto resize = [&](ggml_tensor* feature) {
        feature = conv(feature);
        feature = ggml_cont(ctx, ggml_permute(ctx, feature, 2, 0, 1, 3));
        feature = ggml_interpolate(ctx, feature, 64, 64, 256, 1,
                                   GGML_SCALE_MODE_BICUBIC);
        return ggml_cont(ctx, ggml_permute(ctx, feature, 1, 2, 0, 3));
    };
    auto* stage4 = resize(x);
    stage3 = resize(stage3);
    stage2 = resize(stage2);
    x = ggml_add(ctx, stage4, ggml_add(ctx, stage3, stage2));
    for (int block = 0; block < 4 + model.hparams.efficientvit_variant * 4;
         ++block) {
        residual = x;
        x = gelu(conv(x));
        x = ggml_add(ctx, residual, conv(x));
    }
    x = conv(x);
    x = ggml_map_custom1(ctx, x, samhq_normalize, GGML_N_TASKS_MAX,
                         reinterpret_cast<void*>(1));
    x = ggml_mul(ctx, x,
                 model.tensors.at("image_encoder.efficientvit.norm.weight"));
    return ggml_add(ctx, x,
                    model.tensors.at("image_encoder.efficientvit.norm.bias"));
}

static ggml_tensor* samhq_feature_upscale(ggml_context* ctx,
                                          const sam3_model& model,
                                          ggml_tensor* input,
                                          const std::string& base);

// The frozen GeCo encoder receives unnormalized RGB/255 with floor-sized
// linear resizing and zero padding, unlike the SAM segmentation encoder.
static std::vector<float> geco_preprocess(const sam3_image& image) {
    const double scale = 1024.0 / std::max(image.width, image.height);
    const int width = std::max(1, static_cast<int>(image.width * scale));
    const int height = std::max(1, static_cast<int>(image.height * scale));
    aicore::img::Image source;
    source.width = image.width;
    source.height = image.height;
    source.borrowed_data = image.data.data();
    std::vector<uint8_t> resized(width * height * 3);
    aicore::img::cv_resize_linear_u8(source, resized.data(), width, height, 3);
    std::vector<float> result(3 * 1024 * 1024, 0.f);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c)
                result[c * 1024 * 1024 + y * 1024 + x] = static_cast<float>(
                        resized[(y * width + x) * 3 + c] / 255.0);
    return result;
}

static bool samhq_encode_image(sam3_state& state,
                               const sam3_model& model,
                               const sam3_image& image) {
    state.encoder_timings = {};
    const auto started = std::chrono::steady_clock::now();
    if (sam3_eff_img_size(state, model.hparams) != model.hparams.img_size ||
        image.width <= 0 || image.height <= 0 || image.channels != 3)
        return false;
    auto execution = aicore::runtime::lock_backend_leases(
            {model.backend_lease, model.cpu_lease});
    sam3_backend_set_n_threads(model.cpu_lease.handle(), state.n_threads);
    sam3_backend_set_n_threads(model.backend, state.n_threads);
    const auto& hp = model.hparams;
    const int width = hp.vit_embed_dim, heads = hp.vit_num_heads;
    const int grid = hp.feat_size();
    const int head_dim = hp.vit_head_dim();
    state.orig_width = image.width;
    state.orig_height = image.height;
    if (!state.enc_ctx) {
        ggml_init_params params{};
        params.no_alloc = true;
        params.mem_size = 16000 * ggml_tensor_overhead() +
                          ggml_graph_overhead_custom(16000, false);
        state.enc_ctx = ggml_init(params);
        if (!state.enc_ctx) return false;
        auto* ctx = state.enc_ctx;
        auto* graph = ggml_new_graph_custom(ctx, 16000, false);
        state.enc_graph = graph;
        const int input_size = hp.is_efficientvit() ? 512 : hp.img_size;
        state.enc_inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, input_size,
                                           input_size, 3, 1);
        ggml_set_input(state.enc_inp);
        ggml_tensor* relative[2];
        for (int i = 0; !hp.tiny_vit && !hp.is_edge_sam() &&
                        !hp.is_efficientvit() && i < 2;
             ++i) {
            const int n = i ? grid : 14;
            relative[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n * n);
            ggml_set_name(relative[i],
                          i ? "sam_hq_relative64" : "sam_hq_relative14");
            ggml_set_input(relative[i]);
        }
        auto weight = [&](const std::string& name) {
            return model.tensors.at(name);
        };
        auto product = [&](ggml_tensor* a, ggml_tensor* b) {
            if (!hp.is_geco()) return ggml_common::source_mul_mat(ctx, a, b);
            if (a->ne[3] != b->ne[3])
                a = ggml_repeat_4d(ctx, a, a->ne[0], a->ne[1], a->ne[2],
                                   b->ne[3]);
            return ggml_mul_mat(ctx, a, b);
        };
        auto norm = [&](ggml_tensor* x, const std::string& base) {
            if (hp.is_geco()) {
                x = ggml_norm(ctx, ggml_cont(ctx, x), 1e-6f);
                return ggml_add(ctx, ggml_mul(ctx, x, weight(base + ".weight")),
                                weight(base + ".bias"));
            }
            if (base.find(".blocks.") != std::string::npos) {
                // The pinned encoder LayerNorm uses Welford followed by
                // separate scale and bias. A fused affine reduction changes
                // activation quantization bytes and the resulting masks.
                x = ggml_map_custom1(
                        ctx, ggml_cont(ctx, x), samhq_normalize,
                        GGML_N_TASKS_MAX,
                        hp.is_med2d()
                                ? reinterpret_cast<void*>(
                                          base.find(".Adapter.") !=
                                                          std::string::npos
                                                  ? 2
                                                  : 1)
                        : !hp.vit_fused_norm &&
                                        base == "image_encoder.blocks.0.norm1"
                                ? reinterpret_cast<void*>(1)
                                : nullptr);
                return ggml_add(ctx, ggml_mul(ctx, x, weight(base + ".weight")),
                                weight(base + ".bias"));
            }
            // Source NCHW channel reductions retain their sequential mean,
            // variance and division before the unfused affine transform.
            x = ggml_map_custom1(ctx, ggml_cont(ctx, x), samhq_normalize,
                                 GGML_N_TASKS_MAX, reinterpret_cast<void*>(1));
            return ggml_add(ctx, ggml_mul(ctx, x, weight(base + ".weight")),
                            weight(base + ".bias"));
        };
        ggml_tensor* x;
        if (hp.is_efficientvit()) {
            x = efficientvit_backbone(ctx, model, state.enc_inp);
        } else if (hp.is_edge_sam()) {
            x = edge_sam_backbone(ctx, model, state.enc_inp);
        } else if (hp.tiny_vit) {
            x = mobile_sam_backbone(ctx, model, state.enc_inp);
        } else {
            x = samhq_projection(ctx, model, state.enc_inp,
                                 "image_encoder.patch_embed.proj", 16);
            x = ggml_add(ctx, x, weight("image_encoder.pos_embed"));
            for (int layer = 0; layer < hp.vit_depth; ++layer) {
                const auto base =
                        "image_encoder.blocks." + std::to_string(layer);
                auto* residual = x;
                x = norm(x, base + ".norm1");
                const bool global = model.hparams.is_global_attn(layer);
                if (!global)
                    x = hp.is_geco() ? sam3_win_part(ctx, x, 14)
                                     : ggml_win_part(ctx, x, 14);
                const int w = x->ne[1], h = x->ne[2], b = x->ne[3];
                x = samhq_projection(ctx, model, x, base + ".attn.qkv");
                x = ggml_reshape_4d(ctx, x, width, 3, w * h, b);
                x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 3, 1, 2));
                ggml_tensor* qkv[3];
                for (int j = 0; j < 3; ++j) {
                    auto* part = ggml_view_3d(ctx, x, width, w * h, b, x->nb[1],
                                              x->nb[2], j * x->nb[3]);
                    part = ggml_reshape_4d(ctx, part, head_dim, heads, w * h,
                                           b);
                    part = ggml_cont(ctx,
                                     ggml_permute(ctx, part, j == 2 ? 1 : 0, 2,
                                                  j == 2 ? 0 : 1, 3));
                    qkv[j] = ggml_reshape_3d(
                            ctx, part, j == 2 ? w * h : head_dim,
                            j == 2 ? head_dim : w * h, b * heads);
                }
                auto* scores = ggml_scale(
                        ctx, product(qkv[1], qkv[0]),
                        1.f / std::sqrt(static_cast<float>(head_dim)));
                auto* rw = ggml_reshape_3d(
                        ctx,
                        ggml_get_rows(ctx, weight(base + ".attn.rel_pos_w"),
                                      relative[global]),
                        head_dim, w, w);
                auto* rh = ggml_reshape_3d(
                        ctx,
                        ggml_get_rows(ctx, weight(base + ".attn.rel_pos_h"),
                                      relative[global]),
                        head_dim, h, h);
                auto* qr =
                        ggml_reshape_4d(ctx, qkv[0], head_dim, w, h, b * heads);
                auto* relw = ggml_cont(
                        ctx,
                        ggml_permute(
                                ctx,
                                product(rw,
                                        ggml_cont(ctx, ggml_permute(ctx, qr, 0,
                                                                    2, 1, 3))),
                                0, 2, 1, 3));
                auto* relh = product(rh, qr);
                // Source adds height before width. The fused relative-position
                // op interleaves additions and changes later quantization
                // bytes.
                scores = ggml_reshape_4d(ctx, scores, w, h, w * h, b * heads);
                auto* height = ggml_cont(
                        ctx, ggml_permute(ctx,
                                          ggml_reshape_4d(ctx, relh, h, 1,
                                                          w * h, b * heads),
                                          1, 0, 2, 3));
                scores = ggml_add(ctx, scores, height);
                scores = ggml_add(
                        ctx, scores,
                        ggml_reshape_4d(ctx, relw, w, 1, w * h, b * heads));
                scores = ggml_reshape_3d(ctx, scores, w * h, w * h, b * heads);
                scores = hp.is_geco()
                                 ? ggml_soft_max(ctx, scores)
                                 : ggml_map_custom1(ctx, scores,
                                                    ggml_common::source_softmax,
                                                    GGML_N_TASKS_MAX, nullptr);
                auto* value = product(qkv[2], scores);
                value = ggml_reshape_4d(ctx, value, head_dim, w * h, heads, b);
                value = ggml_cont(ctx, ggml_permute(ctx, value, 0, 2, 1, 3));
                x = ggml_reshape_4d(ctx, value, width, w, h, b);
                x = samhq_projection(ctx, model, x, base + ".attn.proj");
                if (!global)
                    x = hp.is_geco() ? sam3_win_unpart(ctx, x, grid, grid, 14)
                                     : ggml_win_unpart(ctx, x, grid, grid, 14);
                x = ggml_add(ctx, x, residual);
                residual = x;
                x = norm(x, base + ".norm2");
                auto* adapter_input = x;
                x = samhq_projection(ctx, model, x, base + ".mlp.lin1");
                x = hp.is_geco()
                            ? ggml_gelu_erf(ctx, x)
                            : ggml_map_custom1(ctx, x, ggml_common::source_gelu,
                                               GGML_N_TASKS_MAX, nullptr);
                x = samhq_projection(ctx, model, x, base + ".mlp.lin2");
                x = ggml_add(ctx, x, residual);
                if (hp.is_med2d())
                    x = ggml_add(ctx, x,
                                 med2d_adapter(ctx, model, adapter_input,
                                               base + ".Adapter"));
                if ((hp.is_samhq() || hp.is_geco()) &&
                    layer == hp.global_attn_idx[0]) {
                    state.enc_fpn[1] = x;
                    ggml_set_name(x, "sam_hq_interm");
                    ggml_set_output(x);
                    ggml_build_forward_expand(graph, x);
                }
            }
        }
        if (!hp.is_efficientvit()) {
            x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
            x = samhq_projection(ctx, model, x, "image_encoder.neck.0", 1);
            x = norm(x, "image_encoder.neck.1");
            x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
            x = samhq_projection(ctx, model, x, "image_encoder.neck.2", 1, 1);
            x = norm(x, "image_encoder.neck.3");
        }
        state.enc_fpn[0] = x;
        ggml_set_name(x, "sam_hq_image_embedding");
        ggml_set_output(x);
        ggml_build_forward_expand(graph, x);
        if (hp.is_geco()) {
            state.enc_fpn[2] = ggml_add(
                    ctx,
                    samhq_feature_upscale(ctx, model, x,
                                          "mask_decoder.embedding_encoder"),
                    samhq_feature_upscale(ctx, model, state.enc_fpn[1],
                                          "mask_decoder.compress_vit_feat"));
            ggml_set_name(state.enc_fpn[2], "geco_hq_features");
            ggml_set_output(state.enc_fpn[2]);
            ggml_build_forward_expand(graph, state.enc_fpn[2]);
        }
        sam_source_precision(ctx, graph);
        ggml_backend_t backends[] = {model.backend, model.cpu_lease.handle()};
        state.enc_scheduler = ggml_backend_sched_new(
                backends, nullptr, model.backend_lease.is_cpu() ? 1 : 2, 16000,
                false, true);
        if (hp.is_geco() && state.enc_scheduler) {
            ggml_backend_sched_set_tensor_backend(state.enc_scheduler,
                                                  state.enc_inp, model.backend);
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto* node = ggml_graph_node(graph, i);
                if (!ggml_backend_supports_op(model.backend, node)) {
                    AICORE_LOG_ERROR(
                            "[sam3] ",
                            "GeCo encoder backend does not support %s\n",
                            ggml_op_name(node->op));
                    ggml_backend_sched_free(state.enc_scheduler);
                    state.enc_scheduler = nullptr;
                    break;
                }
                ggml_backend_sched_set_tensor_backend(state.enc_scheduler, node,
                                                      model.backend);
            }
        }
        if (!state.enc_scheduler ||
            !ggml_backend_sched_alloc_graph(state.enc_scheduler, graph)) {
            if (state.enc_scheduler)
                ggml_backend_sched_free(state.enc_scheduler);
            state.enc_scheduler = nullptr;
            ggml_free(state.enc_ctx);
            state.enc_ctx = nullptr;
            state.enc_graph = nullptr;
            state.enc_inp = nullptr;
            state.enc_fpn[0] = nullptr;
            state.enc_fpn[1] = nullptr;
            state.enc_fpn[2] = nullptr;
            return false;
        }
    }
    if (hp.is_geco()) {
        for (int i = 0; i < ggml_graph_n_nodes(state.enc_graph); ++i) {
            auto* node = ggml_graph_node(state.enc_graph, i);
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
                node->op == GGML_OP_TRANSPOSE)
                continue;
            if (ggml_backend_sched_get_tensor_backend(state.enc_scheduler,
                                                      node) != model.backend) {
                AICORE_LOG_ERROR("[sam3] ",
                                 "GeCo encoder requires CPU fallback: %s\n",
                                 ggml_op_name(node->op));
                return false;
            }
        }
    }
    // Graph inputs may be reused as scratch after their last consumer.
    // Upload relative indices with each image, just like the image input.
    if (!hp.tiny_vit && !hp.is_edge_sam() && !hp.is_efficientvit())
        for (int n : {14, grid}) {
            const char* name =
                    n == 14 ? "sam_hq_relative14" : "sam_hq_relative64";
            auto* tensor = ggml_graph_get_tensor(state.enc_graph, name);
            std::vector<int32_t> indices(n * n);
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) indices[y * n + x] = n - x - 1 + y;
            ggml_backend_tensor_set(tensor, indices.data(), 0,
                                    indices.size() * sizeof(int32_t));
        }
    auto pixels =
            hp.is_geco()           ? geco_preprocess(image)
            : hp.is_efficientvit() ? efficientvit_preprocess(image)
            : hp.is_edge_sam()     ? edge_sam_preprocess(image)
            : hp.is_med2d()
                    ? med2d_preprocess(image)
                    : samhq_preprocess(image, state.original_sam_input_height);
    const auto prepared = std::chrono::steady_clock::now();
    ggml_backend_tensor_set(state.enc_inp, pixels.data(), 0,
                            pixels.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(
                state.enc_scheduler, state.enc_graph) != GGML_STATUS_SUCCESS)
        return false;
    state.neck_trk[0] = state.enc_fpn[0];
    state.neck_trk[2] = state.enc_fpn[0];
    if (hp.is_geco()) {
        const auto ended = std::chrono::steady_clock::now();
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        state.encoder_timings = {AICORE_PIPELINE_TIMINGS_ABI_VERSION,
                                 AICORE_TIMING_PREPROCESS |
                                         AICORE_TIMING_INFERENCE |
                                         AICORE_TIMING_E2E,
                                 ms(started, prepared),
                                 ms(prepared, ended),
                                 0.,
                                 0.,
                                 ms(started, ended)};
    }
    return true;
}

static bool sam3_encode_image_impl(sam3_state& state,
                                   const sam3_model& model,
                                   const sam3_image& image,
                                   bool tracker_only) {
    if (model.hparams.is_sam_vit())
        return samhq_encode_image(state, model, image);
    // ── SAM2 dispatch ────────────────────────────────────────────────────
    if (model.hparams.is_sam2()) {
        return sam2_encode_image_hiera(state, model, image);
    }

#if SAM3_LOG_LEVEL >= 1
    auto t_start = std::chrono::high_resolution_clock::now();
#endif
    sam3_probe_backend_scope scope(model);
    const auto& hp = model.hparams;
    const int img_size = sam3_eff_img_size(state, hp);

    state.orig_width = image.width;
    state.orig_height = image.height;

    auto img_data = sam3_preprocess_image(image, img_size);

    // ── Build or reuse the cached SAM3 encode graph ──────────────────────
    // The graph topology is a pure function of (model hparams, img_size), so
    // a state that already encoded at this resolution can skip rebuild +
    // realloc entirely and, crucially, keeps all tensor addresses stable
    // across frames — the precondition for ggml-cuda's CUDA-graph capture
    // (GGML_CUDA_GRAPHS=ON) to hit instead of re-capturing every frame.
    const bool graph_cached = (state.sam3_ctx != nullptr) &&
                              (state.sam3_img_size == img_size) &&
                              (state.sam3_tracker_only == tracker_only ||
                               model.hparams.visual_only);

    struct ggml_tensor* inp = nullptr;
    struct ggml_tensor* vit_out = nullptr;
    struct ggml_tensor* neck_det_out[4] = {};
    struct ggml_tensor* neck_trk_out[4] = {};
    struct ggml_context* ctx0;
    struct ggml_cgraph* graph;
    struct ggml_gallocr* galloc;

    if (graph_cached) {
        // Reuse cached graph — all tensor addresses stay the same.
        ctx0 = state.sam3_ctx;
        graph = state.sam3_graph;
        galloc = state.sam3_galloc;
        inp = ggml_graph_get_tensor(graph, "input_image");
        vit_out = state.vit_output;
        for (int i = 0; i < 4; ++i) {
            neck_det_out[i] = state.neck_det[i];
            neck_trk_out[i] = state.neck_trk[i];
        }

        if (!inp) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: cached graph missing input_image tensor\n",
                             __func__);
            return false;
        }
    } else {
        // Free stale SAM3 cache. state.ctx/galloc alias the same allocations
        // as sam3_ctx/sam3_galloc (both are assigned the current ctx0/galloc
        // below), so clear them together — otherwise the cache-swap block
        // below double-frees the old context when switching PVS ↔ PCS
        // (tracker_only flag changes, graph_cached goes false).
        if (state.sam3_ctx) {
            ggml_gallocr_free(state.sam3_galloc);
            ggml_free(state.sam3_ctx);
            state.sam3_ctx = nullptr;
            state.sam3_graph = nullptr;
            state.sam3_galloc = nullptr;
            state.sam3_img_size = 0;
            state.sam3_tracker_only = false;
            state.ctx = nullptr;
            state.galloc = nullptr;
        }

        const size_t buf_size =
                ggml_tensor_overhead() * 8192 + ggml_graph_overhead() * 2;
        struct ggml_init_params gparams = {
                /*.mem_size   =*/buf_size,
                /*.mem_buffer =*/nullptr,
                /*.no_alloc   =*/true,
        };
        ctx0 = ggml_init(gparams);
        if (!ctx0) {
            AICORE_LOG_ERROR("[sam3] ", "%s: failed to init compute context\n",
                             __func__);
            return false;
        }

        inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img_size, img_size, 3, 1);
        ggml_set_name(inp, "input_image");
        ggml_set_input(inp);

        vit_out = sam3_build_vit_graph(ctx0, inp, model);
        ggml_set_name(vit_out, "vit_output");
        ggml_set_output(vit_out);

        // Both necks consume the same convolution-layout tensor. Sharing this
        // materialization avoids a duplicate 20 MiB permute+copy per encode.
        auto* neck_input =
                ggml_cont(ctx0, ggml_permute(ctx0, vit_out, 2, 0, 1, 3));
        if (!model.hparams.visual_only && !tracker_only) {
            sam3_build_neck_graph(ctx0, neck_input, model.neck_det,
                                  neck_det_out);
        }
        sam3_build_neck_graph(ctx0, neck_input, model.neck_trk, neck_trk_out);

        for (int i = 0; i < 4; ++i) {
            char name[64];
            if (!model.hparams.visual_only && !tracker_only) {
                snprintf(name, sizeof(name), "neck_det_%d", i);
                ggml_set_name(neck_det_out[i], name);
                ggml_set_output(neck_det_out[i]);
            }
            snprintf(name, sizeof(name), "neck_trk_%d", i);
            ggml_set_name(neck_trk_out[i], name);
            ggml_set_output(neck_trk_out[i]);
        }

        graph = ggml_new_graph_custom(ctx0, 16384, false);
        for (int i = 0; i < 4; ++i) {
            if (!model.hparams.visual_only && !tracker_only) {
                ggml_build_forward_expand(graph, neck_det_out[i]);
            }
            ggml_build_forward_expand(graph, neck_trk_out[i]);
        }

        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));

        if (!ggml_gallocr_reserve(galloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: failed to reserve graph memory\n",
                             __func__);
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }

        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate graph\n",
                             __func__);
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }
    }

    ggml_backend_tensor_set(inp, img_data.data(), 0,
                            img_data.size() * sizeof(float));

    {
#if SAM3_LOG_LEVEL >= 1
        auto t0 = std::chrono::high_resolution_clock::now();
#endif
        if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
            return false;
        }
#if SAM3_LOG_LEVEL >= 1
        auto t1 = std::chrono::high_resolution_clock::now();
        double compute_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        SAM3_LOG(1, "%s: graph computed in %.1f ms (%d threads)\n", __func__,
                 compute_ms, state.n_threads);
#endif
    }

    if (!graph_cached) {
        // Cache ctx/galloc/graph for reuse at same resolution.
        // Free stale state.ctx/galloc before overwriting.
        if (state.ctx) {
            ggml_gallocr_free(state.galloc);
            ggml_free(state.ctx);
        }
        state.ctx = ctx0;
        state.galloc = galloc;
        state.backend = model.backend;
        state.vit_output = vit_out;

        for (int i = 0; i < 4; ++i) {
            state.neck_det[i] = (model.hparams.visual_only || tracker_only)
                                        ? nullptr
                                        : neck_det_out[i];
            state.neck_trk[i] = neck_trk_out[i];
        }

        // Save to SAM3-specific cache fields
        state.sam3_ctx = ctx0;
        state.sam3_graph = graph;
        state.sam3_galloc = galloc;
        state.sam3_img_size = img_size;
        state.sam3_tracker_only = tracker_only;

        // Invalidate the prompt-encoder PE cache so segment reprocesses PEs
        state.pe_cache_valid = false;

        // Neck positional encodings are only consumed by PCS. Building all
        // four levels here costs about 250 ms and 111 MB even for PVS-only
        // callers, so invalidate them now and create them on first PCS use.
        if (state.pe_buf) {
            ggml_backend_buffer_free(state.pe_buf);
            state.pe_buf = nullptr;
        }
        if (state.pe_ctx) {
            ggml_free(state.pe_ctx);
            state.pe_ctx = nullptr;
        }
        for (int i = 0; i < 4; ++i) {
            state.neck_det_pe[i] = nullptr;
            state.neck_trk_pe[i] = nullptr;
        }
    }

#if SAM3_LOG_LEVEL >= 1
    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms =
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
    SAM3_LOG(1, "%s: image encoded successfully in %.1f ms\n", __func__,
             total_ms);
#endif
    return true;
}

bool sam3_encode_image(sam3_state& state,
                       const sam3_model& model,
                       const sam3_image& image) {
    return sam3_encode_image_impl(state, model, image, false);
}

aicore_pipeline_timings sam3_last_encoder_timings(const sam3_state& state) {
    return state.encoder_timings;
}

bool sam3_encode_image_pvs(sam3_state& state,
                           const sam3_model& model,
                           const sam3_image& image) {
    return sam3_encode_image_impl(state, model, image, true);
}

static bool sam3_ensure_neck_pe(sam3_state& state, const sam3_model& model) {
    if (state.neck_det_pe[2]) {
        return true;
    }
    if (!state.neck_det[0]) {
        return false;
    }

    if (state.pe_buf) {
        ggml_backend_buffer_free(state.pe_buf);
        state.pe_buf = nullptr;
    }
    if (state.pe_ctx) {
        ggml_free(state.pe_ctx);
        state.pe_ctx = nullptr;
    }
    for (int i = 0; i < 4; ++i) {
        state.neck_det_pe[i] = nullptr;
        state.neck_trk_pe[i] = nullptr;
    }

    struct ggml_init_params pe_params = {
            /*.mem_size   =*/ggml_tensor_overhead() * 4 + 256,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };
    state.pe_ctx = ggml_init(pe_params);
    if (!state.pe_ctx) {
        return false;
    }

    struct ggml_tensor* pe_tensors[4] = {};
    for (int i = 0; i < 4; ++i) {
        auto* feature = state.neck_det[i];
        if (!feature) {
            continue;
        }
        pe_tensors[i] = ggml_new_tensor_4d(state.pe_ctx, GGML_TYPE_F32,
                                           model.hparams.neck_dim,
                                           feature->ne[1], feature->ne[2], 1);
        char name[64];
        snprintf(name, sizeof(name), "pe_%d", i);
        ggml_set_name(pe_tensors[i], name);
    }

    state.pe_buf = ggml_backend_alloc_ctx_tensors(state.pe_ctx, model.backend);
    if (!state.pe_buf) {
        ggml_free(state.pe_ctx);
        state.pe_ctx = nullptr;
        return false;
    }

    for (int i = 0; i < 4; ++i) {
        if (!pe_tensors[i]) {
            continue;
        }
        const int W = (int)pe_tensors[i]->ne[1];
        const int H = (int)pe_tensors[i]->ne[2];
        auto pe_data = sam3_sinusoidal_pe_2d(H, W, model.hparams.neck_dim);
        ggml_backend_tensor_set(pe_tensors[i], pe_data.data(), 0,
                                pe_data.size() * sizeof(float));
        state.neck_det_pe[i] = pe_tensors[i];
        state.neck_trk_pe[i] = pe_tensors[i];
    }
    return true;
}

static void sam3_clear_encoder_state(sam3_state& state) {
    state.vit_output = nullptr;
    for (int i = 0; i < 4; ++i) {
        state.neck_det[i] = nullptr;
        state.neck_trk[i] = nullptr;
        state.neck_det_pe[i] = nullptr;
        state.neck_trk_pe[i] = nullptr;
    }
}

static bool sam3_mark_named_outputs(
        struct ggml_context* ctx,
        const std::vector<std::string>& output_tensors) {
    for (const auto& name : output_tensors) {
        struct ggml_tensor* t = ggml_get_tensor(ctx, name.c_str());
        if (!t) {
            AICORE_LOG_ERROR("[sam3] ",
                             "%s: requested tensor '%s' was not found\n",
                             __func__, name.c_str());
            return false;
        }
        ggml_set_output(t);
    }
    return true;
}

bool sam3_encode_vit_from_preprocessed_selective(
        sam3_state& state,
        const sam3_model& model,
        const float* chw_data,
        int img_size,
        const std::vector<std::string>& output_tensors) {
    sam3_probe_backend_scope scope(model);
    const auto& hp = model.hparams;

    if (img_size != hp.img_size) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: img_size mismatch: got %d, expected %d\n",
                         __func__, img_size, hp.img_size);
        return false;
    }

    state.orig_width = img_size;
    state.orig_height = img_size;

    const size_t buf_size =
            ggml_tensor_overhead() * 4096 + ggml_graph_overhead() * 2;
    struct ggml_init_params gparams = {
            /*.mem_size   =*/buf_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };
    struct ggml_context* ctx0 = ggml_init(gparams);
    if (!ctx0) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to init compute context\n",
                         __func__);
        return false;
    }

    auto* inp =
            ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img_size, img_size, 3, 1);
    ggml_set_name(inp, "input_image");
    ggml_set_input(inp);

    auto* vit_out = sam3_build_vit_graph(ctx0, inp, model);
    ggml_set_name(vit_out, "vit_output");
    ggml_set_output(vit_out);

    if (!sam3_mark_named_outputs(ctx0, output_tensors)) {
        ggml_free(ctx0);
        return false;
    }

    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx0, 8192, false);
    ggml_build_forward_expand(graph, vit_out);

    auto* galloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(model.backend));
    if (!ggml_gallocr_reserve(galloc, graph)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to reserve graph memory\n",
                         __func__);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return false;
    }

    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate graph\n", __func__);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return false;
    }

    const size_t data_bytes = (size_t)3 * img_size * img_size * sizeof(float);
    ggml_backend_tensor_set(inp, chw_data, 0, data_bytes);
    if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return false;
    }

    if (state.galloc) {
        ggml_gallocr_free(state.galloc);
    }
    if (state.ctx) {
        ggml_free(state.ctx);
    }
    if (state.pe_buf) {
        ggml_backend_buffer_free(state.pe_buf);
        state.pe_buf = nullptr;
    }
    if (state.pe_ctx) {
        ggml_free(state.pe_ctx);
        state.pe_ctx = nullptr;
    }

    state.ctx = ctx0;
    state.galloc = galloc;
    state.backend = model.backend;
    sam3_clear_encoder_state(state);
    state.vit_output = vit_out;
    state.pe_cache_valid = false;

    return true;
}

static void sam3_normalize_ne4(const int64_t input_ne[4], int64_t ne[4]);
static struct ggml_tensor* sam3_new_f32_tensor_4d_from_ne(
        struct ggml_context* ctx, const int64_t ne[4]);
static bool sam3_copy_tensor_to_f32(struct ggml_tensor* t,
                                    std::vector<float>& output);
static struct ggml_tensor* sam3_build_vit_prefix_stage_from_input(
        struct ggml_context* ctx,
        struct ggml_tensor* input,
        const sam3_model& model,
        sam3_vit_prefix_stage stage);

bool sam3_test_run_vit_block0_input(const sam3_model& model,
                                    const float* chw_data,
                                    int img_size,
                                    std::vector<float>& output_data,
                                    int64_t output_ne[4],
                                    int n_threads) {
    if (!chw_data) {
        AICORE_LOG_ERROR("[sam3] ", "%s: chw_data is null\n", __func__);
        return false;
    }
    if (img_size != model.hparams.img_size) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: img_size mismatch: got %d, expected %d\n",
                         __func__, img_size, model.hparams.img_size);
        return false;
    }

    const size_t ctx_size =
            ggml_tensor_overhead() * 256 + ggml_graph_overhead();
    ggml_init_params params = {
            /*.mem_size   =*/ctx_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };

    struct ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to create ggml context\n",
                         __func__);
        return false;
    }

    struct ggml_tensor* input =
            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, img_size, img_size, 3, 1);
    ggml_set_name(input, "vit_prefix_input");
    ggml_set_input(input);

    struct ggml_tensor* output = sam3_build_vit_prefix_graph(ctx, input, model);
    ggml_set_name(output, "vit_block0_input");
    ggml_set_output(output);

    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(graph, output);

    auto* galloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(model.backend));
    if (!ggml_gallocr_reserve(galloc, graph) ||
        !ggml_gallocr_alloc_graph(galloc, graph)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate graph\n", __func__);
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        return false;
    }

    const size_t input_bytes = (size_t)3 * img_size * img_size * sizeof(float);
    ggml_backend_tensor_set(input, chw_data, 0, input_bytes);
    sam3_graph_compute(model.backend, graph, n_threads);

    for (int i = 0; i < 4; ++i) {
        output_ne[i] = output->ne[i];
    }

    const bool ok = sam3_copy_tensor_to_f32(output, output_data);
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return ok;
}

bool sam3_test_run_vit_prefix_stage(const sam3_model& model,
                                    sam3_vit_prefix_stage stage,
                                    const float* input_data,
                                    const int64_t input_ne[4],
                                    std::vector<float>& output_data,
                                    int64_t output_ne[4],
                                    int n_threads) {
    sam3_probe_backend_scope scope(model);
    if (!input_data) {
        AICORE_LOG_ERROR("[sam3] ", "%s: input_data is null\n", __func__);
        return false;
    }

    int64_t ne[4];
    sam3_normalize_ne4(input_ne, ne);

    switch (stage) {
        case SAM3_VIT_PREFIX_STAGE_PATCH_IM2COL:
        case SAM3_VIT_PREFIX_STAGE_PATCH_EMBED:
            if (ne[0] != model.hparams.img_size ||
                ne[1] != model.hparams.img_size || ne[2] != 3) {
                AICORE_LOG_ERROR("[sam3] ",
                                 "%s: patch_embed input shape mismatch "
                                 "[%lld,%lld,%lld,%lld]\n",
                                 __func__, (long long)ne[0], (long long)ne[1],
                                 (long long)ne[2], (long long)ne[3]);
                return false;
            }
            break;

        case SAM3_VIT_PREFIX_STAGE_PATCH_MULMAT_RAW:
        case SAM3_VIT_PREFIX_STAGE_PATCH_MULMAT:
            if (ne[0] != model.vit.patch_embed_w->ne[0] *
                                 model.vit.patch_embed_w->ne[1] *
                                 model.vit.patch_embed_w->ne[2] ||
                ne[1] != model.hparams.n_img_embd() ||
                ne[2] != model.hparams.n_img_embd()) {
                AICORE_LOG_ERROR("[sam3] ",
                                 "%s: patch_mulmat input shape mismatch "
                                 "[%lld,%lld,%lld,%lld]\n",
                                 __func__, (long long)ne[0], (long long)ne[1],
                                 (long long)ne[2], (long long)ne[3]);
                return false;
            }
            break;

        default:
            if (ne[0] != model.hparams.vit_embed_dim ||
                ne[1] != model.hparams.n_img_embd() ||
                ne[2] != model.hparams.n_img_embd()) {
                AICORE_LOG_ERROR("[sam3] ",
                                 "%s: prefix feature input shape mismatch "
                                 "[%lld,%lld,%lld,%lld]\n",
                                 __func__, (long long)ne[0], (long long)ne[1],
                                 (long long)ne[2], (long long)ne[3]);
                return false;
            }
            break;
    }

    const size_t ctx_size =
            ggml_tensor_overhead() * 128 + ggml_graph_overhead();
    ggml_init_params params = {
            /*.mem_size   =*/ctx_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };

    struct ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to create ggml context\n",
                         __func__);
        return false;
    }

    struct ggml_tensor* input = nullptr;
    if (stage == SAM3_VIT_PREFIX_STAGE_PATCH_MULMAT_RAW ||
        stage == SAM3_VIT_PREFIX_STAGE_PATCH_MULMAT) {
        input = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ne[0], ne[1], ne[2],
                                   ne[3]);
    } else {
        input = sam3_new_f32_tensor_4d_from_ne(ctx, ne);
    }
    ggml_set_name(input, "vit_prefix_stage_input");
    ggml_set_input(input);

    struct ggml_tensor* output =
            sam3_build_vit_prefix_stage_from_input(ctx, input, model, stage);
    if (!output) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to build prefix stage %d\n",
                         __func__, (int)stage);
        ggml_free(ctx);
        return false;
    }
    ggml_set_name(output, "vit_prefix_stage_output");
    ggml_set_output(output);

    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(graph, output);

    auto* galloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(model.backend));
    if (!ggml_gallocr_reserve(galloc, graph) ||
        !ggml_gallocr_alloc_graph(galloc, graph)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate graph\n", __func__);
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        return false;
    }

    if (input->type == GGML_TYPE_F16) {
        const int64_t numel = ggml_nelements(input);
        std::vector<ggml_fp16_t> tmp((size_t)numel);
        ggml_fp32_to_fp16_row(input_data, tmp.data(), numel);
        ggml_backend_tensor_set(input, tmp.data(), 0,
                                (size_t)numel * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(input, input_data, 0,
                                (size_t)ggml_nbytes(input));
    }
    sam3_graph_compute(model.backend, graph, n_threads);

    for (int i = 0; i < 4; ++i) {
        output_ne[i] = output->ne[i];
    }

    const bool ok = sam3_copy_tensor_to_f32(output, output_data);
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return ok;
}

bool sam3_test_run_patch_mulmat_host_ref(const sam3_model& model,
                                         const float* input_data,
                                         const int64_t input_ne[4],
                                         bool use_double_accum,
                                         std::vector<float>& output_data,
                                         int64_t output_ne[4]) {
    if (!input_data) {
        return false;
    }

    int64_t ne[4];
    sam3_normalize_ne4(input_ne, ne);

    const int64_t patch_k = model.vit.patch_embed_w->ne[0] *
                            model.vit.patch_embed_w->ne[1] *
                            model.vit.patch_embed_w->ne[2];
    const int64_t n_img = model.hparams.n_img_embd();

    if (ne[0] != patch_k || ne[1] != n_img || ne[2] != n_img) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: patch_mulmat input shape mismatch [%lld,%lld,%lld,%lld]\n",
                __func__, (long long)ne[0], (long long)ne[1], (long long)ne[2],
                (long long)ne[3]);
        return false;
    }

    const int64_t n_patch = ne[1] * ne[2] * ne[3];
    const int64_t n_out = model.vit.patch_embed_w->ne[3];

    std::vector<ggml_fp16_t> input_f16((size_t)(patch_k * n_patch));
    ggml_fp32_to_fp16_row(input_data, input_f16.data(), patch_k * n_patch);

    std::vector<ggml_fp16_t> weight_f16((size_t)(patch_k * n_out));
    ggml_backend_tensor_get(model.vit.patch_embed_w, weight_f16.data(), 0,
                            weight_f16.size() * sizeof(ggml_fp16_t));

    output_data.resize((size_t)(n_patch * n_out));
    output_ne[0] = n_patch;
    output_ne[1] = n_out;
    output_ne[2] = 1;
    output_ne[3] = 1;

    for (int64_t oc = 0; oc < n_out; ++oc) {
        const ggml_fp16_t* w_row = weight_f16.data() + oc * patch_k;
        float* dst_row = output_data.data() + oc * n_patch;

        for (int64_t p = 0; p < n_patch; ++p) {
            const ggml_fp16_t* x_row = input_f16.data() + p * patch_k;

            if (use_double_accum) {
                double acc = 0.0;
                for (int64_t k = 0; k < patch_k; ++k) {
                    acc += (double)ggml_fp16_to_fp32(x_row[k]) *
                           (double)ggml_fp16_to_fp32(w_row[k]);
                }
                dst_row[p] = (float)acc;
            } else {
                float acc = 0.0f;
                for (int64_t k = 0; k < patch_k; ++k) {
                    acc += ggml_fp16_to_fp32(x_row[k]) *
                           ggml_fp16_to_fp32(w_row[k]);
                }
                dst_row[p] = acc;
            }
        }
    }

    return true;
}

bool sam3_test_run_vit_block_linear_host_ref(const sam3_model& model,
                                             int block_idx,
                                             sam3_vit_block_stage stage,
                                             const float* input_data,
                                             const int64_t input_ne[4],
                                             bool use_double_accum,
                                             std::vector<float>& output_data,
                                             int64_t output_ne[4]) {
    if (!input_data || block_idx < 0 ||
        block_idx >= (int)model.vit.blocks.size()) {
        return false;
    }

    const sam3_vit_block& blk = model.vit.blocks[(size_t)block_idx];

    const ggml_tensor* w = nullptr;
    const ggml_tensor* b = nullptr;

    switch (stage) {
        case SAM3_VIT_BLOCK_STAGE_QKV_PROJ:
            w = blk.qkv_w;
            b = blk.qkv_b;
            break;
        case SAM3_VIT_BLOCK_STAGE_ATTN_PROJ:
            w = blk.proj_w;
            b = blk.proj_b;
            break;
        case SAM3_VIT_BLOCK_STAGE_MLP_FC1:
            w = blk.mlp_fc1_w;
            b = blk.mlp_fc1_b;
            break;
        case SAM3_VIT_BLOCK_STAGE_MLP_FC2:
            w = blk.mlp_fc2_w;
            b = blk.mlp_fc2_b;
            break;
        default:
            AICORE_LOG_ERROR("[sam3] ", "%s: unsupported stage %d\n", __func__,
                             (int)stage);
            return false;
    }

    if (!w || !b || w->type != GGML_TYPE_F16 || b->type != GGML_TYPE_F32) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: unsupported tensor types for stage %d\n",
                         __func__, (int)stage);
        return false;
    }

    int64_t ne[4];
    sam3_normalize_ne4(input_ne, ne);

    const int64_t k = w->ne[0];
    const int64_t out_dim = w->ne[1];
    const int64_t n_col = ne[1] * ne[2] * ne[3];

    if (ne[0] != k) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: linear input shape mismatch "
                         "[%lld,%lld,%lld,%lld] for K=%lld\n",
                         __func__, (long long)ne[0], (long long)ne[1],
                         (long long)ne[2], (long long)ne[3], (long long)k);
        return false;
    }

    std::vector<ggml_fp16_t> input_f16((size_t)(k * n_col));
    ggml_fp32_to_fp16_row(input_data, input_f16.data(), k * n_col);

    std::vector<ggml_fp16_t> weight_f16((size_t)(k * out_dim));
    ggml_backend_tensor_get(w, weight_f16.data(), 0,
                            weight_f16.size() * sizeof(ggml_fp16_t));

    std::vector<float> bias_f32((size_t)out_dim);
    ggml_backend_tensor_get(b, bias_f32.data(), 0,
                            bias_f32.size() * sizeof(float));

    output_data.resize((size_t)(out_dim * n_col));
    output_ne[0] = out_dim;
    output_ne[1] = ne[1];
    output_ne[2] = ne[2];
    output_ne[3] = ne[3];

    for (int64_t col = 0; col < n_col; ++col) {
        const ggml_fp16_t* x_col = input_f16.data() + col * k;
        float* dst_col = output_data.data() + col * out_dim;

        for (int64_t oc = 0; oc < out_dim; ++oc) {
            const ggml_fp16_t* w_row = weight_f16.data() + oc * k;

            if (use_double_accum) {
                double acc = (double)bias_f32[oc];
                for (int64_t i = 0; i < k; ++i) {
                    acc += (double)ggml_fp16_to_fp32(w_row[i]) *
                           (double)ggml_fp16_to_fp32(x_col[i]);
                }
                dst_col[oc] = (float)acc;
            } else {
                float acc = bias_f32[oc];
                for (int64_t i = 0; i < k; ++i) {
                    acc += ggml_fp16_to_fp32(w_row[i]) *
                           ggml_fp16_to_fp32(x_col[i]);
                }
                dst_col[oc] = acc;
            }
        }
    }

    return true;
}

static void sam3_normalize_ne4(const int64_t input_ne[4], int64_t ne[4]) {
    for (int i = 0; i < 4; ++i) {
        ne[i] = (input_ne && input_ne[i] > 0) ? input_ne[i] : 1;
    }
}

static struct ggml_tensor* sam3_new_f32_tensor_4d_from_ne(
        struct ggml_context* ctx, const int64_t ne[4]) {
    return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
}

static bool sam3_copy_tensor_to_f32(struct ggml_tensor* t,
                                    std::vector<float>& output) {
    if (!t) {
        return false;
    }
    if (!ggml_is_contiguous(t)) {
        AICORE_LOG_PRINT("[sam3] ", "%s: tensor '%s' is not contiguous\n",
                         __func__, ggml_get_name(t));
        return false;
    }

    const int64_t numel = ggml_nelements(t);
    output.resize((size_t)numel);

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, output.data(), 0,
                                (size_t)numel * sizeof(float));
        return true;
    }

    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t)numel);
        ggml_backend_tensor_get(t, tmp.data(), 0,
                                (size_t)numel * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), output.data(), numel);
        return true;
    }

    AICORE_LOG_ERROR("[sam3] ", "%s: unsupported tensor type %d for '%s'\n",
                     __func__, (int)t->type, ggml_get_name(t));
    return false;
}

static struct ggml_tensor* sam3_build_vit_prefix_stage_from_input(
        struct ggml_context* ctx,
        struct ggml_tensor* input,
        const sam3_model& model,
        sam3_vit_prefix_stage stage) {
    const bool onnx_f32 = sam3_backend_is_cuda() &&
                          model.vit.patch_embed_w->type == GGML_TYPE_F32;
    switch (stage) {
        case SAM3_VIT_PREFIX_STAGE_PATCH_IM2COL:
            return ggml_im2col(ctx, model.vit.patch_embed_w, input,
                               model.vit.patch_embed_w->ne[0],
                               model.vit.patch_embed_w->ne[1], 0, 0, 1, 1, true,
                               model.vit.patch_embed_w->type);

        case SAM3_VIT_PREFIX_STAGE_PATCH_MULMAT_RAW:
        case SAM3_VIT_PREFIX_STAGE_PATCH_MULMAT: {
            struct ggml_tensor* result = ggml_mul_mat(
                    ctx,
                    ggml_reshape_2d(ctx, input, input->ne[0],
                                    input->ne[3] * input->ne[2] * input->ne[1]),
                    ggml_reshape_2d(ctx, model.vit.patch_embed_w,
                                    model.vit.patch_embed_w->ne[0] *
                                            model.vit.patch_embed_w->ne[1] *
                                            model.vit.patch_embed_w->ne[2],
                                    model.vit.patch_embed_w->ne[3]));
            if (onnx_f32) ggml_mul_mat_set_hint(result, GGML_HINT_SERIAL_F32);

            if (stage == SAM3_VIT_PREFIX_STAGE_PATCH_MULMAT_RAW) {
                return result;
            }

            result = ggml_reshape_4d(ctx, result, input->ne[1], input->ne[2],
                                     input->ne[3],
                                     model.vit.patch_embed_w->ne[3]);
            return ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));
        }

        case SAM3_VIT_PREFIX_STAGE_PATCH_EMBED: {
            struct ggml_tensor* x =
                    onnx_f32 ? sam2_conv_2d(ctx, model.vit.patch_embed_w, input,
                                            model.vit.patch_embed_w->ne[0], 0,
                                            true, true)
                             : ggml_conv_2d_sk_p0(ctx, model.vit.patch_embed_w,
                                                  input);
            return ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        }

        case SAM3_VIT_PREFIX_STAGE_POS_ADD: {
            struct ggml_tensor* pos_target = ggml_new_tensor_4d(
                    ctx, GGML_TYPE_F32, model.hparams.vit_embed_dim,
                    model.hparams.n_img_embd(), model.hparams.n_img_embd(), 1);
            struct ggml_tensor* pos_tiled =
                    ggml_repeat(ctx, model.vit.pos_embed, pos_target);
            return ggml_add(ctx, input, pos_tiled);
        }

        case SAM3_VIT_PREFIX_STAGE_LN_PRE_NORM: {
            struct ggml_tensor* x = ggml_norm(ctx, input, 1e-5f);
            if (onnx_f32) ggml_norm_set_hint(x, GGML_HINT_ONNX_F32);
            return x;
        }
        case SAM3_VIT_PREFIX_STAGE_LN_PRE:
            return sam3_layer_norm(ctx, input, model.vit.ln_pre_w,
                                   model.vit.ln_pre_b, onnx_f32);
    }

    return nullptr;
}

static struct ggml_tensor* sam3_build_vit_attn_core_from_qkv(
        struct ggml_context* ctx,
        struct ggml_tensor* qkv,
        const sam3_vit_block& blk,
        const sam3_hparams& hp) {
    const int E = hp.vit_embed_dim;
    const int NH = hp.vit_num_heads;
    const int HD = hp.vit_head_dim();
    const bool onnx_f32 =
            sam3_backend_is_cuda() && blk.qkv_w->type == GGML_TYPE_F32;

    const int64_t W_cur = qkv->ne[1];
    const int64_t H_cur = qkv->ne[2];
    const int64_t B_cur = qkv->ne[3];

    struct ggml_tensor* cur =
            ggml_reshape_4d(ctx, qkv, E, 3, W_cur * H_cur, B_cur);
    cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 3, 1, 2));

    struct ggml_tensor* Q = ggml_view_3d(ctx, cur, E, W_cur * H_cur, B_cur,
                                         cur->nb[1], cur->nb[2], 0);
    struct ggml_tensor* K =
            ggml_view_3d(ctx, cur, E, W_cur * H_cur, B_cur, cur->nb[1],
                         cur->nb[2], 1 * cur->nb[3]);
    struct ggml_tensor* V =
            ggml_view_3d(ctx, cur, E, W_cur * H_cur, B_cur, cur->nb[1],
                         cur->nb[2], 2 * cur->nb[3]);

    Q = ggml_reshape_4d(ctx, Q, HD, NH, W_cur * H_cur, B_cur);
    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
    Q = ggml_reshape_3d(ctx, Q, HD, W_cur * H_cur, NH * B_cur);

    K = ggml_reshape_4d(ctx, K, HD, NH, W_cur * H_cur, B_cur);
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
    K = ggml_reshape_3d(ctx, K, HD, W_cur * H_cur, NH * B_cur);

    V = ggml_reshape_4d(ctx, V, HD, NH, W_cur * H_cur, B_cur);
    V = ggml_permute(ctx, V, 0, 2, 1, 3);

    if (blk.freqs_cis) {
        Q = sam3_apply_rope(ctx, Q, blk.freqs_cis, false, onnx_f32);
        K = sam3_apply_rope(ctx, K, blk.freqs_cis, false, onnx_f32);
    }

    Q = ggml_reshape_4d(ctx, Q, HD, W_cur * H_cur, NH, B_cur);
    K = ggml_reshape_4d(ctx, K, HD, W_cur * H_cur, NH, B_cur);

    const float scale = onnx_f32 ? 0x1.fffffep-4f : 1.0f / sqrtf((float)HD);
    struct ggml_tensor* attn_out = sam3_attn_ext(
            ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f, onnx_f32, onnx_f32);

    return ggml_cont(ctx,
                     ggml_reshape_4d(ctx, attn_out, E, W_cur, H_cur, B_cur));
}

static struct ggml_tensor* sam3_build_vit_block_stage_from_input(
        struct ggml_context* ctx,
        struct ggml_tensor* input,
        const sam3_vit_block& blk,
        const sam3_hparams& hp,
        sam3_vit_block_stage stage) {
    const bool onnx_f32 =
            sam3_backend_is_cuda() && blk.qkv_w->type == GGML_TYPE_F32;
    switch (stage) {
        case SAM3_VIT_BLOCK_STAGE_NORM1:
            return sam3_layer_norm(ctx, input, blk.norm1_w, blk.norm1_b,
                                   onnx_f32);

        case SAM3_VIT_BLOCK_STAGE_WINDOW_PART:
            return sam3_win_part(ctx, input, hp.vit_window_size);

        case SAM3_VIT_BLOCK_STAGE_QKV_PROJ:
            return ggml_add(ctx,
                            sam3_vit_mul_mat(ctx, blk.qkv_w, input, onnx_f32),
                            blk.qkv_b);

        case SAM3_VIT_BLOCK_STAGE_ATTN_CORE:
            return sam3_build_vit_attn_core_from_qkv(ctx, input, blk, hp);

        case SAM3_VIT_BLOCK_STAGE_ATTN_PROJ:
            return ggml_add(ctx,
                            sam3_vit_mul_mat(ctx, blk.proj_w, input, onnx_f32,
                                             onnx_f32),
                            blk.proj_b);

        case SAM3_VIT_BLOCK_STAGE_WINDOW_UNPART:
            return sam3_win_unpart(ctx, input, hp.n_img_embd(), hp.n_img_embd(),
                                   hp.vit_window_size);

        case SAM3_VIT_BLOCK_STAGE_NORM2:
            return sam3_layer_norm(ctx, input, blk.norm2_w, blk.norm2_b,
                                   onnx_f32);

        case SAM3_VIT_BLOCK_STAGE_MLP_FC1:
            return ggml_add(
                    ctx, sam3_vit_mul_mat(ctx, blk.mlp_fc1_w, input, onnx_f32),
                    blk.mlp_fc1_b);

        case SAM3_VIT_BLOCK_STAGE_MLP_GELU: {
            auto* x = ggml_gelu_erf(ctx, input);
            if (onnx_f32) ggml_elementwise_set_hint(x, GGML_HINT_ONNX_F32);
            return x;
        }

        case SAM3_VIT_BLOCK_STAGE_MLP_FC2:
            return ggml_add(
                    ctx, sam3_vit_mul_mat(ctx, blk.mlp_fc2_w, input, onnx_f32),
                    blk.mlp_fc2_b);

        case SAM3_VIT_BLOCK_STAGE_MLP: {
            struct ggml_tensor* x =
                    sam3_vit_mul_mat(ctx, blk.mlp_fc1_w, input, onnx_f32);
            x = ggml_add(ctx, x, blk.mlp_fc1_b);
            x = ggml_gelu_erf(ctx, x);
            if (onnx_f32) ggml_elementwise_set_hint(x, GGML_HINT_ONNX_F32);
            x = sam3_vit_mul_mat(ctx, blk.mlp_fc2_w, x, onnx_f32);
            x = ggml_add(ctx, x, blk.mlp_fc2_b);
            return x;
        }
    }

    return nullptr;
}

bool sam3_test_run_vit_block_stage(const sam3_model& model,
                                   int block_idx,
                                   sam3_vit_block_stage stage,
                                   const float* input_data,
                                   const int64_t input_ne[4],
                                   std::vector<float>& output_data,
                                   int64_t output_ne[4],
                                   int n_threads) {
    sam3_probe_backend_scope scope(model);
    if (!input_data) {
        AICORE_LOG_ERROR("[sam3] ", "%s: input_data is null\n", __func__);
        return false;
    }
    if (block_idx < 0 || block_idx >= (int)model.vit.blocks.size()) {
        AICORE_LOG_ERROR("[sam3] ", "%s: invalid block_idx=%d\n", __func__,
                         block_idx);
        return false;
    }

    const auto& hp = model.hparams;
    const auto& blk = model.vit.blocks[block_idx];

    int64_t ne[4];
    sam3_normalize_ne4(input_ne, ne);

    switch (stage) {
        case SAM3_VIT_BLOCK_STAGE_WINDOW_PART:
        case SAM3_VIT_BLOCK_STAGE_WINDOW_UNPART:
            if (ne[0] != hp.vit_embed_dim) {
                AICORE_LOG_PRINT(
                        "[sam3] ",
                        "%s: window stage input ne0=%lld expected %d\n",
                        __func__, (long long)ne[0], hp.vit_embed_dim);
                return false;
            }
            break;
        case SAM3_VIT_BLOCK_STAGE_QKV_PROJ:
            if (ne[0] != hp.vit_embed_dim) {
                AICORE_LOG_PRINT("[sam3] ",
                                 "%s: qkv input ne0=%lld expected %d\n",
                                 __func__, (long long)ne[0], hp.vit_embed_dim);
                return false;
            }
            break;
        case SAM3_VIT_BLOCK_STAGE_ATTN_CORE:
            if (ne[0] != 3 * hp.vit_embed_dim) {
                AICORE_LOG_PRINT(
                        "[sam3] ", "%s: attn input ne0=%lld expected %d\n",
                        __func__, (long long)ne[0], 3 * hp.vit_embed_dim);
                return false;
            }
            break;
        case SAM3_VIT_BLOCK_STAGE_MLP_FC1:
            if (ne[0] != hp.vit_embed_dim) {
                AICORE_LOG_PRINT("[sam3] ",
                                 "%s: mlp_fc1 input ne0=%lld expected %d\n",
                                 __func__, (long long)ne[0], hp.vit_embed_dim);
                return false;
            }
            break;
        case SAM3_VIT_BLOCK_STAGE_MLP_GELU:
        case SAM3_VIT_BLOCK_STAGE_MLP_FC2:
            if (ne[0] != hp.vit_mlp_dim) {
                AICORE_LOG_PRINT("[sam3] ",
                                 "%s: mlp stage input ne0=%lld expected %d\n",
                                 __func__, (long long)ne[0], hp.vit_mlp_dim);
                return false;
            }
            break;
        default:
            if (ne[0] != hp.vit_embed_dim) {
                AICORE_LOG_PRINT("[sam3] ",
                                 "%s: stage input ne0=%lld expected %d\n",
                                 __func__, (long long)ne[0], hp.vit_embed_dim);
                return false;
            }
            break;
    }

    const size_t ctx_size =
            ggml_tensor_overhead() * 256 + ggml_graph_overhead();
    ggml_init_params params = {
            /*.mem_size   =*/ctx_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };

    struct ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to create ggml context\n",
                         __func__);
        return false;
    }

    struct ggml_tensor* input = sam3_new_f32_tensor_4d_from_ne(ctx, ne);
    ggml_set_name(input, "vit_block_stage_input");
    ggml_set_input(input);

    struct ggml_tensor* output =
            sam3_build_vit_block_stage_from_input(ctx, input, blk, hp, stage);
    if (!output) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to build stage %d\n", __func__,
                         (int)stage);
        ggml_free(ctx);
        return false;
    }
    ggml_set_name(output, "vit_block_stage_output");
    ggml_set_output(output);

    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(graph, output);

    auto* galloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(model.backend));
    if (!ggml_gallocr_reserve(galloc, graph) ||
        !ggml_gallocr_alloc_graph(galloc, graph)) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: failed to allocate graph for stage %d\n",
                         __func__, (int)stage);
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        return false;
    }

    const size_t input_bytes = (size_t)ne[0] * (size_t)ne[1] * (size_t)ne[2] *
                               (size_t)ne[3] * sizeof(float);
    ggml_backend_tensor_set(input, input_data, 0, input_bytes);
    sam3_graph_compute(model.backend, graph, n_threads);

    for (int i = 0; i < 4; ++i) {
        output_ne[i] = output->ne[i];
    }

    const bool ok = sam3_copy_tensor_to_f32(output, output_data);
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return ok;
}

// Test-only: encode from pre-preprocessed float data (bypasses C++
// resize/normalize). chw_data is in [C, H, W] layout, already normalized, with
// C=3, H=W=img_size.
bool sam3_encode_image_from_preprocessed(sam3_state& state,
                                         const sam3_model& model,
                                         const float* chw_data,
                                         int img_size) {
    sam3_probe_backend_scope scope(model);
    auto t_start = std::chrono::high_resolution_clock::now();
    const auto& hp = model.hparams;

    if (img_size != hp.img_size) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: img_size mismatch: got %d, expected %d\n",
                         __func__, img_size, hp.img_size);
        return false;
    }

    // SAM2 dispatch: build a fake sam3_image and use the SAM2 encoder
    if (hp.is_sam2()) {
        state.orig_width = img_size;
        state.orig_height = img_size;

        // sam2_encode_image_hiera expects an image struct, but we have raw CHW
        // data. We need to bypass preprocessing and inject the data directly
        // into the graph. Build the Hiera graph, set the input from chw_data
        // (already CHW normalized).

        const size_t buf_size =
                ggml_tensor_overhead() * 16384 + ggml_graph_overhead() * 2;
        struct ggml_init_params gparams = {buf_size, nullptr, true};
        auto* ctx0 = ggml_init(gparams);
        if (!ctx0) return false;

        auto* inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img_size, img_size,
                                       3, 1);
        ggml_set_name(inp, "input_image");
        ggml_set_input(inp);

        struct ggml_tensor* stage_outs[4] = {};
        sam2_build_hiera_graph(ctx0, inp, model, stage_outs,
                               state.sam2_profile);

        struct ggml_tensor* fpn_outs[4] = {};
        sam2_build_fpn_neck_graph(
                ctx0, stage_outs, model, fpn_outs,
                state.sam2_profile == AICORE_SAM2_PROFILE_CAMERA);

        int n_fpn = 4 - hp.scalp;
        for (int i = 0; i < n_fpn; ++i) {
            char name[64];
            snprintf(name, sizeof(name), "fpn_out_%d", i);
            ggml_set_name(fpn_outs[i], name);
            ggml_set_output(fpn_outs[i]);
        }

        auto* graph = ggml_new_graph_custom(ctx0, 32768, false);
        for (int i = 0; i < n_fpn; ++i)
            ggml_build_forward_expand(graph, fpn_outs[i]);
        if (state.sam2_profile != AICORE_SAM2_PROFILE_NATIVE)
            sam_source_precision(ctx0, graph);

        auto* galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(galloc, graph) ||
            !ggml_gallocr_alloc_graph(galloc, graph)) {
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }

        // Set input image — CHW data needs to go into ggml's [W, H, C, B]
        // layout The input tensor is [img_size, img_size, 3, 1] in ggml = [W,
        // H, C, B] CHW data: element (c, h, w) at c*H*W + h*W + w ggml data:
        // element at w + h*W_stride... but ggml_conv_2d expects [W, H, C, B]
        // which means ne[0]=W, ne[1]=H, ne[2]=C, ne[3]=B
        // flat index: w + h*W + c*W*H + b*W*H*C
        // CHW: c*H*W + h*W + w → same flat index! So we can just copy directly.
        ggml_backend_tensor_set(inp, chw_data, 0,
                                3 * img_size * img_size * sizeof(float));

        // Set positional embedding
        {
            int pe_H = img_size / 4, pe_W = img_size / 4;
            auto pe_data = sam2_compute_pos_embed(model, pe_H, pe_W);
            auto* pe_tensor = ggml_graph_get_tensor(graph, "hiera_pos_embed");
            ggml_backend_tensor_set(pe_tensor, pe_data.data(), 0,
                                    pe_data.size() * sizeof(float));
        }

        sam3_backend_set_n_threads(model.backend, state.n_threads);
        if (ggml_backend_graph_compute(model.backend, graph) !=
            GGML_STATUS_SUCCESS) {
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }

        // Copy to state (same as sam2_encode_image_hiera)
        if (state.buffer) {
            ggml_backend_buffer_free(state.buffer);
            state.buffer = nullptr;
        }
        if (state.pe_buf) {
            ggml_backend_buffer_free(state.pe_buf);
            state.pe_buf = nullptr;
        }
        if (state.pe_ctx) {
            ggml_free(state.pe_ctx);
            state.pe_ctx = nullptr;
        }
        if (state.ctx) {
            ggml_free(state.ctx);
            state.ctx = nullptr;
        }

        size_t state_ctx_size = ggml_tensor_overhead() * 32;
        struct ggml_init_params sparams = {state_ctx_size, nullptr, true};
        state.ctx = ggml_init(sparams);

        for (int i = 0; i < n_fpn; ++i) {
            auto* src = fpn_outs[i];
            state.neck_trk[i] =
                    ggml_new_tensor_4d(state.ctx, GGML_TYPE_F32, src->ne[0],
                                       src->ne[1], src->ne[2], src->ne[3]);
        }
        for (int i = n_fpn; i < 4; ++i) state.neck_trk[i] = nullptr;

        state.buffer = ggml_backend_alloc_ctx_tensors(state.ctx, model.backend);
        for (int i = 0; i < n_fpn; ++i) {
            int64_t n_bytes = ggml_nbytes(state.neck_trk[i]);
            std::vector<char> buf(n_bytes);
            ggml_backend_tensor_get(fpn_outs[i], buf.data(), 0, n_bytes);
            ggml_backend_tensor_set(state.neck_trk[i], buf.data(), 0, n_bytes);
        }

        // Compute sinusoidal PE
        size_t pe_ctx_size = ggml_tensor_overhead() * 16;
        struct ggml_init_params pe_params = {pe_ctx_size, nullptr, true};
        state.pe_ctx = ggml_init(pe_params);
        for (int i = 0; i < n_fpn; ++i) {
            int H = (int)state.neck_trk[i]->ne[2];
            int W = (int)state.neck_trk[i]->ne[1];
            state.neck_trk_pe[i] = ggml_new_tensor_4d(
                    state.pe_ctx, GGML_TYPE_F32, hp.neck_dim, W, H, 1);
        }
        state.pe_buf =
                ggml_backend_alloc_ctx_tensors(state.pe_ctx, model.backend);
        for (int i = 0; i < n_fpn; ++i) {
            int H = (int)state.neck_trk[i]->ne[2];
            int W = (int)state.neck_trk[i]->ne[1];
            auto pe = sam3_sinusoidal_pe_2d(H, W, hp.neck_dim);
            ggml_backend_tensor_set(state.neck_trk_pe[i], pe.data(), 0,
                                    pe.size() * sizeof(float));
        }

        ggml_gallocr_free(galloc);
        ggml_free(ctx0);

        SAM3_LOG(1, "%s: SAM2 encoding from preprocessed done\n", __func__);
        return true;
    }

    state.orig_width = img_size;
    state.orig_height = img_size;

    // ── Build computation graph (SAM3 path) ──
    const size_t buf_size =
            ggml_tensor_overhead() * 8192 + ggml_graph_overhead() * 2;
    struct ggml_init_params gparams = {
            /*.mem_size   =*/buf_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };
    struct ggml_context* ctx0 = ggml_init(gparams);
    if (!ctx0) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to init compute context\n",
                         __func__);
        return false;
    }

    auto* inp =
            ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img_size, img_size, 3, 1);
    ggml_set_name(inp, "input_image");
    ggml_set_input(inp);

    auto* vit_out = sam3_build_vit_graph(ctx0, inp, model);
    ggml_set_name(vit_out, "vit_output");
    ggml_set_output(vit_out);

    struct ggml_tensor* neck_det_out[4] = {};
    struct ggml_tensor* neck_trk_out[4];
    auto* neck_input = ggml_cont(ctx0, ggml_permute(ctx0, vit_out, 2, 0, 1, 3));
    if (!model.hparams.visual_only) {
        sam3_build_neck_graph(ctx0, neck_input, model.neck_det, neck_det_out);
    }
    sam3_build_neck_graph(ctx0, neck_input, model.neck_trk, neck_trk_out);

    for (int i = 0; i < 4; ++i) {
        char name[64];
        if (!model.hparams.visual_only) {
            snprintf(name, sizeof(name), "neck_det_%d", i);
            ggml_set_name(neck_det_out[i], name);
            ggml_set_output(neck_det_out[i]);
        }
        snprintf(name, sizeof(name), "neck_trk_%d", i);
        ggml_set_name(neck_trk_out[i], name);
        ggml_set_output(neck_trk_out[i]);
    }

    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx0, 16384, false);
    for (int i = 0; i < 4; ++i) {
        if (!model.hparams.visual_only) {
            ggml_build_forward_expand(graph, neck_det_out[i]);
        }
        ggml_build_forward_expand(graph, neck_trk_out[i]);
    }

    auto* galloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(model.backend));

    if (!ggml_gallocr_reserve(galloc, graph)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to reserve graph memory\n",
                         __func__);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return false;
    }

    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate graph\n", __func__);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
        return false;
    }

    // Upload preprocessed data directly (already in CHW = ggml [W, H, C, B]
    // layout)
    const size_t data_bytes = (size_t)3 * img_size * img_size * sizeof(float);
    ggml_backend_tensor_set(inp, chw_data, 0, data_bytes);

    // Compute
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return false;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        SAM3_LOG(1, "%s: graph computed in %.1f ms (%d threads)\n", __func__,
                 ms, state.n_threads);
    }

    // Cache results in state
    if (state.galloc) ggml_gallocr_free(state.galloc);
    if (state.ctx) ggml_free(state.ctx);

    state.ctx = ctx0;
    state.galloc = galloc;
    state.backend = model.backend;
    state.vit_output = vit_out;

    for (int i = 0; i < 4; ++i) {
        state.neck_det[i] =
                model.hparams.visual_only ? nullptr : neck_det_out[i];
        state.neck_trk[i] = neck_trk_out[i];
    }

    // Compute sinusoidal PEs
    {
        const int neck_dim = hp.neck_dim;
        const int scale_sizes[4] = {
                hp.n_img_embd() * 4,
                hp.n_img_embd() * 2,
                hp.n_img_embd(),
                hp.n_img_embd() / 2,
        };

        if (state.pe_buf) {
            ggml_backend_buffer_free(state.pe_buf);
            state.pe_buf = nullptr;
        }
        if (state.pe_ctx) {
            ggml_free(state.pe_ctx);
            state.pe_ctx = nullptr;
        }

        struct ggml_init_params pe_params = {
                /*.mem_size   =*/ggml_tensor_overhead() * 4 + 256,
                /*.mem_buffer =*/nullptr,
                /*.no_alloc   =*/true,
        };
        state.pe_ctx = ggml_init(pe_params);

        struct ggml_tensor* pe_tensors[4];
        for (int i = 0; i < 4; ++i) {
            const int S = scale_sizes[i];
            pe_tensors[i] = ggml_new_tensor_4d(state.pe_ctx, GGML_TYPE_F32,
                                               neck_dim, S, S, 1);
            char name[64];
            snprintf(name, sizeof(name), "pe_%d", i);
            ggml_set_name(pe_tensors[i], name);
        }

        state.pe_buf =
                ggml_backend_alloc_ctx_tensors(state.pe_ctx, model.backend);
        if (!state.pe_buf) {
            AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate PE buffer\n",
                             __func__);
        } else {
            for (int i = 0; i < 4; ++i) {
                const int S = scale_sizes[i];
                auto pe_data = sam3_sinusoidal_pe_2d(S, S, neck_dim);
                ggml_backend_tensor_set(pe_tensors[i], pe_data.data(), 0,
                                        pe_data.size() * sizeof(float));
                state.neck_det_pe[i] = pe_tensors[i];
                state.neck_trk_pe[i] = pe_tensors[i];
            }
        }
    }

    state.pe_cache_valid = false;

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms =
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
    SAM3_LOG(1, "%s: encoded successfully in %.1f ms\n", __func__, total_ms);
    return true;
}

/*****************************************************************************
** Multi-head attention helper (used by fusion encoder, DETR decoder, seg head)
*****************************************************************************/

// Standard multi-head attention with fused in_proj.
// q_in, k_in, v_in: [D, N, B]  (if fused_qkv, only q_in is used and contains
// QKV stacked) in_proj_w: [D, 3*D] (fused Q/K/V projection) in_proj_b: [3*D]
// out_proj_w: [D, D], out_proj_b: [D]
// n_heads: number of attention heads
// Returns: [D, N_q, B]
//
// If separate_kv is true, q_in/k_in/v_in are already separate (no fused proj
// needed). The in_proj is applied to form Q from q_in, and K/V from the
// concatenated k/v source.
static struct ggml_tensor* sam3_multihead_attn_fused(
        struct ggml_context* ctx,
        struct ggml_tensor* q_in,  // [D, N_q, B]
        struct ggml_tensor*
                kv_in,  // [D, N_kv, B] (can be same as q_in for self-attn)
        struct ggml_tensor* in_proj_w,   // [D, 3*D] — fused QKV weights
        struct ggml_tensor* in_proj_b,   // [3*D]
        struct ggml_tensor* out_proj_w,  // [D, D]
        struct ggml_tensor* out_proj_b,  // [D]
        int n_heads,
        struct ggml_tensor* attn_mask = nullptr)  // [N_kv, N_q] or nullptr
{
    const int64_t D = q_in->ne[0];  // 256
    const int64_t N_q = q_in->ne[1];
    const int64_t B = q_in->ne[2];
    const int64_t N_kv = kv_in->ne[1];
    const int64_t HD = D / n_heads;

    auto* q_w = ggml_view_2d(ctx, in_proj_w, D, D, in_proj_w->nb[1], 0);
    auto* k_w = ggml_view_2d(ctx, in_proj_w, D, D, in_proj_w->nb[1],
                             D * in_proj_w->nb[1]);
    auto* v_w = ggml_view_2d(ctx, in_proj_w, D, D, in_proj_w->nb[1],
                             2 * D * in_proj_w->nb[1]);

    auto* q_b = ggml_view_1d(ctx, in_proj_b, D, 0);
    auto* k_b = ggml_view_1d(ctx, in_proj_b, D, D * sizeof(float));
    auto* v_b = ggml_view_1d(ctx, in_proj_b, D, 2 * D * sizeof(float));

    auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, q_w, q_in), q_b);
    auto* K = ggml_add(ctx, ggml_mul_mat(ctx, k_w, kv_in), k_b);
    auto* V = ggml_add(ctx, ggml_mul_mat(ctx, v_w, kv_in), v_b);

    Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N_q, B);
    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));  // [HD, N_q, NH, B]

    K = ggml_reshape_4d(ctx, K, HD, n_heads, N_kv, B);
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));  // [HD, N_kv, NH, B]

    V = ggml_reshape_4d(ctx, V, HD, n_heads, N_kv, B);
    V = ggml_permute(
            ctx, V, 0, 2, 1,
            3);  // [HD, N_kv, NH, B] non-contiguous; flash_attn uses strides

    float scale = 1.0f / sqrtf((float)HD);
    auto* attn_out = sam3_attn_ext(ctx, Q, K, V, attn_mask, scale, 0.0f, 0.0f);

    auto* merged = ggml_reshape_3d(ctx, attn_out, D, N_q, B);
    merged = ggml_mul_mat(ctx, out_proj_w, merged);
    merged = ggml_add(ctx, merged, out_proj_b);

    return merged;
}

static struct ggml_tensor* sam3_expand_token_attn_bias(
        struct ggml_context* ctx,
        struct ggml_tensor* token_bias,  // [T, 1, B] or nullptr
        int64_t n_q,
        int n_heads,
        int64_t batch) {
    if (!token_bias) {
        return nullptr;
    }

    const int64_t n_kv = token_bias->ne[0];
    auto* bias_4d = ggml_reshape_4d(ctx, token_bias, n_kv, 1, 1, batch);
    auto* full_bias = ggml_repeat(
            ctx, bias_4d,
            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_q, n_heads, batch));

    // ggml_flash_attn_ext expects mask storage in fp16.
    return ggml_cont(ctx, ggml_cast(ctx, full_bias, GGML_TYPE_F16));
}

/*****************************************************************************
** Geometry / exemplar encoder — graph building
*****************************************************************************/

// Geometry inputs contain only prompt coordinates and ROI sampling metadata.
// Learned projections, feature sampling, and normalization stay on the backend.
struct sam3_geom_inputs {
    std::vector<std::pair<ggml_tensor*, std::vector<float>>> floats;
    std::vector<std::pair<ggml_tensor*, std::vector<int32_t>>> integers;
};

static ggml_tensor* sam3_build_geom_input(ggml_context* ctx,
                                          const sam3_model& model,
                                          const sam3_pcs_params& params,
                                          ggml_tensor* img_feats,
                                          int img_w,
                                          int img_h,
                                          sam3_geom_inputs& inputs) {
    const auto& ge = model.geom_enc;
    const bool onnx_f32 =
            sam3_backend_is_cuda() && model.weight_type == GGML_TYPE_F32;
    const int D = model.hparams.neck_dim;
    const int H = static_cast<int>(std::sqrt(img_feats->ne[1]));
    GGML_ASSERT(H * H == img_feats->ne[1] && img_w > 0 && img_h > 0);
    auto input = [&](std::vector<float> values) {
        auto* tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, values.size());
        ggml_set_input(tensor);
        inputs.floats.emplace_back(tensor, std::move(values));
        return tensor;
    };
    auto linear = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
        auto* product = ggml_mul_mat(ctx, w, x);
        ggml_prec_set_acc(product, GGML_PREC_F32);
        return ggml_add(ctx, product, b);
    };
    const int n_boxes =
            params.pos_exemplars.size() + params.neg_exemplars.size();
    ggml_tensor* boxes = nullptr;
    if (n_boxes) {
        auto* normed = sam3_layer_norm(ctx, img_feats, ge.img_pre_norm_w,
                                       ge.img_pre_norm_b, onnx_f32);
        normed = ggml_reshape_2d(ctx, normed, D, H * H);
        ggml_set_name(normed, "geom_img_pre_norm");
        // Preserve the fixed F32 constants in the source geometry graph.
        std::vector<float> divisors = {
                0x1.000000p+0f,  0x1.279fcap+0f,  0x1.5561aap+0f,
                0x1.8a38a0p+0f,  0x1.c73d52p+0f,  0x1.06d9e8p+1f,
                0x1.2f892cp+1f,  0x1.5e8488p+1f,  0x1.94c584p+1f,
                0x1.d36c42p+1f,  0x1.0de2c2p+2f,  0x1.37a8c2p+2f,
                0x1.67e600p+2f,  0x1.9f9ab0p+2f,  0x1.dfeeaap+2f,
                0x1.151bccp+3f,  0x1.400000p+3f,  0x1.7187bep+3f,
                0x1.aaba14p+3f,  0x1.ecc6c8p+3f,  0x1.1c8654p+4f,
                0x1.489062p+4f,  0x1.7b6b76p+4f,  0x1.b625acp+4f,
                0x1.f9f6e4p+4f,  0x1.2423aap+5f,  0x1.515b72p+5f,
                0x1.8592f4p+5f,  0x1.c1df80p+5f,  0x1.03c0aep+6f,
                0x1.2bf52ap+6f,  0x1.5a62c0p+6f,  0x1.900000p+6f,
                0x1.cde9aep+6f,  0x1.0ab44cp+7f,  0x1.33fc3cp+7f,
                0x1.63a7e8p+7f,  0x1.9ab47cp+7f,  0x1.da4656p+7f,
                0x1.11d78ap+8f,  0x1.3c3a4ep+8f,  0x1.6d2c94p+8f,
                0x1.a5b24ep+8f,  0x1.e6f7b0p+8f,  0x1.192bb0p+9f,
                0x1.44b0dap+9f,  0x1.76f276p+9f,  0x1.b0fb70p+9f,
                0x1.f40000p+9f,  0x1.20b20cp+10f, 0x1.4d615ep+10f,
                0x1.80fb4cp+10f, 0x1.bc91e2p+10f, 0x1.00b0cep+11f,
                0x1.286bf6p+11f, 0x1.564d6ep+11f, 0x1.8b48e2p+11f,
                0x1.c877b8p+11f, 0x1.078f70p+12f, 0x1.305acep+12f,
                0x1.5f769cp+12f, 0x1.95dd10p+12f, 0x1.d4af12p+12f,
                0x1.0e9d26p+13f,
        };
        auto* dim_t = input(std::move(divisors));
        auto* pool_weight =
                ggml_reshape_2d(ctx, ge.box_pool_proj_w, 7 * 7 * D, D);
        for (int bi = 0; bi < n_boxes; ++bi) {
            const bool positive = bi < (int)params.pos_exemplars.size();
            const auto& box =
                    positive
                            ? params.pos_exemplars[bi]
                            : params.neg_exemplars[bi -
                                                   params.pos_exemplars.size()];
            const float cx = ((box.x0 + box.x1) * .5f) / img_w;
            const float cy = ((box.y0 + box.y1) * .5f) / img_h;
            const float width = (box.x1 - box.x0) / img_w;
            const float height = (box.y1 - box.y0) / img_h;
            auto* coords = input({cx, cy, width, height});
            auto* direct = linear(coords, ge.box_proj_w, ge.box_proj_b);
            sam3_name_tensorf(direct, "geom_box%d_direct", bi);

            // ONNX output_half_pixel RoiAlign is torchvision aligned=false:
            // no half-pixel shift and a minimum ROI width/height of one pixel.
            const float left = (cx - width * .5f) * H;
            const float top = (cy - height * .5f) * H;
            ggml_tensor* roi = nullptr;
            if (onnx_f32) {
                auto* corners = input({left, top, (cx + width * .5f) * H,
                                       (cy + height * .5f) * H});
                ggml_tensor* args[]{ggml_reshape_3d(ctx, normed, D, H, H),
                                    corners};
                // A fused CUDA operator preserves the source coordinate/FMA
                // and sample reduction order before the learned pool
                // projection.
                roi = ggml_custom_4d(
                        ctx, GGML_TYPE_F32, D, 7, 7, 1, args, 2,
                        [](ggml_tensor*, int, int, void*) {
                            GGML_ABORT(
                                    "ONNX RoiAlign requires the CUDA backend");
                        },
                        1, nullptr);
                ggml_set_name(roi, "onnx_roi_align");
            } else {
                const float roi_w =
                        std::max((cx + width * .5f) * H - left, 1.f);
                const float roi_h =
                        std::max((cy + height * .5f) * H - top, 1.f);
                const float bin_w = roi_w / 7.f, bin_h = roi_h / 7.f;
                const int nx = static_cast<int>(std::ceil(bin_w));
                const int ny = static_cast<int>(std::ceil(bin_h));
                const int samples = nx * ny;
                std::vector<int32_t> indices[4];
                std::vector<float> coefficients[4];
                for (int ph = 0; ph < 7; ++ph)
                    for (int pw = 0; pw < 7; ++pw)
                        for (int iy = 0; iy < ny; ++iy)
                            for (int ix = 0; ix < nx; ++ix) {
                                float x = left + bin_w * (pw + (ix + .5f) / nx);
                                float y = top + bin_h * (ph + (iy + .5f) / ny);
                                const bool outside =
                                        x < -1.f || x > H || y < -1.f || y > H;
                                x = std::max(0.f, std::min(x, float(H - 1)));
                                y = std::max(0.f, std::min(y, float(H - 1)));
                                const int xl = static_cast<int>(x);
                                const int yl = static_cast<int>(y);
                                const int xh = std::min(H - 1, xl + 1);
                                const int yh = std::min(H - 1, yl + 1);
                                const float dx = x - xl, dy = y - yl;
                                const int32_t ids[] = {yl * H + xl, yl * H + xh,
                                                       yh * H + xl,
                                                       yh * H + xh};
                                const float coeff[] = {(1 - dy) * (1 - dx),
                                                       (1 - dy) * dx,
                                                       dy * (1 - dx), dy * dx};
                                for (int j = 0; j < 4; ++j) {
                                    indices[j].push_back(ids[j]);
                                    coefficients[j].push_back(
                                            outside ? 0.f : coeff[j]);
                                }
                            }
                ggml_tensor* sampled = nullptr;
                for (int j = 0; j < 4; ++j) {
                    auto* ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                                                   49 * samples);
                    ggml_set_input(ids);
                    inputs.integers.emplace_back(ids, std::move(indices[j]));
                    auto* coeff = ggml_reshape_2d(
                            ctx, input(std::move(coefficients[j])), 1,
                            49 * samples);
                    auto* value = ggml_mul(ctx, ggml_get_rows(ctx, normed, ids),
                                           coeff);
                    sampled = sampled ? ggml_add(ctx, sampled, value) : value;
                }
                sampled = ggml_reshape_3d(ctx, sampled, D, samples, 49);
                sampled =
                        ggml_cont(ctx, ggml_permute(ctx, sampled, 1, 0, 2, 3));
                roi = ggml_scale(ctx, ggml_sum_rows(ctx, sampled),
                                 1.f / samples);
            }
            roi = ggml_reshape_2d(ctx, roi, D, 49);
            sam3_name_tensorf(roi, "geom_box%d_roi", bi);
            // Pool Conv2d weights are [KW, KH, C_in, C_out].
            auto* patch = ggml_reshape_2d(
                    ctx, ggml_cont(ctx, ggml_transpose(ctx, roi)), 49 * D, 1);
            auto* pooled = ggml_mul_mat(ctx, pool_weight, patch);
            ggml_prec_set_acc(pooled, GGML_PREC_F32);
            // The source pool convolution accumulates in C/KH/KW order.
            if (onnx_f32) ggml_mul_mat_set_hint(pooled, GGML_HINT_SERIAL_F32);
            pooled = ggml_add(ctx, pooled, ge.box_pool_proj_b);
            sam3_name_tensorf(pooled, "geom_box%d_pool", bi);
            auto* embedded = ggml_add(ctx, direct, pooled);

            auto sine = [&](int component) {
                auto* scalar =
                        ggml_view_1d(ctx, coords, 1, component * sizeof(float));
                auto* angle = ggml_div(
                        ctx,
                        ggml_repeat(ctx,
                                    ggml_scale(ctx, scalar, 2.f * float(M_PI)),
                                    dim_t),
                        dim_t);
                auto* sin = ggml_sin(ctx, angle);
                auto* cos = ggml_cos(ctx, angle);
                if (onnx_f32) {
                    // Preserve source F32 division and trigonometric rounding.
                    ggml_elementwise_set_hint(angle, GGML_HINT_STRICT_F32);
                    ggml_elementwise_set_hint(sin, GGML_HINT_STRICT_F32);
                    ggml_elementwise_set_hint(cos, GGML_HINT_STRICT_F32);
                }
                auto* even = ggml_reshape_2d(ctx, sin, 1, 64);
                auto* odd = ggml_reshape_2d(ctx, cos, 1, 64);
                return ggml_reshape_1d(ctx, ggml_concat(ctx, even, odd, 0),
                                       128);
            };
            auto* pos = ggml_concat(ctx, sine(1), sine(0), 0);
            pos = ggml_concat(ctx, pos,
                              ggml_view_1d(ctx, coords, 1, 3 * sizeof(float)),
                              0);
            pos = ggml_concat(ctx, pos,
                              ggml_view_1d(ctx, coords, 1, 2 * sizeof(float)),
                              0);
            sam3_name_tensorf(pos, "geom_box%d_sine", bi);
            auto* projected = linear(pos, ge.box_pos_proj_w, ge.box_pos_proj_b);
            sam3_name_tensorf(projected, "geom_box%d_pos", bi);
            embedded = ggml_add(ctx, embedded, projected);
            // Frozen SAM3 prompts use label 1 for positive, 0 for negative.
            auto* label = ggml_view_1d(ctx, ge.type_embed, D,
                                       (positive ? D : 0) * sizeof(float));
            embedded = ggml_add(ctx, embedded, label);
            sam3_name_tensorf(embedded, "geom_box%d_embed", bi);
            boxes = boxes ? ggml_concat(ctx, boxes, embedded, 1) : embedded;
        }
    }
    auto* tokens =
            boxes ? ggml_concat(ctx, boxes, ge.cls_token, 1) : ge.cls_token;
    auto* projected = linear(tokens, ge.post_proj_w, ge.post_proj_b);
    auto* result =
            sam3_layer_norm(ctx, projected, ge.norm_w, ge.norm_b, onnx_f32);
    ggml_set_name(result, "geom_post_final_proj");
    return result;
}

struct sam3_geom_result {
    struct ggml_tensor* geo_feats;  // [D, N_geo, 1]
    int n_tokens;                   // N_geo
};

static sam3_geom_result sam3_build_geom_enc_graph(
        struct ggml_context* ctx,
        const sam3_model& model,
        const sam3_pcs_params& params,
        struct ggml_tensor* img_feats,  // [D, N_img, 1] where N_img = H*H
        struct ggml_tensor* img_pe,     // [D, N_img, 1] sinusoidal PE
        int img_w,
        int img_h,
        sam3_geom_inputs& inputs) {
    const auto& ge = model.geom_enc;
    const bool onnx_f32 =
            sam3_backend_is_cuda() && model.weight_type == GGML_TYPE_F32;
    const int D = model.hparams.neck_dim;  // 256
    const int n_heads = 8;
    const int n_boxes =
            (int)(params.pos_exemplars.size() + params.neg_exemplars.size());
    const int N_geo = n_boxes + 1;  // +1 for CLS

    auto* x = sam3_build_geom_input(ctx, model, params, img_feats, img_w, img_h,
                                    inputs);

    // Transformer layers (3 layers: self-attn + cross-attn + FFN, pre-norm)
    for (int i = 0; i < (int)ge.layers.size(); ++i) {
        const auto& ly = ge.layers[i];

        // 1. Self-attention (pre-norm, pos_enc_at_attn=False)
        {
            auto* shortcut = x;
            auto* xn =
                    sam3_layer_norm(ctx, x, ly.norm1_w, ly.norm1_b, onnx_f32);

            // Q = K = V = norm(x) — no positional encoding at self-attention
            auto* Q = ggml_add(
                    ctx,
                    ggml_mul_mat(ctx,
                                 ggml_view_2d(ctx, ly.sa_in_proj_w, D, D,
                                              ly.sa_in_proj_w->nb[1], 0),
                                 xn),
                    ggml_view_1d(ctx, ly.sa_in_proj_b, D, 0));
            auto* K = ggml_add(
                    ctx,
                    ggml_mul_mat(ctx,
                                 ggml_view_2d(ctx, ly.sa_in_proj_w, D, D,
                                              ly.sa_in_proj_w->nb[1],
                                              D * ly.sa_in_proj_w->nb[1]),
                                 xn),
                    ggml_view_1d(ctx, ly.sa_in_proj_b, D, D * sizeof(float)));
            auto* V = ggml_add(
                    ctx,
                    ggml_mul_mat(ctx,
                                 ggml_view_2d(ctx, ly.sa_in_proj_w, D, D,
                                              ly.sa_in_proj_w->nb[1],
                                              2 * D * ly.sa_in_proj_w->nb[1]),
                                 xn),
                    ggml_view_1d(ctx, ly.sa_in_proj_b, D,
                                 2 * D * sizeof(float)));

            const int64_t S = N_geo;
            const int64_t HD = D / n_heads;

            Q = ggml_reshape_4d(ctx, Q, HD, n_heads, S, 1);
            Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
            K = ggml_reshape_4d(ctx, K, HD, n_heads, S, 1);
            K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
            V = ggml_reshape_4d(ctx, V, HD, n_heads, S, 1);
            V = ggml_permute(ctx, V, 0, 2, 1, 3);

            float scale = 1.0f / sqrtf((float)HD);
            auto* sa_out =
                    sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
            sa_out = ggml_reshape_3d(ctx, sa_out, D, S, 1);

            sa_out = ggml_mul_mat(ctx, ly.sa_out_proj_w, sa_out);
            sa_out = ggml_add(ctx, sa_out, ly.sa_out_proj_b);

            x = ggml_add(ctx, shortcut, sa_out);
        }

        // 2. Cross-attention (pre-norm, Q from x, K from img+PE, V from img)
        {
            auto* shortcut = x;
            auto* xn =
                    sam3_layer_norm(ctx, x, ly.norm2_w, ly.norm2_b, onnx_f32);

            // Q from normalized geometry tokens (no pos)
            // K from image features + PE
            // V from image features
            auto* q_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1], 0);
            auto* k_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1],
                                     D * ly.ca_q_w->nb[1]);
            auto* v_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1],
                                     2 * D * ly.ca_q_w->nb[1]);
            auto* q_b = ggml_view_1d(ctx, ly.ca_q_b, D, 0);
            auto* k_b = ggml_view_1d(ctx, ly.ca_q_b, D, D * sizeof(float));
            auto* v_b = ggml_view_1d(ctx, ly.ca_q_b, D, 2 * D * sizeof(float));

            auto* k_input = ggml_add(ctx, img_feats,
                                     img_pe);  // pos_enc_at_cross_attn_keys

            auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, q_w, xn), q_b);
            auto* K = ggml_add(ctx, ggml_mul_mat(ctx, k_w, k_input), k_b);
            auto* V = ggml_add(ctx, ggml_mul_mat(ctx, v_w, img_feats), v_b);

            const int64_t S_q = N_geo;
            const int64_t S_kv = img_feats->ne[1];
            const int64_t HD = D / n_heads;

            Q = ggml_reshape_4d(ctx, Q, HD, n_heads, S_q, 1);
            Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
            K = ggml_reshape_4d(ctx, K, HD, n_heads, S_kv, 1);
            K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
            V = ggml_reshape_4d(ctx, V, HD, n_heads, S_kv, 1);
            V = ggml_permute(ctx, V, 0, 2, 1, 3);

            float scale = 1.0f / sqrtf((float)HD);
            auto* ca_out =
                    sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
            ca_out = ggml_reshape_3d(ctx, ca_out, D, S_q, 1);

            ca_out = ggml_mul_mat(ctx, ly.ca_out_w, ca_out);
            ca_out = ggml_add(ctx, ca_out, ly.ca_out_b);

            x = ggml_add(ctx, shortcut, ca_out);
        }

        // 3. FFN (pre-norm, ReLU)
        {
            auto* shortcut = x;
            auto* xn =
                    sam3_layer_norm(ctx, x, ly.norm3_w, ly.norm3_b, onnx_f32);
            auto* ffn = ggml_mul_mat(ctx, ly.ffn_fc1_w, xn);
            ffn = ggml_add(ctx, ffn, ly.ffn_fc1_b);
            ffn = ggml_relu(ctx, ffn);
            ffn = ggml_mul_mat(ctx, ly.ffn_fc2_w, ffn);
            ffn = ggml_add(ctx, ffn, ly.ffn_fc2_b);
            x = ggml_add(ctx, shortcut, ffn);
        }
        sam3_name_tensorf(x, "geom_layer%d_out", i);
    }

    // Final encode norm
    x = sam3_layer_norm(ctx, x, ge.encode_norm_w, ge.encode_norm_b, onnx_f32);
    ggml_set_name(x, "geom_output");
    ggml_set_output(x);

    sam3_geom_result result;
    result.geo_feats = x;
    result.n_tokens = N_geo;
    return result;
}

/*****************************************************************************
** Fusion encoder — graph building (6 layers)
*****************************************************************************/

// Single fusion encoder layer.
// x: [D, N, B] image features (N=5184), prompt: [D, T, B] text/exemplar tokens,
// pos: [D, N, B] Returns: updated x [D, N, B]
static struct ggml_tensor* sam3_fenc_layer_forward(
        struct ggml_context* ctx,
        const sam3_fenc_layer& ly,
        struct ggml_tensor* x,
        struct ggml_tensor* prompt,
        struct ggml_tensor* pos,
        struct ggml_tensor* prompt_attn_bias,
        int n_heads) {
    // Self-attention: Q/K get positional encoding, V does not
    {
        auto* shortcut = x;
        auto* x_norm = sam3_layer_norm(ctx, x, ly.norm1_w, ly.norm1_b);
        auto* q_in = ggml_add(ctx, x_norm, pos);
        auto* k_in = ggml_add(ctx, x_norm, pos);

        const int64_t D = x->ne[0];

        auto* q_w = ggml_view_2d(ctx, ly.sa_in_proj_w, D, D,
                                 ly.sa_in_proj_w->nb[1], 0);
        auto* k_w =
                ggml_view_2d(ctx, ly.sa_in_proj_w, D, D, ly.sa_in_proj_w->nb[1],
                             D * ly.sa_in_proj_w->nb[1]);
        auto* v_w =
                ggml_view_2d(ctx, ly.sa_in_proj_w, D, D, ly.sa_in_proj_w->nb[1],
                             2 * D * ly.sa_in_proj_w->nb[1]);

        auto* q_b = ggml_view_1d(ctx, ly.sa_in_proj_b, D, 0);
        auto* k_b = ggml_view_1d(ctx, ly.sa_in_proj_b, D, D * sizeof(float));
        auto* v_b =
                ggml_view_1d(ctx, ly.sa_in_proj_b, D, 2 * D * sizeof(float));

        auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, q_w, q_in), q_b);
        auto* K = ggml_add(ctx, ggml_mul_mat(ctx, k_w, k_in), k_b);
        auto* V = ggml_add(ctx, ggml_mul_mat(ctx, v_w, x_norm), v_b);

        const int64_t N = x->ne[1];
        const int64_t B = x->ne[2];
        const int64_t HD = D / n_heads;

        Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N, B);
        Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
        K = ggml_reshape_4d(ctx, K, HD, n_heads, N, B);
        K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
        V = ggml_reshape_4d(ctx, V, HD, n_heads, N, B);
        V = ggml_permute(ctx, V, 0, 2, 1, 3);

        float scale = 1.0f / sqrtf((float)HD);
        auto* sa_out = sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
        sa_out = ggml_reshape_3d(ctx, sa_out, D, N, B);

        sa_out = ggml_mul_mat(ctx, ly.sa_out_proj_w, sa_out);
        sa_out = ggml_add(ctx, sa_out, ly.sa_out_proj_b);

        x = ggml_add(ctx, shortcut, sa_out);
    }

    // Cross-attention: Q from image features, K/V from prompt tokens.
    // ca_q_w stores fused [D, 3*D] weights split as Q-proj, K-proj, V-proj.
    {
        auto* shortcut = x;
        auto* x_norm = sam3_layer_norm(ctx, x, ly.norm2_w, ly.norm2_b);
        const int64_t D = x->ne[0];

        auto* q_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1], 0);
        auto* k_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1],
                                 D * ly.ca_q_w->nb[1]);
        auto* v_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1],
                                 2 * D * ly.ca_q_w->nb[1]);

        auto* q_b = ggml_view_1d(ctx, ly.ca_q_b, D, 0);
        auto* k_b = ggml_view_1d(ctx, ly.ca_q_b, D, D * sizeof(float));
        auto* v_b = ggml_view_1d(ctx, ly.ca_q_b, D, 2 * D * sizeof(float));

        auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, q_w, x_norm), q_b);
        auto* K = ggml_add(ctx, ggml_mul_mat(ctx, k_w, prompt), k_b);
        auto* V = ggml_add(ctx, ggml_mul_mat(ctx, v_w, prompt), v_b);

        const int64_t N_q = x->ne[1];
        const int64_t N_kv = prompt->ne[1];
        const int64_t B = x->ne[2];
        const int64_t HD = D / n_heads;

        Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N_q, B);
        Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
        K = ggml_reshape_4d(ctx, K, HD, n_heads, N_kv, B);
        K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
        V = ggml_reshape_4d(ctx, V, HD, n_heads, N_kv, B);
        V = ggml_permute(ctx, V, 0, 2, 1, 3);

        auto* ca_mask = sam3_expand_token_attn_bias(ctx, prompt_attn_bias, N_q,
                                                    n_heads, B);
        float scale = 1.0f / sqrtf((float)HD);
        auto* ca_out = sam3_attn_ext(ctx, Q, K, V, ca_mask, scale, 0.0f, 0.0f);
        ca_out = ggml_reshape_3d(ctx, ca_out, D, N_q, B);

        ca_out = ggml_mul_mat(ctx, ly.ca_out_w, ca_out);
        ca_out = ggml_add(ctx, ca_out, ly.ca_out_b);

        x = ggml_add(ctx, shortcut, ca_out);
    }

    {
        auto* shortcut = x;
        auto* x_norm = sam3_layer_norm(ctx, x, ly.norm3_w, ly.norm3_b);

        auto* ffn = ggml_mul_mat(ctx, ly.ffn_fc1_w, x_norm);
        ffn = ggml_add(ctx, ffn, ly.ffn_fc1_b);
        ffn = ggml_relu(ctx, ffn);
        ffn = ggml_mul_mat(ctx, ly.ffn_fc2_w, ffn);
        ffn = ggml_add(ctx, ffn, ly.ffn_fc2_b);

        x = ggml_add(ctx, shortcut, ffn);
    }

    return x;
}

// Build full fusion encoder graph (6 layers).
// image_feats: [D, N, B] where N=5184 (72*72), D=256
// prompt_tokens: [D, T, B] text/exemplar features
// pos_enc: [D, N, B] sinusoidal positional encoding for image features
// Returns: conditioned_features [D, N, B]
static struct ggml_tensor* sam3_build_fenc_graph(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* image_feats,
        struct ggml_tensor* prompt_tokens,
        struct ggml_tensor* pos_enc,
        struct ggml_tensor* prompt_attn_bias = nullptr) {
    const auto& hp = model.hparams;
    auto* x = image_feats;

    for (int i = 0; i < hp.fenc_layers; ++i) {
        x = sam3_fenc_layer_forward(ctx, model.fenc.layers[i], x, prompt_tokens,
                                    pos_enc, prompt_attn_bias, hp.fenc_heads);
        sam3_name_tensorf(x, "fenc_layer%d_out", i);
    }

    return x;
}

/*****************************************************************************
** DETR decoder — graph building (6 layers)
*****************************************************************************/

// inverse_sigmoid: log(x / (1 - x)), clamped to avoid inf
// Python reference uses eps=1e-3: x1 = x.clamp(min=eps), x2 =
// (1-x).clamp(min=eps)
static struct ggml_tensor* sam3_inverse_sigmoid(struct ggml_context* ctx,
                                                struct ggml_tensor* x) {
    // clamp x to [1e-3, 1-1e-3] to match Python eps=1e-3
    x = ggml_clamp(ctx, x, 1e-3f, 1.0f - 1e-3f);
    // log(x / (1 - x)) = log(x) - log(1 - x)
    auto* log_x = ggml_log(ctx, x);
    // Compute (1 - x) as (-1)*x + 1.  We use ggml_scale_bias which takes float
    // scalars (no tensor allocation needed, safe in no_alloc contexts).
    auto* one_minus = ggml_scale_bias(ctx, x, -1.0f, 1.0f);
    auto* log_1mx = ggml_log(ctx, one_minus);
    return ggml_sub(ctx, log_x, log_1mx);
}

// Box refinement MLP (3 layers: D→D→D→4 with ReLU)
static struct ggml_tensor* sam3_bbox_mlp(struct ggml_context* ctx,
                                         struct ggml_tensor* x,
                                         struct ggml_tensor* w[3],
                                         struct ggml_tensor* b[3]) {
    for (int j = 0; j < 3; ++j) {
        x = ggml_mul_mat(ctx, w[j], x);
        x = ggml_add(ctx, x, b[j]);
        if (j < 2) x = ggml_relu(ctx, x);
    }
    return x;
}

// Build sinusoidal positional embedding for 4D reference points in the ggml
// graph. ref_boxes: [4, NQ, B] — (cx, cy, w, h) after sigmoid, B=1 sine_dim_t:
// [1, 64] — pre-computed angle multipliers (2π / 10000^(2i/128)) Returns: [512,
// NQ, B] sinusoidal embedding matching Python gen_sineembed_for_position
static struct ggml_tensor* sam3_build_sine_pos_embed_4d(
        struct ggml_context* ctx,
        struct ggml_tensor* ref_boxes,     // [4, NQ, B]
        struct ggml_tensor* sine_dim_t) {  // [1, 64]
    const int64_t NQ = ref_boxes->ne[1];

    // Python output order: [cy, cx, w, h] → coord indices from boxes
    // [cx(0),cy(1),w(2),h(3)]
    const int coord_order[4] = {1, 0, 2, 3};

    struct ggml_tensor* coord_embeds[4];

    for (int c = 0; c < 4; ++c) {
        int ci = coord_order[c];
        // Extract one coordinate: view into ref_boxes [4, NQ, 1] at element ci
        auto* coord = ggml_view_2d(ctx, ref_boxes, 1, NQ, ref_boxes->nb[1],
                                   ci * sizeof(float));  // [1, NQ]

        // Outer product: angles[i, q] = dim_t[i] * coord[q]
        // ggml_mul_mat(A=[1,64], B=[1,NQ]) = A^T @ B = [64,1]@[1,NQ] = [64, NQ]
        auto* angles = ggml_mul_mat(ctx, sine_dim_t, coord);  // [64, NQ]

        auto* sin_vals = ggml_sin(ctx, angles);  // [64, NQ]
        auto* cos_vals = ggml_cos(ctx, angles);  // [64, NQ]

        // Interleave: [sin_0, cos_0, sin_1, cos_1, ...]
        auto* sin_r = ggml_reshape_3d(ctx, sin_vals, 1, 64, NQ);
        auto* cos_r = ggml_reshape_3d(ctx, cos_vals, 1, 64, NQ);
        auto* interleaved = ggml_concat(ctx, sin_r, cos_r, 0);  // [2, 64, NQ]
        coord_embeds[c] = ggml_reshape_2d(ctx, interleaved, 128, NQ);
    }

    // Concatenate all 4 coordinates → [512, NQ]
    auto* embed =
            ggml_concat(ctx, coord_embeds[0], coord_embeds[1], 0);  // [256, NQ]
    embed = ggml_concat(ctx, embed, coord_embeds[2], 0);            // [384, NQ]
    embed = ggml_concat(ctx, embed, coord_embeds[3], 0);            // [512, NQ]

    return embed;
}

// Build query positional encoding from reference boxes via sine embed +
// ref_point_head MLP. ref_boxes: [4, NQ, 1] — after sigmoid sine_dim_t: [1, 64]
// Returns: [D, NQ+1, 1] (zeros for presence token at index 0, MLP output for
// object queries)
static struct ggml_tensor* sam3_build_query_pos(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* ref_boxes,   // [4, NQ, 1]
        struct ggml_tensor* sine_dim_t,  // [1, 64]
        int layer_idx = -1) {
    const auto& tensors = model.tensors;
    const int64_t NQ = ref_boxes->ne[1];
    const int D = model.hparams.neck_dim;  // 256

    // 1. Sine positional embedding: [512, NQ]
    auto* sine_embed = sam3_build_sine_pos_embed_4d(ctx, ref_boxes, sine_dim_t);
    if (layer_idx == 0) {
        ggml_set_name(sine_embed, "ddec_query_sine_0");
    }

    // 2. ref_point_head MLP: 512 → 256 → 256
    // Layer 0: relu(W0 @ sine_embed + b0)
    auto* h = ggml_mul_mat(
            ctx, tensors.at("ddec.ref_point_head.layers.0.weight"), sine_embed);
    h = ggml_add(ctx, h, tensors.at("ddec.ref_point_head.layers.0.bias"));
    h = ggml_relu(ctx, h);
    // Layer 1: W1 @ h + b1 (no activation)
    auto* qpos_obj = ggml_mul_mat(
            ctx, tensors.at("ddec.ref_point_head.layers.1.weight"), h);
    qpos_obj = ggml_add(ctx, qpos_obj,
                        tensors.at("ddec.ref_point_head.layers.1.bias"));
    // qpos_obj: [D, NQ]
    if (layer_idx == 0) {
        ggml_set_name(qpos_obj, "ddec_query_pos_0");
    }

    // 3. Reshape to 3D and prepend zeros for presence token
    qpos_obj = ggml_reshape_3d(ctx, qpos_obj, D, NQ, 1);
    auto* qpos_pres = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, 1);
    ggml_set_name(qpos_pres, "ddec_query_pos_pres");
    ggml_set_input(qpos_pres);  // zeros — set by caller

    return ggml_concat(ctx, qpos_pres, qpos_obj, 1);  // [D, NQ+1, 1]
}

// Build box-relative positional bias for DETR cross-attention.
// ref_boxes: [4, N_q, B] — (cx, cy, w, h) in [0,1]
// rpb_coords: [feat_hw] — normalized coords [0/H, 1/H, ..., (H-1)/H] (input
// tensor) Returns: bias tensor [N_kv, N_q+1, n_heads, B] for
// ggml_flash_attn_ext mask
//
// Python _get_rpb_matrix with boxRPB="log":
//   1. boxes → xyxy
//   2. deltas_x[q,w,:2] = [coord_w - x0, coord_w - x1]
//   3. deltas_y[q,h,:2] = [coord_h - y0, coord_h - y1]
//   4. log transform: sign(d*8) * log2(|d*8|+1) / log2(8)
//   5. MLP: [2] → [256] → [n_heads]
//   6. outer sum: B[h,w] = delta_y[h] + delta_x[w]
static struct ggml_tensor* sam3_compute_box_rpb(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* ref_boxes,  // [4, N_q, B]
        struct ggml_tensor*
                rpb_coords,  // [feat_hw] — pre-filled grid coordinates
        int feat_hw,
        int layer_idx = -1) {
    const int64_t NQ = ref_boxes->ne[1];
    const int NH = model.hparams.ddec_heads;  // 8
    const int W = feat_hw;
    const int H = feat_hw;
    const auto& tensors = model.tensors;

    // ── 1. Convert cxcywh → xyxy ─────────────────────────────────────────
    // ggml_view_2d on strided data is non-contiguous — ggml_scale requires
    // contiguous. Use ggml_cont to make each coordinate slice contiguous.
    auto* cx = ggml_cont(
            ctx, ggml_view_2d(ctx, ref_boxes, 1, NQ, ref_boxes->nb[1], 0));
    auto* cy =
            ggml_cont(ctx, ggml_view_2d(ctx, ref_boxes, 1, NQ, ref_boxes->nb[1],
                                        1 * sizeof(float)));
    auto* bw =
            ggml_cont(ctx, ggml_view_2d(ctx, ref_boxes, 1, NQ, ref_boxes->nb[1],
                                        2 * sizeof(float)));
    auto* bh =
            ggml_cont(ctx, ggml_view_2d(ctx, ref_boxes, 1, NQ, ref_boxes->nb[1],
                                        3 * sizeof(float)));
    // x0 = cx - w/2, x1 = cx + w/2
    auto* half_w = ggml_scale(ctx, bw, 0.5f);
    auto* half_h = ggml_scale(ctx, bh, 0.5f);
    auto* x0 = ggml_sub(ctx, cx, half_w);  // [1, NQ]
    auto* x1 = ggml_add(ctx, cx, half_w);
    auto* y0 = ggml_sub(ctx, cy, half_h);
    auto* y1 = ggml_add(ctx, cy, half_h);

    // ── 2. Compute deltas via outer subtract ──────────────────────────────
    // coords: [W] → reshape to [W, 1] for outer subtract
    auto* cw = ggml_reshape_2d(ctx, rpb_coords, W, 1);  // [W, 1]

    // Outer subtract: delta[w, q] = coord[w] - edge[q]
    // Use ggml_mul_mat trick: not applicable for subtraction.
    // Instead: repeat coords to [W, NQ], repeat edge to [W, NQ], subtract.
    auto* shape_wn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, NQ);

    auto* cw_rep =
            ggml_repeat(ctx, cw, shape_wn);  // [W, NQ] (each column = coords)
    auto* x0_t = ggml_cont(ctx, ggml_transpose(ctx, x0));  // [NQ, 1]
    auto* x0_rep =
            ggml_repeat(ctx, ggml_reshape_2d(ctx, x0_t, 1, NQ), shape_wn);
    auto* x1_t = ggml_cont(ctx, ggml_transpose(ctx, x1));
    auto* x1_rep =
            ggml_repeat(ctx, ggml_reshape_2d(ctx, x1_t, 1, NQ), shape_wn);
    auto* y0_t = ggml_cont(ctx, ggml_transpose(ctx, y0));
    auto* y0_rep =
            ggml_repeat(ctx, ggml_reshape_2d(ctx, y0_t, 1, NQ), shape_wn);
    auto* y1_t = ggml_cont(ctx, ggml_transpose(ctx, y1));
    auto* y1_rep =
            ggml_repeat(ctx, ggml_reshape_2d(ctx, y1_t, 1, NQ), shape_wn);

    auto* dx0 = ggml_sub(ctx, cw_rep, x0_rep);  // [W, NQ]
    auto* dx1 = ggml_sub(ctx, cw_rep, x1_rep);
    auto* dy0 = ggml_sub(ctx, cw_rep, y0_rep);  // reusing coords for H (H==W)
    auto* dy1 = ggml_sub(ctx, cw_rep, y1_rep);

    // Stack into [2, W, NQ]: reshape each to [1, W, NQ], concat dim 0
    auto* dx0_r = ggml_reshape_3d(ctx, dx0, 1, W, NQ);
    auto* dx1_r = ggml_reshape_3d(ctx, dx1, 1, W, NQ);
    auto* deltas_x = ggml_concat(ctx, dx0_r, dx1_r, 0);  // [2, W, NQ]
    auto* dy0_r = ggml_reshape_3d(ctx, dy0, 1, H, NQ);
    auto* dy1_r = ggml_reshape_3d(ctx, dy1, 1, H, NQ);
    auto* deltas_y = ggml_concat(ctx, dy0_r, dy1_r, 0);  // [2, H, NQ]

    // ── 3. Log transform: sign(d*8) * log2(|d*8|+1) / log2(8) ────────────
    const float scale8 = 8.0f;
    const float inv_log2_8 = 1.0f / log2f(8.0f);  // = 1/3

    auto rpb_log = [&](struct ggml_tensor * d) -> struct ggml_tensor* {
        auto* d8 = ggml_scale(ctx, d, scale8);
        auto* sign_d = ggml_sgn(ctx, d8);
        auto* abs_d = ggml_abs(ctx, d8);
        auto* log_val = ggml_log(ctx, ggml_scale_bias(ctx, abs_d, 1.0f, 1.0f));
        // log2(x) = ln(x) / ln(2)
        log_val = ggml_scale(ctx, log_val, 1.0f / logf(2.0f));
        return ggml_mul(ctx, sign_d, ggml_scale(ctx, log_val, inv_log2_8));
    };

    deltas_x = rpb_log(deltas_x);  // [2, W, NQ]
    deltas_y = rpb_log(deltas_y);  // [2, H, NQ]

    // ── 4. MLP: [2, W*NQ] → [NH, W*NQ] ───────────────────────────────────
    // boxRPB_embed_x: MLP(2, 256, 8, 2) = Linear(2→256)+ReLU, Linear(256→8)
    // Reshape to [2, W*NQ] so matmul treats each (w, q) pair as a sample
    auto rpb_mlp = [&](struct ggml_tensor * d,
                       const char* axis) -> struct ggml_tensor* {
        int64_t spatial = d->ne[1];
        int64_t nq = d->ne[2];
        auto* flat = ggml_reshape_2d(ctx, d, 2, spatial * nq);  // [2, W*NQ]
        auto wn0 =
                std::string("ddec.boxRPB_embed_") + axis + ".layers.0.weight";
        auto bn0 = std::string("ddec.boxRPB_embed_") + axis + ".layers.0.bias";
        auto wn1 =
                std::string("ddec.boxRPB_embed_") + axis + ".layers.1.weight";
        auto bn1 = std::string("ddec.boxRPB_embed_") + axis + ".layers.1.bias";
        flat = ggml_mul_mat(ctx, tensors.at(wn0), flat);
        flat = ggml_add(ctx, flat, tensors.at(bn0));
        flat = ggml_relu(ctx, flat);
        flat = ggml_mul_mat(ctx, tensors.at(wn1), flat);
        flat = ggml_add(ctx, flat, tensors.at(bn1));
        // flat: [NH, W*NQ] → reshape to [NH, spatial, NQ]
        return ggml_reshape_3d(ctx, flat, NH, spatial, nq);
    };

    auto* rpb_x = rpb_mlp(deltas_x, "x");  // [NH, W, NQ]
    auto* rpb_y = rpb_mlp(deltas_y, "y");  // [NH, H, NQ]

    // ── 5. Outer sum: B[nh, w, h, q] = rpb_y[nh, h, q] + rpb_x[nh, w, q] ─
    // Reshape for broadcasting:
    //   rpb_y → [NH, 1, H, NQ]
    //   rpb_x → [NH, W, 1, NQ]
    //
    // Keep W in ne[1] so reshaping [NH, W, H, NQ] → [NH, H*W, NQ, 1]
    // preserves Python's flatten(H, W) order where W is the fast spatial axis.
    auto* rpb_y_4d = ggml_reshape_4d(ctx, rpb_y, NH, 1, H, NQ);
    auto* rpb_x_4d = ggml_reshape_4d(ctx, rpb_x, NH, W, 1, NQ);

    // ggml_add broadcasts: where one dim is 1, the other is used
    auto* rpb_hw =
            ggml_repeat(ctx, rpb_y_4d,
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, NH, W, H, NQ));
    auto* rpb_hw_x =
            ggml_repeat(ctx, rpb_x_4d,
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, NH, W, H, NQ));
    auto* rpb = ggml_add(ctx, rpb_hw, rpb_hw_x);  // [NH, W, H, NQ]

    // ── 6. Reshape to [H*W, NQ, NH, 1] for flash_attn_ext mask ───────────
    // Current: [NH, W, H, NQ]. Need: [N_kv=H*W, NQ, NH, B=1]
    rpb = ggml_reshape_4d(ctx, rpb, NH, H * W, NQ, 1);
    rpb = ggml_cont(ctx,
                    ggml_permute(ctx, rpb, 2, 0, 1, 3));  // [H*W, NQ, NH, 1]

    // Prepend zeros for presence token: mask for presence token has no
    // box-relative bias
    auto* pres_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H * W, 1, NH, 1);
    ggml_set_name(pres_mask, "rpb_pres_zeros");
    ggml_set_input(pres_mask);  // zeros — set by caller

    // [H*W, NQ+1, NH, 1]
    auto* full_rpb = ggml_concat(ctx, pres_mask, rpb, 1);
    full_rpb = ggml_cont(ctx, full_rpb);
    if (layer_idx == 0) {
        ggml_set_name(full_rpb, "ddec_rpb_mask_0");
    }

    return full_rpb;
}

// Single DETR decoder layer.
// queries: [D, N_q, B] where N_q = 201 (200 object queries + 1 presence token)
// query_pos: [D, N_q, B] positional encoding for queries
// enc_feats: [D, N_kv, B] conditioned image features from fusion encoder
// enc_pos: [D, N_kv, B] positional encoding for image features
// text_feats: [D, T, B] text features
// rpb_mask: [N_kv, N_q, n_heads, B] box-relative positional bias (or nullptr)
// Returns: updated queries [D, N_q, B]
static struct ggml_tensor* sam3_ddec_layer_forward(
        struct ggml_context* ctx,
        const sam3_ddec_layer& ly,
        struct ggml_tensor* queries,
        struct ggml_tensor* query_pos,
        struct ggml_tensor* enc_feats,
        struct ggml_tensor* enc_pos,
        struct ggml_tensor* text_feats,
        int n_heads,
        struct ggml_tensor* text_attn_bias = nullptr,
        struct ggml_tensor* rpb_mask = nullptr,
        int layer_idx = -1) {
    const int64_t D = queries->ne[0];

    // Python decoder layer order (all post-norm):
    //   1. Self-attention → norm2 (post-norm)
    //   2. Text cross-attention (ca_text) → catext_norm (post-norm)
    //   3. Image cross-attention (cross_attn) → norm1 (post-norm)
    //   4. FFN → norm3 (post-norm)
    //
    // Norm weight mapping:
    //   ly.norm2_w  = ".norm2.weight"        = Python norm2 (post-SA)
    //   ly.norm3_w  = ".norm_ca_text.weight"  = Python catext_norm
    //   (post-text-CA) ly.norm1_w  = ".norm1.weight"         = Python norm1
    //   (post-image-CA) ly.norm4_w  = ".norm3.weight"         = Python norm3
    //   (post-FFN)

    // 1. Self-attention among queries (post-norm)
    {
        // Q = K = queries + query_pos, V = queries (no pos)
        auto* q_in = ggml_add(ctx, queries, query_pos);

        auto* q_w = ggml_view_2d(ctx, ly.sa_in_proj_w, D, D,
                                 ly.sa_in_proj_w->nb[1], 0);
        auto* k_w =
                ggml_view_2d(ctx, ly.sa_in_proj_w, D, D, ly.sa_in_proj_w->nb[1],
                             D * ly.sa_in_proj_w->nb[1]);
        auto* v_w =
                ggml_view_2d(ctx, ly.sa_in_proj_w, D, D, ly.sa_in_proj_w->nb[1],
                             2 * D * ly.sa_in_proj_w->nb[1]);
        auto* q_b = ggml_view_1d(ctx, ly.sa_in_proj_b, D, 0);
        auto* k_b = ggml_view_1d(ctx, ly.sa_in_proj_b, D, D * sizeof(float));
        auto* v_b =
                ggml_view_1d(ctx, ly.sa_in_proj_b, D, 2 * D * sizeof(float));

        const int64_t N = queries->ne[1];
        const int64_t B = queries->ne[2];
        const int64_t HD = D / n_heads;

        auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, q_w, q_in), q_b);
        auto* K = ggml_add(ctx, ggml_mul_mat(ctx, k_w, q_in), k_b);
        auto* V = ggml_add(ctx, ggml_mul_mat(ctx, v_w, queries), v_b);

        Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N, B);
        Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
        K = ggml_reshape_4d(ctx, K, HD, n_heads, N, B);
        K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
        V = ggml_reshape_4d(ctx, V, HD, n_heads, N, B);
        V = ggml_permute(ctx, V, 0, 2, 1, 3);

        float scale = 1.0f / sqrtf((float)HD);
        auto* sa_out = sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
        sa_out = ggml_reshape_3d(ctx, sa_out, D, N, B);
        sa_out = ggml_mul_mat(ctx, ly.sa_out_proj_w, sa_out);
        sa_out = ggml_add(ctx, sa_out, ly.sa_out_proj_b);

        queries = ggml_add(ctx, queries, sa_out);
        // Post-norm: norm2 (Python's post-SA norm)
        queries = sam3_layer_norm(ctx, queries, ly.norm2_w, ly.norm2_b);
        if (layer_idx == 0) {
            ggml_set_name(queries, "ddec_layer0_after_sa");
        }
    }

    // 2. Cross-attention to text tokens (post-norm)
    {
        // Q = queries + query_pos, K = V = text_feats
        auto* q_in = ggml_add(ctx, queries, query_pos);

        auto* q_w = ggml_view_2d(ctx, ly.ca_text_q_w, D, D,
                                 ly.ca_text_q_w->nb[1], 0);
        auto* k_w =
                ggml_view_2d(ctx, ly.ca_text_q_w, D, D, ly.ca_text_q_w->nb[1],
                             D * ly.ca_text_q_w->nb[1]);
        auto* v_w =
                ggml_view_2d(ctx, ly.ca_text_q_w, D, D, ly.ca_text_q_w->nb[1],
                             2 * D * ly.ca_text_q_w->nb[1]);
        auto* q_b = ggml_view_1d(ctx, ly.ca_text_q_b, D, 0);
        auto* k_b = ggml_view_1d(ctx, ly.ca_text_q_b, D, D * sizeof(float));
        auto* v_b = ggml_view_1d(ctx, ly.ca_text_q_b, D, 2 * D * sizeof(float));

        const int64_t N_q = queries->ne[1];
        const int64_t N_kv = text_feats->ne[1];
        const int64_t B = queries->ne[2];
        const int64_t HD = D / n_heads;

        auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, q_w, q_in), q_b);
        auto* K = ggml_add(ctx, ggml_mul_mat(ctx, k_w, text_feats), k_b);
        auto* V = ggml_add(ctx, ggml_mul_mat(ctx, v_w, text_feats), v_b);

        Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N_q, B);
        Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
        K = ggml_reshape_4d(ctx, K, HD, n_heads, N_kv, B);
        K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
        V = ggml_reshape_4d(ctx, V, HD, n_heads, N_kv, B);
        V = ggml_permute(ctx, V, 0, 2, 1, 3);

        auto* text_mask = sam3_expand_token_attn_bias(ctx, text_attn_bias, N_q,
                                                      n_heads, B);
        float scale = 1.0f / sqrtf((float)HD);
        auto* ca_out =
                sam3_attn_ext(ctx, Q, K, V, text_mask, scale, 0.0f, 0.0f);
        ca_out = ggml_reshape_3d(ctx, ca_out, D, N_q, B);
        ca_out = ggml_mul_mat(ctx, ly.ca_text_out_w, ca_out);
        ca_out = ggml_add(ctx, ca_out, ly.ca_text_out_b);

        queries = ggml_add(ctx, queries, ca_out);
        // Post-norm: catext_norm (Python's post-text-CA norm)
        queries = sam3_layer_norm(ctx, queries, ly.norm3_w, ly.norm3_b);
        if (layer_idx == 0) {
            ggml_set_name(queries, "ddec_layer0_after_text_ca");
        }
    }

    // 3. Cross-attention to conditioned image features (post-norm)
    {
        // Q = queries + query_pos, K = enc_feats + enc_pos, V = enc_feats
        auto* q_in = ggml_add(ctx, queries, query_pos);
        auto* k_in = ggml_add(ctx, enc_feats, enc_pos);

        auto* q_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1], 0);
        auto* k_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1],
                                 D * ly.ca_q_w->nb[1]);
        auto* v_w = ggml_view_2d(ctx, ly.ca_q_w, D, D, ly.ca_q_w->nb[1],
                                 2 * D * ly.ca_q_w->nb[1]);
        auto* q_b = ggml_view_1d(ctx, ly.ca_q_b, D, 0);
        auto* k_b = ggml_view_1d(ctx, ly.ca_q_b, D, D * sizeof(float));
        auto* v_b = ggml_view_1d(ctx, ly.ca_q_b, D, 2 * D * sizeof(float));

        const int64_t N_q = queries->ne[1];
        const int64_t N_kv = enc_feats->ne[1];
        const int64_t B = queries->ne[2];
        const int64_t HD = D / n_heads;

        auto* Q = ggml_add(ctx, ggml_mul_mat(ctx, q_w, q_in), q_b);
        auto* K = ggml_add(ctx, ggml_mul_mat(ctx, k_w, k_in), k_b);
        auto* V = ggml_add(ctx, ggml_mul_mat(ctx, v_w, enc_feats), v_b);

        Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N_q, B);
        Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
        K = ggml_reshape_4d(ctx, K, HD, n_heads, N_kv, B);
        K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
        V = ggml_reshape_4d(ctx, V, HD, n_heads, N_kv, B);
        V = ggml_permute(ctx, V, 0, 2, 1, 3);

        float scale = 1.0f / sqrtf((float)HD);
        struct ggml_tensor* ca_out = nullptr;

        if (rpb_mask) {
            // Keep the box-relative positional bias in fp32. The CPU flash-attn
            // kernel reads mask storage as fp16, which is good enough for token
            // padding masks but introduces avoidable drift here.
            auto* kq = ggml_mul_mat(ctx, K, Q);  // [N_kv, N_q, NH, B]
            kq = ggml_soft_max_ext(ctx, kq, rpb_mask, scale,
                                   0.0f);  // [N_kv, N_q, NH, B]

            auto* v_t = ggml_cont(ctx,
                                  ggml_transpose(ctx, V));  // [N_kv, HD, NH, B]
            ca_out = ggml_mul_mat(ctx, v_t, kq);            // [HD, N_q, NH, B]
            ca_out = ggml_cont(ctx, ggml_permute(ctx, ca_out, 0, 2, 1, 3));
        } else {
            ca_out = sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f);
        }

        ca_out = ggml_reshape_3d(ctx, ca_out, D, N_q, B);
        ca_out = ggml_mul_mat(ctx, ly.ca_out_w, ca_out);
        ca_out = ggml_add(ctx, ca_out, ly.ca_out_b);

        queries = ggml_add(ctx, queries, ca_out);
        // Post-norm: norm1 (Python's post-image-CA norm)
        queries = sam3_layer_norm(ctx, queries, ly.norm1_w, ly.norm1_b);
        if (layer_idx == 0) {
            ggml_set_name(queries, "ddec_layer0_after_img_ca");
        }
    }

    // 4. FFN (post-norm, ReLU)
    {
        auto* ffn = ggml_mul_mat(ctx, ly.ffn_fc1_w, queries);
        ffn = ggml_add(ctx, ffn, ly.ffn_fc1_b);
        ffn = ggml_relu(ctx, ffn);
        ffn = ggml_mul_mat(ctx, ly.ffn_fc2_w, ffn);
        ffn = ggml_add(ctx, ffn, ly.ffn_fc2_b);

        queries = ggml_add(ctx, queries, ffn);
        // Post-norm: norm3 (Python's post-FFN norm)
        queries = sam3_layer_norm(ctx, queries, ly.norm4_w, ly.norm4_b);
        if (layer_idx == 0) {
            ggml_set_name(queries, "ddec_layer0_full_out");
        }
    }

    return queries;
}

// DotProductScoring: classify queries against text features via dot product.
//
// Python reference (DotProductScoring.forward):
//   1. prompt_mlp(prompt) → residual MLP + LN on text features
//   2. mean_pool_text(result, prompt_mask) → pooled [BS, D] (only valid tokens)
//   3. prompt_proj(pooled) → [BS, D]
//   4. hs_proj(hs) → [num_layer, BS, N_q, D]
//   5. matmul(proj_hs, proj_pooled.unsqueeze(-1)) → dot product → [num_layer,
//   BS, N_q, 1]
//   6. scale by 1/sqrt(D)
//   7. clamp to [-12, 12]
//
// query_outputs: [D, N_q, B] — the 200 object query outputs
// text_features: [D, T, B] — text encoder output (already through resizer)
// text_valid_mask: [T, 1, B] — 1.0 for valid tokens, 0.0 for padding (or
// nullptr for all-valid) Returns: class_scores [N_q, B] (one score per query
// per batch)
static struct ggml_tensor* sam3_dot_product_scoring(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* query_outputs,    // [D, N_q, B]
        struct ggml_tensor* text_features,    // [D, T, B]
        struct ggml_tensor* text_valid_mask)  // [T, 1, B] or nullptr
{
    const auto& tensors = model.tensors;
    const int64_t D = query_outputs->ne[0];  // 256
    const int64_t T = text_features->ne[1];
    const int64_t B = text_features->ne[2];

    // Step 1: Apply prompt_mlp on text features (residual MLP + LayerNorm)
    auto* text_mlp = text_features;  // [D, T, B]
    auto* orig_text = text_features;
    text_mlp = ggml_mul_mat(
            ctx, tensors.at("scoring.prompt_mlp.layers.0.weight"), text_mlp);
    text_mlp = ggml_add(ctx, text_mlp,
                        tensors.at("scoring.prompt_mlp.layers.0.bias"));
    text_mlp = ggml_relu(ctx, text_mlp);
    text_mlp = ggml_mul_mat(
            ctx, tensors.at("scoring.prompt_mlp.layers.1.weight"), text_mlp);
    text_mlp = ggml_add(ctx, text_mlp,
                        tensors.at("scoring.prompt_mlp.layers.1.bias"));
    text_mlp = ggml_add(ctx, text_mlp, orig_text);
    text_mlp = sam3_layer_norm(ctx, text_mlp,
                               tensors.at("scoring.prompt_mlp.out_norm.weight"),
                               tensors.at("scoring.prompt_mlp.out_norm.bias"));
    // text_mlp: [D, T, B]
    ggml_set_name(text_mlp, "scoring_prompt_mlp_out");

    // Step 2: Mean-pool over valid text tokens → [D, 1, B]
    // Python: pooled = (prompt * is_valid).sum(0) / num_valid
    // The masked path bakes T/n_valid into the mask values for valid tokens (0
    // for padding), so mean(mask * features) = sum(valid * T/n_valid) / T =
    // sum(valid)/n_valid.
    struct ggml_tensor* text_pooled;
    if (text_valid_mask) {
        auto* tp = ggml_cont(
                ctx, ggml_permute(ctx, text_mlp, 1, 0, 2, 3));  // [T, D, B]
        tp = ggml_mul(ctx, tp,
                      text_valid_mask);  // padding zeroed (scale baked in)
        auto* pooled_t = sam3_global_mean_dim0(ctx, tp, (int)T);  // [1, D, B]
        text_pooled = ggml_cont(
                ctx, ggml_permute(ctx, pooled_t, 1, 0, 2, 3));  // [D, 1, B]
    } else {
        auto* tp = ggml_cont(ctx, ggml_permute(ctx, text_mlp, 1, 0, 2, 3));
        auto* pooled_t = sam3_global_mean_dim0(ctx, tp, (int)T);
        text_pooled = ggml_cont(ctx, ggml_permute(ctx, pooled_t, 1, 0, 2, 3));
    }
    ggml_set_name(text_pooled, "scoring_pooled");

    // Step 3: Project pooled prompt through prompt_proj: D→D
    auto* proj_pooled = ggml_mul_mat(
            ctx, tensors.at("scoring.prompt_proj.weight"), text_pooled);
    proj_pooled =
            ggml_add(ctx, proj_pooled, tensors.at("scoring.prompt_proj.bias"));
    // proj_pooled: [D, 1, B]
    ggml_set_name(proj_pooled, "scoring_proj_pooled");

    // Step 4: Project queries through hs_proj: D→D
    auto* proj_hs = ggml_mul_mat(ctx, tensors.at("scoring.hs_proj.weight"),
                                 query_outputs);
    proj_hs = ggml_add(ctx, proj_hs, tensors.at("scoring.hs_proj.bias"));
    // proj_hs: [D, N_q, B]
    ggml_set_name(proj_hs, "scoring_proj_hs");

    // Step 5: Dot product — for each query, dot with pooled prompt
    // matmul(proj_hs, proj_pooled.unsqueeze(-1)) in Python = batched
    // vector-matrix multiply ggml_mul_mat(A, B) = A^T @ B With A = proj_pooled
    // [D, 1, B], B = proj_hs [D, N_q, B]: result = [1, N_q, B] — each element
    // is dot product of query with pooled prompt
    auto* scores = ggml_mul_mat(ctx, proj_pooled, proj_hs);  // [1, N_q, B]

    // Step 6: Scale by 1/sqrt(D)
    float scale = 1.0f / sqrtf((float)D);
    scores = ggml_scale(ctx, scores, scale);

    // Step 7: Clamp to [-12, 12]
    scores = ggml_clamp(ctx, scores, -12.0f, 12.0f);

    // Reshape to [N_q, B]
    const int64_t N_q = query_outputs->ne[1];
    scores = ggml_reshape_2d(ctx, scores, N_q, B);
    ggml_set_name(scores, "scoring_class_scores");

    return scores;
}

// Build full DETR decoder graph.
// enc_feats: [D, N_kv, B] conditioned features from fusion encoder (N_kv=5184)
// enc_pos: [D, N_kv, B] positional encoding
// text_feats: [D, T, B] text features
// Returns struct with:
//   queries: [D, 201, B] (all query outputs including presence token)
//   pred_boxes: [4, 200, B] (cx, cy, w, h in [0,1])
//   class_scores: [200, B]
//   presence_score: [1, B]
struct sam3_ddec_output {
    struct ggml_tensor* queries;  // [D, 201, B]
    struct ggml_tensor*
            presence_feats;  // [D, 1, B] pre-decoder-norm presence token
    struct ggml_tensor* pred_boxes;      // [4, 200, B]
    struct ggml_tensor* class_scores;    // [200, B]
    struct ggml_tensor* presence_score;  // [1, B]
};

static sam3_ddec_output sam3_build_ddec_graph(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* enc_feats,   // [D, N_kv, B]
        struct ggml_tensor* enc_pos,     // [D, N_kv, B]
        struct ggml_tensor* text_feats,  // [D, T, B]
        struct ggml_tensor*
                sine_dim_t,  // [1, 64] — pre-computed angle multipliers
        struct ggml_tensor*
                rpb_coords,  // [feat_hw] — normalized grid coords (or nullptr)
        struct ggml_tensor* text_attn_bias =
                nullptr,  // [T, 1, B] additive text padding bias
        struct ggml_tensor* text_valid_mask =
                nullptr)  // [T, 1, B] for scoring (or nullptr)
{
    const auto& hp = model.hparams;
    const auto& tensors = model.tensors;
    const int D = hp.neck_dim;            // 256
    const int NQ = hp.ddec_num_queries;   // 200
    const int B = (int)enc_feats->ne[2];  // batch (1)
    const int feat_hw = hp.n_img_embd();  // 72

    // ── Initialize queries from query_embed ──────────────────────────────
    auto* content = ggml_reshape_3d(ctx, model.ddec.query_embed, D, NQ, 1);
    auto* pres_tok = ggml_reshape_3d(ctx, model.ddec.presence_token, D, 1, 1);
    auto* queries = ggml_concat(ctx, pres_tok, content, 1);  // [D, NQ+1, B=1]

    // Reference points: sigmoid → initial anchor boxes
    auto* ref_pts_raw = ggml_cont(
            ctx, tensors.at("ddec.reference_points.weight"));  // [4, NQ]
    auto* ref_boxes = ggml_sigmoid(ctx, ref_pts_raw);          // [4, NQ]
    ref_boxes = ggml_reshape_3d(ctx, ref_boxes, 4, NQ, 1);     // [4, NQ, 1]
#ifndef NDEBUG
    auto* ref_boxes_dbg = ggml_cont(ctx, ref_boxes);
    ggml_set_name(ref_boxes_dbg, "ddec_ref_boxes_init");
#endif

    // ── Run decoder layers ───────────────────────────────────────────────
    // Per-layer: recompute query_pos from updated ref_boxes (matching Python
    // exactly)
    struct ggml_tensor* last_presence = pres_tok;
    for (int i = 0; i < hp.ddec_layers; ++i) {
        // Recompute query_pos from current ref_boxes via sine embed +
        // ref_point_head MLP
        auto* query_pos =
                sam3_build_query_pos(ctx, model, ref_boxes, sine_dim_t, i);

        // Compute box-relative positional bias for image cross-attention
        struct ggml_tensor* rpb_mask = nullptr;
        if (rpb_coords) {
            rpb_mask = sam3_compute_box_rpb(ctx, model, ref_boxes, rpb_coords,
                                            feat_hw, i);
        }

        queries = sam3_ddec_layer_forward(ctx, model.ddec.layers[i], queries,
                                          query_pos, enc_feats, enc_pos,
                                          text_feats, hp.ddec_heads,
                                          text_attn_bias, rpb_mask, i);

        // Box refinement after each layer (on object queries only, not presence
        // token)
        auto* obj_q = ggml_view_3d(ctx, queries, D, NQ, 1, queries->nb[1],
                                   queries->nb[2], 1 * queries->nb[1]);
        obj_q = ggml_cont(ctx, obj_q);
        sam3_name_tensorf(obj_q, "ddec_layer%d_out", i);

        auto* pres_q = ggml_view_3d(ctx, queries, D, 1, 1, queries->nb[1],
                                    queries->nb[2], 0);
        pres_q = ggml_cont(ctx, pres_q);
        if (i == 0) {
            ggml_set_name(pres_q, "ddec_layer0_presence");
        }
        last_presence = pres_q;

        // Apply the final decoder norm before box refinement
        // (use_normed_output_consistently)
        auto* obj_q_normed =
                sam3_layer_norm(ctx, obj_q, tensors.at("ddec.norm.weight"),
                                tensors.at("ddec.norm.bias"));

        // Shared bbox_embed MLP
        auto* bd = obj_q_normed;
        for (int j = 0; j < 3; ++j) {
            auto wn = "ddec.bbox_embed.layers." + std::to_string(j) + ".weight";
            auto bn = "ddec.bbox_embed.layers." + std::to_string(j) + ".bias";
            bd = ggml_mul_mat(ctx, tensors.at(wn), bd);
            bd = ggml_add(ctx, bd, tensors.at(bn));
            if (j < 2) bd = ggml_relu(ctx, bd);
        }
        // bd: [4, NQ, 1]

        // ref_boxes = sigmoid(inverse_sigmoid(ref_boxes) + box_delta)
        auto* ref_inv_cur = sam3_inverse_sigmoid(ctx, ref_boxes);
        ref_boxes = ggml_sigmoid(ctx, ggml_add(ctx, ref_inv_cur, bd));
        sam3_name_tensorf(ref_boxes, "ddec_layer%d_refboxes", i);
    }

    // ── Final normalization ──────────────────────────────────────────────
    // Match Python: decoder.norm is applied to object queries only.
    auto* obj_queries = ggml_view_3d(ctx, queries, D, NQ, 1, queries->nb[1],
                                     queries->nb[2], 1 * queries->nb[1]);
    obj_queries = ggml_cont(ctx, obj_queries);
    obj_queries =
            sam3_layer_norm(ctx, obj_queries, tensors.at("ddec.norm.weight"),
                            tensors.at("ddec.norm.bias"));
    ggml_set_name(obj_queries, "ddec_normed_output");

    auto* queries_for_seg = ggml_concat(ctx, last_presence, obj_queries, 1);

    auto* class_scores = sam3_dot_product_scoring(ctx, model, obj_queries,
                                                  text_feats, text_valid_mask);
    // class_scores: [NQ, B]

    // ── Presence score ───────────────────────────────────────────────────
    // Presence token head: LN + 3-layer MLP (D→D→D→1)
    auto* pres_out =
            sam3_layer_norm(ctx, last_presence,
                            tensors.at("ddec.presence_token_out_norm.weight"),
                            tensors.at("ddec.presence_token_out_norm.bias"));

    for (int j = 0; j < 3; ++j) {
        auto wn = "ddec.presence_token_head.layers." + std::to_string(j) +
                  ".weight";
        auto bn = "ddec.presence_token_head.layers." + std::to_string(j) +
                  ".bias";
        pres_out = ggml_mul_mat(ctx, tensors.at(wn), pres_out);
        pres_out = ggml_add(ctx, pres_out, tensors.at(bn));
        if (j < 2) pres_out = ggml_relu(ctx, pres_out);
    }
    // Keep presence as raw logit (no sigmoid yet — applied during
    // post-processing)
    auto* presence_score = ggml_reshape_2d(ctx, pres_out, 1, 1);
    // presence_score: [1, B] — raw logit

    sam3_ddec_output out;
    out.queries = queries_for_seg;        // [D, NQ+1, B]
    out.presence_feats = last_presence;   // [D, 1, B]
    out.pred_boxes = ref_boxes;           // [4, NQ, B]
    out.class_scores = class_scores;      // [NQ, B]
    out.presence_score = presence_score;  // [1, B]

    return out;
}

/*****************************************************************************
** Segmentation head (MaskFormer) — graph building
*****************************************************************************/

// Build pixel decoder: progressively upsample FPN features.
// fpn_feats[0]: [D, 288, 288, B] (highest res)
// fpn_feats[1]: [D, 144, 144, B]
// fpn_feats[2]: [D,  72,  72, B] (lowest res)
// Returns: [D, 288, 288, B] pixel features
//
// Python PixelDecoder.forward:
//   prev_fpn = backbone_feats[-1]  (lowest res)
//   for bb_feat in backbone_feats[:-1][::-1]:  (iterate from second-lowest to
//   highest)
//       prev_fpn = bb_feat + F.interpolate(prev_fpn, size=bb_feat.shape[-2:],
//       mode="nearest") prev_fpn = conv_layers[i](prev_fpn)    # conv on the
//       MERGED result prev_fpn = F.relu(norms[i](prev_fpn))  # GroupNorm then
//       ReLU
//
// Python uses GroupNorm(8, 256) — we use ggml_group_norm which normalizes ne[2]
// (the channel dim) in groups.  The conv output is [W, H, D, B] with D in
// ne[2].
static struct ggml_tensor* sam3_pixel_decoder(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* fpn_feats[3])  // [D, W, H, B] at 3 scales
{
    const auto& seg = model.seg_head;

    // Start from lowest resolution
    auto* feat = fpn_feats[2];  // [D, 72, 72, B]

    // Iteration 0: merge with FPN[1] (144x144)
    // prev_fpn = FPN[1] + upsample(prev_fpn)
    // Permute to [W, H, D, B] for conv operations
    auto* prev = ggml_cont(
            ctx, ggml_permute(ctx, feat, 2, 0, 1, 3));  // [72, 72, D, B]
    prev = ggml_upscale(ctx, prev, 2,
                        GGML_SCALE_MODE_NEAREST);  // [144, 144, D, B]
    auto* fpn1 = ggml_cont(ctx, ggml_permute(ctx, fpn_feats[1], 2, 0, 1,
                                             3));  // [144, 144, D, B]
    prev = ggml_add(ctx, fpn1, prev);              // merged
    // Conv 3x3 on the MERGED result (not individual FPN feat)
    prev = ggml_conv_2d_s1_ph(ctx, seg.up_conv_w[0], prev);
    {
        auto* b3d = ggml_reshape_3d(ctx, seg.up_conv_b[0], 1, 1,
                                    seg.up_conv_b[0]->ne[0]);
        prev = ggml_add(ctx, prev, ggml_repeat(ctx, b3d, prev));
    }
    // GroupNorm(8, 256) then ReLU — prev is [W, H, D, B] with D in ne[2]
    prev = ggml_group_norm(ctx, prev, 8, 1e-5f);
    {
        auto* w3d = ggml_reshape_3d(ctx, seg.up_norm_w[0], 1, 1,
                                    seg.up_norm_w[0]->ne[0]);
        prev = ggml_mul(ctx, prev, ggml_repeat(ctx, w3d, prev));
        auto* bn3d = ggml_reshape_3d(ctx, seg.up_norm_b[0], 1, 1,
                                     seg.up_norm_b[0]->ne[0]);
        prev = ggml_add(ctx, prev, ggml_repeat(ctx, bn3d, prev));
    }
    prev = ggml_relu(ctx, prev);
    ggml_set_name(prev, "seg_pixel_dec_stage0");

    // Iteration 1: merge with FPN[0] (288x288)
    prev = ggml_upscale(ctx, prev, 2,
                        GGML_SCALE_MODE_NEAREST);  // [288, 288, D, B]
    auto* fpn0 = ggml_cont(ctx, ggml_permute(ctx, fpn_feats[0], 2, 0, 1,
                                             3));  // [288, 288, D, B]
    prev = ggml_add(ctx, fpn0, prev);              // merged
    // Conv 3x3 on the MERGED result
    prev = ggml_conv_2d_s1_ph(ctx, seg.up_conv_w[1], prev);
    {
        auto* b3d = ggml_reshape_3d(ctx, seg.up_conv_b[1], 1, 1,
                                    seg.up_conv_b[1]->ne[0]);
        prev = ggml_add(ctx, prev, ggml_repeat(ctx, b3d, prev));
    }
    // GroupNorm(8, 256) then ReLU
    prev = ggml_group_norm(ctx, prev, 8, 1e-5f);
    {
        auto* w3d = ggml_reshape_3d(ctx, seg.up_norm_w[1], 1, 1,
                                    seg.up_norm_w[1]->ne[0]);
        prev = ggml_mul(ctx, prev, ggml_repeat(ctx, w3d, prev));
        auto* bn3d = ggml_reshape_3d(ctx, seg.up_norm_b[1], 1, 1,
                                     seg.up_norm_b[1]->ne[0]);
        prev = ggml_add(ctx, prev, ggml_repeat(ctx, bn3d, prev));
    }
    prev = ggml_relu(ctx, prev);
    ggml_set_name(prev, "seg_pixel_dec_stage1");

    // Python PixelDecoder allocates 3 conv layers but only uses 2 (one per
    // upsample step). The 3rd conv (up_conv_w[2]) is unused.

    auto* out = ggml_cont(
            ctx, ggml_permute(ctx, prev, 1, 2, 0, 3));  // [D, 288, 288, B]
    return out;
}

// Build the full segmentation head graph.
//
// Python UniversalSegmentationHead.forward:
//   1. Cross-attend encoder_hidden_states to prompt → updated encoder
//   2. _embed_pixels: replace lowest-res FPN feat with spatial portion of
//   encoder output
//   3. Run pixel decoder on modified FPN feats
//   4. instance_seg_head (Conv1x1)
//   5. mask_predictor: einsum(mask_embed(queries), instance_embeds)
//
// enc_hidden: [D, N_spatial, B] — fusion encoder output (cross-attended in step
// 1) fpn_feats[3]: the 3 FPN features at different resolutions query_outputs:
// [D, N, B] selected object query outputs text_features: [D, T, B] for
// cross-attention (prompt) Returns: mask_logits [W*H, N, B] (raw logits, not
// sigmoid)
static struct ggml_tensor* sam3_build_seg_head_graph(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor*
                enc_hidden,  // [D, N_spatial, B] fusion encoder output
        struct ggml_tensor* fpn_feats[3],   // FPN features at 3 scales
        struct ggml_tensor* query_outputs,  // [D, N, B]
        struct ggml_tensor*
                text_features,  // [D, T, B] (for cross-attn, can be nullptr)
        struct ggml_tensor* text_attn_bias = nullptr) {
    const auto& seg = model.seg_head;
    const auto& tensors = model.tensors;
    const int64_t D = enc_hidden->ne[0];     // 256
    const int64_t B = enc_hidden->ne[2];     // 1
    const int64_t N = query_outputs->ne[1];  // number of selected queries

    auto* enc = enc_hidden;
    if (text_features) {
        auto* ca_norm = sam3_layer_norm(
                ctx, enc, tensors.at("seg.cross_attn_norm.weight"),
                tensors.at("seg.cross_attn_norm.bias"));

        auto* ca_mask = sam3_expand_token_attn_bias(ctx, text_attn_bias,
                                                    enc->ne[1], 8, B);
        auto* ca_out = sam3_multihead_attn_fused(
                ctx, ca_norm, text_features, seg.ca_prompt_q_w,
                seg.ca_prompt_q_b, seg.ca_prompt_out_w, seg.ca_prompt_out_b, 8,
                ca_mask);
        enc = ggml_add(ctx, enc, ca_out);
    }
    // enc: [D, N_spatial, B]
    ggml_set_name(enc, "seg_enc_after_ca");

    // Replace lowest-res FPN feat with spatial portion of encoder output
    const int64_t feat_hw = model.hparams.n_img_embd();  // 72
    auto* enc_spatial = ggml_reshape_4d(ctx, enc, D, feat_hw, feat_hw, B);
#ifndef NDEBUG
    auto* enc_spatial_dbg =
            ggml_cont(ctx, ggml_permute(ctx, enc_spatial, 2, 0, 1, 3));
    ggml_set_name(enc_spatial_dbg, "seg_enc_visual");
#endif

    struct ggml_tensor* modified_fpn[3] = {
            fpn_feats[0], fpn_feats[1],
            enc_spatial,  // replaces original lowest-res FPN
    };

    auto* pixel_feats = sam3_pixel_decoder(ctx, model, modified_fpn);
#ifndef NDEBUG
    auto* pixel_feats_dbg =
            ggml_cont(ctx, ggml_permute(ctx, pixel_feats, 2, 0, 1, 3));
    ggml_set_name(pixel_feats_dbg, "seg_pixel_decoder_out");
#endif

    const int64_t W = pixel_feats->ne[1];  // 288
    const int64_t H = pixel_feats->ne[2];  // 288

    // Instance segmentation head (Conv1x1)
    auto* pf_conv = ggml_cont(ctx, ggml_permute(ctx, pixel_feats, 2, 0, 1, 3));
    pf_conv = ggml_conv_2d_sk_p0(
            ctx, tensors.at("seg.instance_seg_head.weight"), pf_conv);
    {
        auto* b3d = ggml_reshape_3d(
                ctx, tensors.at("seg.instance_seg_head.bias"), 1, 1,
                tensors.at("seg.instance_seg_head.bias")->ne[0]);
        pf_conv = ggml_add(ctx, pf_conv, ggml_repeat(ctx, b3d, pf_conv));
    }
    auto* pixel_embed = ggml_cont(
            ctx, ggml_permute(ctx, pf_conv, 1, 2, 0, 3));  // [D, W, H, B]
#ifndef NDEBUG
    auto* pixel_embed_dbg =
            ggml_cont(ctx, ggml_permute(ctx, pixel_embed, 2, 0, 1, 3));
    ggml_set_name(pixel_embed_dbg, "seg_instance_embed");
#endif

    // Mask embedding MLP
    auto* mask_embed = query_outputs;
    for (int j = 0; j < 3; ++j) {
        auto wn = "seg.mask_predictor.mask_embed.layers." + std::to_string(j) +
                  ".weight";
        auto bn = "seg.mask_predictor.mask_embed.layers." + std::to_string(j) +
                  ".bias";
        mask_embed = ggml_mul_mat(ctx, tensors.at(wn), mask_embed);
        mask_embed = ggml_add(ctx, mask_embed, tensors.at(bn));
        if (j < 2) mask_embed = ggml_relu(ctx, mask_embed);
    }
    ggml_set_name(mask_embed, "seg_mask_embed");

    // Mask prediction: einsum('bqc,bchw->bqhw')
    auto* pe_flat = ggml_reshape_3d(ctx, pixel_embed, D, W * H, B);
    auto* masks = ggml_mul_mat(ctx, pe_flat, mask_embed);
    ggml_set_name(masks, "seg_mask_logits");

    return masks;
}

/*****************************************************************************
** Memory encoder (Phase 7, Step 7.1)
*****************************************************************************/

// CXBlock: depthwise conv + LayerNorm + pointwise MLP with residual scaling.
static struct ggml_tensor* sam3_cxblock_forward(
        struct ggml_context* ctx,
        struct ggml_tensor* x,       // [D, H, W, B]
        struct ggml_tensor* dw_w,    // [7, 7, 1, D] depthwise
        struct ggml_tensor* dw_b,    // [D]
        struct ggml_tensor* norm_w,  // [D]
        struct ggml_tensor* norm_b,  // [D]
        struct ggml_tensor* fc1_w,   // [D, 1024]
        struct ggml_tensor* fc1_b,   // [1024]
        struct ggml_tensor* fc2_w,   // [1024, D]
        struct ggml_tensor* fc2_b,   // [D]
        struct ggml_tensor* gamma,   // [D]
        bool exact_gelu = false) {
    const int D = (int)x->ne[0];
    const int H = (int)x->ne[1];
    const int W = (int)x->ne[2];

    // ggml conv expects WHCB layout; internal feature maps are stored as CWHB.
    auto* x_whcb = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));

    // Depthwise conv (groups = D): use the direct depthwise path.
    // ggml_conv_2d_dw_direct only supports f32 kernel — cast if needed.
    auto* dw_w_f32 = (dw_w->type == GGML_TYPE_F32)
                             ? dw_w
                             : ggml_cast(ctx, dw_w, GGML_TYPE_F32);
    auto* h = ggml_conv_2d_dw_direct(ctx, dw_w_f32, x_whcb, 1, 1, 3, 3, 1, 1);
    h = ggml_add(ctx, h, ggml_reshape_4d(ctx, dw_b, 1, 1, D, 1));
    h = ggml_cont(ctx, ggml_permute(ctx, h, 1, 2, 0, 3));

    // LayerNorm2d
    h = sam3_layer_norm_2d(ctx, h, norm_w, norm_b);

    // Pointwise MLP: reshape to [D, H*W, B], apply FC, reshape back
    auto* flat = ggml_reshape_3d(ctx, h, D, H * W, 1);
    flat = ggml_add(ctx, ggml_mul_mat(ctx, fc1_w, flat), fc1_b);
    flat = exact_gelu ? ggml_gelu_erf(ctx, flat) : ggml_gelu(ctx, flat);
    flat = ggml_add(ctx, ggml_mul_mat(ctx, fc2_w, flat), fc2_b);
    h = ggml_reshape_4d(ctx, flat, D, H, W, 1);

    // Residual with learnable scaling: x + gamma * h
    auto* gamma_4d = ggml_reshape_4d(ctx, gamma, D, 1, 1, 1);
    h = ggml_mul(ctx, h, gamma_4d);
    return ggml_add(ctx, x, h);
}

/*****************************************************************************
** Prompt building for memory attention (Phase 7)
*****************************************************************************/

struct sam3_prompt_data {
    std::vector<float> prompt;      // [MD * M_total] flat
    std::vector<float> prompt_pos;  // [MD * M_total] flat
    int M_total;                    // total prompt tokens
    int num_obj_ptr_tokens;  // pointer tokens at end (excluded from RoPE)
    int M_spatial;  // spatial memory tokens = M_total - num_obj_ptr_tokens
};

// Build prompt and prompt_pos tensors CPU-side for memory attention.
// mem_slot_feats[i]: [MD * H * H] raw spatial features (ggml layout)
// mem_slot_pes[i]: [MD * H * H] sinusoidal spatial PE (ggml layout)
// spatial_tpos[i]: temporal position for slot i (0 = conditioning, >0 =
// non-cond t_pos) obj_ptrs[i]: [D] object pointer data ptr_tpos[i]: temporal
// position for pointer i (<0 = skip)
static sam3_prompt_data sam3_build_prompt_and_pos(
        const sam3_model& model,
        const std::vector<std::vector<float>>& mem_slot_feats,
        const std::vector<std::vector<float>>& mem_slot_pes,
        const std::vector<int>& spatial_tpos,
        const std::vector<std::vector<float>>& obj_ptrs,
        const std::vector<int>& ptr_tpos,
        int eff_feat_size = 0,
        // Optional caches for the immutable model weights read below; when
        // provided, the per-frame GPU reads are skipped (hot path only).
        const std::vector<float>* tpos_enc_cache = nullptr,
        const std::vector<float>* ptr_tpos_w_cache = nullptr,
        const std::vector<float>* ptr_tpos_b_cache = nullptr,
        // Official sine-PE denominator: min(num_frames, max_obj_ptrs) - 1.
        // Callers without a declared video length keep the 16-frame default.
        int ptr_t_diff_max = 15) {
    const auto& hp = model.hparams;
    const int MD = hp.mem_out_dim;  // 64
    const int D = hp.neck_dim;      // 256
    const int H = (eff_feat_size > 0) ? eff_feat_size : hp.feat_size();
    // Per-slot token count comes from the stored feature tensor.
    const int HH = mem_slot_feats.empty()
                           ? (H * H)
                           : (int)(mem_slot_feats[0].size() / MD);

    sam3_prompt_data pd;
    pd.num_obj_ptr_tokens = 0;

    // Read maskmem_tpos_enc from model (one tensor [MD, 1, 1, 7])
    std::vector<float> tpos_all(MD * hp.num_maskmem);
    if (model.mem_enc.tpos[0]) {
        if (tpos_enc_cache &&
            tpos_enc_cache->size() >= (size_t)(MD * hp.num_maskmem)) {
            tpos_all.assign(tpos_enc_cache->begin(),
                            tpos_enc_cache->begin() + MD * hp.num_maskmem);
        } else {
            sam3_read_f32(model.mem_enc.tpos[0], tpos_all.data(),
                          MD * hp.num_maskmem);
        }
    }

    // 1. Spatial memory tokens
    for (size_t s = 0; s < mem_slot_feats.size(); ++s) {
        const int slot_tokens = (int)(mem_slot_feats[s].size() / MD);
        // Append spatial features
        pd.prompt.insert(pd.prompt.end(), mem_slot_feats[s].begin(),
                         mem_slot_feats[s].end());

        // Build positional encoding: spatial PE + temporal PE
        std::vector<float> pos = mem_slot_pes[s];  // copy spatial PE
        int tpos_idx = spatial_tpos[s];
        if (tpos_idx >= 0 && tpos_idx < hp.num_maskmem) {
            int enc_idx =
                    hp.num_maskmem - tpos_idx -
                    1;  // Python: maskmem_tpos_enc[num_maskmem - tpos - 1]
            for (int n = 0; n < slot_tokens; ++n)
                for (int d = 0; d < MD; ++d)
                    pos[d + n * MD] += tpos_all[d + enc_idx * MD];
        }
        pd.prompt_pos.insert(pd.prompt_pos.end(), pos.begin(), pos.end());
    }
    pd.M_spatial = (int)mem_slot_feats.size() * HH;

    // 2. Object pointer tokens (split each D=256 pointer into D/MD=4 tokens of
    // MD=64)
    const int split = D / MD;  // 4

    // Read obj_ptr_tpos_proj weights for CPU-side matmul
    std::vector<float> tpos_w(D * MD), tpos_b(MD);
    if (model.obj_ptr_tpos_w) {
        if (ptr_tpos_w_cache && ptr_tpos_w_cache->size() >= (size_t)(D * MD) &&
            ptr_tpos_b_cache && ptr_tpos_b_cache->size() >= (size_t)MD) {
            tpos_w.assign(ptr_tpos_w_cache->begin(),
                          ptr_tpos_w_cache->begin() + D * MD);
            tpos_b.assign(ptr_tpos_b_cache->begin(),
                          ptr_tpos_b_cache->begin() + MD);
        } else {
            sam3_read_f32(model.obj_ptr_tpos_w, tpos_w.data(), D * MD);
            sam3_read_f32(model.obj_ptr_tpos_b, tpos_b.data(), MD);
        }
    }

    for (size_t p = 0; p < obj_ptrs.size(); ++p) {
        int rel = ptr_tpos[p];
        if (rel < 0) continue;

        // 1D sine PE for temporal position, normalized by the official
        // t_diff_max (min(num_frames, max_obj_ptrs) - 1; 15 by default).
        std::vector<float> sine_pe(D);
        sam3_get_1d_sine_pe(sine_pe.data(), (float)rel / (float)ptr_t_diff_max,
                            D);

        // Project 256-dim sine PE → 64-dim via obj_ptr_tpos_proj (CPU matmul)
        // W is [D=256, MD=64] in ggml; y[j] = sum_i W[i + j*D] * x[i] + b[j]
        std::vector<float> proj_pe(MD, 0.0f);
        for (int j = 0; j < MD; ++j) {
            float sum = tpos_b[j];
            for (int i = 0; i < D; ++i) sum += tpos_w[i + j * D] * sine_pe[i];
            proj_pe[j] = sum;
        }

        // Split pointer [256] → 4 tokens of [64]
        // Python: ptr.view(1,1,4,64).permute(1,2,0,3).reshape(4,1,64)
        const auto& ptr = obj_ptrs[p];
        for (int t = 0; t < split; ++t) {
            for (int d = 0; d < MD; ++d) {
                pd.prompt.push_back(ptr[t * MD + d]);
                pd.prompt_pos.push_back(proj_pe[d]);
            }
            pd.num_obj_ptr_tokens++;
        }
    }

    pd.M_total = pd.M_spatial + pd.num_obj_ptr_tokens;
    return pd;
}

/*****************************************************************************
** Memory attention (Phase 7, Step 7.2)
*****************************************************************************/

// Build memory attention graph.
// curr_tokens: [D, N, 1] — current frame image tokens (flattened from 72x72 =
// 5184) src_pos:     [D, N, 1] — sinusoidal PE for current tokens
// (pos_enc_at_input) prompt:      [MD, M_total, 1] — concatenated memory
// features + split pointer tokens prompt_pos:  [MD, M_total, 1] — positional
// encodings for prompt rope_freqs:  [2, D/2, N] — axial RoPE frequencies for Q
// and self-attn K rope_k_freqs:[2, D/2, M_spatial] — repeated axial RoPE for
// cross-attn spatial K num_obj_ptr_tokens: number of pointer tokens at end of
// prompt (excluded from RoPE) Returns: conditioned tokens [D, N, 1]
static struct ggml_tensor* sam3_build_mem_attn_graph(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* curr_tokens,   // [D, N, 1]
        struct ggml_tensor* src_pos,       // [D, N, 1]
        struct ggml_tensor* prompt,        // [MD, M_total, 1]
        struct ggml_tensor* prompt_pos,    // [MD, M_total, 1]
        struct ggml_tensor* rope_freqs,    // [2, D/2, N]
        struct ggml_tensor* rope_k_freqs,  // [2, D/2, M_spatial] or nullptr
        int num_obj_ptr_tokens,
        bool full_precision = false) {
    const auto& ma = model.mem_attn;
    const int D = model.hparams.neck_dim;  // 256
    const int N = (int)curr_tokens->ne[1];
    const int M_total = (int)prompt->ne[1];
    const int M_spatial = M_total - num_obj_ptr_tokens;

    // pos_enc_at_input: x = curr + 0.1 * src_pos
    auto* x = ggml_add(ctx, curr_tokens, ggml_scale(ctx, src_pos, 0.1f));
    ggml_set_name(x, "phase7_mem_attn_input");

    for (int l = 0; l < (int)ma.layers.size(); ++l) {
        const auto& ly = ma.layers[l];

        // ── Self-attention with RoPE ──────────────────────────────────────
        {
            auto* x_norm = sam3_layer_norm(ctx, x, ly.norm1_w, ly.norm1_b);
            auto* q = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_q_w, x_norm),
                               ly.sa_q_b);
            auto* k = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_k_w, x_norm),
                               ly.sa_k_b);
            auto* v = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_v_w, x_norm),
                               ly.sa_v_b);

            // Apply RoPE to Q and K (single-head, [D, N, 1])
            q = sam3_apply_rope(ctx, q, rope_freqs);
            k = sam3_apply_rope(ctx, k, rope_freqs);

            // Single-head attention (256-dim)
            q = ggml_reshape_4d(ctx, q, D, 1, N, 1);
            k = ggml_reshape_4d(ctx, k, D, 1, N, 1);
            v = ggml_reshape_4d(ctx, v, D, 1, N, 1);
            q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_permute(ctx, v, 0, 2, 1, 3);

            float scale = 1.0f / sqrtf((float)D);
            auto* sa_out = sam3_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f,
                                         0.0f, full_precision);
            sa_out = ggml_reshape_3d(ctx, sa_out, D, N, 1);
            sa_out = ggml_add(ctx, ggml_mul_mat(ctx, ly.sa_out_w, sa_out),
                              ly.sa_out_b);
            x = ggml_add(ctx, x, sa_out);
            sam3_name_tensorf(x, "phase7_mem_attn_layer%d_after_sa", l);
        }

        // ── Cross-attention to memory (kv_dim=64→256) with RoPE ──────────
        {
            auto* x_norm = sam3_layer_norm(ctx, x, ly.norm2_w, ly.norm2_b);
            auto* q = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_q_w, x_norm),
                               ly.ca_q_b);

            // K: project from (prompt + prompt_pos) — pos enc added before
            // projection
            auto* kv_with_pos = ggml_add(ctx, prompt, prompt_pos);
            auto* k = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_k_w, kv_with_pos),
                               ly.ca_k_b);
            // V: project from prompt only (no pos enc)
            auto* v = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_v_w, prompt),
                               ly.ca_v_b);

            // Apply RoPE to Q
            q = sam3_apply_rope(ctx, q, rope_freqs);

            // Apply RoPE to spatial K only (exclude num_obj_ptr_tokens tail
            // keys)
            if (M_spatial > 0 && rope_k_freqs) {
                auto* k_spatial =
                        ggml_cont(ctx, ggml_view_3d(ctx, k, D, M_spatial, 1,
                                                    k->nb[1], k->nb[2], 0));
                k_spatial = sam3_apply_rope(ctx, k_spatial, rope_k_freqs);
                if (num_obj_ptr_tokens > 0) {
                    auto* k_ptr = ggml_cont(
                            ctx, ggml_view_3d(ctx, k, D, num_obj_ptr_tokens, 1,
                                              k->nb[1], k->nb[2],
                                              (size_t)M_spatial * k->nb[1]));
                    k = ggml_concat(ctx, k_spatial, k_ptr, 1);
                } else {
                    k = k_spatial;
                }
            }

            // Flash attention (single head)
            q = ggml_reshape_4d(ctx, q, D, 1, N, 1);
            k = ggml_reshape_4d(ctx, k, D, 1, M_total, 1);
            v = ggml_reshape_4d(ctx, v, D, 1, M_total, 1);
            q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_permute(ctx, v, 0, 2, 1, 3);

            float scale = 1.0f / sqrtf((float)D);
            auto* ca_out = sam3_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f,
                                         0.0f, full_precision);
            ca_out = ggml_reshape_3d(ctx, ca_out, D, N, 1);
            ca_out = ggml_add(ctx, ggml_mul_mat(ctx, ly.ca_out_w, ca_out),
                              ly.ca_out_b);
            x = ggml_add(ctx, x, ca_out);
            sam3_name_tensorf(x, "phase7_mem_attn_layer%d_after_ca", l);
        }

        // ── FFN ───────────────────────────────────────────────────────────
        {
            auto* x_norm = sam3_layer_norm(ctx, x, ly.norm3_w, ly.norm3_b);
            auto* ffn = ggml_add(ctx, ggml_mul_mat(ctx, ly.ffn_fc1_w, x_norm),
                                 ly.ffn_fc1_b);
            ffn = ggml_relu(ctx, ffn);
            ffn = ggml_add(ctx, ggml_mul_mat(ctx, ly.ffn_fc2_w, ffn),
                           ly.ffn_fc2_b);
            x = ggml_add(ctx, x, ffn);
            sam3_name_tensorf(x, "phase7_mem_attn_layer%d_after_ffn", l);
        }
    }

    // Final norm
    auto* norm_w = model.tensors.at("mem_attn.norm.weight");
    auto* norm_b = model.tensors.at("mem_attn.norm.bias");
    x = sam3_layer_norm(ctx, x, norm_w, norm_b);
    ggml_set_name(x, "phase7_mem_attn_output");

    return x;  // [D, N, 1]
}

/*****************************************************************************
** Object pointer extraction (Phase 7, Step 7.3)
*****************************************************************************/

// Extract object pointer from SAM output token via 3-layer MLP (CPU-side).
static void sam3_extract_obj_ptr_cpu(const sam3_model& model,
                                     const float* sam_token_data,  // [D]
                                     float obj_score,
                                     float* out_ptr)  // [D]
{
    const auto& hp = model.hparams;
    const int D = hp.neck_dim;

    // SAM2 with fixed_no_obj_ptr: blend projected ptr with no_obj_ptr
    // based on presence score λ.
    // SAM3 / SAM2 without fixed_no_obj_ptr: binary threshold.
    if (hp.is_sam2() && hp.fixed_no_obj_ptr) {
        // λ = (obj_score > 0) ? 1.0 : 0.0  (hard threshold, not sigmoid)
        float lambda = (obj_score > 0.0f) ? 1.0f : 0.0f;

        // Project token through MLP
        std::vector<float> h(D), tmp(D);
        std::copy(sam_token_data, sam_token_data + D, h.data());
        for (int j = 0; j < 3; ++j) {
            auto* w = model.obj_ptr_proj_w[j];
            auto* b = model.obj_ptr_proj_b[j];
            int nel_w = (int)(w->ne[0] * w->ne[1]);
            std::vector<float> w_data(nel_w), b_data(D);
            sam3_read_f32(w, w_data.data(), nel_w);
            sam3_read_f32(b, b_data.data(), D);
            for (int o = 0; o < D; ++o) {
                float sum = b_data[o];
                for (int i = 0; i < D; ++i) sum += w_data[o * D + i] * h[i];
                tmp[o] = (j < 2) ? std::max(0.0f, sum) : sum;
            }
            std::swap(h, tmp);
        }

        // Blend: obj_ptr = λ * projected + (1-λ) * no_obj_ptr
        std::vector<float> no_ptr(D);
        ggml_backend_tensor_get(model.no_obj_ptr, no_ptr.data(), 0,
                                D * sizeof(float));
        for (int i = 0; i < D; ++i)
            out_ptr[i] = lambda * h[i] + (1.0f - lambda) * no_ptr[i];
        return;
    }

    // SAM3 / default path: binary threshold
    if (obj_score <= 0.0f) {
        ggml_backend_tensor_get(model.no_obj_ptr, out_ptr, 0,
                                D * sizeof(float));
        return;
    }

    std::vector<float> h(D), tmp(D);
    std::copy(sam_token_data, sam_token_data + D, h.data());

    for (int j = 0; j < 3; ++j) {
        auto* w = model.obj_ptr_proj_w[j];
        auto* b = model.obj_ptr_proj_b[j];

        int nel_w = (int)(w->ne[0] * w->ne[1]);
        std::vector<float> w_data(nel_w);
        sam3_read_f32(w, w_data.data(), nel_w);

        std::vector<float> b_data(D);
        sam3_read_f32(b, b_data.data(), D);

        for (int o = 0; o < D; ++o) {
            float sum = b_data[o];
            for (int i = 0; i < D; ++i) {
                sum += w_data[o * D + i] * h[i];
            }
            tmp[o] = (j < 2) ? std::max(0.0f, sum) : sum;
        }
        std::swap(h, tmp);
    }
    std::copy(h.begin(), h.end(), out_ptr);
}

/*****************************************************************************
** Tracker infrastructure (Phase 7, Step 7.4)
*****************************************************************************/

// Select memory frames for propagation (most recent + evenly spaced).
static std::vector<int> sam3_select_memory_frames(
        const std::vector<sam3_memory_slot>& bank, int max_slots) {
    if ((int)bank.size() <= max_slots) {
        std::vector<int> all(bank.size());
        for (int i = 0; i < (int)bank.size(); ++i) all[i] = i;
        return all;
    }
    std::vector<int> selected;
    selected.push_back(0);
    selected.push_back((int)bank.size() - 1);
    int remaining = max_slots - 2;
    if (remaining > 0) {
        float step = (float)(bank.size() - 2) / (remaining + 1);
        for (int i = 0; i < remaining; ++i) {
            int idx = 1 + (int)((i + 1) * step);
            idx = std::min(idx, (int)bank.size() - 2);
            selected.push_back(idx);
        }
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()),
                   selected.end());
    return selected;
}

// Compute mask IoU between two binary masks.
static float sam3_mask_iou(const uint8_t* a, const uint8_t* b, int n) {
    int inter = 0, uni = 0;
    for (int i = 0; i < n; ++i) {
        bool va = a[i] > 127;
        bool vb = b[i] > 127;
        if (va && vb) ++inter;
        if (va || vb) ++uni;
    }
    return (uni > 0) ? (float)inter / uni : 0.0f;
}

/*****************************************************************************
** Post-processing: hole filling and sprinkle removal (Phase 7, Step 7.8)
*****************************************************************************/

// Fill small holes in a binary mask using BFS connected components.
static void sam3_fill_holes(uint8_t* mask, int w, int h, int area_threshold) {
    const int n = w * h;
    std::vector<int> labels(n, -1);
    int next_label = 0;
    std::vector<int> component_sizes;

    for (int i = 0; i < n; ++i) {
        if (mask[i] > 127 || labels[i] >= 0) continue;
        int label = next_label++;
        component_sizes.push_back(0);
        std::vector<int> queue;
        queue.push_back(i);
        labels[i] = label;
        int head = 0;
        bool touches_border = false;
        while (head < (int)queue.size()) {
            int p = queue[head++];
            component_sizes[label]++;
            int px = p % w, py = p / w;
            if (px == 0 || px == w - 1 || py == 0 || py == h - 1)
                touches_border = true;
            int dx[] = {-1, 1, 0, 0};
            int dy[] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                int nx2 = px + dx[d], ny2 = py + dy[d];
                if (nx2 < 0 || nx2 >= w || ny2 < 0 || ny2 >= h) continue;
                int ni = ny2 * w + nx2;
                if (mask[ni] <= 127 && labels[ni] < 0) {
                    labels[ni] = label;
                    queue.push_back(ni);
                }
            }
        }
        if (touches_border) component_sizes[label] = area_threshold + 1;
    }
    for (int i = 0; i < n; ++i) {
        if (mask[i] <= 127 && labels[i] >= 0 &&
            component_sizes[labels[i]] <= area_threshold) {
            mask[i] = 255;
        }
    }
}

// Remove small foreground sprinkles.
static void sam3_remove_sprinkles(uint8_t* mask,
                                  int w,
                                  int h,
                                  int area_threshold) {
    const int n = w * h;
    std::vector<int> labels(n, -1);
    int next_label = 0;
    std::vector<int> component_sizes;

    for (int i = 0; i < n; ++i) {
        if (mask[i] <= 127 || labels[i] >= 0) continue;
        int label = next_label++;
        component_sizes.push_back(0);
        std::vector<int> queue;
        queue.push_back(i);
        labels[i] = label;
        int head = 0;
        while (head < (int)queue.size()) {
            int p = queue[head++];
            component_sizes[label]++;
            int px = p % w, py = p / w;
            int dx[] = {-1, 1, 0, 0};
            int dy[] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                int nx2 = px + dx[d], ny2 = py + dy[d];
                if (nx2 < 0 || nx2 >= w || ny2 < 0 || ny2 >= h) continue;
                int ni = ny2 * w + nx2;
                if (mask[ni] > 127 && labels[ni] < 0) {
                    labels[ni] = label;
                    queue.push_back(ni);
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        if (mask[i] > 127 && labels[i] >= 0 &&
            component_sizes[labels[i]] <= area_threshold) {
            mask[i] = 0;
        }
    }
}

// Resolve overlapping masks: higher-scoring instances take priority.
static void sam3_resolve_overlaps(std::vector<sam3_detection>& dets) {
    if (dets.size() <= 1) return;
    const int w = dets[0].mask.width;
    const int h = dets[0].mask.height;
    if (w == 0 || h == 0) return;
    std::sort(dets.begin(), dets.end(),
              [](const sam3_detection& a, const sam3_detection& b) {
                  return a.score > b.score;
              });
    const int n = w * h;
    for (int i = 0; i < n; ++i) {
        bool claimed = false;
        for (auto& det : dets) {
            if (det.mask.data.empty()) continue;
            if (claimed) {
                det.mask.data[i] = 0;
            } else if (det.mask.data[i] > 127) {
                claimed = true;
            }
        }
    }
}

/*****************************************************************************
** Post-processing: NMS, bilinear interpolation, mask binarization
*****************************************************************************/

// Compute IoU between two boxes [x0, y0, x1, y1].
static float sam3_box_iou(const sam3_box& a, const sam3_box& b) {
    float x0 = std::max(a.x0, b.x0);
    float y0 = std::max(a.y0, b.y0);
    float x1 = std::min(a.x1, b.x1);
    float y1 = std::min(a.y1, b.y1);
    float inter = std::max(0.0f, x1 - x0) * std::max(0.0f, y1 - y0);
    float area_a = (a.x1 - a.x0) * (a.y1 - a.y0);
    float area_b = (b.x1 - b.x0) * (b.y1 - b.y0);
    float uni = area_a + area_b - inter;
    return (uni > 0.0f) ? inter / uni : 0.0f;
}

// Decoder tensors can contain NaN/Inf when a backend kernel or quantized
// weight overflows.  Letting those values reach sigmoid, resize, NMS, or the
// UI turns a numerical failure into a silently empty mask.  Keep the check in
// the common post-processing path so every backend observes the same contract.
static bool sam3_finite(float v) { return std::isfinite(v); }

static bool sam3_finite_box(const sam3_box& box) {
    return sam3_finite(box.x0) && sam3_finite(box.y0) && sam3_finite(box.x1) &&
           sam3_finite(box.y1);
}

static bool sam3_finite_values(const float* values, size_t count) {
    if (!values) return false;
    for (size_t i = 0; i < count; ++i)
        if (!sam3_finite(values[i])) return false;
    return true;
}

static float sam3_sigmoid_finite(float logit) {
    if (!sam3_finite(logit)) return std::numeric_limits<float>::quiet_NaN();
    // Avoid exp overflow while preserving the exact sigmoid value in the
    // numerically relevant range.
    if (logit >= 0.0f) {
        const float z = expf(-logit);
        return 1.0f / (1.0f + z);
    }
    const float z = expf(logit);
    return z / (1.0f + z);
}

// Non-maximum suppression on detections, sorted by score descending.
// Returns indices of kept detections.
static std::vector<int> sam3_nms(const std::vector<sam3_detection>& dets,
                                 float iou_thresh) {
    // Sort indices by score descending
    std::vector<int> indices(dets.size());
    for (int i = 0; i < (int)dets.size(); ++i) indices[i] = i;
    std::sort(indices.begin(), indices.end(),
              [&](int a, int b) { return dets[a].score > dets[b].score; });

    std::vector<bool> suppressed(dets.size(), false);
    std::vector<int> keep;

    for (int idx : indices) {
        if (suppressed[idx]) continue;
        keep.push_back(idx);
        for (int j : indices) {
            if (suppressed[j] || j == idx) continue;
            if (sam3_box_iou(dets[idx].box, dets[j].box) > iou_thresh) {
                suppressed[j] = true;
            }
        }
    }

    return keep;
}

// Bilinear interpolation of a flat mask [H_in * W_in] to [H_out * W_out].
// Uses double for coordinate math to match PyTorch F.interpolate precision.
static std::vector<float> sam3_bilinear_interpolate(
        const float* src, int src_w, int src_h, int dst_w, int dst_h) {
    std::vector<float> dst(dst_w * dst_h);
    const double sx = (double)src_w / dst_w;
    const double sy = (double)src_h / dst_h;

    for (int y = 0; y < dst_h; ++y) {
        double fy = (y + 0.5) * sy - 0.5;
        fy = std::max(0.0, std::min(fy, (double)(src_h - 1)));
        const int y0 = std::min((int)fy, src_h - 2);
        const int y1 = y0 + 1;
        const float wy = (float)(fy - y0);

        for (int x = 0; x < dst_w; ++x) {
            double fx = (x + 0.5) * sx - 0.5;
            fx = std::max(0.0, std::min(fx, (double)(src_w - 1)));
            const int x0 = std::min((int)fx, src_w - 2);
            const int x1 = x0 + 1;
            const float wx = (float)(fx - x0);

            float v = (1 - wy) * ((1 - wx) * src[y0 * src_w + x0] +
                                  wx * src[y0 * src_w + x1]) +
                      wy * ((1 - wx) * src[y1 * src_w + x0] +
                            wx * src[y1 * src_w + x1]);
            dst[y * dst_w + x] = v;
        }
    }
    return dst;
}

// Keep automatic-mask candidates compressed until both NMS passes finish.
// At 32x32 points, retaining three full-size masks per point is unbounded
// relative to the decoder's working set. Runs use the source's row-major order.
struct sam3_amg_candidate {
    std::vector<uint32_t> runs;
    sam3_box box;
    float score;
    float priority;
};

static sam3_amg_candidate sam3_amg_pack(const std::vector<uint8_t>& mask,
                                        int width,
                                        int height,
                                        float score) {
    sam3_amg_candidate candidate{
            {}, {float(width), float(height), -1, -1}, score, score};
    bool foreground = false;
    uint32_t run = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        const bool value = mask[i] != 0;
        if (value != foreground) {
            candidate.runs.push_back(run);
            run = 0;
            foreground = value;
        }
        ++run;
        if (value) {
            const float x = float(i % width), y = float(i / width);
            candidate.box.x0 = std::min(candidate.box.x0, x);
            candidate.box.y0 = std::min(candidate.box.y0, y);
            candidate.box.x1 = std::max(candidate.box.x1, x);
            candidate.box.y1 = std::max(candidate.box.y1, y);
        }
    }
    candidate.runs.push_back(run);
    return candidate;
}

static std::vector<uint8_t> sam3_amg_unpack(const sam3_amg_candidate& mask) {
    std::vector<uint8_t> pixels;
    bool foreground = false;
    for (uint32_t run : mask.runs) {
        pixels.insert(pixels.end(), run, foreground ? 255 : 0);
        foreground = !foreground;
    }
    return pixels;
}

static bool sam3_amg_remove_regions(std::vector<uint8_t>& mask,
                                    int width,
                                    int height,
                                    int area,
                                    bool holes) {
    std::vector<int> labels(mask.size(), -1), sizes;
    std::vector<size_t> queue;
    for (size_t seed = 0; seed < mask.size(); ++seed) {
        if (labels[seed] >= 0 || (mask[seed] != 0) == holes) continue;
        const int label = int(sizes.size());
        labels[seed] = label;
        queue.assign(1, seed);
        for (size_t head = 0; head < queue.size(); ++head) {
            const int x = int(queue[head] % width);
            const int y = int(queue[head] / width);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height)
                        continue;
                    const size_t next = size_t(ny) * width + nx;
                    if (labels[next] < 0 && (mask[next] != 0) != holes) {
                        labels[next] = label;
                        queue.push_back(next);
                    }
                }
            }
        }
        sizes.push_back(int(queue.size()));
    }
    if (sizes.empty() || std::none_of(sizes.begin(), sizes.end(),
                                      [area](int size) { return size < area; }))
        return false;
    const int largest =
            int(std::max_element(sizes.begin(), sizes.end()) - sizes.begin());
    const bool all_small = sizes[largest] < area;
    for (size_t i = 0; i < mask.size(); ++i) {
        const int label = labels[i];
        if (label < 0 || sizes[label] >= area) continue;
        // The source preserves the first largest island if all are small.
        if (holes || !all_small || label != largest) mask[i] = holes ? 255 : 0;
    }
    return true;
}

static std::vector<sam3_amg_candidate> sam3_amg_nms(
        std::vector<sam3_amg_candidate> candidates, float threshold) {
    std::stable_sort(
            candidates.begin(), candidates.end(),
            [](const sam3_amg_candidate& a, const sam3_amg_candidate& b) {
                return a.priority > b.priority;
            });
    std::vector<sam3_amg_candidate> kept;
    // O(K^2) preserves the official greedy, stable score ordering; changing
    // it to per-point suppression changes which later masks survive.
    for (auto& candidate : candidates) {
        if (aicore_cancel_requested()) return {};
        if (std::none_of(kept.begin(), kept.end(), [&](const auto& other) {
                return sam3_box_iou(candidate.box, other.box) > threshold;
            }))
            kept.push_back(std::move(candidate));
    }
    return kept;
}

static bool sam3_amg_collect(sam3_detection& detection,
                             int width,
                             int height,
                             int mask_size,
                             const aicore_sam3_amg_options& options,
                             std::vector<sam3_amg_candidate>& candidates) {
    if (options.pred_iou_threshold > 0 &&
        detection.iou_score <= options.pred_iou_threshold)
        return true;
    if (detection.mask_logits.size() != size_t(mask_size) * mask_size)
        return false;
    const auto logits = sam3_bilinear_interpolate(
            detection.mask_logits.data(), mask_size, mask_size, width, height);
    size_t high = 0, low = 0;
    for (float value : logits) {
        high += value > options.mask_threshold + options.stability_offset;
        low += value > options.mask_threshold - options.stability_offset;
    }
    const double stability = low ? double(high) / low : 0;
    if (options.stability_threshold > 0 &&
        stability < options.stability_threshold)
        return true;
    std::vector<uint8_t> mask(logits.size());
    for (size_t i = 0; i < logits.size(); ++i)
        mask[i] = logits[i] > options.mask_threshold ? 255 : 0;
    auto candidate = sam3_amg_pack(mask, width, height, detection.iou_score);
    if (candidate.box.x1 >= 0) candidates.push_back(std::move(candidate));
    return true;
}

bool sam3_generate_masks(sam3_state& state,
                         const sam3_model& model,
                         const aicore_sam3_amg_options& options,
                         sam3_result& result) {
    result.detections.clear();
    const int width = state.orig_width, height = state.orig_height;
    std::vector<sam3_amg_candidate> candidates;
    for (int y = 0; y < options.points_per_side; ++y) {
        for (int x = 0; x < options.points_per_side; ++x) {
            if (aicore_cancel_requested()) return false;
            sam3_pvs_params prompt;
            prompt.multimask = true;
            prompt.pos_points.push_back(
                    {float((x + .5) / options.points_per_side * width),
                     float((y + .5) / options.points_per_side * height)});
            auto decoded = sam3_segment_pvs(state, model, prompt);
            if (decoded.detections.empty()) return false;
            for (auto& detection : decoded.detections) {
                if (!sam3_amg_collect(
                            detection, width, height,
                            sam3_eff_feat_size(state, model.hparams) * 4,
                            options, candidates))
                    return false;
            }
        }
    }
    candidates = sam3_amg_nms(std::move(candidates), options.box_nms_threshold);
    if (options.min_region_area > 0) {
        for (auto& candidate : candidates) {
            if (aicore_cancel_requested()) return false;
            auto mask = sam3_amg_unpack(candidate);
            const bool holes = sam3_amg_remove_regions(
                    mask, width, height, options.min_region_area, true);
            const bool islands = sam3_amg_remove_regions(
                    mask, width, height, options.min_region_area, false);
            const float score = candidate.score;
            candidate = sam3_amg_pack(mask, width, height, score);
            candidate.priority = holes || islands ? 0.f : 1.f;
        }
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                        [](const auto& candidate) {
                                            return candidate.box.x1 < 0;
                                        }),
                         candidates.end());
        candidates =
                sam3_amg_nms(std::move(candidates), options.box_nms_threshold);
    }
    if (aicore_cancel_requested()) return false;
    for (const auto& candidate : candidates) {
        sam3_detection detection;
        detection.box = candidate.box;
        detection.score = detection.iou_score = candidate.score;
        detection.mask.width = width;
        detection.mask.height = height;
        detection.mask.iou_score = candidate.score;
        detection.mask.data = sam3_amg_unpack(candidate);
        result.detections.push_back(std::move(detection));
    }
    return true;
}

// Convert (cx, cy, w, h) in [0,1] to (x0, y0, x1, y1) in pixel coordinates.
static sam3_box sam3_cxcywh_to_xyxy(
        float cx, float cy, float w, float h, int img_w, int img_h) {
    sam3_box box;
    box.x0 = (cx - w * 0.5f) * img_w;
    box.y0 = (cy - h * 0.5f) * img_h;
    box.x1 = (cx + w * 0.5f) * img_w;
    box.y1 = (cy + h * 0.5f) * img_h;
    return box;
}

/*****************************************************************************
** Image segmentation — PCS (text-prompted)
*****************************************************************************/

sam3_result sam3_segment_pcs(sam3_state& state,
                             const sam3_model& model,
                             const sam3_pcs_params& params) {
    sam3_probe_backend_scope scope(model);
    if (model.hparams.visual_only || model.hparams.is_sam2()) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: ERROR: PCS not available on %s model\n", __func__,
                         model.hparams.is_sam2() ? "SAM2" : "visual-only");
        return sam3_result{};
    }

#if SAM3_LOG_LEVEL >= 1
    auto t_start = std::chrono::high_resolution_clock::now();
#endif
    const auto& hp = model.hparams;
    const int D = hp.neck_dim;           // 256
    const int H = hp.n_img_embd();       // 72
    const int L = hp.text_ctx_len;       // 32
    const int NQ = hp.ddec_num_queries;  // 200
    const int N_spatial = H * H;         // 5184
    sam3_result result;

    // ── Check that image has been encoded ────────────────────────────────
    if (!state.neck_det[0]) {
        AICORE_LOG_PRINT(
                "[sam3] ",
                "%s: image not encoded — call sam3_encode_image first\n",
                __func__);
        return result;
    }
    if (!sam3_ensure_neck_pe(state, model)) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: failed to initialize detector positional encodings\n",
                __func__);
        return result;
    }

    // ── Tokenize text prompt ─────────────────────────────────────────────
    auto token_ids =
            sam3_tokenize(const_cast<sam3_bpe_tokenizer&>(model.tokenizer),
                          params.text_prompt, L);
    if (token_ids.empty()) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to tokenize text prompt\n",
                         __func__);
        return result;
    }

    // ── Helper: run a sub-graph with its own context and allocator ──────
    // Each stage below follows this exact pattern:
    //   1. Create fresh ggml_context + graph + allocator
    //   2. Create INPUT tensors (ggml_set_input)
    //   3. Build the computation graph
    //   4. Mark outputs (ggml_set_output)
    //   5. Allocate → set input data → compute → read output data
    //   6. Free allocator + context
    // This ensures ZERO buffer sharing between stages.

    // ── Pre-compute shared CPU data used by multiple stages ─────────────
    const int n_boxes =
            (int)(params.pos_exemplars.size() + params.neg_exemplars.size());
    const int N_geo = n_boxes + 1;  // +1 for CLS
    const int T = L + N_geo;        // total prompt tokens (text + geometry)

    // Read image features and PE from state into CPU buffers (used by multiple
    // stages)
    std::vector<float> img_feats_cpu(D * N_spatial);
    std::vector<float> img_pe_cpu(D * N_spatial);
    ggml_backend_tensor_get(state.neck_det[2], img_feats_cpu.data(), 0,
                            D * N_spatial * sizeof(float));
    ggml_backend_tensor_get(state.neck_det_pe[2], img_pe_cpu.data(), 0,
                            D * N_spatial * sizeof(float));

    // Pre-compute constant input vectors
    std::vector<float> sine_dim_t_cpu(64);
    for (int i = 0; i < 64; ++i)
        sine_dim_t_cpu[i] =
                2.0f * (float)M_PI / powf(10000.0f, 2.0f * (float)i / 128.0f);

    std::vector<float> rpb_coords_cpu(H);
    for (int i = 0; i < H; ++i) rpb_coords_cpu[i] = (float)i / (float)H;

    // Build combined attention bias for the prompt: [T] = [L + N_geo]
    // 0.0 for valid tokens, -1e9 for padding text tokens, 0.0 for geo tokens
    std::vector<float> combined_bias_cpu(T);
    for (int i = 0; i < L; ++i)
        combined_bias_cpu[i] = (token_ids[i] != 0) ? 0.0f : -1.0e9f;
    for (int i = 0; i < N_geo; ++i) combined_bias_cpu[L + i] = 0.0f;

    // Build text validity mask for DotProductScoring: [T]
    int n_valid_tokens = 0;
    for (int i = 0; i < L; ++i)
        if (token_ids[i] != 0) ++n_valid_tokens;
    n_valid_tokens += N_geo;
    if (n_valid_tokens == 0) n_valid_tokens = 1;
    float tvm_scale = (float)T / (float)n_valid_tokens;
    std::vector<float> text_valid_mask_cpu(T);
    for (int i = 0; i < L; ++i)
        text_valid_mask_cpu[i] = (token_ids[i] != 0) ? tvm_scale : 0.0f;
    for (int i = 0; i < N_geo; ++i) text_valid_mask_cpu[L + i] = tvm_scale;

    /*
    ** ── SUB-GRAPH 1: Text Encoder ────────────────────────────────────
    */
    std::vector<float> text_feats_cpu(D * L);
    {
        const size_t sz =
                ggml_tensor_overhead() * 16384 + ggml_graph_overhead() * 2;
        struct ggml_init_params gp = {sz, nullptr, true};
        auto* ctx = ggml_init(gp);

        auto* inp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
        ggml_set_name(inp, "text_token_ids");
        ggml_set_input(inp);

        auto* out = sam3_build_text_encoder_graph(ctx, inp, model);
        ggml_set_output(out);

        auto* graph = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(graph, out);
        // Text projections must preserve F32 operands through every GEMM.
        sam_source_precision(ctx, graph);

        auto* causal = ggml_get_tensor(ctx, "causal_mask");
        auto* alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(alloc, graph) ||
            !ggml_gallocr_alloc_graph(alloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: text encoder alloc failed\n",
                             __func__);
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }

        if (inp->buffer) {
            ggml_backend_tensor_set(inp, token_ids.data(), 0,
                                    L * sizeof(int32_t));
        } else {
            AICORE_LOG_ERROR(
                    "[sam3] ",
                    "%s: ERROR: text encoder input tensor has no buffer!\n",
                    __func__);
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }
        if (causal && causal->buffer) {
            std::vector<ggml_fp16_t> cm(L * L);
            sam3_fill_causal_mask(cm.data(), L);
            ggml_backend_tensor_set(causal, cm.data(), 0,
                                    L * L * sizeof(ggml_fp16_t));
        }

        if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }
        ggml_backend_tensor_get(out, text_feats_cpu.data(), 0,
                                D * L * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    /*
    ** ── SUB-GRAPH 2: Geometry Encoder ────────────────────────────────
    */
    std::vector<float> geo_feats_cpu(D * N_geo);
    {
        const size_t sz =
                ggml_tensor_overhead() * 4096 + ggml_graph_overhead() * 2;
        struct ggml_init_params gp = {sz, nullptr, true};
        auto* ctx = ggml_init(gp);

        auto* g_img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_spatial, 1);
        ggml_set_name(g_img, "geo_img");
        ggml_set_input(g_img);
        auto* g_pe = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_spatial, 1);
        ggml_set_name(g_pe, "geo_pe");
        ggml_set_input(g_pe);

        sam3_geom_inputs geom_inputs;
        auto gr = sam3_build_geom_enc_graph(ctx, model, params, g_img, g_pe,
                                            state.orig_width, state.orig_height,
                                            geom_inputs);
        ggml_set_output(gr.geo_feats);

        auto* graph = ggml_new_graph_custom(ctx, 4096, false);
        ggml_build_forward_expand(graph, gr.geo_feats);
        if (sam3_backend_is_cuda() && model.weight_type == GGML_TYPE_F32) {
            // ONNX GEMM uses NN cuBLAS reduction; batched attention retains
            // its separate layout and arithmetic contract.
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto* node = ggml_graph_node(graph, i);
                if (node->op != GGML_OP_MUL_MAT) continue;
                if (ggml_mul_mat_get_hint(node) == GGML_HINT_SERIAL_F32)
                    continue;
                const auto* a = node->src[0];
                const auto* b = node->src[1];
                if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                    a->ne[2] == 1 && a->ne[3] == 1 && b->ne[2] == 1 &&
                    b->ne[3] == 1) {
                    ggml_prec_set_acc(node, GGML_PREC_F32);
                    ggml_mul_mat_set_hint(node, GGML_HINT_ONNX_F32);
                }
            }
        }

        auto* alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(alloc, graph) ||
            !ggml_gallocr_alloc_graph(alloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: geometry encoder alloc failed\n",
                             __func__);
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }

        ggml_backend_tensor_set(g_img, img_feats_cpu.data(), 0,
                                D * N_spatial * sizeof(float));
        ggml_backend_tensor_set(g_pe, img_pe_cpu.data(), 0,
                                D * N_spatial * sizeof(float));

        for (const auto& item : geom_inputs.floats)
            ggml_backend_tensor_set(item.first, item.second.data(), 0,
                                    item.second.size() * sizeof(float));
        for (const auto& item : geom_inputs.integers)
            ggml_backend_tensor_set(item.first, item.second.data(), 0,
                                    item.second.size() * sizeof(int32_t));

        if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }
        ggml_backend_tensor_get(gr.geo_feats, geo_feats_cpu.data(), 0,
                                D * N_geo * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    // Build combined prompt on CPU: [text_feats, geo_feats] → [D * T]
    std::vector<float> combined_prompt_cpu(D * T);
    memcpy(combined_prompt_cpu.data(), text_feats_cpu.data(),
           D * L * sizeof(float));
    memcpy(combined_prompt_cpu.data() + D * L, geo_feats_cpu.data(),
           D * N_geo * sizeof(float));

    /*
    ** ── SUB-GRAPH 3: Fusion Encoder ──────────────────────────────────
    */
    std::vector<float> fenc_output_cpu(D * N_spatial);
    {
        const size_t sz =
                ggml_tensor_overhead() * 16384 + ggml_graph_overhead() * 2;
        struct ggml_init_params gp = {sz, nullptr, true};
        auto* ctx = ggml_init(gp);

        auto* img = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_spatial, 1);
        ggml_set_name(img, "fenc_img");
        ggml_set_input(img);
        auto* pe = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_spatial, 1);
        ggml_set_name(pe, "fenc_pe");
        ggml_set_input(pe);
        auto* prompt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, T, 1);
        ggml_set_name(prompt, "fenc_prompt");
        ggml_set_input(prompt);
        auto* bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, 1, 1);
        ggml_set_name(bias, "fenc_bias");
        ggml_set_input(bias);

        auto* out = sam3_build_fenc_graph(ctx, model, img, prompt, pe, bias);
        ggml_set_output(out);

        auto* graph = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(graph, out);

        auto* alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(alloc, graph) ||
            !ggml_gallocr_alloc_graph(alloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: fusion encoder alloc failed\n",
                             __func__);
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }

        ggml_backend_tensor_set(img, img_feats_cpu.data(), 0,
                                D * N_spatial * sizeof(float));
        ggml_backend_tensor_set(pe, img_pe_cpu.data(), 0,
                                D * N_spatial * sizeof(float));
        ggml_backend_tensor_set(prompt, combined_prompt_cpu.data(), 0,
                                D * T * sizeof(float));
        ggml_backend_tensor_set(bias, combined_bias_cpu.data(), 0,
                                T * sizeof(float));

        if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }
        ggml_backend_tensor_get(out, fenc_output_cpu.data(), 0,
                                D * N_spatial * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    /*
    ** ── SUB-GRAPH 4: DETR Decoder + Scoring ──────────────────────────
    */
    std::vector<float> scores_data(NQ);
    std::vector<float> boxes_data(4 * NQ);
    std::vector<float> queries_data(D * (NQ + 1));  // 201 = NQ + presence token
    float presence_logit = 0.0f;
    {
        const size_t sz =
                ggml_tensor_overhead() * 32768 + ggml_graph_overhead() * 2;
        struct ggml_init_params gp = {sz, nullptr, true};
        auto* ctx = ggml_init(gp);

        auto* enc = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_spatial, 1);
        ggml_set_name(enc, "ddec_enc");
        ggml_set_input(enc);
        auto* pe = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_spatial, 1);
        ggml_set_name(pe, "ddec_pe");
        ggml_set_input(pe);
        auto* txt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, T, 1);
        ggml_set_name(txt, "ddec_text");
        ggml_set_input(txt);
        auto* sdt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 64);
        ggml_set_name(sdt, "sine_dim_t");
        ggml_set_input(sdt);
        auto* rpb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_set_name(rpb, "rpb_coords");
        ggml_set_input(rpb);
        auto* tab = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, 1, 1);
        ggml_set_name(tab, "text_attn_bias");
        ggml_set_input(tab);
        auto* tvm = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, 1, 1);
        ggml_set_name(tvm, "text_valid_mask");
        ggml_set_input(tvm);

        auto dout = sam3_build_ddec_graph(ctx, model, enc, pe, txt, sdt, rpb,
                                          tab, tvm);
        ggml_set_output(dout.class_scores);
        ggml_set_output(dout.pred_boxes);
        ggml_set_output(dout.presence_score);
        ggml_set_output(dout.queries);

        auto* graph = ggml_new_graph_custom(ctx, 65536, false);
        ggml_build_forward_expand(graph, dout.class_scores);
        ggml_build_forward_expand(graph, dout.pred_boxes);
        ggml_build_forward_expand(graph, dout.presence_score);
        ggml_build_forward_expand(graph, dout.queries);

        auto* alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(alloc, graph) ||
            !ggml_gallocr_alloc_graph(alloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: DETR decoder alloc failed\n",
                             __func__);
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }

        ggml_backend_tensor_set(enc, fenc_output_cpu.data(), 0,
                                D * N_spatial * sizeof(float));
        ggml_backend_tensor_set(pe, img_pe_cpu.data(), 0,
                                D * N_spatial * sizeof(float));
        ggml_backend_tensor_set(txt, combined_prompt_cpu.data(), 0,
                                D * T * sizeof(float));
        ggml_backend_tensor_set(sdt, sine_dim_t_cpu.data(), 0,
                                64 * sizeof(float));
        ggml_backend_tensor_set(rpb, rpb_coords_cpu.data(), 0,
                                H * sizeof(float));
        ggml_backend_tensor_set(tab, combined_bias_cpu.data(), 0,
                                T * sizeof(float));
        ggml_backend_tensor_set(tvm, text_valid_mask_cpu.data(), 0,
                                T * sizeof(float));

        // Presence token position encoding: zeros
        auto* qpos = ggml_get_tensor(ctx, "ddec_query_pos_pres");
        if (qpos) {
            std::vector<float> z(D, 0.0f);
            ggml_backend_tensor_set(qpos, z.data(), 0, D * sizeof(float));
        }
        auto* rpbz = ggml_get_tensor(ctx, "rpb_pres_zeros");
        if (rpbz) {
            int n = (int)(rpbz->ne[0] * rpbz->ne[1] * rpbz->ne[2] *
                          rpbz->ne[3]);
            std::vector<float> z(n, 0.0f);
            ggml_backend_tensor_set(rpbz, z.data(), 0, n * sizeof(float));
        }

        if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }

        ggml_backend_tensor_get(dout.class_scores, scores_data.data(), 0,
                                NQ * sizeof(float));
        ggml_backend_tensor_get(dout.pred_boxes, boxes_data.data(), 0,
                                4 * NQ * sizeof(float));
        ggml_backend_tensor_get(dout.presence_score, &presence_logit, 0,
                                sizeof(float));
        ggml_backend_tensor_get(dout.queries, queries_data.data(), 0,
                                D * (NQ + 1) * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    float presence_prob = sam3_sigmoid_finite(presence_logit);
    if (!sam3_finite(presence_prob)) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: non-finite presence logit; returning no detections\n",
                __func__);
        return result;
    }

    // When the text prompt is effectively empty (only SOT+EOT framing tokens,
    // no content), the presence head has no semantic concept to evaluate and
    // defaults to a very negative logit (~-8), which multiplies all class
    // scores by ~0.0003 — effectively zeroing out every detection. This is
    // correct for "does the text concept exist?" but meaningless when there
    // is no text concept.  The presence head was designed specifically for
    // negative-phrase rejection (see SAM3 paper §3); with no phrase at all,
    // we bypass it so exemplar-only detection can work.
    const int n_text_tokens = n_valid_tokens - N_geo;
    if (n_text_tokens <= 2) {
        presence_prob = 1.0f;
    }

    SAM3_LOG(1, "%s: presence_logit=%.3f presence_prob=%.6f (text_tokens=%d)\n",
             __func__, presence_logit, presence_prob, n_text_tokens);

    /*
    ** ── SUB-GRAPH 5: Segmentation Head ───────────────────────────────
    */
    const int mask_hw = H * 4;  // 288 for SAM3
    std::vector<float> all_masks(NQ * mask_hw * mask_hw);
    {
        const size_t sz =
                ggml_tensor_overhead() * 16384 + ggml_graph_overhead() * 2;
        struct ggml_init_params gp = {sz, nullptr, true};
        auto* ctx = ggml_init(gp);

        auto* enc_h = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_spatial, 1);
        ggml_set_name(enc_h, "seg_enc");
        ggml_set_input(enc_h);

        // FPN features at 3 scales — create fresh inputs
        const int H0 = H * 4, H1 = H * 2;
        auto* fpn0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H0, H0, 1);
        ggml_set_name(fpn0, "seg_fpn0");
        ggml_set_input(fpn0);
        auto* fpn1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H1, H1, 1);
        ggml_set_name(fpn1, "seg_fpn1");
        ggml_set_input(fpn1);
        auto* fpn2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, H, 1);
        ggml_set_name(fpn2, "seg_fpn2");
        ggml_set_input(fpn2);
        struct ggml_tensor* fpn_feats[3] = {fpn0, fpn1, fpn2};

        // Object queries (skip presence token at index 0 → start at index 1)
        auto* oq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NQ, 1);
        ggml_set_name(oq, "seg_queries");
        ggml_set_input(oq);

        auto* txt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, T, 1);
        ggml_set_name(txt, "seg_text");
        ggml_set_input(txt);
        auto* tab = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, 1, 1);
        ggml_set_name(tab, "seg_bias");
        ggml_set_input(tab);

        auto* out = sam3_build_seg_head_graph(ctx, model, enc_h, fpn_feats, oq,
                                              txt, tab);
        ggml_set_output(out);

        auto* graph = ggml_new_graph_custom(ctx, 32768, false);
        ggml_build_forward_expand(graph, out);

        auto* alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(alloc, graph) ||
            !ggml_gallocr_alloc_graph(alloc, graph)) {
            AICORE_LOG_ERROR("[sam3] ", "%s: segmentation head alloc failed\n",
                             __func__);
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }

        ggml_backend_tensor_set(enc_h, fenc_output_cpu.data(), 0,
                                D * N_spatial * sizeof(float));

        // Copy FPN features from state
        {
            size_t s0 = (size_t)D * H0 * H0 * sizeof(float);
            size_t s1 = (size_t)D * H1 * H1 * sizeof(float);
            size_t s2 = (size_t)D * H * H * sizeof(float);
            std::vector<float> b0(D * H0 * H0), b1(D * H1 * H1), b2(D * H * H);
            ggml_backend_tensor_get(state.neck_det[0], b0.data(), 0, s0);
            if (fpn0->buffer) ggml_backend_tensor_set(fpn0, b0.data(), 0, s0);
            ggml_backend_tensor_get(state.neck_det[1], b1.data(), 0, s1);
            if (fpn1->buffer) ggml_backend_tensor_set(fpn1, b1.data(), 0, s1);
            ggml_backend_tensor_get(state.neck_det[2], b2.data(), 0, s2);
            if (fpn2->buffer) ggml_backend_tensor_set(fpn2, b2.data(), 0, s2);
        }

        // Object queries: extract from DETR queries (skip presence token at
        // slot 0) queries_data is flat [D * 201], presence token is at
        // positions [0..D-1] Object queries start at position [D..D*(NQ+1)-1]
        ggml_backend_tensor_set(oq, queries_data.data() + D, 0,
                                D * NQ * sizeof(float));

        ggml_backend_tensor_set(txt, combined_prompt_cpu.data(), 0,
                                D * T * sizeof(float));
        ggml_backend_tensor_set(tab, combined_bias_cpu.data(), 0,
                                T * sizeof(float));

        if (!sam3_graph_compute(model.backend, graph, state.n_threads)) {
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            return result;
        }
        ggml_backend_tensor_get(out, all_masks.data(), 0,
                                all_masks.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    /*
    ** ── Post-processing: thresholding + NMS + mask resize ────────────
    */
    std::vector<sam3_detection> dets;
    for (int q = 0; q < NQ; ++q) {
        if (!sam3_finite(scores_data[q]) ||
            !sam3_finite_values(boxes_data.data() + q * 4, 4)) {
            SAM3_LOG(1, "%s: dropping query %d with non-finite score/box\n",
                     __func__, q);
            continue;
        }
        float class_prob = sam3_sigmoid_finite(scores_data[q]);
        float score = class_prob * presence_prob;
        if (!sam3_finite(score) || score < params.score_threshold) continue;

        sam3_detection det;
        float cx = boxes_data[0 + q * 4];
        float cy = boxes_data[1 + q * 4];
        float bw = boxes_data[2 + q * 4];
        float bh = boxes_data[3 + q * 4];

        det.box = sam3_cxcywh_to_xyxy(cx, cy, bw, bh, state.orig_width,
                                      state.orig_height);
        if (!sam3_finite_box(det.box)) {
            SAM3_LOG(1, "%s: dropping query %d with non-finite box\n", __func__,
                     q);
            continue;
        }
        det.score = score;

        const float* mask_ptr = all_masks.data() + q * mask_hw * mask_hw;
        auto mask_resized =
                sam3_bilinear_interpolate(mask_ptr, mask_hw, mask_hw,
                                          state.orig_width, state.orig_height);
        if (!sam3_finite_values(mask_ptr, (size_t)mask_hw * mask_hw) ||
            !sam3_finite_values(mask_resized.data(), mask_resized.size())) {
            SAM3_LOG(1, "%s: dropping query %d with non-finite mask logits\n",
                     __func__, q);
            continue;
        }
        det.mask.width = state.orig_width;
        det.mask.height = state.orig_height;
        det.mask.data.resize(state.orig_width * state.orig_height);
        for (int i = 0; i < (int)mask_resized.size(); ++i)
            det.mask.data[i] = (mask_resized[i] > 0.0f) ? 255 : 0;
        det.mask.iou_score = score;

        dets.push_back(std::move(det));
    }

    auto keep = sam3_nms(dets, params.nms_threshold);
    // Filtering retains decoder query order, as in the source PCS output.
    std::sort(keep.begin(), keep.end());
    for (int i = 0; i < (int)keep.size(); ++i) {
        dets[keep[i]].instance_id = i + 1;
        result.detections.push_back(std::move(dets[keep[i]]));
    }

#if SAM3_LOG_LEVEL >= 1
    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms =
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
    SAM3_LOG(1, "%s: completed in %.1f ms\n", __func__, total_ms);
#endif

    return result;
}

/*****************************************************************************
** SAM attention helper (separate Q, K, V weight/bias)
*****************************************************************************/

static ggml_tensor* sam3_sam_projection(ggml_context* ctx,
                                        ggml_tensor* input,
                                        ggml_tensor* weight,
                                        ggml_tensor* bias,
                                        const sam3_model* quantized_model) {
    if (quantized_model) {
        std::string base = ggml_get_name(weight);
        base.resize(base.size() - 7);  // registered ".weight" suffix
        return samhq_projection(ctx, *quantized_model, input, base);
    }
    return ggml_add(ctx, ggml_mul_mat(ctx, weight, input), bias);
}

static struct ggml_tensor* sam3_sam_attention(
        struct ggml_context* ctx,
        struct ggml_tensor* q_in,  // [D, N_q, B]
        struct ggml_tensor* k_in,  // [D, N_kv, B]
        struct ggml_tensor* v_in,  // [D, N_kv, B]
        const sam3_sam_attn& attn,
        int n_heads,
        bool full_precision,
        const sam3_model* quantized_model = nullptr) {
    const int64_t N_q = q_in->ne[1];
    const int64_t B = q_in->ne[2];
    const int64_t N_kv = k_in->ne[1];

    // Project
    auto project = [&](ggml_tensor* input, ggml_tensor* weight,
                       ggml_tensor* bias) {
        return sam3_sam_projection(ctx, input, weight, bias, quantized_model);
    };
    auto* Q = project(q_in, attn.q_w, attn.q_b);
    auto* K = project(k_in, attn.k_w, attn.k_b);
    auto* V = project(v_in, attn.v_w, attn.v_b);

    // internal_dim = out_proj cols = attn.q_w->ne[1]
    const int64_t ID = attn.q_w->ne[1];
    const int64_t HD = ID / n_heads;

    // Reshape to multi-head: [HD, N, NH, B]
    Q = ggml_reshape_4d(ctx, Q, HD, n_heads, N_q, B);
    Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));  // [HD, N_q, NH, B]

    K = ggml_reshape_4d(ctx, K, HD, n_heads, N_kv, B);
    K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));  // [HD, N_kv, NH, B]

    V = ggml_reshape_4d(ctx, V, HD, n_heads, N_kv, B);
    V = ggml_cont(ctx, ggml_permute(ctx, V, 0, 2, 1,
                                    3));  // [HD, N_kv, NH, B] contiguous

    // Attention
    float scale = 1.0f / sqrtf((float)HD);
    ggml_tensor* out;
    if (quantized_model) {
        // Source accumulation order matters before the next dynamic
        // quantizer: a one-ULP attention change can change its integer input.
        auto* scores =
                ggml_scale(ctx, ggml_common::source_mul_mat(ctx, K, Q), scale);
        scores = ggml_map_custom1(ctx, scores, ggml_common::source_softmax,
                                  GGML_N_TASKS_MAX, nullptr);
        auto* vt = ggml_cont(ctx, ggml_permute(ctx, V, 1, 0, 2, 3));
        auto* values = ggml_common::source_mul_mat(ctx, vt, scores);
        out = ggml_cont(ctx, ggml_permute(ctx, values, 0, 2, 1, 3));
    } else {
        out = sam3_attn_ext(ctx, Q, K, V, nullptr, scale, 0.0f, 0.0f,
                            full_precision);
    }
    // out: [HD, NH, N_q, B] (flash_attn_ext swaps dims 1,2 vs input)

    // Merge heads: [ID=HD*NH, N_q, B]
    auto* merged = ggml_reshape_3d(ctx, out, ID, N_q, B);

    // Output projection
    out = project(merged, attn.out_w, attn.out_b);

    return out;
}

/*****************************************************************************
** SAM prompt encoder — graph building (Phase 6, Step 6.1)
*****************************************************************************/

// Random Fourier positional encoding for a single (x, y) coordinate
// coords_norm: normalized to [0, 1], pe_gaussian: PyTorch row-major [2, 128]
// Output: [256] = [sin(128); cos(128)]
static void sam3_pe_encode_coord(float* out,
                                 float x_norm,
                                 float y_norm,
                                 const float* pe_gauss,
                                 int num_pos_feats) {
    // Map [0,1] → [-1,1]
    float coords[2] = {2.0f * x_norm - 1.0f, 2.0f * y_norm - 1.0f};

    // coords @ pe_gaussian → [128]
    for (int i = 0; i < num_pos_feats; ++i) {
        float dot = coords[0] * pe_gauss[i] +
                    coords[1] * pe_gauss[num_pos_feats + i];
        dot *= 2.0f * (float)M_PI;
        out[i] = sinf(dot);
        out[i + num_pos_feats] = cosf(dot);
    }
}

// Read SAM prompt encoder weights from GPU and cache them in state.
// Also pre-computes the dense PE grid and no-mask tiled embedding.
// These never change between PVS calls for the same model.
static void sam3_populate_pe_cache(sam3_state& state, const sam3_model& model) {
    if (state.pe_cache_valid) return;

    const int D = model.hparams.sam_embed_dim;  // 256
    const int H = sam3_eff_feat_size(state, model.hparams);
    const int num_pos_feats = D / 2;       // 128
    const int pe_nel = 2 * num_pos_feats;  // 256
    const auto& pe = model.sam_pe;

    state.pe_gauss_cache.resize(pe_nel);
    if (pe.pe_gaussian->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(pe_nel);
        ggml_backend_tensor_get(pe.pe_gaussian, tmp.data(), 0,
                                pe_nel * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), state.pe_gauss_cache.data(), pe_nel);
    } else {
        ggml_backend_tensor_get(pe.pe_gaussian, state.pe_gauss_cache.data(), 0,
                                pe_nel * sizeof(float));
    }

    for (int i = 0; i < 4; ++i) {
        if (pe.point_embed[i]->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(D);
            ggml_backend_tensor_get(pe.point_embed[i], tmp.data(), 0,
                                    D * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(tmp.data(), state.point_emb_cache[i], D);
        } else {
            ggml_backend_tensor_get(pe.point_embed[i], state.point_emb_cache[i],
                                    0, D * sizeof(float));
        }
    }

    if (pe.not_a_point_embed->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(D);
        ggml_backend_tensor_get(pe.not_a_point_embed, tmp.data(), 0,
                                D * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), state.not_a_point_cache, D);
    } else {
        ggml_backend_tensor_get(pe.not_a_point_embed, state.not_a_point_cache,
                                0, D * sizeof(float));
    }

    if (pe.no_mask_embed->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(D);
        ggml_backend_tensor_get(pe.no_mask_embed, tmp.data(), 0,
                                D * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), state.no_mask_emb_cache, D);
    } else {
        ggml_backend_tensor_get(pe.no_mask_embed, state.no_mask_emb_cache, 0,
                                D * sizeof(float));
    }

    state.dense_pe_cache.resize(D * H * H);
    const auto dense_pe = model.tensors.find("prompt_encoder.dense_pe");
    if (dense_pe != model.tensors.end()) {
        ggml_backend_tensor_get(dense_pe->second, state.dense_pe_cache.data(),
                                0, state.dense_pe_cache.size() * sizeof(float));
    } else
        for (int row = 0; row < H; ++row) {
            for (int col = 0; col < H; ++col) {
                float x_norm = ((float)col + 0.5f) / (float)H;
                float y_norm = ((float)row + 0.5f) / (float)H;
                float pe_vec[256];
                sam3_pe_encode_coord(pe_vec, x_norm, y_norm,
                                     state.pe_gauss_cache.data(),
                                     num_pos_feats);
                for (int d = 0; d < D; ++d)
                    state.dense_pe_cache[d + col * D + row * D * H] = pe_vec[d];
            }
        }

    state.dense_nomask_cache.resize(D * H * H);
    for (int row = 0; row < H; ++row) {
        for (int col = 0; col < H; ++col) {
            for (int d = 0; d < D; ++d)
                state.dense_nomask_cache[d + col * D + row * D * H] =
                        state.no_mask_emb_cache[d];
        }
    }

    state.pe_cache_valid = true;
}

// SAM2 places box corners before points; original SAM places points first.
// Even when a box is present, keep the final padding token because boxes
// are merged into the point stream before calling PromptEncoder(points=...,
// boxes=None).
static void sam3_collect_pvs_prompt_tokens(const sam3_pvs_params& params,
                                           std::vector<float>& all_coords,
                                           std::vector<int>& all_labels,
                                           bool box_first) {
    all_coords.clear();
    all_labels.clear();

    for (const auto& pt : params.pos_points) {
        all_coords.push_back(pt.x);
        all_coords.push_back(pt.y);
        all_labels.push_back(1);
    }
    for (const auto& pt : params.neg_points) {
        all_coords.push_back(pt.x);
        all_coords.push_back(pt.y);
        all_labels.push_back(0);
    }

    if (params.use_box) {
        all_coords.push_back(params.box.x0);
        all_coords.push_back(params.box.y0);
        all_labels.push_back(2);

        all_coords.push_back(params.box.x1);
        all_coords.push_back(params.box.y1);
        all_labels.push_back(3);
    }

    if (params.use_box && box_first) {
        std::rotate(all_coords.begin(), all_coords.end() - 4, all_coords.end());
        std::rotate(all_labels.begin(), all_labels.end() - 2, all_labels.end());
    }

    all_coords.push_back(0.0f);
    all_coords.push_back(0.0f);
    all_labels.push_back(-1);
}

// Build sparse and dense embeddings from point/box prompts
// sparse_out: [D, N_pts, 1] where N_pts = n_pos + n_neg + (use_box ? 2 : 0) +
// pad dense_out:  [D, H, H, 1] (no-mask default or mask downsample)
struct sam3_pe_result {
    struct ggml_tensor* sparse;  // [D, N_pts, 1]
    struct ggml_tensor* dense;   // [D, H, H, 1]
    struct ggml_tensor*
            image_pe;  // [D, H, H, 1] — dense positional encoding grid
    int n_tokens;
};

static sam3_pe_result sam3_build_sam_pe(struct ggml_context* ctx,
                                        const sam3_pvs_params& params,
                                        int embed_dim,
                                        int feat_size,
                                        bool pad = true) {
    const int D = embed_dim;  // 256
    const int H = feat_size;  // 72

    int N_pts = (int)(params.pos_points.size() + params.neg_points.size()) +
                int(pad);
    if (params.use_box) N_pts += 2;

    auto* sparse = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_pts, 1);
    ggml_set_name(sparse, "sam_pe_sparse");
    ggml_set_input(sparse);

    auto* image_pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(image_pe, "sam_pe_image_pe");
    ggml_set_input(image_pe);

    auto* dense = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(dense, "sam_pe_dense");
    ggml_set_input(dense);

    sam3_pe_result result;
    result.sparse = sparse;
    result.dense = dense;
    result.image_pe = image_pe;
    result.n_tokens = N_pts;
    return result;
}

/*****************************************************************************
** SAM mask decoder — graph building (Phase 6, Step 6.2)
*****************************************************************************/

static ggml_tensor* sam3_sam_layer_norm(ggml_context* ctx,
                                        ggml_tensor* input,
                                        ggml_tensor* scale,
                                        ggml_tensor* bias,
                                        const sam3_model* quantized_model,
                                        bool efficientvit = false) {
    if (efficientvit) {
        auto* normalized = ggml_norm(ctx, input, 1e-6f);
        return ggml_add(ctx, ggml_mul(ctx, normalized, scale), bias);
    }
    if (quantized_model)
        return ggml_map_custom3(ctx, input, scale, bias, sam_source_normalize,
                                GGML_N_TASKS_MAX, nullptr);
    return sam3_layer_norm(ctx, input, scale, bias);
}

// TwoWayAttentionBlock forward
static void sam3_twoway_block_forward(
        struct ggml_context* ctx,
        struct ggml_tensor*& queries,  // [D, N_q, B] — modified in place
        struct ggml_tensor*& keys,     // [D, N_kv, B] — modified in place
        struct ggml_tensor* query_pe,  // [D, N_q, B]
        struct ggml_tensor* key_pe,    // [D, N_kv, B]
        const sam3_twoway_block& blk,
        int n_heads,
        bool skip_first_layer_pe,
        bool full_precision,
        const sam3_model* quantized_model = nullptr,
        bool efficientvit = false) {
    // 1. Self-attention on queries
    if (skip_first_layer_pe) {
        // Python: queries = self.self_attn(q=queries, k=queries, v=queries)
        // No residual connection when skipping first layer PE
        queries = sam3_sam_attention(ctx, queries, queries, queries,
                                     blk.self_attn, n_heads, full_precision,
                                     quantized_model);
    } else {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* attn_out =
                sam3_sam_attention(ctx, q, q, queries, blk.self_attn, n_heads,
                                   full_precision, quantized_model);
        queries = ggml_add(ctx, queries, attn_out);
    }
    queries = sam3_sam_layer_norm(ctx, queries, blk.norm1_w, blk.norm1_b,
                                  quantized_model, efficientvit);

    // 2. Cross-attention: tokens attending to image
    {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* k = ggml_add(ctx, keys, key_pe);
        auto* attn_out =
                sam3_sam_attention(ctx, q, k, keys, blk.ca_tok2img, n_heads,
                                   full_precision, quantized_model);
        queries = ggml_add(ctx, queries, attn_out);
        queries = sam3_sam_layer_norm(ctx, queries, blk.norm2_w, blk.norm2_b,
                                      quantized_model, efficientvit);
    }

    // 3. MLP on queries (ReLU activation)
    {
        auto* mlp = sam3_sam_projection(ctx, queries, blk.mlp_fc1_w,
                                        blk.mlp_fc1_b, quantized_model);
        mlp = ggml_relu(ctx, mlp);
        mlp = sam3_sam_projection(ctx, mlp, blk.mlp_fc2_w, blk.mlp_fc2_b,
                                  quantized_model);
        queries = ggml_add(ctx, queries, mlp);
        queries = sam3_sam_layer_norm(ctx, queries, blk.norm3_w, blk.norm3_b,
                                      quantized_model, efficientvit);
    }

    // 4. Cross-attention: image attending to tokens
    {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* k = ggml_add(ctx, keys, key_pe);
        // Note: q and k are swapped — image (k) attends to tokens (q)
        auto* attn_out =
                sam3_sam_attention(ctx, k, q, queries, blk.ca_img2tok, n_heads,
                                   full_precision, quantized_model);
        keys = ggml_add(ctx, keys, attn_out);
        keys = sam3_sam_layer_norm(ctx, keys, blk.norm4_w, blk.norm4_b,
                                   quantized_model, efficientvit);
    }
}

// MLP forward: N layers with ReLU (except last), optional sigmoid on last
static struct ggml_tensor* sam3_mlp_forward(
        struct ggml_context* ctx,
        struct ggml_tensor* x,
        struct ggml_tensor* const* weights,
        struct ggml_tensor* const* biases,
        int n_layers,
        bool sigmoid_output = false,
        const sam3_model* quantized_model = nullptr) {
    for (int i = 0; i < n_layers; ++i) {
        x = sam3_sam_projection(ctx, x, weights[i], biases[i], quantized_model);
        if (i < n_layers - 1) {
            x = ggml_relu(ctx, x);
        }
    }
    if (sigmoid_output) {
        x = ggml_sigmoid(ctx, x);
    }
    return x;
}

// Full SAM mask decoder graph
// Inputs:
//   image_feats:  [D, H, H, 1] — tracker neck features (scale 2 = 72×72)
//   image_pe:     [D, H, H, 1] — dense positional encoding
//   sparse_emb:   [D, N_pts, 1] — sparse prompt embeddings
//   dense_emb:    [D, H, H, 1] — dense prompt embeddings (no_mask default)
//   feat_s0:      [D, H0, H0, 1] — high-res features (scale 0 = 288×288)
//   feat_s1:      [D, H1, H1, 1] — mid-res features (scale 1 = 144×144)
// Outputs: sam3_dec_result with masks, iou_pred, obj_score, sam_token_out
struct sam3_dec_result {
    struct ggml_tensor* masks;        // [288*288, N_masks, 1]
    struct ggml_tensor* iou_pred;     // [N_masks, 1]
    struct ggml_tensor* obj_score;    // [1, 1]
    struct ggml_tensor* sam_token;    // [D, 1] — for object pointer
    struct ggml_tensor* mask_tokens;  // [D, N_masks, 1] — raw SAM mask tokens
};

// Stride-2, 2x2 transposed convolution has no overlapping output pixels.
// Express it as an F32 projection followed by spatial interleaving so SAM-HQ
// retains the source decoder weights without the legacy F16 deconv cast.
static ggml_tensor* samhq_deconv(ggml_context* ctx,
                                 ggml_tensor* input,
                                 ggml_tensor* weight,
                                 ggml_tensor* bias) {
    const int in = input->ne[0], w = input->ne[1], h = input->ne[2];
    const int out = weight->ne[2];
    auto* kernel = ggml_cont(ctx, ggml_permute(ctx, weight, 2, 3, 1, 0));
    kernel = ggml_reshape_2d(ctx, kernel, in, out * 4);
    auto* result =
            ggml_mul_mat(ctx, kernel, ggml_reshape_2d(ctx, input, in, w * h));
    ggml_prec_set_acc(result, GGML_PREC_F32);
    result = ggml_reshape_4d(ctx, result, out * 2, 2, w, h);
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
    result = ggml_reshape_3d(ctx, result, out, w * 2, h * 2);
    return ggml_add(ctx, result, bias);
}

static ggml_tensor* samhq_feature_upscale(ggml_context* ctx,
                                          const sam3_model& model,
                                          ggml_tensor* input,
                                          const std::string& base) {
    const auto& t = model.tensors;
    auto* x = samhq_deconv(ctx, input, t.at(base + ".0.weight"),
                           t.at(base + ".0.bias"));
    x = sam3_layer_norm_2d(ctx, x, t.at(base + ".1.weight"),
                           t.at(base + ".1.bias"));
    x = ggml_gelu_erf(ctx, x);
    return samhq_deconv(ctx, x, t.at(base + ".3.weight"),
                        t.at(base + ".3.bias"));
}

bool sam3_count_exemplars(sam3_state& state,
                          const sam3_model& model,
                          const std::vector<sam3_box>& boxes,
                          sam3_count_result& result,
                          aicore_pipeline_timings& timings) {
    result = {};
    timings = {};
    if (!model.hparams.is_geco() || !state.enc_fpn[0] || !state.enc_fpn[2] ||
        boxes.empty() || state.orig_width <= 0 || state.orig_height <= 0)
        return false;
    const auto start = std::chrono::steady_clock::now();
    auto elapsed = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto execution =
            aicore::runtime::lock_backend_leases({model.backend_lease});
    const double scale = 1024.0 / std::max(state.orig_width, state.orig_height);
    const size_t capacity = 8192 + boxes.size() * 64;
    ggml_init_params params{};
    params.no_alloc = true;
    params.mem_size = capacity * ggml_tensor_overhead() +
                      ggml_graph_overhead_custom(capacity, false);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> holder(
            ggml_init(params), ggml_free);
    if (!holder) return false;
    auto* ctx = holder.get();
    auto* graph = ggml_new_graph_custom(ctx, capacity, false);
    std::vector<std::pair<ggml_tensor*, std::vector<float>>> floats;
    std::vector<std::pair<ggml_tensor*, std::vector<int32_t>>> integers;
    auto float_input = [&](int rows, int columns, std::vector<float> values) {
        auto* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, columns);
        ggml_set_input(tensor);
        floats.emplace_back(tensor, std::move(values));
        return tensor;
    };
    auto weight = [&](const std::string& name) {
        return model.tensors.at("count_decoder." + name);
    };
    auto linear = [&](ggml_tensor* x, const std::string& name) {
        return sam3_sam_projection(ctx, x, weight(name + ".weight"),
                                   weight(name + ".bias"), &model);
    };
    auto norm = [&](ggml_tensor* x, const std::string& name) {
        return sam3_layer_norm(ctx, x, weight(name + ".weight"),
                               weight(name + ".bias"));
    };
    auto attention = [&](ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                         const std::string& name) {
        sam3_sam_attn attn;
        attn.q_w = weight(name + ".q_proj.weight");
        attn.q_b = weight(name + ".q_proj.bias");
        attn.k_w = weight(name + ".k_proj.weight");
        attn.k_b = weight(name + ".k_proj.bias");
        attn.v_w = weight(name + ".v_proj.weight");
        attn.v_b = weight(name + ".v_proj.bias");
        attn.out_w = weight(name + ".out_proj.weight");
        attn.out_b = weight(name + ".out_proj.bias");
        return sam3_sam_attention(ctx, q, k, v, attn, 8, true);
    };
    auto* embedding = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 64, 64);
    auto* hq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 256, 256);
    ggml_set_input(embedding);
    ggml_set_input(hq);
    auto* image = ggml_reshape_2d(ctx, embedding, 256, 64 * 64);
    ggml_tensor* exemplars = nullptr;
    std::vector<float> box_hw;
    for (const auto& box : boxes) {
        if (!std::isfinite(box.x0) || !std::isfinite(box.y0) ||
            !std::isfinite(box.x1) || !std::isfinite(box.y1) || box.x0 < 0 ||
            box.y0 < 0 || box.x1 > state.orig_width ||
            box.y1 > state.orig_height || box.x1 <= box.x0 || box.y1 <= box.y0)
            return false;
        // Match float32 boxes supplied to ONNX RoiAlign after float64 scaling.
        const float x0 = static_cast<float>(box.x0 * scale);
        const float y0 = static_cast<float>(box.y0 * scale);
        const float x1 = static_cast<float>(box.x1 * scale);
        const float y1 = static_cast<float>(box.y1 * scale);
        box_hw.push_back(x1 - x0);
        box_hw.push_back(y1 - y0);
        const float left = x0 / 16.f - .5f, top = y0 / 16.f - .5f;
        const float width = (x1 / 16.f - .5f) - left;
        const float height = (y1 / 16.f - .5f) - top;
        const int nx = std::max(1, static_cast<int>(std::ceil(width)));
        const int ny = std::max(1, static_cast<int>(std::ceil(height)));
        const int samples = nx * ny;
        std::vector<int32_t> indices[4];
        std::vector<float> coefficients[4];
        for (int iy = 0; iy < ny; ++iy)
            for (int ix = 0; ix < nx; ++ix) {
                const float x = std::max(0.f, left + (ix + .5f) * width / nx);
                const float y = std::max(0.f, top + (iy + .5f) * height / ny);
                const int xl = std::min(63, static_cast<int>(x));
                const int yl = std::min(63, static_cast<int>(y));
                const int xh = std::min(63, xl + 1), yh = std::min(63, yl + 1);
                const float dx = xl == 63 ? 0.f : x - xl;
                const float dy = yl == 63 ? 0.f : y - yl;
                const int32_t ids[] = {yl * 64 + xl, yl * 64 + xh, yh * 64 + xl,
                                       yh * 64 + xh};
                const float coeff[] = {(1 - dy) * (1 - dx), (1 - dy) * dx,
                                       dy * (1 - dx), dy * dx};
                for (int j = 0; j < 4; ++j) {
                    indices[j].push_back(ids[j]);
                    coefficients[j].push_back(coeff[j]);
                }
            }
        ggml_tensor* samples_tensor = nullptr;
        for (int j = 0; j < 4; ++j) {
            auto* idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, samples);
            ggml_set_input(idx);
            integers.emplace_back(idx, std::move(indices[j]));
            auto* value = ggml_mul(
                    ctx, ggml_get_rows(ctx, image, idx),
                    float_input(1, samples, std::move(coefficients[j])));
            samples_tensor = samples_tensor
                                     ? ggml_add(ctx, samples_tensor, value)
                                     : value;
        }
        auto* pooled = ggml_scale(
                ctx,
                ggml_sum_rows(
                        ctx,
                        ggml_cont(ctx, ggml_transpose(ctx, samples_tensor))),
                1.f / samples);
        pooled = ggml_reshape_2d(ctx, pooled, 256, 1);
        exemplars = exemplars ? ggml_concat(ctx, exemplars, pooled, 1) : pooled;
    }
    auto* shape = float_input(2, boxes.size(), std::move(box_hw));
    shape = ggml_relu(ctx, linear(shape, "shape_or_objectness.0"));
    shape = ggml_relu(ctx, linear(shape, "shape_or_objectness.2"));
    shape = linear(shape, "shape_or_objectness.4");
    auto* prototypes = ggml_concat(ctx, exemplars, shape, 1);
    std::vector<float> coordinates(2 * 64 * 64);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x) {
            coordinates[2 * (y * 64 + x)] = 2.f * ((x + .5f) / 64.f) - 1.f;
            coordinates[2 * (y * 64 + x) + 1] = 2.f * ((y + .5f) / 64.f) - 1.f;
        }
    auto* pe = ggml_mul_mat(
            ctx,
            ggml_cont(ctx,
                      ggml_transpose(
                              ctx, weight("prompt_encoder.pe_layer.positional_"
                                          "encoding_gaussian_matrix"))),
            float_input(2, 64 * 64, std::move(coordinates)));
    pe = ggml_scale(ctx, pe, 2.f * static_cast<float>(M_PI));
    pe = ggml_concat(ctx, ggml_sin(ctx, pe), ggml_cos(ctx, pe), 0);
    auto* src = image;
    for (int i = 0; i < 3; ++i) {
        const auto base =
                "adapt_features.prototype_attention." + std::to_string(i);
        src = norm(ggml_add(ctx, src,
                            attention(src, prototypes, prototypes,
                                      base + ".cross_attention")),
                   base + ".norm");
    }
    for (int i = 0; i < 2; ++i) {
        const auto base = "adapt_features.image_attention." + std::to_string(i);
        auto* positioned = ggml_add(ctx, image, pe);
        auto* adapted =
                norm(ggml_add(ctx, image,
                              attention(positioned, positioned, positioned,
                                        base + ".self_attention")),
                     base + ".norm1");
        auto* prior = ggml_add(ctx, src, pe);
        src = norm(ggml_add(ctx, adapted,
                            attention(ggml_add(ctx, adapted, pe), prior, prior,
                                      base + ".cross_attention")),
                   base + ".norm2");
    }
    src = ggml_reshape_3d(ctx, src, 256, 64, 64);
    for (const char* layer : {"upscale.0", "upscale.1", "upscale_hq"}) {
        if (std::string(layer) == "upscale_hq")
            src = ggml_concat(ctx, src, hq, 0);
        const auto base = std::string("adapt_features.") + layer + ".layer.0";
        auto* nchw = ggml_cont(ctx, ggml_permute(ctx, src, 2, 0, 1, 3));
        auto* kernel = weight(base + ".weight");
        auto* patches = ggml_im2col(ctx, kernel, nchw, 1, 1, 1, 1, 1, 1, true,
                                    GGML_TYPE_F32);
        auto* conv = ggml_mul_mat(
                ctx, ggml_reshape_2d(ctx, kernel, patches->ne[0], 256),
                ggml_reshape_2d(ctx, patches, patches->ne[0],
                                src->ne[1] * src->ne[2]));
        conv = ggml_leaky_relu(ctx, ggml_add(ctx, conv, weight(base + ".bias")),
                               .01f, false);
        conv = ggml_reshape_3d(ctx, conv, 256, src->ne[1], src->ne[2]);
        conv = ggml_cont(ctx, ggml_permute(ctx, conv, 2, 0, 1, 3));
        conv = ggml_interpolate(
                ctx, conv, conv->ne[0] * 2, conv->ne[1] * 2, 256, 1,
                GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
        src = ggml_cont(ctx, ggml_permute(ctx, conv, 1, 2, 0, 3));
    }
    src = ggml_reshape_2d(ctx, src, 256, 512 * 512);
    auto* scores =
            ggml_leaky_relu(ctx, linear(src, "class_embed.0"), .01f, false);
    auto* offsets = src;
    for (int i = 0; i < 3; ++i) {
        offsets = linear(offsets, "bbox_embed.layers." + std::to_string(i));
        offsets = i < 2 ? ggml_relu(ctx, offsets) : ggml_sigmoid(ctx, offsets);
    }
    ggml_set_output(scores);
    ggml_set_output(offsets);
    ggml_build_forward_expand(graph, scores);
    ggml_build_forward_expand(graph, offsets);
    sam_source_precision(ctx, graph);
    ggml_backend_t backends[] = {model.backend, model.cpu_lease.handle()};
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>
            scheduler(
                    ggml_backend_sched_new(backends, nullptr,
                                           model.backend_lease.is_cpu() ? 1 : 2,
                                           capacity, false, true),
                    ggml_backend_sched_free);
    if (!scheduler) return false;
    ggml_backend_sched_set_tensor_backend(scheduler.get(), embedding,
                                          model.backend);
    ggml_backend_sched_set_tensor_backend(scheduler.get(), hq, model.backend);
    for (const auto& input : floats)
        ggml_backend_sched_set_tensor_backend(scheduler.get(), input.first,
                                              model.backend);
    for (const auto& input : integers)
        ggml_backend_sched_set_tensor_backend(scheduler.get(), input.first,
                                              model.backend);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto* node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(model.backend, node)) {
            AICORE_LOG_ERROR("[sam3] ",
                             "GeCo decoder backend does not support %s\n",
                             ggml_op_name(node->op));
            return false;
        }
        ggml_backend_sched_set_tensor_backend(scheduler.get(), node,
                                              model.backend);
    }
    if (!ggml_backend_sched_alloc_graph(scheduler.get(), graph)) return false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto* node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE)
            continue;
        if (ggml_backend_sched_get_tensor_backend(scheduler.get(), node) !=
            model.backend) {
            AICORE_LOG_ERROR("[sam3] ",
                             "GeCo decoder requires CPU fallback: %s\n",
                             ggml_op_name(node->op));
            return false;
        }
    }
    const auto prepared = std::chrono::steady_clock::now();
    ggml_backend_tensor_copy(state.enc_fpn[0], embedding);
    ggml_backend_tensor_copy(state.enc_fpn[2], hq);
    for (const auto& input : floats)
        ggml_backend_tensor_set(input.first, input.second.data(), 0,
                                input.second.size() * sizeof(float));
    for (const auto& input : integers)
        ggml_backend_tensor_set(input.first, input.second.data(), 0,
                                input.second.size() * sizeof(int32_t));
    if (ggml_backend_sched_graph_compute(scheduler.get(), graph) !=
        GGML_STATUS_SUCCESS)
        return false;
    std::vector<float> score_data(512 * 512), offset_data(4 * 512 * 512);
    ggml_backend_tensor_get(scores, score_data.data(), 0,
                            score_data.size() * sizeof(float));
    ggml_backend_tensor_get(offsets, offset_data.data(), 0,
                            offset_data.size() * sizeof(float));
    const auto inferred = std::chrono::steady_clock::now();
    if (!std::all_of(score_data.begin(), score_data.end(),
                     [](float v) { return std::isfinite(v); }) ||
        !std::all_of(offset_data.begin(), offset_data.end(),
                     [](float v) { return std::isfinite(v); }))
        return false;
    float max_score = 0.f;
    for (int y = 0; y < 512; ++y)
        for (int x = 0; x < 512; ++x) {
            const int index = y * 512 + x;
            const float score = score_data[index];
            if (score <= .001f) continue;
            float maximum = score;
            for (int yy = std::max(0, y - 1); yy <= std::min(511, y + 1); ++yy)
                for (int xx = std::max(0, x - 1); xx <= std::min(511, x + 1);
                     ++xx)
                    maximum = std::max(maximum, score_data[yy * 512 + xx]);
            if (score != maximum) continue;
            const auto* d = offset_data.data() + index * 4;
            result.candidates.push_back({x / 512.f - d[0], y / 512.f - d[1],
                                         x / 512.f + d[2], y / 512.f + d[3]});
            result.candidate_scores.push_back(score);
            max_score = std::max(max_score, score);
        }
    std::vector<size_t> order;
    for (size_t i = 0; i < result.candidates.size(); ++i)
        if (result.candidate_scores[i] > max_score / 4.f) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return result.candidate_scores[a] > result.candidate_scores[b];
    });
    std::vector<size_t> kept;
    for (size_t i : order) {
        const auto& box = result.candidates[i];
        bool suppress = false;
        for (size_t j : kept) {
            const auto& other = result.candidates[j];
            // OpenCV receives float32 xywh promoted to Rect2d; preserve
            // the subtraction rounding before computing double endpoints.
            const double w = box.x1 - box.x0, h = box.y1 - box.y0;
            const double ow = other.x1 - other.x0, oh = other.y1 - other.y0;
            const double intersection =
                    std::max(0., std::min(box.x0 + w, other.x0 + ow) -
                                         double(std::max(box.x0, other.x0))) *
                    std::max(0., std::min(box.y0 + h, other.y0 + oh) -
                                         double(std::max(box.y0, other.y0)));
            const double area = w * h, other_area = ow * oh;
            if (intersection / (area + other_area - intersection) > .5) {
                suppress = true;
                break;
            }
        }
        if (suppress) continue;
        kept.push_back(i);
        auto restore = [&](float v) {
            return static_cast<float>(std::max(0.f, std::min(1.f, v)) / scale *
                                      1024.0);
        };
        result.boxes.push_back({restore(box.x0), restore(box.y0),
                                restore(box.x1), restore(box.y1)});
        result.scores.push_back(result.candidate_scores[i]);
    }
    const auto end = std::chrono::steady_clock::now();
    timings = {AICORE_PIPELINE_TIMINGS_ABI_VERSION,
               AICORE_TIMING_PREPROCESS | AICORE_TIMING_INFERENCE |
                       AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E,
               elapsed(start, prepared),
               elapsed(prepared, inferred),
               elapsed(inferred, end),
               0.,
               elapsed(start, end)};
    return true;
}

static ggml_tensor* samhq_mask_features(ggml_context* ctx,
                                        const sam3_model& model,
                                        ggml_tensor* input) {
    auto* x = input;
    for (int layer : {0, 3}) {
        const auto base =
                "mask_decoder.embedding_maskfeature." + std::to_string(layer);
        auto* kernel = model.tensors.at(base + ".weight");
        const int w = x->ne[1], h = x->ne[2];
        auto* nchw = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        auto* patches = ggml_im2col(ctx, kernel, nchw, 1, 1, 1, 1, 1, 1, true,
                                    GGML_TYPE_F32);
        x = ggml_mul_mat(
                ctx,
                ggml_reshape_2d(ctx, kernel, patches->ne[0], kernel->ne[3]),
                ggml_reshape_2d(ctx, patches, patches->ne[0], w * h));
        ggml_prec_set_acc(x, GGML_PREC_F32);
        x = ggml_add(ctx, x, model.tensors.at(base + ".bias"));
        x = ggml_reshape_3d(ctx, x, kernel->ne[3], w, h);
        if (layer == 0) {
            x = sam3_layer_norm_2d(
                    ctx, x,
                    model.tensors.at(
                            "mask_decoder.embedding_maskfeature.1.weight"),
                    model.tensors.at(
                            "mask_decoder.embedding_maskfeature.1.bias"));
            x = ggml_gelu_erf(ctx, x);
        }
    }
    return x;
}

static sam3_dec_result sam3_build_sam_dec_graph(
        struct ggml_context* ctx,
        const sam3_model& model,
        struct ggml_tensor* image_feats,  // [D, H, H, 1]
        struct ggml_tensor* image_pe,     // [D, H, H, 1]
        struct ggml_tensor* sparse_emb,   // [D, N_pts, 1]
        struct ggml_tensor* dense_emb,    // [D, H, H, 1]
        struct ggml_tensor* feat_s0,      // [D, H*4, H*4, 1] high-res
        struct ggml_tensor* feat_s1,      // [D, H*2, H*2, 1] mid-res
        int eff_feat_size = 0,
        bool source_compatibility = false,
        bool source_iou = false) {
    const auto& dec = model.sam_dec;
    const auto& hp = model.hparams;
    const int D = hp.sam_embed_dim;  // 256
    const int H = (eff_feat_size > 0) ? eff_feat_size : hp.feat_size();
    const int N_pts = (int)sparse_emb->ne[1];
    const int n_heads = 8;                               // SAM uses 8 heads
    const int num_mask_tokens = hp.sam_n_multimask + 1;  // 4

    // ── Concatenate output tokens ────────────────────────────────────────
    // When pred_obj_scores=True:  [obj_score(1,D), iou(1,D), masks(4,D)] = 6
    // tokens When pred_obj_scores=False: [iou(1,D), masks(4,D)] = 5 tokens
    // (older SAM2)
    const bool has_obj_score = (dec.obj_score_token != nullptr);
    const bool hq = hp.is_samhq();
    const bool full_precision = hp.is_sam_vit() || source_compatibility;
    const auto* quantized_model =
            hp.model_type == SAM3_MODEL_SAM &&
                            model.tensors.count(
                                    "prompt_encoder.pe_layer.positional_"
                                    "encoding_gaussian_matrix.scale")
                    ? &model
                    : nullptr;
    const int n_special = (has_obj_score || hq ? 6 : 5);

    struct ggml_tensor* output_tokens;
    if (has_obj_score) {
        output_tokens = ggml_concat(ctx, dec.obj_score_token, dec.iou_token, 1);
    } else {
        output_tokens = ggml_reshape_2d(ctx, dec.iou_token, D, 1);
    }
    output_tokens = ggml_concat(ctx, output_tokens, dec.mask_tokens, 1);
    if (hq)
        output_tokens = ggml_concat(
                ctx, output_tokens,
                model.tensors.at("mask_decoder.hf_token.weight"), 1);
    output_tokens = ggml_reshape_3d(ctx, output_tokens, D, n_special, 1);
    auto* tokens = ggml_concat(ctx, output_tokens, sparse_emb, 1);
    ggml_set_name(tokens, "sam_dec_tokens_initial");
    ggml_set_output(tokens);

    const int N_tok = 6 + N_pts;

    auto* src = ggml_add(ctx, image_feats, dense_emb);
    src = ggml_reshape_3d(ctx, src, D, H * H, 1);
    auto* pos_src = ggml_reshape_3d(ctx, image_pe, D, H * H, 1);

    auto* queries = tokens;
    auto* keys = src;
    auto* query_pe = tokens;  // query PE = initial point embedding
    auto* key_pe = pos_src;

    for (int i = 0; i < hp.sam_dec_depth; ++i) {
        sam3_twoway_block_forward(ctx, queries, keys, query_pe, key_pe,
                                  dec.twoway_blocks[i], n_heads,
                                  /*skip_first_layer_pe=*/(i == 0),
                                  full_precision, quantized_model,
                                  hp.is_efficientvit());
        sam3_name_tensorf(queries, "sam_dec_block%d_queries", i);
        ggml_set_output(queries);
        sam3_name_tensorf(keys, "sam_dec_block%d_keys", i);
        ggml_set_output(keys);
    }

    // Final attention: tokens → image
    {
        auto* q = ggml_add(ctx, queries, query_pe);
        auto* k = ggml_add(ctx, keys, key_pe);
        auto* attn_out =
                sam3_sam_attention(ctx, q, k, keys, dec.final_attn, n_heads,
                                   full_precision, quantized_model);
        queries = ggml_add(ctx, queries, attn_out);
        queries = sam3_sam_layer_norm(ctx, queries, dec.final_norm_w,
                                      dec.final_norm_b, quantized_model,
                                      hp.is_efficientvit());
        ggml_set_name(queries, "sam_dec_final_queries");
    }

    // ── Extract output tokens ────────────────────────────────────────────
    // With pred_obj_scores=True (6 tokens):  obj(0), iou(1), masks(2..5)
    // With pred_obj_scores=False (5 tokens): iou(0), masks(1..4)
    const int s = has_obj_score ? 1 : 0;
    auto* iou_token_out = ggml_view_3d(ctx, queries, D, 1, 1, queries->nb[1],
                                       queries->nb[2], s * queries->nb[1]);
    iou_token_out = ggml_cont(ctx, iou_token_out);  // [D, 1, 1]

    auto* mask_tokens_out =
            ggml_view_3d(ctx, queries, D, num_mask_tokens, 1, queries->nb[1],
                         queries->nb[2], (s + 1) * queries->nb[1]);
    mask_tokens_out = ggml_cont(ctx, mask_tokens_out);  // [D, 4, 1]
    ggml_set_name(mask_tokens_out, "sam_dec_mask_tokens");

    struct ggml_tensor* obj_in = nullptr;
    if (has_obj_score) {
        obj_in = ggml_view_3d(ctx, queries, D, 1, 1, queries->nb[1],
                              queries->nb[2], 0);
        obj_in = ggml_cont(ctx, obj_in);  // [D, 1, 1]
    }

    // SAM output token = first mask token, used for object pointer
    auto* sam_token = ggml_view_2d(ctx, queries, D, 1, queries->nb[1],
                                   (s + 1) * queries->nb[1]);
    sam_token = ggml_cont(ctx, sam_token);  // [D, 1]
    ggml_set_name(sam_token, "sam_dec_sam_token");

    // Upscale: [D, H*H, 1] → ConvTranspose → high-res masks
    ggml_tensor* up2;
    if (hp.is_sam_vit()) {
        up2 = samhq_feature_upscale(ctx, model,
                                    ggml_reshape_3d(ctx, keys, D, H, H),
                                    "mask_decoder.output_upscaling");
        up2 = ggml_gelu_erf(ctx, up2);
    } else {
        auto* src_img = ggml_reshape_4d(ctx, keys, D, H, H, 1);
        src_img = ggml_cont(ctx, ggml_permute(ctx, src_img, 2, 0, 1, 3));

        auto* up1 = ggml_conv_transpose_2d_p0(
                ctx, sam3_conv_transpose_weight(ctx, dec.up1_w), src_img, 2);
        up1 = ggml_add(ctx, up1,
                       ggml_reshape_4d(ctx, dec.up1_b, 1, 1,
                                       ggml_nelements(dec.up1_b), 1));

        auto* fs1 = ggml_cont(ctx, ggml_permute(ctx, feat_s1, 2, 0, 1, 3));
        auto* hs1 =
                ggml_conv_2d_sk_p0(ctx, dec.conv_s1_w, fs1);  // [W, H, 64, B]
        hs1 = ggml_add(ctx, hs1,
                       ggml_reshape_4d(ctx, dec.conv_s1_b, 1, 1, 64, 1));
        ggml_set_name(hs1, "sam_dec_feat_s1_proj");

        // Python: act1(ln1(dc1(src) + feat_s1)) — add before LayerNorm
        up1 = ggml_add(ctx, up1, hs1);
        up1 = ggml_cont(ctx, ggml_permute(ctx, up1, 1, 2, 0, 3));
        up1 = sam3_layer_norm_2d(ctx, up1, dec.up1_norm_w, dec.up1_norm_b);

        up1 = ggml_gelu_erf(ctx, up1);

        // Permute back to [W, H, C, B] for next deconv
        up1 = ggml_cont(
                ctx, ggml_permute(ctx, up1, 2, 0, 1, 3));  // [144, 144, 64, 1]

        // dc2: ConvTranspose2d(64, 32, k=2, s=2) → [288, 288, 32, 1]
        up2 = ggml_conv_transpose_2d_p0(
                ctx, sam3_conv_transpose_weight(ctx, dec.up2_w), up1, 2);
        up2 = ggml_add(ctx, up2,
                       ggml_reshape_4d(ctx, dec.up2_b, 1, 1,
                                       ggml_nelements(dec.up2_b), 1));

        // conv_s0: 1x1 conv on feat_s0 (256→32). feat_s0 is [C, W, H, B] —
        // permute for conv.
        auto* fs0 = ggml_cont(
                ctx, ggml_permute(ctx, feat_s0, 2, 0, 1, 3));  // [W, H, C, B]
        auto* hs0 =
                ggml_conv_2d_sk_p0(ctx, dec.conv_s0_w, fs0);  // [W, H, 32, B]
        hs0 = ggml_add(ctx, hs0,
                       ggml_reshape_4d(ctx, dec.conv_s0_b, 1, 1, 32, 1));
        ggml_set_name(hs0, "sam_dec_feat_s0_proj");

        // Python: act2(dc2(upscaled_embedding) + feat_s0) — no LayerNorm here
        up2 = ggml_add(ctx, up2, hs0);  // both [W, H, 32, B]

        // Permute to [C, W, H, B] for subsequent operations
        up2 = ggml_cont(
                ctx, ggml_permute(ctx, up2, 1, 2, 0, 3));  // [32, 288, 288, 1]

        // GELU activation (exact, matching Python nn.GELU)
        up2 = ggml_gelu_erf(ctx, up2);
    }

    // up2: [32, 288, 288, 1] — this is our upscaled_embedding
    ggml_set_name(up2, "sam_dec_upscaled");

    // ── Hypernetwork: predict masks ──────────────────────────────────────
    // For each mask token i, pass through 3-layer MLP to get [32] vector
    // Then dot product with upscaled_embedding [32, (H*4)^2] to get mask
    const int H4 = H * 4;
    auto* up_flat = ggml_reshape_3d(ctx, up2, 32, H4 * H4, 1);

    // Process each mask token through its hypernetwork MLP
    // mask_tokens_out: [D, 4, 1]
    struct ggml_tensor* mask_list[4];
    for (int m = 0; m < num_mask_tokens; ++m) {
        // Extract token m: [D, 1, 1]
        auto* tok = ggml_view_3d(ctx, mask_tokens_out, D, 1, 1,
                                 mask_tokens_out->nb[1], mask_tokens_out->nb[2],
                                 m * mask_tokens_out->nb[1]);
        tok = ggml_cont(ctx, tok);  // [D, 1, 1]

        // MLP: 3 layers, 256→256→256→32, ReLU on first two
        // NOTE: do not name this "hyper" — Windows SDK's rpcndr.h typedefs
        // `hyper` to __int64, which makes MSVC reject it as a variable name.
        auto* hyper_out =
                sam3_mlp_forward(ctx, tok, dec.hyper_w[m], dec.hyper_b[m], 3,
                                 false, quantized_model);
        // hyper_out: [32, 1, 1]

        // Dot product: hyper_out^T @ up_flat → [1, 288*288, 1]
        // Use mul_mat: up_flat^T [288*288, 32] @ hyper_out [32, 1] →
        // [288*288, 1, 1]
        auto* mask = ggml_mul_mat(ctx, up_flat, hyper_out);  // [288*288, 1, 1]
        mask_list[m] = mask;
    }

    // Stack masks: [288*288, 4, 1]
    auto* masks = mask_list[0];
    for (int m = 1; m < num_mask_tokens; ++m) {
        masks = ggml_concat(ctx, masks, mask_list[m], 1);
    }
    if (hq) {
        auto* hq_token =
                ggml_cont(ctx, ggml_view_2d(ctx, queries, D, 1, queries->nb[1],
                                            5 * queries->nb[1]));
        ggml_tensor* hw[3];
        ggml_tensor* hb[3];
        for (int i = 0; i < 3; ++i) {
            const auto base = "mask_decoder.hf_mlp.layers." + std::to_string(i);
            hw[i] = model.tensors.at(base + ".weight");
            hb[i] = model.tensors.at(base + ".bias");
        }
        auto* hq_hyper = sam3_mlp_forward(ctx, hq_token, hw, hb, 3);
        auto* hq_feature = ggml_add(
                ctx,
                samhq_feature_upscale(ctx, model, image_feats,
                                      "mask_decoder.embedding_encoder"),
                samhq_feature_upscale(ctx, model, feat_s0,
                                      "mask_decoder.compress_vit_feat"));
        hq_feature =
                ggml_add(ctx, hq_feature, samhq_mask_features(ctx, model, up2));
        auto* hq_mask = ggml_mul_mat(
                ctx, ggml_reshape_2d(ctx, hq_feature, 32, H4 * H4), hq_hyper);
        masks = ggml_add(ctx, masks, hq_mask);
    }
    ggml_set_name(masks, "sam_dec_masks");

    // ── IoU prediction ───────────────────────────────────────────────────
    // iou_token_out: [D, 1, 1]
    auto* iou_pred = sam3_mlp_forward(
            ctx, iou_token_out, dec.iou_head_w, dec.iou_head_b, 3,
            /*sigmoid_output=*/!hp.is_sam_vit() && !source_iou,
            quantized_model);
    // iou_pred: [4, 1, 1] → reshape to [4, 1]
    iou_pred = ggml_reshape_2d(ctx, iou_pred, num_mask_tokens, 1);
    ggml_set_name(iou_pred, "sam_dec_iou");

    // ── Object score ─────────────────────────────────────────────────────
    struct ggml_tensor* obj_score;
    if (has_obj_score) {
        // obj_in: [D, 1, 1] → MLP → [1, 1, 1]
        obj_score = sam3_mlp_forward(ctx, obj_in, dec.obj_head_w,
                                     dec.obj_head_b, 3);
        obj_score = ggml_reshape_2d(ctx, obj_score, 1, 1);
    } else {
        // No obj_score prediction — return raw logit 10.0 (sigmoid ≈ 1.0,
        // object always present)
        obj_score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
        ggml_set_name(obj_score, "sam_dec_obj_score");
        ggml_set_input(obj_score);
        // Mark that callers must set this to 10.0f before compute
    }

    sam3_dec_result res;
    res.masks = masks;
    res.iou_pred = iou_pred;
    res.obj_score = obj_score;
    res.sam_token = sam_token;
    res.mask_tokens = mask_tokens_out;
    return res;
}

/*****************************************************************************
** Image segmentation — PVS (visual-prompted) (Phase 6, Step 6.3)
*****************************************************************************/

static std::vector<float> edge_sam_restore_mask(const float* input,
                                                int width,
                                                int height) {
    auto square = sam3_bilinear_interpolate(input, 256, 256, 1024, 1024);
    const double scale = 1024.0 / std::max(width, height);
    const int resized_width = static_cast<int>(width * scale + .5);
    const int resized_height = static_cast<int>(height * scale + .5);
    std::vector<float> cropped(resized_width * resized_height);
    for (int y = 0; y < resized_height; ++y)
        std::copy_n(square.data() + y * 1024, resized_width,
                    cropped.data() + y * resized_width);
    return sam3_bilinear_interpolate(cropped.data(), resized_width,
                                     resized_height, width, height);
}

static std::vector<float> samhq_restore_mask(const float* input,
                                             int width,
                                             int height,
                                             int input_height,
                                             bool original_sam) {
    auto square = sam3_bilinear_interpolate(input, 256, 256, 1024, 1024);
    // Every pinned original SAM decoder crops to 683 rows, then resizes to
    // orig_im_size. SAM-HQ uses the 684-row crop directly.
    if (original_sam)
        square = sam3_bilinear_interpolate(square.data(), 1024, 683, 1024,
                                           input_height);
    const double scale =
            std::min(1024.0 / width, double(input_height) / height);
    std::vector<float> result(static_cast<size_t>(width) * height);
    for (int y = 0; y < height; ++y) {
        const int qy = samhq_affine_coord(y, scale);
        const int sy = qy >> 5;
        const float fy = static_cast<float>(qy & 31) / 32.f;
        for (int x = 0; x < width; ++x) {
            const int qx = samhq_affine_coord(x, scale);
            const int sx = qx >> 5;
            const float fx = static_cast<float>(qx & 31) / 32.f;
            float value = 0.f;
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const int ix = sx + dx, iy = sy + dy;
                    if (ix >= 0 && iy >= 0 && ix < 1024 && iy < input_height)
                        value += square[iy * 1024 + ix] * (dx ? fx : 1.f - fx) *
                                 (dy ? fy : 1.f - fy);
                }
            result[static_cast<size_t>(y) * width + x] = value;
        }
    }
    return result;
}

sam3_result sam3_segment_pvs(sam3_state& state,
                             const sam3_model& model,
                             const sam3_pvs_params& params) {
    sam3_probe_backend_scope scope(model);
#if SAM3_LOG_LEVEL >= 1
    auto t_start = std::chrono::high_resolution_clock::now();
#endif
    const auto& hp = model.hparams;
    const bool hq = hp.is_samhq();
    const bool sam_vit = hp.is_sam_vit();
    const int D = hp.sam_embed_dim;  // 256
    const int H = sam3_eff_feat_size(state, hp);
    const int num_mask_tokens = hp.sam_n_multimask + 1;  // 4
    const int eff_img_size = sam3_eff_img_size(state, hp);
    sam3_result result;

    // ── Validate ─────────────────────────────────────────────────────────
    if (!state.neck_trk[0]) {
        AICORE_LOG_PRINT(
                "[sam3] ",
                "%s: image not encoded — call sam3_encode_image first\n",
                __func__);
        return result;
    }
    if (params.pos_points.empty() && params.neg_points.empty() &&
        !params.use_box) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: no prompts provided (need at least one point or box)\n",
                __func__);
        return result;
    }

    // ── Build computation graph ──────────────────────────────────────────
    const size_t buf_size =
            ggml_tensor_overhead() * 8192 + ggml_graph_overhead() * 2;
    struct ggml_init_params gparams = {
            /*.mem_size   =*/buf_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
    };
    struct ggml_context* ctx0 = ggml_init(gparams);
    if (!ctx0) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to init compute context\n",
                         __func__);
        return result;
    }

    // ── SAM prompt encoder (CPU pre-compute + input tensors) ─────────────
    auto pe_out = sam3_build_sam_pe(
            ctx0, params, D, H,
            !hp.is_med2d() && !hp.is_edge_sam() && !hp.is_efficientvit());

    // ── Create fresh input tensors for tracker features ──────────────────
    // CRITICAL: Do NOT use state.neck_trk[*] directly in graph operations
    // (like ggml_add). They are tensors from a previous graph, and
    // ggml_build_forward_expand traces all ancestors — which would pull in
    // the ENTIRE ViT + neck recomputation (2500+ nodes, ~37 seconds).
    // Instead: create fresh input tensors and copy the state data into them.
    const int H0 = H * 4;  // 288
    const int H1 = H * 2;  // 144

    auto* image_feats = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
    ggml_set_name(image_feats, "sam_dec_image_feats");
    ggml_set_input(image_feats);

    ggml_tensor* feat_s0 = nullptr;
    if (hq)
        feat_s0 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, hp.vit_embed_dim, H,
                                     H, 1);
    else if (!sam_vit)
        feat_s0 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H0, H0, 1);
    if (feat_s0) {
        ggml_set_name(feat_s0, "pvs_feat_s0");
        ggml_set_input(feat_s0);
    }

    auto* feat_s1 =
            sam_vit ? nullptr
                    : ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H1, H1, 1);
    if (feat_s1) {
        ggml_set_name(feat_s1, "pvs_feat_s1");
        ggml_set_input(feat_s1);
    }

    // ── SAM mask decoder graph ───────────────────────────────────────────
    const bool source_iou =
            hp.is_sam2() &&
            state.sam2_profile == AICORE_SAM2_PROFILE_XANYLABELING;
    auto dec_out = sam3_build_sam_dec_graph(
            ctx0, model, image_feats, pe_out.image_pe, pe_out.sparse,
            pe_out.dense, feat_s0, feat_s1, H,
            hp.is_sam2() && (state.sam2_profile != AICORE_SAM2_PROFILE_NATIVE),
            source_iou);

    // Mark outputs
    ggml_set_output(dec_out.masks);
    ggml_set_output(dec_out.iou_pred);
    ggml_set_output(dec_out.obj_score);
    ggml_set_output(dec_out.sam_token);

    // ── Build and allocate graph ─────────────────────────────────────────
    struct ggml_cgraph* graph = ggml_new_graph_custom(ctx0, 32768, false);
    ggml_build_forward_expand(graph, dec_out.masks);
    ggml_build_forward_expand(graph, dec_out.iou_pred);
    ggml_build_forward_expand(graph, dec_out.sam_token);
    if (hp.is_sam_vit() ||
        (hp.is_sam2() && state.sam2_profile != AICORE_SAM2_PROFILE_NATIVE))
        sam_source_precision(ctx0, graph);
    // Without an object head this output is a standalone input, so add it
    // after the matrix graph's dependency rewrite.
    ggml_build_forward_expand(graph, dec_out.obj_score);

    // Dynamic quantization callbacks run on the leased CPU backend; matrix
    // and attention nodes retain the requested backend through the scheduler.
    const bool quantized_decoder = hp.model_type == SAM3_MODEL_SAM &&
                                   model.tensors.count(
                                           "prompt_encoder.pe_layer.positional_"
                                           "encoding_gaussian_matrix.scale");
    ggml_backend_sched_t scheduler = nullptr;
    ggml_gallocr_t galloc = nullptr;
    auto release_graph = [&]() {
        if (scheduler) ggml_backend_sched_free(scheduler);
        if (galloc) ggml_gallocr_free(galloc);
        ggml_free(ctx0);
    };
    bool allocated;
    if (quantized_decoder) {
        ggml_backend_t backends[] = {model.backend, model.cpu_lease.handle()};
        scheduler = ggml_backend_sched_new(backends, nullptr,
                                           model.backend_lease.is_cpu() ? 1 : 2,
                                           32768, false, true);
        allocated =
                scheduler && ggml_backend_sched_alloc_graph(scheduler, graph);
    } else {
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        allocated = ggml_gallocr_reserve(galloc, graph) &&
                    ggml_gallocr_alloc_graph(galloc, graph);
    }
    if (!allocated) {
        AICORE_LOG_ERROR("[sam3] ", "%s: failed to allocate graph\n", __func__);
        release_graph();
        return result;
    }

    // Set default obj_score when pred_obj_scores=False (older SAM2 models)
    if (!model.sam_dec.obj_score_token) {
        auto* t = ggml_graph_get_tensor(graph, "sam_dec_obj_score");
        if (t) {
            float v = 10.0f;
            ggml_backend_tensor_set(t, &v, 0, sizeof(float));
        }
    }

    // ── Upload input data (using cached embeddings) ────────────────────
    // Populate PE cache on first call (reads model weights from GPU once)
    sam3_populate_pe_cache(state, model);

    {
        const int N_pts = pe_out.n_tokens;
        const int num_pos_feats = D / 2;

        std::vector<float> all_coords;
        std::vector<int> all_labels;
        sam3_collect_pvs_prompt_tokens(params, all_coords, all_labels,
                                       !sam_vit);
        if (hp.is_med2d() || hp.is_edge_sam() || hp.is_efficientvit()) {
            all_coords.resize(all_coords.size() - 2);
            all_labels.pop_back();
        }

        std::vector<float> normalized_coords(N_pts * 2);
        for (int p = 0; p < N_pts; ++p) {
            // Scale from original image space to model input space, then shift
            // to pixel center
            float px = all_coords[p * 2 + 0] / (float)state.orig_width *
                               (float)eff_img_size +
                       0.5f;
            float py = all_coords[p * 2 + 1] / (float)state.orig_height *
                               (float)eff_img_size +
                       0.5f;
            if (hp.is_med2d()) {
                px = static_cast<float>(all_coords[p * 2] *
                                        (256.0 / state.orig_width)) +
                     .5f;
                py = static_cast<float>(all_coords[p * 2 + 1] *
                                        (256.0 / state.orig_height)) +
                     .5f;
            } else if (hp.is_edge_sam() || hp.is_efficientvit()) {
                const double scale =
                        1024.0 / std::max(state.orig_width, state.orig_height);
                const int w = static_cast<int>(state.orig_width * scale + .5);
                const int h = static_cast<int>(state.orig_height * scale + .5);
                px = static_cast<float>(all_coords[p * 2] *
                                        (double(w) / state.orig_width)) +
                     .5f;
                py = static_cast<float>(all_coords[p * 2 + 1] *
                                        (double(h) / state.orig_height)) +
                     .5f;
            } else if (sam_vit) {
                const double scale =
                        std::min(1024.0 / state.orig_width,
                                 double(state.original_sam_input_height) /
                                         state.orig_height);
                px = static_cast<float>(all_coords[p * 2] * scale) + .5f;
                py = static_cast<float>(all_coords[p * 2 + 1] * scale) + .5f;
            }
            normalized_coords[p * 2] = px / (float)eff_img_size;
            normalized_coords[p * 2 + 1] = py / (float)eff_img_size;
        }
        const auto gaussian_scale = model.tensors.find(
                "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix."
                "scale");
        float projection_scale = 1.f;
        if (gaussian_scale != model.tensors.end()) {
            // The source quantizes all prompt coordinates together, including
            // the trailing dummy point, before the Gaussian projection.
            for (auto& value : normalized_coords) value = 2.f * value - 1.f;
            float quantization[2];
            ggml_common::quantization_parameters(normalized_coords.data(),
                                                 normalized_coords.size(),
                                                 quantization);
            ggml_common::quantize_activation(
                    normalized_coords.data(), normalized_coords.data(),
                    quantization, 0, normalized_coords.size());
            ggml_backend_tensor_get(gaussian_scale->second, &projection_scale,
                                    0, sizeof(projection_scale));
            projection_scale *= quantization[0];
        }

        // Sparse embeddings — only this changes per call
        std::vector<float> sparse_data(N_pts * D, 0.0f);
        for (int p = 0; p < N_pts; ++p) {
            float pe_vec[256];
            if (gaussian_scale != model.tensors.end()) {
                for (int i = 0; i < num_pos_feats; ++i) {
                    float dot =
                            normalized_coords[p * 2] * state.pe_gauss_cache[i] +
                            normalized_coords[p * 2 + 1] *
                                    state.pe_gauss_cache[num_pos_feats + i];
                    dot *= projection_scale;
                    dot *= 2.f * static_cast<float>(M_PI);
                    pe_vec[i] = sinf(dot);
                    pe_vec[i + num_pos_feats] = cosf(dot);
                }
            } else {
                sam3_pe_encode_coord(pe_vec, normalized_coords[p * 2],
                                     normalized_coords[p * 2 + 1],
                                     state.pe_gauss_cache.data(),
                                     num_pos_feats);
            }
            int label = all_labels[p];
            if (label == -1) {
                for (int d = 0; d < D; ++d)
                    sparse_data[p * D + d] = state.not_a_point_cache[d];
            } else {
                for (int d = 0; d < D; ++d)
                    sparse_data[p * D + d] =
                            pe_vec[d] + state.point_emb_cache[label][d];
            }
        }
        ggml_backend_tensor_set(pe_out.sparse, sparse_data.data(), 0,
                                N_pts * D * sizeof(float));

        // Dense PE grid and no-mask embedding — use pre-computed caches
        ggml_backend_tensor_set(pe_out.image_pe, state.dense_pe_cache.data(), 0,
                                D * H * H * sizeof(float));
        ggml_backend_tensor_set(pe_out.dense, state.dense_nomask_cache.data(),
                                0, D * H * H * sizeof(float));
    }

    // ── Copy tracker features from state to fresh input tensors ─────────
    // image_feats = neck_trk[2] + no_mem_embed (computed on CPU)
    if (sam_vit) {
        ggml_backend_tensor_copy(state.enc_fpn[0], image_feats);
        if (hq) ggml_backend_tensor_copy(state.enc_fpn[1], feat_s0);
    } else {
        const int n2 = D * H * H;
        std::vector<float> trk2(n2), no_mem_data(D);
        ggml_backend_tensor_get(state.neck_trk[2], trk2.data(), 0,
                                n2 * sizeof(float));
        ggml_backend_tensor_get(model.tensors.at("no_mem_embed"),
                                no_mem_data.data(), 0, D * sizeof(float));
        // Add no_mem_embed (broadcast [D] to [D, H, H])
        for (int s = 0; s < H * H; ++s)
            for (int d = 0; d < D; ++d) trk2[d + s * D] += no_mem_data[d];
        ggml_backend_tensor_set(image_feats, trk2.data(), 0,
                                n2 * sizeof(float));

        ggml_backend_tensor_copy(state.neck_trk[0], feat_s0);
        ggml_backend_tensor_copy(state.neck_trk[1], feat_s1);
    }

    // ── Compute ──────────────────────────────────────────────────────────
    {
#if SAM3_LOG_LEVEL >= 1
        auto t0 = std::chrono::high_resolution_clock::now();
#endif
        bool computed;
        if (scheduler) {
            auto execution = aicore::runtime::lock_backend_leases(
                    {model.backend_lease, model.cpu_lease});
            sam3_backend_set_n_threads(model.backend, state.n_threads);
            sam3_backend_set_n_threads(model.cpu_lease.handle(),
                                       state.n_threads);
            computed = ggml_backend_sched_graph_compute(scheduler, graph) ==
                       GGML_STATUS_SUCCESS;
        } else {
            computed =
                    sam3_graph_compute(model.backend, graph, state.n_threads);
        }
        if (!computed) {
            release_graph();
            return result;
        }
#if SAM3_LOG_LEVEL >= 1
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        SAM3_LOG(1, "%s: graph computed in %.1f ms (%d threads)\n", __func__,
                 ms, state.n_threads);
#endif
    }

    // ── Read outputs ─────────────────────────────────────────────────────
    // masks: [H*4×H*4, 4, 1]
    const int mask_hw = H * 4;
    std::vector<float> masks_data(mask_hw * mask_hw * num_mask_tokens);
    ggml_backend_tensor_get(dec_out.masks, masks_data.data(), 0,
                            masks_data.size() * sizeof(float));

    // IoU predictions: [4, 1]
    std::vector<float> iou_data(num_mask_tokens);
    ggml_backend_tensor_get(dec_out.iou_pred, iou_data.data(), 0,
                            num_mask_tokens * sizeof(float));

    // Object score: [1, 1]
    float obj_logit = 0.0f;
    ggml_backend_tensor_get(dec_out.obj_score, &obj_logit, 0, sizeof(float));
    float obj_score = sam3_sigmoid_finite(obj_logit);
    if (!sam3_finite(obj_score) ||
        !sam3_finite_values(iou_data.data(), iou_data.size()) ||
        !sam3_finite_values(masks_data.data(), masks_data.size())) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: non-finite decoder output (obj/iou/mask); "
                         "returning no masks\n",
                         __func__);
        release_graph();
        return result;
    }

    // Match the ONNX score rounding before mask selection. In particular,
    // saturated zero scores must tie in source order on every backend.
    if (source_iou)
        aicore::source_math::logistic(iou_data.data(), iou_data.data(),
                                      num_mask_tokens);

    // SAM output token: [D, 1] — needed for object pointer extraction in
    // tracking
    std::vector<float> sam_token_data(D);
    ggml_backend_tensor_get(dec_out.sam_token, sam_token_data.data(), 0,
                            D * sizeof(float));
    if (!sam3_finite_values(sam_token_data.data(), sam_token_data.size())) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: non-finite SAM token output; returning no masks\n",
                __func__);
        release_graph();
        return result;
    }

    // ── Select masks based on multimask mode ─────────────────────────────
    // Python: if multimask_output → masks[:, 1:, :, :], iou_pred[:, 1:]
    //         else                → masks[:, 0:1, :, :], iou_pred[:, 0:1]
    int start_idx, end_idx;
    if (hp.is_edge_sam()) {
        // Frozen EdgeSAM ignores the IoU head when selecting a mask. Scan in
        // token order; retain the first tie (and first NaN, like np.argmax).
        start_idx = 0;
        double best = -1.;
        for (int m = 0; m < num_mask_tokens; ++m) {
            int intersection = 0, united = 0;
            for (int i = 0; i < mask_hw * mask_hw; ++i) {
                const float value = masks_data[m * mask_hw * mask_hw + i];
                intersection += value > 1.f;
                united += value > -1.f;
            }
            const double stability = double(intersection) / united;
            iou_data[m] = static_cast<float>(stability);
            if ((std::isnan(stability) && !std::isnan(best)) ||
                stability > best) {
                best = stability;
                start_idx = m;
            }
        }
        end_idx = start_idx + 1;
    } else if (hp.model_type == SAM3_MODEL_SAM || hp.is_med2d() ||
               hp.is_efficientvit()) {
        // Match the original single-mask export, including the dummy point.
        // Scan four scores in source order so ties retain the first token.
        start_idx = 0;
        float best_score = iou_data[0] + (pe_out.n_tokens - 2.5f) * 1000.f;
        for (int m = 1; m < num_mask_tokens; ++m) {
            if (iou_data[m] > best_score) {
                best_score = iou_data[m];
                start_idx = m;
            }
        }
        end_idx = start_idx + 1;
    } else if (params.multimask && !hq) {
        start_idx = 1;
        end_idx = num_mask_tokens;
    } else {
        start_idx = 0;
        end_idx = 1;
    }

    for (int m = start_idx; m < end_idx; ++m) {
        sam3_detection det;
        det.sam_token = sam_token_data;

        // Resize mask from 288×288 to original image size
        const float* mask_ptr = masks_data.data() + m * mask_hw * mask_hw;
        det.mask_logits.assign(mask_ptr, mask_ptr + mask_hw * mask_hw);
        det.obj_score_logit = obj_logit;
        auto med2d_square = hp.is_med2d() ? sam3_bilinear_interpolate(
                                                    mask_ptr, 64, 64, 256, 256)
                                          : std::vector<float>{};
        auto efficientvit_square =
                hp.is_efficientvit() ? sam3_bilinear_interpolate(
                                               mask_ptr, 256, 256, 1024, 1024)
                                     : std::vector<float>{};
        auto mask_resized =
                hp.is_efficientvit()
                        ? sam3_bilinear_interpolate(efficientvit_square.data(),
                                                    1024, 768, state.orig_width,
                                                    state.orig_height)
                : hp.is_edge_sam()
                        ? edge_sam_restore_mask(mask_ptr, state.orig_width,
                                                state.orig_height)
                : hp.is_med2d() ? sam3_bilinear_interpolate(
                                          med2d_square.data(), 256, 256,
                                          state.orig_width, state.orig_height)
                : sam_vit ? samhq_restore_mask(mask_ptr, state.orig_width,
                                               state.orig_height,
                                               state.original_sam_input_height,
                                               hp.model_type == SAM3_MODEL_SAM)
                          : sam3_bilinear_interpolate(mask_ptr, mask_hw,
                                                      mask_hw, state.orig_width,
                                                      state.orig_height);

        // Binarize at threshold 0.0 (sigmoid(logit) > 0.5 ↔ logit > 0.0)
        det.mask.width = state.orig_width;
        det.mask.height = state.orig_height;
        det.mask.data.resize(state.orig_width * state.orig_height);
        for (int i = 0; i < (int)mask_resized.size(); ++i) {
            det.mask.data[i] = (mask_resized[i] > 0.0f) ? 255 : 0;
        }

        det.mask.iou_score = iou_data[m];
        det.mask.obj_score = obj_score;
        det.mask.instance_id = m;
        det.score = iou_data[m];
        det.iou_score = iou_data[m];
        det.instance_id = m;

        // Compute bounding box from mask
        int min_x = state.orig_width, min_y = state.orig_height;
        int max_x = 0, max_y = 0;
        for (int y = 0; y < state.orig_height; ++y) {
            for (int x = 0; x < state.orig_width; ++x) {
                if (det.mask.data[y * state.orig_width + x] > 0) {
                    min_x = std::min(min_x, x);
                    min_y = std::min(min_y, y);
                    max_x = std::max(max_x, x);
                    max_y = std::max(max_y, y);
                }
            }
        }
        det.box = {(float)min_x, (float)min_y, (float)max_x, (float)max_y};

        result.detections.push_back(std::move(det));
    }

    // ── Cleanup ──────────────────────────────────────────────────────────
    release_graph();

#if SAM3_LOG_LEVEL >= 1
    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms =
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
    SAM3_LOG(1, "%s: completed in %.1f ms\n", __func__, total_ms);
#endif

    return result;
}

/*****************************************************************************
** Video tracking (Phase 7)
*****************************************************************************/

// Lazily compute and cache PE/RoPE data that is identical across all
// propagation calls.
static void sam3_ensure_tracker_pe_caches(sam3_tracker& tracker,
                                          const sam3_hparams& hp,
                                          int eff_feat_size = 0) {
    const int H = (eff_feat_size > 0) ? eff_feat_size : hp.feat_size();
    if (tracker.pe_caches_valid) return;

    const int D = hp.neck_dim;      // 256
    const int MD = hp.mem_out_dim;  // 64
    const int N = H * H;
    const int half_d = D / 2;  // 128

    tracker.cached_sinpe_256 = sam3_sinusoidal_pe_2d(H, H, D);
    tracker.cached_sinpe_64 = sam3_sinusoidal_pe_2d(H, H, MD);

    // Compute axial CIS and reorder to [2, half_d, N] layout
    std::vector<float> rope_raw(N * D);
    sam3_compute_axial_cis(rope_raw.data(), D, H, H, 10000.0f, 1.0f);
    tracker.cached_axial_cis_reord.resize(2 * half_d * N);
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < half_d; ++i) {
            tracker.cached_axial_cis_reord[0 + i * 2 + n * D] =
                    rope_raw[n * D + i * 2 + 0];
            tracker.cached_axial_cis_reord[1 + i * 2 + n * D] =
                    rope_raw[n * D + i * 2 + 1];
        }

    tracker.pe_caches_valid = true;
}

// Official select_closest_cond_frames (sam3_tracker_utils.py): up to
// `max_cond` conditioning frames closest to the current frame — the closest
// one before it, the closest one at/after it, then the rest by |t - frame_idx|
// ascending. max_cond < 0 (SAM2 video predictor) keeps every frame.
static std::vector<int> sam3_select_closest_cond(
        const std::vector<int>& cond_frames, int frame_idx, int max_cond) {
    if (max_cond < 0 || (int)cond_frames.size() <= max_cond) return cond_frames;
    int before = INT_MIN, after = INT_MAX;
    for (int t : cond_frames) {
        if (t < frame_idx && t > before) before = t;
        if (t >= frame_idx && t < after) after = t;
    }
    std::vector<int> selected;
    if (before != INT_MIN) selected.push_back(before);
    if (after != INT_MAX) selected.push_back(after);
    std::vector<int> rest;
    for (int t : cond_frames)
        if (t != before && t != after) rest.push_back(t);
    std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) {
        return std::abs(a - frame_idx) < std::abs(b - frame_idx);
    });
    for (int t : rest) {
        if ((int)selected.size() >= max_cond) break;
        selected.push_back(t);
    }
    return selected;
}

// Official cal_mem_score (video_tracking_multiplex.py): per-frame memory
// selection score — sigmoid(obj_logit) rescaled to [0,1] (0 when the object
// is absent) times the best mask IoU — stored on the just-written
// non-conditioning memory slot for the next frame's frame_filter.
static void sam3_store_eff_iou_score(sam3_tracker& tracker,
                                     int inst_id,
                                     int frame_idx,
                                     float obj_logit,
                                     const std::vector<float>& iou_scores) {
    float best_iou = 0.0f;
    for (float v : iou_scores) best_iou = std::max(best_iou, v);
    const float sig = 1.0f / (1.0f + std::exp(-obj_logit));
    const float norm = obj_logit > 0.0f ? sig * 2.0f - 1.0f : 0.0f;
    auto it = tracker.mem_banks.find(inst_id);
    if (it != tracker.mem_banks.end()) {
        for (auto s = it->second.rbegin(); s != it->second.rend(); ++s)
            if (s->frame_index == frame_idx) {
                s->eff_iou_score = norm * best_iou;
                break;
            }
    }
    tracker.eff_history[inst_id][frame_idx] = norm * best_iou;
}

static sam3_prop_output sam3_propagate_single(
        sam3_tracker& tracker,
        sam3_state& state,
        const sam3_model& model,
        const sam3_masklet& masklet,
        const std::vector<sam3_memory_slot>& mem_bank,
        const std::vector<sam3_ptr_slot>& ptr_bank,
        int frame_idx,
        bool reverse) {
    sam3_prop_output output = {};
    const auto& hp = model.hparams;
    const int D = hp.neck_dim, MD = hp.mem_out_dim;
    const int H = sam3_eff_feat_size(state, hp);
    const int N = H * H;

    // ── Memory slot selection (official _prepare_memory_conditioned_features)
    // Conditioning frames first (official select_closest_cond_frames — no
    // directional filter: a reverse pass still attends to the prompt frame
    // recorded on the other side of the current frame), then non-conditioning
    // frames from the tracking-order past side, earliest first (t_pos = 1 ..
    // num_maskmem-1). With use_memory_selection the non-conditioning set is
    // the official frame_filter result (eff_iou_score threshold + adjacent
    // must-include); without it the bank's sliding window applies.
    std::vector<int> cond_slot_idx, nc_slot_idx;
    for (int i = 0; i < (int)mem_bank.size(); ++i)
        (mem_bank[i].is_cond_frame ? cond_slot_idx : nc_slot_idx).push_back(i);

    auto side_dist = [&](int slot) {
        return reverse ? mem_bank[slot].frame_index - frame_idx
                       : frame_idx - mem_bank[slot].frame_index;
    };

    std::vector<int> sel;
    {
        std::vector<int> cond_frames;
        for (int i : cond_slot_idx)
            cond_frames.push_back(mem_bank[i].frame_index);
        for (int t : sam3_select_closest_cond(cond_frames, frame_idx,
                                              hp.max_cond_frames_in_attn))
            for (int i : cond_slot_idx)
                if (mem_bank[i].frame_index == t) {
                    sel.push_back(i);
                    break;
                }
    }
    const int n_cond = (int)sel.size();

    // frame_filter valid frame indices (ascending, nearest last) — shared by
    // the non-conditioning memory slots and the object pointers, exactly as
    // in the official track_step.
    std::vector<int> ff_valid;
    if (hp.use_memory_selection) {
        const bool at_boundary =
                tracker.total_frames > 0 &&
                ((frame_idx == 0 && !reverse) ||
                 (frame_idx == tracker.total_frames - 1 && reverse));
        if (!at_boundary) {
            const int max_num =
                    std::min(tracker.total_frames > 0 ? tracker.total_frames
                                                      : hp.max_obj_ptrs,
                             (int)hp.max_obj_ptrs);
            const float mf_thr = hp.mf_threshold_x100 / 100.0f;
            const int must_include = reverse ? frame_idx + 1 : frame_idx - 1;
            // Candidates: the full-session eff_iou_score history on the
            // tracking-order past side. The official frame_filter scans the
            // whole (untrimmed) non-cond output dict; the memory bank's
            // sliding window alone would forget old frames, so the durable
            // eff_history is the scan source. Frames whose memory slot or
            // pointer has been evicted simply miss in the consumers below,
            // exactly like an official dict miss.
            std::vector<std::pair<int, float>>
                    scan;  // (frame, eff), nearest first
            auto hist = tracker.eff_history.find(masklet.instance_id);
            if (hist != tracker.eff_history.end())
                for (const auto& [t, e] : hist->second)
                    if ((reverse ? t - frame_idx : frame_idx - t) >= 1)
                        scan.push_back({t, e});
            std::stable_sort(scan.begin(), scan.end(),
                             [&](const std::pair<int, float>& a,
                                 const std::pair<int, float>& b) {
                                 const int da = reverse ? a.first - frame_idx
                                                        : frame_idx - a.first;
                                 const int db = reverse ? b.first - frame_idx
                                                        : frame_idx - b.first;
                                 return da < db;
                             });
            for (const auto& [t, e] : scan) {
                if ((int)ff_valid.size() >= max_num - 1) break;
                if (e > mf_thr) ff_valid.insert(ff_valid.begin(), t);
            }
            // The official filter appends the adjacent frame unconditionally
            // when missing from the list (a frame that was never processed
            // simply misses in the later dict lookup — same here).
            bool has_must = false;
            for (int t : ff_valid)
                if (t == must_include) {
                    has_must = true;
                    break;
                }
            if (!has_must) ff_valid.push_back(must_include);
        }
    }

    std::vector<int> nc;
    if (hp.use_memory_selection) {
        for (int t : ff_valid)
            for (int i : nc_slot_idx)
                if (mem_bank[i].frame_index == t) {
                    nc.push_back(i);
                    break;
                }
    } else {
        // Fixed sliding window: distance-ordered non-cond slots (earliest
        // first, closest last) on the tracking-order past side only.
        for (int i : nc_slot_idx)
            if (side_dist(i) >= 0) nc.push_back(i);
        std::stable_sort(nc.begin(), nc.end(), [&](int a, int b) {
            return side_dist(a) > side_dist(b);
        });
    }
    sel.insert(sel.end(), nc.begin(), nc.end());
    if (sel.empty()) return output;

    // ── Build prompt and prompt_pos via sam3_build_prompt_and_pos ─────────
    const int N_per_slot = N;

    const int n_sel = (int)sel.size();
    const int L = n_sel - n_cond;  // non-cond slots, earliest-first
    std::vector<std::vector<float>> slot_feats(n_sel), slot_pes(n_sel);
    std::vector<int> spatial_tpos(n_sel, 1);  // default t_pos=1 for non-cond
    sam3_ensure_tracker_pe_caches(tracker, hp, H);
    for (int s = 0; s < n_sel; ++s) {
        slot_feats[s].resize(MD * N_per_slot);
        ggml_backend_tensor_get(mem_bank[sel[s]].spatial_feats,
                                slot_feats[s].data(), 0,
                                MD * N_per_slot * sizeof(float));
        // Spatial PE is frame-invariant and belongs in the shared CPU cache.
        slot_pes[s] = tracker.cached_sinpe_64;
        // Official temporal position: cond -> 0; non-cond slot j (0-based,
        // earliest first) -> num_maskmem - (L - j), i.e. POSITIONAL, not the
        // raw frame distance. The closest non-cond slot gets t_pos =
        // num_maskmem-1 -> maskmem_tpos_enc[0], exactly as in Python.
        spatial_tpos[s] =
                (s < n_cond) ? 0 : (hp.num_maskmem - L + (s - n_cond));
    }

    // ── Object pointers (official use_obj_ptrs_in_encoder selection) ──────
    // Conditioning-frame pointers first (same closest-cond set as the memory
    // slots), then up to max_obj_ptrs-1 non-conditioning pointers from the
    // tracking-order past side only (frame_idx-1, -2, ... forward;
    // frame_idx+1, +2, ... reverse — official L1505-1527). Temporal positions
    // are non-negative tracking-order distances; with memory selection they
    // are the 1-based position in the frame_filter valid list (the raw frame
    // distance changes meaning once the filter drops frames). 0 is legal (the
    // conditioning frame itself, re-processed by the first forward call).
    std::vector<const sam3_ptr_slot*> sel_ptrs;
    {
        // Per-identity lookup: the same frame may legitimately hold both a
        // cond pointer (the prompt pass) and a non-cond one (its re-processed
        // pass), mirroring the official cond/non-cond output dicts.
        auto pick = [&](int t, bool cond) -> const sam3_ptr_slot* {
            const sam3_ptr_slot* best = nullptr;
            for (const auto& s : ptr_bank)
                if (s.frame_index == t && s.is_cond == cond) best = &s;
            return best;
        };
        std::vector<int> cond_frames;
        for (const auto& s : ptr_bank)
            if (s.is_cond) cond_frames.push_back(s.frame_index);
        for (int t : sam3_select_closest_cond(cond_frames, frame_idx,
                                              hp.max_cond_frames_in_attn)) {
            const sam3_ptr_slot* s = pick(t, true);
            if (s) sel_ptrs.push_back(s);
        }
        if (hp.use_memory_selection) {
            for (int d = 1; d <= (int)ff_valid.size() && d < hp.max_obj_ptrs;
                 ++d) {
                const sam3_ptr_slot* s =
                        pick(ff_valid[ff_valid.size() - d], false);
                if (s) sel_ptrs.push_back(s);
            }
        } else {
            std::vector<const sam3_ptr_slot*> cand;
            for (const auto& s : ptr_bank) {
                const int dist = reverse ? s.frame_index - frame_idx
                                         : frame_idx - s.frame_index;
                if (!s.is_cond && dist >= 1 && dist < hp.max_obj_ptrs)
                    cand.push_back(&s);
            }
            std::stable_sort(
                    cand.begin(), cand.end(),
                    [&](const sam3_ptr_slot* a, const sam3_ptr_slot* b) {
                        const int da = reverse ? a->frame_index - frame_idx
                                               : frame_idx - a->frame_index;
                        const int db = reverse ? b->frame_index - frame_idx
                                               : frame_idx - b->frame_index;
                        return da < db;  // nearest first (t_diff order)
                    });
            sel_ptrs.insert(sel_ptrs.end(), cand.begin(), cand.end());
        }
    }
    const int P = (int)sel_ptrs.size();
    std::vector<std::vector<float>> obj_ptrs(P);
    std::vector<int> ptr_tpos(P);
    for (int p = 0; p < P; ++p) {
        obj_ptrs[p].resize(D);
        ggml_backend_tensor_get(sel_ptrs[p]->ptr, obj_ptrs[p].data(), 0,
                                D * sizeof(float));
        if (hp.use_memory_selection && !sel_ptrs[p]->is_cond) {
            // position in the frame_filter valid list, nearest = 1
            const int t = sel_ptrs[p]->frame_index;
            ptr_tpos[p] = (int)ff_valid.size() -
                          (int)(std::find(ff_valid.begin(), ff_valid.end(), t) -
                                ff_valid.begin());
        } else {
            // Official: relative distance in tracking order, sign-folded by
            // tpos_sign_mul — the non-negative distance is identical in both
            // directions.
            ptr_tpos[p] = std::abs(frame_idx - sel_ptrs[p]->frame_index);
        }
    }

    // Sine-PE normalization: official divides by (min(num_frames,
    // max_obj_ptrs) - 1). Without a declared video length the denominator
    // is max_obj_ptrs - 1, which is exact for videos of 16+ frames.
    int t_diff_max = hp.max_obj_ptrs - 1;
    if (tracker.total_frames > 0)
        t_diff_max = std::min(tracker.total_frames, hp.max_obj_ptrs) - 1;

    auto pd = sam3_build_prompt_and_pos(
            model, slot_feats, slot_pes, spatial_tpos, obj_ptrs, ptr_tpos, H,
            &tracker.mem_tpos_enc, &tracker.mem_ptr_tpos_w,
            &tracker.mem_ptr_tpos_b, t_diff_max);

    // ── RoPE frequencies (cached) ──────────────────────────────────────
    sam3_ensure_tracker_pe_caches(tracker, hp, H);
    const int half_d = D / 2;  // 128
    const auto& rope_q_reord = tracker.cached_axial_cis_reord;
    // For cross-attn K: build rope_k_data for all M_spatial tokens
    std::vector<float> rope_k_data;
    if (pd.M_spatial > 0) {
        rope_k_data.resize(2 * half_d * pd.M_spatial);
        // Repeat the HxH axial CIS for each memory frame.
        for (int s = 0; s < pd.M_spatial / N; ++s)
            memcpy(rope_k_data.data() + s * D * N, rope_q_reord.data(),
                   D * N * sizeof(float));
    }

    // Fill the one-time caches for the immutable model weights used by
    // sam3_build_prompt_and_pos and for the frame-invariant propagate inputs
    // (rope_q/rope_k, src_pos, sparse, image_pe, dense_emb).  These are
    // uploaded once after each graph rebuild and reused afterwards.
    if (!tracker.mem_w_cache_valid) {
        tracker.mem_tpos_enc.assign((size_t)MD * hp.num_maskmem, 0.0f);
        if (model.mem_enc.tpos[0]) {
            sam3_read_f32(model.mem_enc.tpos[0], tracker.mem_tpos_enc.data(),
                          MD * hp.num_maskmem);
        }
        tracker.mem_ptr_tpos_w.assign((size_t)D * MD, 0.0f);
        tracker.mem_ptr_tpos_b.assign((size_t)MD, 0.0f);
        if (model.obj_ptr_tpos_w) {
            sam3_read_f32(model.obj_ptr_tpos_w, tracker.mem_ptr_tpos_w.data(),
                          D * MD);
            sam3_read_f32(model.obj_ptr_tpos_b, tracker.mem_ptr_tpos_b.data(),
                          MD);
        }
        tracker.mem_w_cache_valid = true;
    }

    // ── Build or reuse cached propagate graph ──────────────────────────
    // The graph topology is a pure function of M_total (total prompt tokens).
    // M_total stabilises after a few frames (once num_maskmem memory slots
    // are filled) and stays constant for the rest of the video.  Caching
    // eliminates per-frame graph build + alloc overhead and keeps tensor
    // addresses stable so that CUDA graph capture can actually hit.
    const bool prop_cached = (tracker.prop_ctx != nullptr) &&
                             (tracker.prop_M_total == pd.M_total);

    struct ggml_tensor *curr, *src_pos_t, *prompt_t, *prompt_pos_t;
    struct ggml_tensor *rope_q_t, *rope_k_t = nullptr;
    struct ggml_tensor *sparse_in, *image_pe, *dense_emb;
    struct ggml_tensor *trk_s0, *trk_s1;
    sam3_dec_result dec;
    struct ggml_context* ctx0;
    struct ggml_cgraph* graph;
    struct ggml_gallocr* galloc;

    if (prop_cached) {
        // Restore all tensor pointers from the cached graph.
        ctx0 = tracker.prop_ctx;
        graph = tracker.prop_graph;
        galloc = tracker.prop_galloc;
        curr = tracker.prop_inp_curr;
        src_pos_t = tracker.prop_inp_src_pos;
        prompt_t = tracker.prop_inp_prompt;
        prompt_pos_t = tracker.prop_inp_prompt_pos;
        rope_q_t = tracker.prop_inp_rope_q;
        rope_k_t = tracker.prop_inp_rope_k;
        sparse_in = tracker.prop_inp_sparse;
        image_pe = tracker.prop_inp_image_pe;
        dense_emb = tracker.prop_inp_dense_emb;
        trk_s0 = tracker.prop_inp_trk_s0;
        trk_s1 = tracker.prop_inp_trk_s1;
        dec.masks = tracker.prop_out_masks;
        dec.iou_pred = tracker.prop_out_iou;
        dec.obj_score = tracker.prop_out_obj;
        dec.sam_token = tracker.prop_out_sam_tok;
        dec.mask_tokens = tracker.prop_out_mask_toks;
    } else {
        // Invalidate stale cache
        if (tracker.prop_galloc) {
            ggml_gallocr_free(tracker.prop_galloc);
            tracker.prop_galloc = nullptr;
        }
        if (tracker.prop_ctx) {
            ggml_free(tracker.prop_ctx);
            tracker.prop_ctx = nullptr;
        }
        tracker.prop_graph = nullptr;

        const size_t buf_size =
                ggml_tensor_overhead() * 32768 + ggml_graph_overhead() * 2;
        struct ggml_init_params gparams = {buf_size, nullptr, true};
        ctx0 = ggml_init(gparams);
        if (!ctx0) return output;

        curr = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, N, 1);
        ggml_set_name(curr, "prop_curr");
        ggml_set_input(curr);

        src_pos_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D, N, 1);
        ggml_set_name(src_pos_t, "src_pos");
        ggml_set_input(src_pos_t);

        prompt_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, MD, pd.M_total, 1);
        ggml_set_name(prompt_t, "prompt");
        ggml_set_input(prompt_t);
        prompt_pos_t =
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, MD, pd.M_total, 1);
        ggml_set_name(prompt_pos_t, "prompt_pos");
        ggml_set_input(prompt_pos_t);

        rope_q_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 2, half_d, N);
        ggml_set_name(rope_q_t, "rope_q");
        ggml_set_input(rope_q_t);
        if (pd.M_spatial > 0) {
            rope_k_t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 2, half_d,
                                          pd.M_spatial);
            ggml_set_name(rope_k_t, "rope_k");
            ggml_set_input(rope_k_t);
        }

        auto* conditioned = sam3_build_mem_attn_graph(
                ctx0, model, curr, src_pos_t, prompt_t, prompt_pos_t, rope_q_t,
                rope_k_t, pd.num_obj_ptr_tokens,
                hp.is_sam2() &&
                        state.sam2_profile == AICORE_SAM2_PROFILE_CAMERA);
        auto* cond_spatial = ggml_reshape_4d(ctx0, conditioned, D, H, H, 1);

        // SAM2's head creates an empty point, then PromptEncoder pads another.
        sparse_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, D,
                                       hp.is_sam2() ? 2 : 1, 1);
        ggml_set_name(sparse_in, "prop_sparse");
        ggml_set_input(sparse_in);

        image_pe = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
        ggml_set_name(image_pe, "prop_pe");
        ggml_set_input(image_pe);
        dense_emb = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
        ggml_set_name(dense_emb, "prop_dense");
        ggml_set_input(dense_emb);

        // These constants survive graph reuse. INPUT alone permits their
        // storage to be overwritten after the last consumer in a compute.
        for (auto* constant :
             {src_pos_t, rope_q_t, rope_k_t, sparse_in, image_pe, dense_emb})
            if (constant) ggml_set_output(constant);

        const int H0 = H * 4, H1 = H * 2;
        trk_s0 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H0, H0, 1);
        ggml_set_name(trk_s0, "prop_trk_s0");
        ggml_set_input(trk_s0);
        trk_s1 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H1, H1, 1);
        ggml_set_name(trk_s1, "prop_trk_s1");
        ggml_set_input(trk_s1);

        dec = sam3_build_sam_dec_graph(
                ctx0, model, cond_spatial, image_pe, sparse_in, dense_emb,
                trk_s0, trk_s1, H,
                hp.is_sam2() &&
                        (state.sam2_profile != AICORE_SAM2_PROFILE_NATIVE));
        ggml_set_output(dec.masks);
        ggml_set_output(dec.iou_pred);
        ggml_set_output(dec.obj_score);
        ggml_set_output(dec.sam_token);
        if (dec.mask_tokens) ggml_set_output(dec.mask_tokens);

        graph = ggml_new_graph_custom(ctx0, 32768, false);
        ggml_build_forward_expand(graph, dec.masks);
        ggml_build_forward_expand(graph, dec.iou_pred);
        ggml_build_forward_expand(graph, dec.sam_token);
        if (dec.mask_tokens) ggml_build_forward_expand(graph, dec.mask_tokens);
        if (hp.is_sam_vit() ||
            (hp.is_sam2() && state.sam2_profile != AICORE_SAM2_PROFILE_NATIVE))
            sam_source_precision(ctx0, graph);
        ggml_build_forward_expand(graph, dec.obj_score);

        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(galloc, graph) ||
            !ggml_gallocr_alloc_graph(galloc, graph)) {
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
            return output;
        }

        // Cache the graph and all tensor pointers for subsequent frames.
        tracker.prop_ctx = ctx0;
        tracker.prop_graph = graph;
        tracker.prop_galloc = galloc;
        tracker.prop_M_total = pd.M_total;
        tracker.prop_inp_curr = curr;
        tracker.prop_inp_src_pos = src_pos_t;
        tracker.prop_inp_prompt = prompt_t;
        tracker.prop_inp_prompt_pos = prompt_pos_t;
        tracker.prop_inp_rope_q = rope_q_t;
        tracker.prop_inp_rope_k = rope_k_t;
        tracker.prop_inp_sparse = sparse_in;
        tracker.prop_inp_image_pe = image_pe;
        tracker.prop_inp_dense_emb = dense_emb;
        tracker.prop_inp_trk_s0 = trk_s0;
        tracker.prop_inp_trk_s1 = trk_s1;
        tracker.prop_out_masks = dec.masks;
        tracker.prop_out_iou = dec.iou_pred;
        tracker.prop_out_obj = dec.obj_score;
        tracker.prop_out_sam_tok = dec.sam_token;
        tracker.prop_out_mask_toks = dec.mask_tokens;
        tracker.prop_consts_uploaded =
                false;  // new tensors: re-upload constants
    }

    // Upload prompt data — the frame-dependent parts are uploaded every frame.
    ggml_backend_tensor_set(prompt_t, pd.prompt.data(), 0,
                            pd.prompt.size() * sizeof(float));
    ggml_backend_tensor_set(prompt_pos_t, pd.prompt_pos.data(), 0,
                            pd.prompt_pos.size() * sizeof(float));

    // All other inputs (rope_q/rope_k, src_pos, sparse, image_pe, dense_emb)
    // are frame-invariant — upload them only once after each graph rebuild.
    if (!tracker.prop_consts_uploaded) {
        ggml_backend_tensor_set(rope_q_t, rope_q_reord.data(), 0,
                                rope_q_reord.size() * sizeof(float));
        if (rope_k_t && !rope_k_data.empty())
            ggml_backend_tensor_set(rope_k_t, rope_k_data.data(), 0,
                                    rope_k_data.size() * sizeof(float));

        // Set default obj_score when pred_obj_scores=False (older SAM2 models)
        if (!model.sam_dec.obj_score_token) {
            auto* t = ggml_graph_get_tensor(graph, "sam_dec_obj_score");
            if (t) {
                float v = 10.0f;
                ggml_backend_tensor_set(t, &v, 0, sizeof(float));
            }
        }

        // Upload src_pos (sinusoidal PE 256-dim)
        ggml_backend_tensor_set(
                src_pos_t, tracker.cached_sinpe_256.data(), 0,
                tracker.cached_sinpe_256.size() * sizeof(float));

        // Upload not_a_point_embed, image_pe, dense_emb from state PE cache
        sam3_populate_pe_cache(state, model);
        for (int point = 0; point < sparse_in->ne[1]; ++point)
            ggml_backend_tensor_set(sparse_in, state.not_a_point_cache,
                                    point * D * sizeof(float),
                                    D * sizeof(float));
        ggml_backend_tensor_set(image_pe, state.dense_pe_cache.data(), 0,
                                state.dense_pe_cache.size() * sizeof(float));
        ggml_backend_tensor_set(
                dense_emb, state.dense_nomask_cache.data(), 0,
                state.dense_nomask_cache.size() * sizeof(float));
        tracker.prop_consts_uploaded = true;
    }

    // Copy tracker features from state to fresh input tensors.
    // GPU→GPU direct copy avoids the expensive GPU→CPU→GPU round trip
    // through a host staging buffer (~11 MB of DMA transfers per frame).
    // ggml_backend_tensor_copy requires matching layouts (same ne[] dims),
    // so we reshape the 3-D curr to 4-D [D,H,H,1] to match neck_trk[2].
    // The reshape is a zero-cost view — the graph still sees [D,N,1].
    {
        auto* curr_4d = ggml_reshape_4d(
                ctx0, curr, state.neck_trk[2]->ne[0], state.neck_trk[2]->ne[1],
                state.neck_trk[2]->ne[2], state.neck_trk[2]->ne[3]);
        ggml_backend_view_init(curr_4d);
        ggml_backend_tensor_copy(state.neck_trk[2], curr_4d);
    }
    ggml_backend_tensor_copy(state.neck_trk[0], trk_s0);
    ggml_backend_tensor_copy(state.neck_trk[1], trk_s1);

    if (!sam3_graph_compute(model.backend, graph, 4)) {
        // Don't free galloc/ctx0 — they're cached in tracker
        return output;
    }

    const int mhw = H * 4;
    const int num_mask_tokens = hp.sam_n_multimask + 1;  // 4

    // SAM2 with multimask_output_in_sam: read all masks, select best by IoU.
    // SAM3 / SAM2 without multimask: use first mask only.
    bool use_multimask = hp.is_sam2() && hp.multimask_output_in_sam;

    if (use_multimask) {
        // Read all 4 IoU predictions
        std::vector<float> all_ious(num_mask_tokens);
        ggml_backend_tensor_get(dec.iou_pred, all_ious.data(), 0,
                                num_mask_tokens * sizeof(float));
        if (!sam3_finite_values(all_ious.data(), all_ious.size())) {
            AICORE_LOG_ERROR("[sam3] ", "%s: non-finite multimask IoU output\n",
                             __func__);
            return {};
        }

        // Multimask uses mask tokens 1-3 (skip token 0 which is the single-mask
        // output)
        int best_idx = 1;
        float best_iou = all_ious[1];
        for (int m = 2; m < num_mask_tokens; ++m) {
            if (all_ious[m] > best_iou) {
                best_iou = all_ious[m];
                best_idx = m;
            }
        }

        output.n_masks = 1;
        output.mask_h = mhw;
        output.mask_w = mhw;
        output.mask_logits.resize(mhw * mhw);
        // Read best mask (offset by best_idx * mhw * mhw)
        ggml_backend_tensor_get(dec.masks, output.mask_logits.data(),
                                best_idx * mhw * mhw * sizeof(float),
                                mhw * mhw * sizeof(float));
        output.iou_scores.resize(1);
        output.iou_scores[0] = best_iou;
        ggml_backend_tensor_get(dec.obj_score, &output.obj_score, 0,
                                sizeof(float));

        // Object pointer token: use best multimask token if
        // use_multimask_token_for_obj_ptr
        output.sam_token.resize(D);
        if (hp.use_multimask_token_for_obj_ptr && dec.mask_tokens) {
            ggml_backend_tensor_get(dec.mask_tokens, output.sam_token.data(),
                                    best_idx * D * sizeof(float),
                                    D * sizeof(float));
        } else {
            ggml_backend_tensor_get(dec.sam_token, output.sam_token.data(), 0,
                                    D * sizeof(float));
        }
    } else {
        output.n_masks = 1;
        output.mask_h = mhw;
        output.mask_w = mhw;
        output.mask_logits.resize(mhw * mhw);
        ggml_backend_tensor_get(dec.masks, output.mask_logits.data(), 0,
                                mhw * mhw * sizeof(float));
        output.iou_scores.resize(1);
        ggml_backend_tensor_get(dec.iou_pred, output.iou_scores.data(), 0,
                                sizeof(float));
        ggml_backend_tensor_get(dec.obj_score, &output.obj_score, 0,
                                sizeof(float));
        output.sam_token.resize(D);
        ggml_backend_tensor_get(dec.sam_token, output.sam_token.data(), 0,
                                D * sizeof(float));
    }

    if (!sam3_finite(output.obj_score) ||
        !sam3_finite_values(output.iou_scores.data(),
                            output.iou_scores.size()) ||
        !sam3_finite_values(output.mask_logits.data(),
                            output.mask_logits.size()) ||
        !sam3_finite_values(output.sam_token.data(), output.sam_token.size())) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: non-finite propagation decoder output\n",
                         __func__);
        return {};
    }

    // NOTE: galloc and ctx0 are cached in tracker (prop_galloc / prop_ctx).
    // They are freed by sam3_tracker_reset, NOT here.
    return output;
}

static std::vector<std::pair<int, int>> sam3_match_detections(
        const std::vector<sam3_masklet>& masklets,
        const std::vector<sam3_detection>& dets,
        const std::vector<sam3_mask>& prop_masks,
        float iou_threshold) {
    std::vector<std::pair<int, int>> matches;
    if (masklets.empty() || dets.empty()) return matches;
    int n_m = (int)masklets.size(), n_d = (int)dets.size();
    std::vector<bool> dm(n_d, false);
    for (int i = 0; i < n_m; ++i) {
        if (i >= (int)prop_masks.size() || prop_masks[i].data.empty()) continue;
        int bj = -1;
        float bi = iou_threshold;
        for (int j = 0; j < n_d; ++j) {
            if (dm[j] || dets[j].mask.data.empty()) continue;
            int w = prop_masks[i].width, h = prop_masks[i].height;
            if (w != dets[j].mask.width || h != dets[j].mask.height) continue;
            float iou = sam3_mask_iou(prop_masks[i].data.data(),
                                      dets[j].mask.data.data(), w * h);
            if (iou > bi) {
                bi = iou;
                bj = j;
            }
        }
        if (bj >= 0) {
            matches.push_back({i, bj});
            dm[bj] = true;
        }
    }
    return matches;
}

static void sam3_update_tracker(sam3_tracker& tracker,
                                int frame_idx,
                                bool reverse) {
    // Hotstart age / keep-alive staleness are measured in *tracking order*,
    // so they fold to the frame distance in either direction.
    for (auto it = tracker.pending.begin(); it != tracker.pending.end();) {
        int age = reverse ? (it->first_frame - frame_idx)
                          : (frame_idx - it->first_frame);
        if (age >= tracker.params.hotstart_delay && it->mds_sum > 0) {
            it->confirmed = true;
            tracker.masklets.push_back(std::move(*it));
            it = tracker.pending.erase(it);
        } else if (age >= tracker.params.hotstart_delay) {
            tracker.mem_banks.erase(it->instance_id);
            tracker.ptr_banks.erase(it->instance_id);
            tracker.eff_history.erase(it->instance_id);
            it = tracker.pending.erase(it);
        } else
            ++it;
    }
    for (auto it = tracker.masklets.begin(); it != tracker.masklets.end();) {
        int idle = reverse ? (it->last_seen - frame_idx)
                           : (frame_idx - it->last_seen);
        if (idle > tracker.params.max_keep_alive) {
            tracker.mem_banks.erase(it->instance_id);
            tracker.ptr_banks.erase(it->instance_id);
            tracker.eff_history.erase(it->instance_id);
            it = tracker.masklets.erase(it);
        } else
            ++it;
    }
}

static bool sam3_encode_memory(
        sam3_tracker& tracker,
        sam3_state& state,
        const sam3_model& model,
        int inst_id,
        const float* mask_logits,
        int mask_h,
        int mask_w,
        int frame_idx,
        bool is_cond,
        float obj_score,
        const sam3_prop_output* conditioning_output = nullptr) {
    if (!mask_logits || mask_h <= 0 || mask_w <= 0 || !sam3_finite(obj_score) ||
        !sam3_finite_values(mask_logits,
                            static_cast<size_t>(mask_h) * mask_w)) {
        AICORE_LOG_ERROR("[sam3] ", "%s: invalid/non-finite memory input\n",
                         __func__);
        return false;
    }
    const auto& hp = model.hparams;
    const bool camera =
            hp.is_sam2() && state.sam2_profile == AICORE_SAM2_PROFILE_CAMERA;
    const int D = hp.neck_dim, MD = hp.mem_out_dim;
    const int H = sam3_eff_feat_size(state, hp);
    const int HIGH_RES = sam3_eff_img_size(state, hp);
    const int INTERPOL = H * 16;

    // Mask preprocessing: mask_logits → HIGH_RES → sigmoid → scale/bias →
    // INTERPOL
    auto m_hires = sam3_bilinear_interpolate(mask_logits, mask_w, mask_h,
                                             HIGH_RES, HIGH_RES);
    const float sig_scale = hp.sigmoid_scale(), sig_bias = hp.sigmoid_bias();
    if (!sam3_finite(sig_scale) || !sam3_finite(sig_bias)) return false;
    for (auto& v : m_hires) {
        const float s = sam3_sigmoid_finite(v);
        if (!sam3_finite(s)) return false;
        v = s * sig_scale + sig_bias;
    }
    auto m_interp = sam3_bilinear_interpolate(m_hires.data(), HIGH_RES,
                                              HIGH_RES, INTERPOL, INTERPOL);
    if (!sam3_finite_values(m_interp.data(), m_interp.size())) return false;

    const size_t bs = ggml_tensor_overhead() * 16384 + ggml_graph_overhead();
    struct ggml_init_params gp = {bs, nullptr, true};

    // ── Build or reuse the cached memory-encoder graph ──────────────────
    // The topology is a pure function of (hparams, H); rebuild only when H
    // changes.  Reuse keeps tensor addresses stable so CUDA graph capture
    // hits, and eliminates the per-frame ggml_init/build/alloc/free cycle.
    const bool mem_cached =
            (tracker.mem_ctx != nullptr) && (tracker.mem_H == H);

    struct ggml_context* ctx0;
    struct ggml_gallocr* ga;
    struct ggml_tensor *mask_in, *pix_in_raw, *mem_out;

    if (mem_cached) {
        ctx0 = tracker.mem_ctx;
        ga = tracker.mem_galloc;
        mask_in = tracker.mem_inp_mask;
        pix_in_raw = tracker.mem_inp_pix;
        mem_out = tracker.mem_out;
    } else {
        // Invalidate stale cache
        if (tracker.mem_galloc) {
            ggml_gallocr_free(tracker.mem_galloc);
            tracker.mem_galloc = nullptr;
        }
        if (tracker.mem_ctx) {
            ggml_free(tracker.mem_ctx);
            tracker.mem_ctx = nullptr;
        }
        tracker.mem_graph = nullptr;

        ctx0 = ggml_init(gp);
        if (!ctx0) return false;

        mask_in = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, INTERPOL, INTERPOL, 1,
                                     1);
        ggml_set_name(mask_in, "mem_mask");
        ggml_set_input(mask_in);

        // Learned mask downsampler: 4 stages conv+LN+GELU + final 1×1
        // Conv output is in ggml "conv" layout. permute(1,2,0,3) converts to
        // "internal" layout where ne[0]=channel for LN2d. permute(2,0,1,3)
        // converts back to "conv" layout.
        auto* ds = mask_in;
        for (int s = 0; s < 4; ++s) {
            int out_ch = (int)model.mem_enc.ds_conv_w[s]->ne[3];
            ds = sam2_conv_2d(ctx0, model.mem_enc.ds_conv_w[s], ds, 2, 1,
                              camera);
            ds = ggml_add(ctx0, ds,
                          ggml_reshape_4d(ctx0, model.mem_enc.ds_conv_b[s], 1,
                                          1, out_ch, 1));
            ds = ggml_cont(ctx0,
                           ggml_permute(ctx0, ds, 1, 2, 0,
                                        3));  // conv→internal (ne[0]=channel)
            ds = sam3_layer_norm_2d(ctx0, ds, model.mem_enc.ds_norm_w[s],
                                    model.mem_enc.ds_norm_b[s]);
            ds = camera ? ggml_gelu_erf(ctx0, ds) : ggml_gelu(ctx0, ds);
            ds = ggml_cont(
                    ctx0, ggml_permute(ctx0, ds, 2, 0, 1, 3));  // internal→conv
        }
        ds = sam2_conv_2d(ctx0, model.mem_enc.ds_conv_w[4], ds, 1, 0, camera);
        ds = ggml_add(
                ctx0, ds,
                ggml_reshape_4d(ctx0, model.mem_enc.ds_conv_b[4], 1, 1, D, 1));
        ds = ggml_cont(ctx0, ggml_permute(ctx0, ds, 1, 2, 0,
                                          3));  // conv→internal [D, ...]

        // Pixel projection — use fresh input tensor to avoid pulling in the
        // entire ViT+neck recomputation from state.neck_trk[2]'s dependency
        // tree
        pix_in_raw = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, D, H, H, 1);
        ggml_set_name(pix_in_raw, "mem_pix_feat");
        ggml_set_input(pix_in_raw);
        auto* pix_in =
                ggml_cont(ctx0, ggml_permute(ctx0, pix_in_raw, 2, 0, 1, 3));
        auto* pix = sam2_conv_2d(ctx0, model.mem_enc.pix_proj_w, pix_in, 1, 0,
                                 camera);
        pix = ggml_add(
                ctx0, pix,
                ggml_reshape_4d(ctx0, model.mem_enc.pix_proj_b, 1, 1, D, 1));
        pix = ggml_cont(ctx0, ggml_permute(ctx0, pix, 1, 2, 0, 3));

        // Fusion: ADD (not multiply)
        auto* fused = ggml_add(ctx0, pix, ds);
        for (int i = 0; i < 2; ++i)
            fused = sam3_cxblock_forward(
                    ctx0, fused, model.mem_enc.fuser_dw_w[i],
                    model.mem_enc.fuser_dw_b[i], model.mem_enc.fuser_norm_w[i],
                    model.mem_enc.fuser_norm_b[i], model.mem_enc.fuser_fc1_w[i],
                    model.mem_enc.fuser_fc1_b[i], model.mem_enc.fuser_fc2_w[i],
                    model.mem_enc.fuser_fc2_b[i], model.mem_enc.fuser_gamma[i],
                    camera);
        auto* fused_out =
                ggml_cont(ctx0, ggml_permute(ctx0, fused, 2, 0, 1, 3));
        auto* mo = sam2_conv_2d(ctx0, model.mem_enc.out_proj_w, fused_out, 1, 0,
                                camera);
        mo = ggml_add(
                ctx0, mo,
                ggml_reshape_4d(ctx0, model.mem_enc.out_proj_b, 1, 1, MD, 1));
        mem_out = ggml_cont(ctx0, ggml_permute(ctx0, mo, 1, 2, 0, 3));
        // The original camera stores memory in BF16, then promotes it before
        // attention. Keep that rounding while reusing the F32 slot contract.
        if (camera)
            mem_out = ggml_cast(ctx0, ggml_cast(ctx0, mem_out, GGML_TYPE_BF16),
                                GGML_TYPE_F32);
        ggml_set_name(mem_out, "mem_out");
        ggml_set_output(mem_out);

        auto* g = ggml_new_graph_custom(ctx0, 16384, false);
        ggml_build_forward_expand(g, mem_out);
        if (camera) sam_source_precision(ctx0, g);
        ga = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(model.backend));
        if (!ggml_gallocr_reserve(ga, g) || !ggml_gallocr_alloc_graph(ga, g)) {
            ggml_gallocr_free(ga);
            ggml_free(ctx0);
            return false;
        }

        tracker.mem_ctx = ctx0;
        tracker.mem_graph = g;
        tracker.mem_galloc = ga;
        tracker.mem_H = H;
        tracker.mem_inp_mask = mask_in;
        tracker.mem_inp_pix = pix_in_raw;
        tracker.mem_out = mem_out;
    }

    ggml_backend_tensor_set(mask_in, m_interp.data(), 0,
                            m_interp.size() * sizeof(float));
    // Copy pixel features from state tensor to fresh input — GPU→GPU direct.
    ggml_backend_tensor_copy(state.neck_trk[2], pix_in_raw);
    if (!sam3_graph_compute(model.backend, tracker.mem_graph, 4)) {
        // Keep the cached graph; a later frame may succeed.
        return false;
    }

    // Read back only when occlusion requires CPU-side post-processing. The
    // common path keeps the result on the GPU and copies it into the slot.
    std::vector<float> md;
    const bool need_noobj = (obj_score <= 0.0f && model.no_obj_embed_spatial);
    if (need_noobj) {
        md.resize(MD * H * H);
        ggml_backend_tensor_get(mem_out, md.data(), 0,
                                md.size() * sizeof(float));

        // Apply no_obj_embed_spatial if occluded (SAM2.1 only).
        if (need_noobj) {
            std::vector<float> no_obj_emb(MD);
            auto* noe = model.no_obj_embed_spatial;
            if (noe->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> tmp(MD);
                ggml_backend_tensor_get(noe, tmp.data(), 0,
                                        MD * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(tmp.data(), no_obj_emb.data(), MD);
            } else {
                ggml_backend_tensor_get(noe, no_obj_emb.data(), 0,
                                        MD * sizeof(float));
            }
            for (int i = 0; i < MD * H * H; ++i) md[i] += no_obj_emb[i % MD];
        }
    }

    // The bank slot owns its tensor and buffer; eviction releases both.
    sam3_memory_slot slot;
    const ggml_init_params tp = {ggml_tensor_overhead(), nullptr, true};
    slot.ctx.reset(ggml_init(tp));
    auto* st = ggml_new_tensor_4d(slot.ctx.get(), GGML_TYPE_F32, MD, H, H, 1);
    slot.buffer.reset(
            ggml_backend_alloc_ctx_tensors(slot.ctx.get(), model.backend));
    if (need_noobj) {
        // Occluded (SAM2.1): blend on CPU and upload the modified copy.
        ggml_backend_tensor_set(st, md.data(), 0, md.size() * sizeof(float));
    } else {
        // GPU→GPU direct copy: avoid the GPU→CPU→GPU round trip through a
        // host staging buffer (~1.3 MB of DMA per frame).
        ggml_backend_tensor_copy(mem_out, st);
    }

    slot.spatial_feats = st;
    slot.frame_index = frame_idx;
    slot.is_cond_frame = is_cond;
    if (conditioning_output) slot.conditioning_output = *conditioning_output;
    auto& bk = tracker.mem_banks[inst_id];
    bk.push_back(std::move(slot));
    while ((int)bk.size() > hp.num_maskmem) {
        bool removed = false;
        for (auto it = bk.begin(); it != bk.end(); ++it)
            if (!it->is_cond_frame) {
                bk.erase(it);
                removed = true;
                break;
            }
        if (!removed) bk.erase(bk.begin() + 1);
    }
    // NOTE: mem_ctx / mem_galloc are cached in tracker and freed by
    // sam3_tracker_reset, NOT here.
    return true;
}

static void sam3_store_obj_ptr(sam3_tracker& tracker,
                               const sam3_model& model,
                               int inst_id,
                               const float* pd,
                               int frame_idx,
                               bool is_cond) {
    const int D = model.hparams.neck_dim;
    auto& bk = tracker.ptr_banks[inst_id];
    // One stored pointer per frame and conditioning identity.
    for (auto& s : bk)
        if (s.frame_index == frame_idx && s.is_cond == is_cond) {
            ggml_backend_tensor_set(s.ptr, pd, 0, D * sizeof(float));
            return;
        }
    sam3_ptr_slot slot;
    const ggml_init_params tp = {ggml_tensor_overhead(), nullptr, true};
    slot.ctx.reset(ggml_init(tp));
    slot.ptr = ggml_new_tensor_2d(slot.ctx.get(), GGML_TYPE_F32, D, 1);
    slot.buffer.reset(
            ggml_backend_alloc_ctx_tensors(slot.ctx.get(), model.backend));
    ggml_backend_tensor_set(slot.ptr, pd, 0, D * sizeof(float));
    slot.frame_index = frame_idx;
    slot.is_cond = is_cond;
    bk.push_back(std::move(slot));
    // The SAM2 camera predictor retains num_maskmem non-conditioning outputs;
    // pointer attention reads that same bounded history. Full-video tracking
    // retains the model's longer pointer window. Keep every camera prompt
    // pointer separately, as in cond_frame_outputs.
    const auto& hp = model.hparams;
    const bool camera = hp.is_sam2() && tracker.total_frames <= 0;
    const int cond_budget =
            camera ? int(std::count_if(
                             bk.begin(), bk.end(),
                             [](const sam3_ptr_slot& s) { return s.is_cond; }))
                   : std::max(0, hp.max_cond_frames_in_attn);
    const int cap = (camera ? hp.num_maskmem : hp.max_obj_ptrs) + cond_budget;
    while ((int)bk.size() > cap) {
        bool evicted = false;
        for (auto it = bk.begin(); it != bk.end(); ++it)
            if (!it->is_cond) {
                bk.erase(it);
                evicted = true;
                break;
            }
        if (!evicted) bk.erase(bk.begin());
    }
}

sam3_tracker_ptr sam3_create_tracker(const sam3_model& model,
                                     const sam3_video_params& params) {
    if (model.hparams.is_sam2()) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: ERROR: text-prompted tracker not available for SAM2 "
                "(use sam3_create_visual_tracker instead)\n",
                __func__);
        return nullptr;
    }
    sam3_tracker_ptr tracker(new sam3_tracker());
    tracker->params = params;
    tracker->total_frames = params.total_frames;
    SAM3_LOG(1, "%s: tracker created (hotstart=%d, max_keep_alive=%d)\n",
             __func__, params.hotstart_delay, params.max_keep_alive);
    return tracker;
}

void sam3_tracker_set_text_prompt(sam3_tracker& tracker,
                                  const std::string& text) {
    tracker.params.text_prompt = text;
}

sam3_result sam3_track_frame(sam3_tracker& tracker,
                             sam3_state& state,
                             const sam3_model& model,
                             const sam3_image& frame) {
    sam3_probe_backend_scope scope(model);
    if (model.hparams.visual_only) {
        AICORE_LOG_ERROR(
                "[sam3] ",
                "%s: ERROR: track_frame not available on visual-only model "
                "(use sam3_propagate_frame instead)\n",
                __func__);
        return sam3_result{};
    }

    sam3_result result;
    const int D = model.hparams.neck_dim;
    if (!sam3_encode_image(state, model, frame)) return result;
    const int fi = tracker.frame_index;

    std::map<int, sam3_mask> pm;
    std::map<int, sam3_prop_output> po;
    for (auto& ml : tracker.masklets) {
        int id = ml.instance_id;
        auto im = tracker.mem_banks.find(id);
        if (im == tracker.mem_banks.end() || im->second.empty()) continue;
        // A conditioning frame owns its prediction and encoded memory.
        // Replaying that frame returns the stored output without adding a
        // second non-conditioning memory for the same image.
        auto cached = std::find_if(
                im->second.begin(), im->second.end(),
                [fi](const sam3_memory_slot& slot) {
                    return slot.is_cond_frame && slot.frame_index == fi &&
                           !slot.conditioning_output.mask_logits.empty();
                });
        const auto& prediction =
                cached != im->second.end()
                        ? cached->conditioning_output
                        : (po[id] = sam3_propagate_single(
                                   tracker, state, model, ml, im->second,
                                   tracker.ptr_banks[id], fi, false));
        if (prediction.mask_logits.empty()) continue;
        auto rs = sam3_bilinear_interpolate(
                prediction.mask_logits.data(), prediction.mask_w,
                prediction.mask_h, state.orig_width, state.orig_height);
        pm[id].width = state.orig_width;
        pm[id].height = state.orig_height;
        pm[id].data.resize(state.orig_width * state.orig_height);
        int fg = 0;
        for (int p = 0; p < (int)rs.size(); ++p) {
            bool f = rs[p] > 0.0f;
            pm[id].data[p] = f ? 255 : 0;
            if (f) fg++;
        }
        ml.last_score = prediction.iou_scores[0];
        ml.last_seen = fi;
        float cov = (float)fg / (state.orig_width * state.orig_height);
        ml.mds_sum += (cov > 0.001f && prediction.obj_score > 0.0f) ? 1 : -1;
    }
    for (auto& ml : tracker.pending) {
        int id = ml.instance_id;
        auto im = tracker.mem_banks.find(id);
        if (im == tracker.mem_banks.end() || im->second.empty()) continue;
        auto p2 = sam3_propagate_single(tracker, state, model, ml, im->second,
                                        tracker.ptr_banks[id], fi, false);
        if (!p2.mask_logits.empty()) {
            ml.last_score = p2.iou_scores[0];
            ml.last_seen = fi;
            auto r2 = sam3_bilinear_interpolate(
                    p2.mask_logits.data(), p2.mask_w, p2.mask_h,
                    state.orig_width, state.orig_height);
            auto& mask = pm[id];
            mask.width = state.orig_width;
            mask.height = state.orig_height;
            mask.data.resize(r2.size());
            int fg2 = 0;
            for (size_t p = 0; p < r2.size(); ++p) {
                mask.data[p] = r2[p] > 0.0f ? 255 : 0;
                if (mask.data[p]) fg2++;
            }
            float c2 = (float)fg2 / (state.orig_width * state.orig_height);
            ml.mds_sum += (c2 > 0.001f && p2.obj_score > 0.0f) ? 1 : -1;
            sam3_encode_memory(tracker, state, model, id, p2.mask_logits.data(),
                               p2.mask_h, p2.mask_w, fi, false, p2.obj_score);
            if (model.hparams.use_memory_selection)
                sam3_store_eff_iou_score(tracker, id, fi, p2.obj_score,
                                         p2.iou_scores);
            std::vector<float> op(D);
            sam3_extract_obj_ptr_cpu(model, p2.sam_token.data(), p2.obj_score,
                                     op.data());
            sam3_store_obj_ptr(tracker, model, id, op.data(), fi, false);
        }
    }
    sam3_result nd;
    if (!tracker.params.text_prompt.empty()) {
        sam3_pcs_params pcs;
        pcs.text_prompt = tracker.params.text_prompt;
        pcs.score_threshold = tracker.params.score_threshold;
        pcs.nms_threshold = tracker.params.nms_threshold;
        nd = sam3_segment_pcs(state, model, pcs);
    }
    // Match new PCS detections against ALL tracked objects (both active AND
    // pending) so that the same object isn't detected as a new instance every
    // frame.
    std::vector<sam3_masklet> all_tracked;
    std::vector<sam3_mask> all_tracked_masks;
    for (auto& ml : tracker.masklets) {
        all_tracked.push_back(ml);
        auto it = pm.find(ml.instance_id);
        all_tracked_masks.push_back(it != pm.end() ? it->second : sam3_mask{});
    }
    for (auto& ml : tracker.pending) {
        all_tracked.push_back(ml);
        auto it = pm.find(ml.instance_id);
        all_tracked_masks.push_back(it != pm.end() ? it->second : sam3_mask{});
    }
    auto mat =
            sam3_match_detections(all_tracked, nd.detections, all_tracked_masks,
                                  tracker.params.assoc_iou_threshold);
    std::vector<bool> dmat(nd.detections.size(), false);
    for (auto& m : mat) {
        dmat[m.second] = true;
        // Update last_seen on the matched masklet (in active or pending)
        int mid = all_tracked[m.first].instance_id;
        for (auto& ml : tracker.masklets)
            if (ml.instance_id == mid) {
                ml.last_seen = fi;
                break;
            }
        for (auto& ml : tracker.pending)
            if (ml.instance_id == mid) {
                ml.last_seen = fi;
                ml.mds_sum++;
                break;
            }
    }
    // Map: pending instance_id → PCS detection index (for display)
    std::map<int, int> pending_det_idx;

    for (int j = 0; j < (int)nd.detections.size(); ++j) {
        if (dmat[j]) continue;
        sam3_masklet ml;
        ml.instance_id = tracker.next_inst_id++;
        ml.first_frame = fi;
        ml.last_seen = fi;
        ml.last_score = nd.detections[j].score;
        ml.mds_sum = 1;
        pending_det_idx[ml.instance_id] = j;

        // Encode the detection's mask into memory so subsequent frames can
        // propagate from it.  Without this, pending masklets have no memory
        // and propagation returns empty on all future frames.
        const auto& det = nd.detections[j];
        if (!det.mask.data.empty()) {
            // Build mask logits from the PCS detection's binary mask.
            const int mh = sam3_eff_feat_size(state, model.hparams) * 4,
                      mw = mh;
            // Resize to mh×mw logit space: inside mask → +5.0, outside → -5.0.
            std::vector<float> det_logits(mh * mw);
            for (int r = 0; r < mh; ++r) {
                for (int c = 0; c < mw; ++c) {
                    int sx = c * det.mask.width / mw;
                    int sy = r * det.mask.height / mh;
                    sx = std::min(sx, det.mask.width - 1);
                    sy = std::min(sy, det.mask.height - 1);
                    det_logits[r * mw + c] =
                            (det.mask.data[sy * det.mask.width + sx] > 127)
                                    ? 5.0f
                                    : -5.0f;
                }
            }
            sam3_encode_memory(tracker, state, model, ml.instance_id,
                               det_logits.data(), mh, mw, fi, true, 1.0f);

            // Store a dummy object pointer (from no_obj_ptr since we don't
            // have a SAM token from PCS — PCS uses a different decoder)
            std::vector<float> no_ptr(D);
            auto* nop = model.tensors.at("no_obj_ptr");
            if (nop->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> tmp(D);
                ggml_backend_tensor_get(nop, tmp.data(), 0,
                                        D * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(tmp.data(), no_ptr.data(), D);
            } else {
                ggml_backend_tensor_get(nop, no_ptr.data(), 0,
                                        D * sizeof(float));
            }
            sam3_store_obj_ptr(tracker, model, ml.instance_id, no_ptr.data(),
                               fi, true);
        }

        tracker.pending.push_back(std::move(ml));
    }
    for (auto& ml : tracker.masklets) {
        int id = ml.instance_id;
        auto it = po.find(id);
        if (it == po.end() || it->second.mask_logits.empty()) continue;
        sam3_encode_memory(tracker, state, model, id,
                           it->second.mask_logits.data(), it->second.mask_h,
                           it->second.mask_w, fi, false, it->second.obj_score);
        if (model.hparams.use_memory_selection)
            sam3_store_eff_iou_score(tracker, id, fi, it->second.obj_score,
                                     po[id].iou_scores);
        std::vector<float> op(D);
        sam3_extract_obj_ptr_cpu(model, it->second.sam_token.data(),
                                 it->second.obj_score, op.data());
        sam3_store_obj_ptr(tracker, model, id, op.data(), fi, false);
    }
    sam3_update_tracker(tracker, fi, false);

    // Helper: build detection from a mask and add to result
    auto add_mask_to_result = [&](int inst_id, float score,
                                  const sam3_mask& mask) {
        if (mask.data.empty()) return;
        sam3_detection det;
        det.instance_id = inst_id;
        det.score = score;
        det.mask = mask;
        det.mask.instance_id = inst_id;
        det.mask.iou_score = score;
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (int p = 0; p < (int)det.mask.data.size(); ++p)
            if (det.mask.data[p] > 127) {
                int x = p % det.mask.width, y = p / det.mask.width;
                x0 = std::min(x0, (float)x);
                y0 = std::min(y0, (float)y);
                x1 = std::max(x1, (float)x);
                y1 = std::max(y1, (float)y);
            }
        if (x0 <= x1) det.box = {x0, y0, x1, y1};
        result.detections.push_back(std::move(det));
    };

    // Include confirmed (active) masklet propagation results
    for (auto& ml : tracker.masklets) {
        auto it = pm.find(ml.instance_id);
        if (it != pm.end())
            add_mask_to_result(ml.instance_id, ml.last_score, it->second);
    }

    // Include pending masklet results: on the detection frame, use the PCS
    // detection mask; on subsequent frames, use the propagated mask.
    for (auto& ml : tracker.pending) {
        auto it = pm.find(ml.instance_id);
        if (it != pm.end() && !it->second.data.empty()) {
            // Propagated mask available (frame > detection frame)
            add_mask_to_result(ml.instance_id, ml.last_score, it->second);
        } else {
            // First detection frame: use the PCS detection's mask+box directly
            auto di = pending_det_idx.find(ml.instance_id);
            if (di != pending_det_idx.end() &&
                di->second < (int)nd.detections.size()) {
                const auto& det = nd.detections[di->second];
                if (!det.mask.data.empty()) {
                    add_mask_to_result(ml.instance_id, ml.last_score, det.mask);
                }
            }
        }
    }
    sam3_resolve_overlaps(result.detections);
    for (auto& d : result.detections) {
        if (d.mask.data.empty()) continue;
        sam3_fill_holes(d.mask.data.data(), d.mask.width, d.mask.height,
                        tracker.params.fill_hole_area);
        sam3_remove_sprinkles(d.mask.data.data(), d.mask.width, d.mask.height,
                              tracker.params.fill_hole_area);
    }
    tracker.frame_index++;
    return result;
}

bool sam3_refine_instance(sam3_tracker& tracker,
                          sam3_state& state,
                          const sam3_model& model,
                          int instance_id,
                          const std::vector<sam3_point>& pos_points,
                          const std::vector<sam3_point>& neg_points,
                          int frame_idx) {
    const int D = model.hparams.neck_dim;
    sam3_masklet* tgt = nullptr;
    for (auto& ml : tracker.masklets)
        if (ml.instance_id == instance_id) {
            tgt = &ml;
            break;
        }
    if (!tgt)
        for (auto& ml : tracker.pending)
            if (ml.instance_id == instance_id) {
                tgt = &ml;
                break;
            }
    if (!tgt) {
        AICORE_LOG_ERROR("[sam3] ", "%s: instance %d not found\n", __func__,
                         instance_id);
        return false;
    }
    sam3_pvs_params pvs;
    pvs.pos_points = pos_points;
    pvs.neg_points = neg_points;
    pvs.multimask = false;
    auto r = sam3_segment_pvs(state, model, pvs);
    if (r.detections.empty()) return false;
    // Conditioning frame: -1 = the frame just tracked / encoded; an explicit
    // value conditions on that frame (official add_prompt at any frame).
    if (frame_idx < -1) {
        AICORE_LOG_ERROR("[sam3] ", "%s: invalid frame_idx %d\n", __func__,
                         frame_idx);
        return false;
    }
    int fi =
            (frame_idx >= 0) ? frame_idx : std::max(0, tracker.frame_index - 1);
    const auto& rdet = r.detections[0];
    tgt->last_score = rdet.score;
    tgt->last_seen = fi;
    std::vector<float> op(D);
    if (!rdet.sam_token.empty()) {
        sam3_extract_obj_ptr_cpu(model, rdet.sam_token.data(),
                                 rdet.obj_score_logit, op.data());
    } else {
        std::fill(op.begin(), op.end(), 0.0f);
    }
    sam3_store_obj_ptr(tracker, model, instance_id, op.data(), fi, false);
    // Official propagate_in_video(start_frame_idx) semantics: the next
    // forward propagate re-processes the refined frame first.
    tracker.frame_index = fi;
    return true;
}

int sam3_tracker_add_instance(sam3_tracker& tracker,
                              sam3_state& state,
                              const sam3_model& model,
                              const sam3_pvs_params& pvs_params,
                              int frame_idx) {
    const int D = model.hparams.neck_dim;
    const int mask_hw = sam3_eff_feat_size(state, model.hparams) * 4;

    // Run PVS to get the segmentation mask
    auto r = sam3_segment_pvs(state, model, pvs_params);
    if (r.detections.empty()) {
        AICORE_LOG_ERROR("[sam3] ", "%s: PVS returned no masks\n", __func__);
        return -1;
    }

    const auto& det = r.detections[0];
    if (det.mask.data.empty()) {
        AICORE_LOG_PRINT("[sam3] ", "%s: PVS mask is empty\n", __func__);
        return -1;
    }

    int inst_id = tracker.next_inst_id++;
    // Conditioning frame: -1 = the frame just tracked / encoded (frame 0 on a
    // fresh tracker); an explicit value conditions on that frame — the caller
    // must have encoded its image. This is what enables starting a track at
    // an arbitrary video position (e.g. reverse tracking from frame N).
    if (frame_idx < -1) {
        AICORE_LOG_ERROR("[sam3] ", "%s: invalid frame_idx %d\n", __func__,
                         frame_idx);
        return -1;
    }
    int fi =
            (frame_idx >= 0) ? frame_idx : std::max(0, tracker.frame_index - 1);

    // Encode into memory bank
    float obj_score = det.obj_score_logit;
    sam3_prop_output seed{
            det.mask_logits, {det.iou_score}, obj_score, det.sam_token, 1,
            mask_hw,         mask_hw};
    if (!sam3_encode_memory(tracker, state, model, inst_id,
                            det.mask_logits.data(), mask_hw, mask_hw, fi, true,
                            obj_score, &seed)) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: failed to encode memory for instance %d\n",
                         __func__, inst_id);
        return -1;
    }

    // Extract object pointer from the SAM decoder token
    std::vector<float> op(D);
    if (!det.sam_token.empty()) {
        sam3_extract_obj_ptr_cpu(model, det.sam_token.data(), obj_score,
                                 op.data());
    } else {
        std::fill(op.begin(), op.end(), 0.0f);
    }
    sam3_store_obj_ptr(tracker, model, inst_id, op.data(), fi, true);

    // Create confirmed masklet
    sam3_masklet ml;
    ml.instance_id = inst_id;
    ml.first_frame = fi;
    ml.last_seen = fi;
    ml.last_score = det.score;
    ml.confirmed = true;
    ml.mds_sum = 1;
    tracker.masklets.push_back(std::move(ml));

    // Forward propagation returns the stored conditioning output first;
    // the caller can then advance to the following frame.
    tracker.frame_index = fi;

    return inst_id;
}

int sam3_tracker_add_instance_from_mask(sam3_tracker& tracker,
                                        sam3_state& state,
                                        const sam3_model& model,
                                        const sam3_mask& mask,
                                        float obj_score,
                                        int frame_idx) {
    const int D = model.hparams.neck_dim;
    const int mask_hw = sam3_eff_feat_size(state, model.hparams) * 4;

    if (mask.data.empty() || mask.width <= 0 || mask.height <= 0) {
        AICORE_LOG_PRINT("[sam3] ", "%s: input mask is empty\n", __func__);
        return -1;
    }
    if ((int)mask.data.size() < mask.width * mask.height) {
        AICORE_LOG_PRINT("[sam3] ", "%s: mask data (%zu) smaller than %dx%d\n",
                         __func__, mask.data.size(), mask.width, mask.height);
        return -1;
    }

    int inst_id = tracker.next_inst_id++;
    // Conditioning frame: -1 = the frame just encoded (frame 0 on a fresh
    // tracker); an explicit value conditions on that frame — the caller must
    // have encoded its image (same convention as sam3_tracker_add_instance).
    if (frame_idx < -1) {
        AICORE_LOG_ERROR("[sam3] ", "%s: invalid frame_idx %d\n", __func__,
                         frame_idx);
        return -1;
    }
    int fi =
            (frame_idx >= 0) ? frame_idx : std::max(0, tracker.frame_index - 1);

    // This input is already binary. Preserve the existing finite +/-6 mask
    // seed contract while resampling to the memory resolution.
    std::vector<float> synth_logits(mask_hw * mask_hw);
    {
        int mw = mask.width, mh = mask.height;
        for (int y = 0; y < mask_hw; ++y) {
            int sy = y * mh / mask_hw;
            for (int x = 0; x < mask_hw; ++x) {
                int sx = x * mw / mask_hw;
                synth_logits[y * mask_hw + x] =
                        (mask.data[sy * mw + sx] > 127) ? 6.0f : -6.0f;
            }
        }
    }

    // Encode into the memory bank as a conditioning frame.
    if (!sam3_encode_memory(tracker, state, model, inst_id, synth_logits.data(),
                            mask_hw, mask_hw, fi, true, obj_score)) {
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: failed to encode memory for instance %d\n",
                         __func__, inst_id);
        return -1;
    }

    // Seed the object pointer.  There is no PVS decode here that would yield a
    // SAM token (as the box/point path gets), but we have just written a
    // conditioning frame into the memory bank — so run one propagation decode
    // against that memory (with an empty pointer bank) to obtain a real SAM
    // token, exactly the way every subsequent tracked frame produces its
    // object pointer.  Seeding the learned no_obj_ptr instead (an "object
    // absent" appearance prior) starves memory attention of any localization
    // cue: the decoder then leans entirely on the pinned spatial conditioning
    // memory and reproduces the seed mask every frame (masks clamped to the
    // input mask).
    std::vector<float> obj_ptr(D);
    bool seeded_ptr = false;
    {
        auto mb = tracker.mem_banks.find(inst_id);
        if (mb != tracker.mem_banks.end() && !mb->second.empty()) {
            // sam3_propagate_single reads no masklet fields; a default probe is
            // fine.
            const std::vector<sam3_ptr_slot> empty_ptr_bank;
            sam3_masklet probe;
            probe.instance_id = inst_id;
            sam3_prop_output seed = sam3_propagate_single(
                    tracker, state, model, probe, mb->second, empty_ptr_bank,
                    fi, false);
            if ((int)seed.sam_token.size() == D) {
                // seed.obj_score is the raw presence logit (thresholded at 0
                // inside sam3_extract_obj_ptr_cpu), matching the propagate
                // path.
                sam3_extract_obj_ptr_cpu(model, seed.sam_token.data(),
                                         seed.obj_score, obj_ptr.data());
                seeded_ptr = true;
            }
        }
    }
    if (!seeded_ptr) {
        // Fallback: learned no_obj_ptr (F32) if the seed decode failed.
        AICORE_LOG_ERROR("[sam3] ",
                         "%s: seed decode failed, falling back to no_obj_ptr\n",
                         __func__);
        ggml_backend_tensor_get(model.no_obj_ptr, obj_ptr.data(), 0,
                                D * sizeof(float));
    }
    sam3_store_obj_ptr(tracker, model, inst_id, obj_ptr.data(), fi, true);

    // Create confirmed masklet
    sam3_masklet ml;
    ml.instance_id = inst_id;
    ml.first_frame = fi;
    ml.last_seen = fi;
    ml.last_score = obj_score;
    ml.confirmed = true;
    ml.mds_sum = 1;
    tracker.masklets.push_back(std::move(ml));

    // Official propagate_in_video semantics: forward propagation re-processes
    // the prompt frame first (range(start, end]); reverse starts at fi-1.
    tracker.frame_index = fi;

    return inst_id;
}

int sam3_tracker_frame_index(const sam3_tracker& tracker) {
    return tracker.frame_index;
}

void sam3_tracker_reset(sam3_tracker& tracker) {
    tracker.frame_index = 0;
    tracker.next_inst_id = 1;
    tracker.masklets.clear();
    tracker.pending.clear();
    tracker.mem_banks.clear();
    tracker.ptr_banks.clear();
    tracker.eff_history.clear();
    // Free cached memory-encoder graph
    if (tracker.mem_galloc) {
        ggml_gallocr_free(tracker.mem_galloc);
        tracker.mem_galloc = nullptr;
    }
    if (tracker.mem_ctx) {
        ggml_free(tracker.mem_ctx);
        tracker.mem_ctx = nullptr;
    }
    tracker.mem_graph = nullptr;
    tracker.mem_H = -1;
    tracker.mem_inp_mask = nullptr;
    tracker.mem_inp_pix = nullptr;
    tracker.mem_out = nullptr;
    // Free cached propagate graph
    if (tracker.prop_galloc) {
        ggml_gallocr_free(tracker.prop_galloc);
        tracker.prop_galloc = nullptr;
    }
    if (tracker.prop_ctx) {
        ggml_free(tracker.prop_ctx);
        tracker.prop_ctx = nullptr;
    }
    tracker.prop_graph = nullptr;
    tracker.prop_M_total = -1;
    tracker.pe_caches_valid = false;
    tracker.mem_w_cache_valid = false;
    tracker.prop_consts_uploaded = false;
}

/*****************************************************************************
** Visual-only video tracking
*****************************************************************************/

sam3_tracker_ptr sam3_create_visual_tracker(
        const sam3_model& model, const sam3_visual_track_params& params) {
    sam3_video_params vp;
    vp.text_prompt = "";  // no PCS detection
    vp.assoc_iou_threshold = params.assoc_iou_threshold;
    vp.max_keep_alive = params.max_keep_alive;
    vp.recondition_every = params.recondition_every;
    vp.fill_hole_area = params.fill_hole_area;
    vp.total_frames = params.total_frames;
    sam3_tracker_ptr tracker(new sam3_tracker());
    tracker->params = vp;
    tracker->total_frames = params.total_frames;
    SAM3_LOG(1, "%s: visual-only tracker created (max_keep_alive=%d)\n",
             __func__, params.max_keep_alive);
    return tracker;
}

sam3_result sam3_propagate_frame(sam3_tracker& tracker,
                                 sam3_state& state,
                                 const sam3_model& model,
                                 const sam3_image& frame) {
    sam3_probe_backend_scope scope(model);
    sam3_result result;
    const int D = model.hparams.neck_dim;
    if (!sam3_encode_image(state, model, frame)) return result;
    const int fi = tracker.frame_index;

    // ── Propagate active masklets ────────────────────────────────────────
    std::map<int, sam3_mask> pm;
    std::map<int, sam3_prop_output> po;
    for (auto& ml : tracker.masklets) {
        int id = ml.instance_id;
        auto im = tracker.mem_banks.find(id);
        if (im == tracker.mem_banks.end() || im->second.empty()) continue;
        // A conditioning frame owns its prediction and encoded memory.
        // Replaying that frame returns the stored output without adding a
        // second non-conditioning memory for the same image.
        auto cached = std::find_if(
                im->second.begin(), im->second.end(),
                [fi](const sam3_memory_slot& slot) {
                    return slot.is_cond_frame && slot.frame_index == fi &&
                           !slot.conditioning_output.mask_logits.empty();
                });
        const auto& prediction =
                cached != im->second.end()
                        ? cached->conditioning_output
                        : (po[id] = sam3_propagate_single(
                                   tracker, state, model, ml, im->second,
                                   tracker.ptr_banks[id], fi, false));
        if (prediction.mask_logits.empty()) continue;
        auto rs = sam3_bilinear_interpolate(
                prediction.mask_logits.data(), prediction.mask_w,
                prediction.mask_h, state.orig_width, state.orig_height);
        pm[id].width = state.orig_width;
        pm[id].height = state.orig_height;
        pm[id].data.resize(state.orig_width * state.orig_height);
        int fg = 0;
        for (int p = 0; p < (int)rs.size(); ++p) {
            bool f = rs[p] > 0.0f;
            pm[id].data[p] = f ? 255 : 0;
            if (f) fg++;
        }
        ml.last_score = prediction.iou_scores[0];
        ml.last_seen = fi;
        float cov = (float)fg / (state.orig_width * state.orig_height);
        ml.mds_sum += (cov > 0.001f && prediction.obj_score > 0.0f) ? 1 : -1;
    }

    // ── Propagate pending masklets ───────────────────────────────────────
    for (auto& ml : tracker.pending) {
        int id = ml.instance_id;
        auto im = tracker.mem_banks.find(id);
        if (im == tracker.mem_banks.end() || im->second.empty()) continue;
        auto p2 = sam3_propagate_single(tracker, state, model, ml, im->second,
                                        tracker.ptr_banks[id], fi, false);
        if (!p2.mask_logits.empty()) {
            ml.last_score = p2.iou_scores[0];
            ml.last_seen = fi;
            auto r2 = sam3_bilinear_interpolate(
                    p2.mask_logits.data(), p2.mask_w, p2.mask_h,
                    state.orig_width, state.orig_height);
            int fg2 = 0;
            for (auto v : r2)
                if (v > 0.0f) fg2++;
            float c2 = (float)fg2 / (state.orig_width * state.orig_height);
            ml.mds_sum += (c2 > 0.001f && p2.obj_score > 0.0f) ? 1 : -1;
            pm[id].width = state.orig_width;
            pm[id].height = state.orig_height;
            pm[id].data.resize(state.orig_width * state.orig_height);
            for (int p = 0; p < (int)r2.size(); ++p)
                pm[id].data[p] = r2[p] > 0.0f ? 255 : 0;
            sam3_encode_memory(tracker, state, model, id, p2.mask_logits.data(),
                               p2.mask_h, p2.mask_w, fi, false, p2.obj_score);
            if (model.hparams.use_memory_selection)
                sam3_store_eff_iou_score(tracker, id, fi, p2.obj_score,
                                         p2.iou_scores);
            std::vector<float> op(D);
            sam3_extract_obj_ptr_cpu(model, p2.sam_token.data(), p2.obj_score,
                                     op.data());
            sam3_store_obj_ptr(tracker, model, id, op.data(), fi, false);
        }
    }

    // ── Encode memory for active masklets ────────────────────────────────
    for (auto& ml : tracker.masklets) {
        int id = ml.instance_id;
        auto it = po.find(id);
        if (it == po.end() || it->second.mask_logits.empty()) continue;
        sam3_encode_memory(tracker, state, model, id,
                           it->second.mask_logits.data(), it->second.mask_h,
                           it->second.mask_w, fi, false, it->second.obj_score);
        if (model.hparams.use_memory_selection)
            sam3_store_eff_iou_score(tracker, id, fi, it->second.obj_score,
                                     po[id].iou_scores);
        std::vector<float> op(D);
        sam3_extract_obj_ptr_cpu(model, it->second.sam_token.data(),
                                 it->second.obj_score, op.data());
        sam3_store_obj_ptr(tracker, model, id, op.data(), fi, false);
    }

    // ── Update tracker state (confirmation / eviction) ───────────────────
    sam3_update_tracker(tracker, fi, false);

    // ── Build result ─────────────────────────────────────────────────────
    auto add_mask_to_result = [&](int inst_id, float score,
                                  const sam3_mask& mask) {
        if (mask.data.empty()) return;
        sam3_detection det;
        det.instance_id = inst_id;
        det.score = score;
        det.mask = mask;
        det.mask.instance_id = inst_id;
        det.mask.iou_score = score;
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (int p = 0; p < (int)det.mask.data.size(); ++p)
            if (det.mask.data[p] > 127) {
                int x = p % det.mask.width, y = p / det.mask.width;
                x0 = std::min(x0, (float)x);
                y0 = std::min(y0, (float)y);
                x1 = std::max(x1, (float)x);
                y1 = std::max(y1, (float)y);
            }
        if (x0 <= x1) det.box = {x0, y0, x1, y1};
        result.detections.push_back(std::move(det));
    };

    for (auto& ml : tracker.masklets) {
        auto it = pm.find(ml.instance_id);
        if (it != pm.end())
            add_mask_to_result(ml.instance_id, ml.last_score, it->second);
    }
    for (auto& ml : tracker.pending) {
        auto it = pm.find(ml.instance_id);
        if (it != pm.end())
            add_mask_to_result(ml.instance_id, ml.last_score, it->second);
    }

    sam3_resolve_overlaps(result.detections);
    for (auto& d : result.detections) {
        if (d.mask.data.empty()) continue;
        sam3_fill_holes(d.mask.data.data(), d.mask.width, d.mask.height,
                        tracker.params.fill_hole_area);
        sam3_remove_sprinkles(d.mask.data.data(), d.mask.width, d.mask.height,
                              tracker.params.fill_hole_area);
    }
    tracker.frame_index++;
    return result;
}

/*****************************************************************************
** Tokenizer — standalone test API (does not require model weights)
*****************************************************************************/

// The diagnostic tokenizer API has no context handle. Keep its state
// thread-local so independent contract tests cannot overwrite one another.
static thread_local sam3_bpe_tokenizer g_test_tokenizer;
static thread_local bool g_test_tokenizer_loaded = false;

bool sam3_test_load_tokenizer(const std::string& model_path) {
    // GGUF metadata only — no tensor data needed for the tokenizer test.
    struct ggml_context* gguf_ctx = nullptr;
    struct gguf_context* gguf = ggml_common::open_gguf_file(
            model_path, /*no_alloc=*/true, &gguf_ctx, "sam3");
    if (!gguf) return false;

    std::string kv_err;
    gguf_kv r{gguf, kv_err};
    sam3_hparams hp;
    if (!sam3_load_hparams(r, hp) || hp.visual_only) {
        gguf_free(gguf);
        ggml_free(gguf_ctx);
        return false;
    }

    const bool ok = sam3_load_bpe_vocab_from_gguf(r, g_test_tokenizer);
    gguf_free(gguf);
    ggml_free(gguf_ctx);
    g_test_tokenizer_loaded = ok;
    return ok;
}

std::vector<int32_t> sam3_test_tokenize(const std::string& text) {
    if (!g_test_tokenizer_loaded) return {};
    return sam3_tokenize(g_test_tokenizer, text, 32);
}

/*****************************************************************************
** Debug: tensor info queries
*****************************************************************************/

static struct ggml_tensor* sam3_find_state_tensor(
        const sam3_state& state, const std::string& tensor_name) {
    struct ggml_tensor* t = nullptr;

    if (tensor_name == "vit_output") {
        t = state.vit_output;
    } else if (tensor_name == "neck_det_0") {
        t = state.neck_det[0];
    } else if (tensor_name == "neck_det_1") {
        t = state.neck_det[1];
    } else if (tensor_name == "neck_det_2") {
        t = state.neck_det[2];
    } else if (tensor_name == "neck_det_3") {
        t = state.neck_det[3];
    } else if (tensor_name == "neck_trk_0") {
        t = state.neck_trk[0];
    } else if (tensor_name == "neck_trk_1") {
        t = state.neck_trk[1];
    } else if (tensor_name == "neck_trk_2") {
        t = state.neck_trk[2];
    } else if (tensor_name == "neck_trk_3") {
        t = state.neck_trk[3];
    } else if (tensor_name == "neck_det_pe_0") {
        t = state.neck_det_pe[0];
    } else if (tensor_name == "neck_det_pe_1") {
        t = state.neck_det_pe[1];
    } else if (tensor_name == "neck_det_pe_2") {
        t = state.neck_det_pe[2];
    } else if (tensor_name == "neck_det_pe_3") {
        t = state.neck_det_pe[3];
    } else {
        // Search by ggml name in the context
        if (state.ctx) {
            t = ggml_get_tensor(state.ctx, tensor_name.c_str());
        }
        if (!t && state.enc_ctx) {
            t = ggml_get_tensor(state.enc_ctx, tensor_name.c_str());
        }
        // Also search PE context
        if (!t && state.pe_ctx) {
            t = ggml_get_tensor(state.pe_ctx, tensor_name.c_str());
        }
    }

    return t;
}

static bool sam3_fill_tensor_info(struct ggml_tensor* t,
                                  sam3_tensor_info& info) {
    if (!t) {
        return false;
    }

    for (int i = 0; i < 4; ++i) {
        info.ne[i] = t->ne[i];
        info.nb[i] = t->nb[i];
    }
    info.type = (int)t->type;
    info.op = (int)t->op;
    info.is_contiguous = ggml_is_contiguous(t);
    return true;
}

bool sam3_get_state_tensor_info(const sam3_state& state,
                                const std::string& tensor_name,
                                sam3_tensor_info& info) {
    struct ggml_tensor* t = sam3_find_state_tensor(state, tensor_name);
    if (!t) {
        AICORE_LOG_ERROR("[sam3] ", "%s: tensor '%s' not found in state\n",
                         __func__, tensor_name.c_str());
        return false;
    }
    return sam3_fill_tensor_info(t, info);
}

bool sam3_get_model_tensor_info(const sam3_model& model,
                                const std::string& tensor_name,
                                sam3_tensor_info& info) {
    auto it = model.tensors.find(tensor_name);
    if (it == model.tensors.end() || !it->second) {
        AICORE_LOG_ERROR("[sam3] ", "%s: tensor '%s' not found in model\n",
                         __func__, tensor_name.c_str());
        return false;
    }
    return sam3_fill_tensor_info(it->second, info);
}

bool sam3_copy_state_tensor_f32(const sam3_state& state,
                                const std::string& tensor_name,
                                sam3_tensor_info& info,
                                std::vector<float>& data) {
    data.clear();
    auto* tensor = sam3_find_state_tensor(state, tensor_name);
    if (!tensor || !tensor->buffer || tensor->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(tensor) ||
        !(tensor->flags & GGML_TENSOR_FLAG_OUTPUT))
        return false;
    sam3_fill_tensor_info(tensor, info);
    data.resize(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, data.data(), 0,
                            data.size() * sizeof(float));
    return true;
}
