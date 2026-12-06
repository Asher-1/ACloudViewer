// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/florence2/session.hpp"

#include <FileSystem.h>
#include <json/json.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <utility>

#include "aicore/runtime_capi.h"
#include "common/ggml_backend_registry.hpp"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

namespace aicore {
namespace florence2 {
namespace {
using Tensor = ggml_tensor;
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

Json::Value metadata(gguf_context* container, const char* key) {
    const int64_t id = gguf_find_key(container, key);
    require(id >= 0 && gguf_get_kv_type(container, id) == GGUF_TYPE_STRING,
            std::string("missing Florence metadata: ") + key);
    Json::CharReaderBuilder builder;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    const std::string text = gguf_get_val_str(container, id);
    Json::Value value;
    std::string error;
    require(reader->parse(text.data(), text.data() + text.size(), &value,
                          &error),
            std::string("invalid Florence metadata: ") + key + ": " + error);
    return value;
}

// AddedToken.lstrip uses Unicode White_Space, independent of the C locale.
// llama's BPE already implements the vocabulary and merges; normalize only
// this processor-owned added-token rule before invoking that tokenizer.
const std::array<const char*, 25>& unicode_spaces() {
    static const std::array<const char*, 25> spaces = {
            "\t",           "\n",           "\v",
            "\f",           "\r",           " ",
            "\xc2\x85",     "\xc2\xa0",     "\xe1\x9a\x80",
            "\xe2\x80\x80", "\xe2\x80\x81", "\xe2\x80\x82",
            "\xe2\x80\x83", "\xe2\x80\x84", "\xe2\x80\x85",
            "\xe2\x80\x86", "\xe2\x80\x87", "\xe2\x80\x88",
            "\xe2\x80\x89", "\xe2\x80\x8a", "\xe2\x80\xa8",
            "\xe2\x80\xa9", "\xe2\x80\xaf", "\xe2\x81\x9f",
            "\xe3\x80\x80"};
    return spaces;
}

void strip_added_token_space(std::string& text, const std::string& token) {
    size_t cursor = 0;
    while ((cursor = text.find(token, cursor)) != std::string::npos) {
        size_t begin = cursor;
        bool found;
        do {
            found = false;
            for (const char* space : unicode_spaces()) {
                const size_t length = std::strlen(space);
                if (begin >= length &&
                    text.compare(begin - length, length, space) == 0) {
                    begin -= length;
                    found = true;
                    break;
                }
            }
        } while (found);
        text.erase(begin, cursor - begin);
        cursor = begin + token.size();
    }
}

void erase_all(std::string& text, const std::string& token) {
    size_t position = 0;
    while ((position = text.find(token, position)) != std::string::npos)
        text.erase(position, token.size());
}

std::string ascii_phrase(std::string text) {
    text.erase(std::remove_if(text.begin(), text.end(),
                              [](unsigned char c) { return c >= 128; }),
               text.end());
    return text;
}

std::string strip_phrase(const std::string& text) {
    size_t begin = 0, end = text.size();
    bool found;
    do {
        found = false;
        for (const char* space : unicode_spaces()) {
            const size_t length = std::strlen(space);
            if (begin + length <= end &&
                text.compare(begin, length, space) == 0) {
                begin += length;
                found = true;
                break;
            }
        }
        if (begin < end && text[begin] >= '\x1c' && text[begin] <= '\x1f') {
            ++begin;
            found = true;
        }
    } while (found);
    do {
        found = false;
        for (const char* space : unicode_spaces()) {
            const size_t length = std::strlen(space);
            if (end >= begin + length &&
                text.compare(end - length, length, space) == 0) {
                end -= length;
                found = true;
                break;
            }
        }
        if (begin < end && text[end - 1] >= '\x1c' && text[end - 1] <= '\x1f') {
            --end;
            found = true;
        }
    } while (found);
    return text.substr(begin, end - begin);
}
}  // namespace

struct Session::Impl {
    gguf_context* container = nullptr;
    ggml_context* descriptors = nullptr;
    ggml_context* weights = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;
    runtime::BackendLease backend, cpu;
    std::map<std::string, Tensor*> tensors;
    llama_model* vocabulary_model = nullptr;
    Json::Value config, processor, tasks, tokenizer;

    ~Impl() {
        auto lock = runtime::lock_backend_leases({backend, cpu});
        if (vocabulary_model) llama_model_free(vocabulary_model);
        if (weight_buffer) ggml_backend_buffer_free(weight_buffer);
        if (weights) ggml_free(weights);
        if (descriptors) ggml_free(descriptors);
        if (container) gguf_free(container);
    }

    Tensor* get(const std::string& name) const {
        const auto it = tensors.find(name);
        require(it != tensors.end(), "missing Florence tensor: " + name);
        return it->second;
    }

    void load(const std::string& path, const std::string& device, int threads) {
        gguf_init_params options{};
        options.no_alloc = true;
        options.ctx = &descriptors;
        container = gguf_init_from_file(path.c_str(), options);
        require(container && descriptors, "cannot read Florence GGUF: " + path);
        const int64_t arch = gguf_find_key(container, "general.architecture");
        require(arch >= 0 && std::string(gguf_get_val_str(container, arch)) ==
                                     "florence2",
                "GGUF is not a Florence-2 model");
        config = metadata(container, "florence2.config");
        processor = metadata(container, "florence2.processor");
        tasks = metadata(container, "florence2.tasks");
        tokenizer = metadata(container, "florence2.tokenizer");
        require(config["text_config"]["d_model"].asInt() == 1024 &&
                        config["text_config"]["vocab_size"].asInt() == 51289 &&
                        config["vision_config"]["window_size"].asInt() == 12 &&
                        processor["size"]["height"].asInt() == 768 &&
                        processor["size"]["width"].asInt() == 768,
                "unsupported Florence model/processor configuration");
        const auto& text = config["text_config"];
        require(text["encoder_layers"].asInt() == 12 &&
                        text["decoder_layers"].asInt() == 12 &&
                        text["encoder_attention_heads"].asInt() == 16 &&
                        text["decoder_attention_heads"].asInt() == 16 &&
                        text["encoder_ffn_dim"].asInt() == 4096 &&
                        text["decoder_ffn_dim"].asInt() == 4096 &&
                        text["activation_function"].asString() == "gelu" &&
                        !text["scale_embedding"].asBool() &&
                        text["max_position_embeddings"].asInt() == 1024 &&
                        text["bos_token_id"].asInt() == 0 &&
                        text["forced_bos_token_id"].asInt() == 0 &&
                        text["eos_token_id"].asInt() == 2 &&
                        text["forced_eos_token_id"].asInt() == 2 &&
                        text["decoder_start_token_id"].asInt() == 2 &&
                        text["no_repeat_ngram_size"].asInt() == 3,
                "unsupported Florence language configuration");
        const auto& vision = config["vision_config"];
        const std::array<int, 4> depths = {1, 1, 9, 1};
        for (int stage = 0; stage < 4; ++stage)
            require(vision["depths"][stage].asInt() == depths[stage] &&
                            vision["dim_embed"][stage].asInt() ==
                                    (256 << stage) &&
                            vision["num_heads"][stage].asInt() ==
                                    (8 << stage) &&
                            vision["num_groups"][stage].asInt() ==
                                    (8 << stage) &&
                            vision["patch_size"][stage].asInt() ==
                                    (stage ? 3 : 7) &&
                            vision["patch_stride"][stage].asInt() ==
                                    (stage ? 2 : 4) &&
                            vision["patch_padding"][stage].asInt() ==
                                    (stage ? 1 : 3) &&
                            vision["patch_prenorm"][stage].asBool() ==
                                    (stage != 0),
                    "unsupported Florence vision configuration");
        require(processor["resample"].asInt() == 3 &&
                        processor["do_resize"].asBool() &&
                        processor["do_rescale"].asBool() &&
                        processor["do_normalize"].asBool() &&
                        !processor["do_center_crop"].asBool(),
                "unsupported Florence image processor");
        std::string error;
        backend = runtime::acquire_backend_lease(device, threads, &error);
        require(bool(backend), error);
        cpu = runtime::acquire_backend_lease("cpu", threads, &error);
        require(bool(cpu), error);
        auto lock = runtime::lock_backend_leases({backend, cpu});
        ggml_init_params params{};
        params.no_alloc = true;
        params.mem_size =
                (gguf_get_n_tensors(container) + 16) * ggml_tensor_overhead();
        weights = ggml_init(params);
        require(weights, "cannot allocate Florence weight descriptors");
        for (int64_t index = 0; index < gguf_get_n_tensors(container);
             ++index) {
            const std::string name = gguf_get_tensor_name(container, index);
            Tensor* source = ggml_get_tensor(descriptors, name.c_str());
            require(source && (source->type == GGML_TYPE_F32 ||
                               source->type == GGML_TYPE_F16),
                    "unsupported Florence weight: " + name);
            // The official checkpoint stores F16 but executes in F32. A
            // ggml F16 matrix also rounds its activations on CPU; an F32
            // accumulator alone does not preserve the source computation.
            Tensor* tensor = ggml_new_tensor(weights, GGML_TYPE_F32,
                                             ggml_n_dims(source), source->ne);
            ggml_set_name(tensor, name.c_str());
            tensors.emplace(name, tensor);
        }
        weight_buffer =
                ggml_backend_alloc_ctx_tensors(weights, backend.handle());
        require(weight_buffer, "cannot allocate Florence model weights");
        ggml_backend_buffer_set_usage(weight_buffer,
                                      GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto file = cloudViewer::utility::filesystem::OpenInputStream(
                path, std::ios::binary);
        require(file.good(), "cannot open Florence weights: " + path);
        std::vector<char> bytes;
        std::vector<float> expanded;
        for (int64_t index = 0; index < gguf_get_n_tensors(container);
             ++index) {
            Tensor* tensor = get(gguf_get_tensor_name(container, index));
            const Tensor* source = ggml_get_tensor(descriptors, tensor->name);
            bytes.resize(ggml_nbytes(source));
            file.seekg(gguf_get_data_offset(container) +
                       gguf_get_tensor_offset(container, index));
            require(bool(file.read(bytes.data(), bytes.size())),
                    std::string("cannot read Florence tensor: ") +
                            tensor->name);
            if (source->type == GGML_TYPE_F16) {
                expanded.resize(ggml_nelements(source));
                ggml_fp16_to_fp32_row(
                        reinterpret_cast<const ggml_fp16_t*>(bytes.data()),
                        expanded.data(), expanded.size());
                ggml_backend_tensor_set(tensor, expanded.data(), 0,
                                        expanded.size() * sizeof(float));
            } else {
                ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
            }
        }
        llama_model_params vocab_options = llama_model_default_params();
        vocab_options.vocab_only = true;
        llama_model_kv_override overrides[2]{};
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::strcpy(overrides[0].key, "general.architecture");
        std::strcpy(overrides[0].val_str, "gpt2");
        vocab_options.kv_overrides = overrides;
        vocabulary_model =
                llama_model_load_from_file(path.c_str(), vocab_options);
        require(vocabulary_model, "cannot load Florence BPE vocabulary");
        require(llama_vocab_n_tokens(llama_model_get_vocab(vocabulary_model)) ==
                        51289,
                "Florence vocabulary size does not match the language head");
    }

    struct Graph {
        Impl& model;
        ggml_context* ctx = nullptr;
        ggml_backend_sched_t scheduler = nullptr;
        std::vector<std::pair<Tensor*, std::vector<int32_t>>> index_inputs;
        std::map<std::string, Tensor*> observations;
        std::vector<Tensor*> writes;

        explicit Graph(Impl& owner) : model(owner) {
            ggml_init_params params{};
            params.no_alloc = true;
            params.mem_size = 20000 * ggml_tensor_overhead() +
                              ggml_graph_overhead_custom(20000, false);
            ctx = ggml_init(params);
            require(ctx, "cannot allocate Florence graph descriptors");
            ggml_backend_t backends[2] = {model.backend.handle(),
                                          model.cpu.handle()};
            scheduler = ggml_backend_sched_new(backends, nullptr,
                                               model.backend.is_cpu() ? 1 : 2,
                                               20000, false, true);
            if (!scheduler) {
                ggml_free(ctx);
                ctx = nullptr;
                throw std::runtime_error("cannot create Florence scheduler");
            }
        }
        ~Graph() {
            if (scheduler) ggml_backend_sched_free(scheduler);
            if (ctx) ggml_free(ctx);
        }
        Tensor* f32(Tensor* x) {
            return x->type == GGML_TYPE_F32 ? x
                                            : ggml_cast(ctx, x, GGML_TYPE_F32);
        }
        Tensor* weight(const std::string& name) { return model.get(name); }
        Tensor* multiply(Tensor* w, Tensor* x) {
            require(w->ne[0] == x->ne[0] && x->ne[2] % w->ne[2] == 0 &&
                            x->ne[3] % w->ne[3] == 0,
                    "incompatible Florence matrix dimensions");
            Tensor* out = ggml_mul_mat(ctx, w, x);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            // F32 accumulation alone permits Vulkan's F16 operand conversion.
            // Coordinate-token decisions require the source's F32 operands.
            ggml_mul_mat_set_hint(out, GGML_HINT_STRICT_F32);
            return out;
        }
        Tensor* linear(Tensor* x, const std::string& base) {
            require(ggml_nelements(weight(base + ".bias")) ==
                            weight(base + ".weight")->ne[1],
                    "incompatible Florence linear bias: " + base);
            return ggml_add(ctx, multiply(weight(base + ".weight"), x),
                            f32(weight(base + ".bias")));
        }
        Tensor* norm(Tensor* x, const std::string& base) {
            require(ggml_nelements(weight(base + ".weight")) == x->ne[0] &&
                            ggml_nelements(weight(base + ".bias")) == x->ne[0],
                    "incompatible Florence normalization: " + base);
            return ggml_add(ctx,
                            ggml_mul(ctx, ggml_norm(ctx, f32(x), 1e-5f),
                                     f32(weight(base + ".weight"))),
                            f32(weight(base + ".bias")));
        }
        Tensor* indices(std::vector<int32_t> values) {
            Tensor* tensor =
                    ggml_new_tensor_1d(ctx, GGML_TYPE_I32, values.size());
            ggml_set_input(tensor);
            index_inputs.emplace_back(tensor, std::move(values));
            return tensor;
        }
        void observe(const std::string& name, Tensor* tensor, bool enabled) {
            if (enabled) observations.emplace(name, tensor);
        }
        Tensor* channels(Tensor* x, int offset, int count) {
            return ggml_view_3d(ctx, x, count, x->ne[1], x->ne[2], x->nb[1],
                                x->nb[2], offset * x->nb[0]);
        }
        Tensor* heads(Tensor* x, int count) {
            x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), x->ne[0] / count, count,
                                x->ne[1], x->ne[2]);
            return ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        }
        Tensor* attention(Tensor* q,
                          Tensor* k,
                          Tensor* v,
                          int count,
                          bool causal = false) {
            q = heads(q, count);
            k = heads(k, count);
            v = heads(v, count);
            q = ggml_scale(ctx, q, 1.f / std::sqrt(float(q->ne[0])));
            Tensor* scores = multiply(k, q);
            if (causal) scores = ggml_diag_mask_inf(ctx, scores, 0);
            Tensor* probabilities = ggml_soft_max(ctx, scores);
            Tensor* out =
                    multiply(ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3)),
                             probabilities);
            out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
            return ggml_reshape_3d(ctx, out, out->ne[0] * out->ne[1],
                                   out->ne[2], out->ne[3]);
        }
        Tensor* convolve(Tensor* x,
                         const std::string& base,
                         int stride,
                         int padding,
                         bool depthwise) {
            Tensor* kernel = weight(base + ".weight");
            if (depthwise) {
                x = ggml_conv_2d_dw_direct(ctx, kernel, x, stride, stride,
                                           padding, padding, 1, 1);
            } else {
                // ggml_conv_2d uses a half-precision im2col even with F32
                // weights. Keep the source model's F32 activation contract.
                Tensor* patches =
                        ggml_im2col(ctx, kernel, x, stride, stride, padding,
                                    padding, 1, 1, true, GGML_TYPE_F32);
                const int64_t width = patches->ne[1], height = patches->ne[2];
                x = multiply(ggml_reshape_2d(ctx, kernel, patches->ne[0],
                                             kernel->ne[3]),
                             ggml_reshape_2d(ctx, patches, patches->ne[0],
                                             width * height));
                x = to_image(x, width);
                require(width == height, "Florence patch image is not square");
            }
            return ggml_add(ctx, x,
                            ggml_reshape_4d(ctx, f32(weight(base + ".bias")), 1,
                                            1, x->ne[2], 1));
        }
        Tensor* to_image(Tensor* x, int height) {
            x = ggml_reshape_3d(ctx, ggml_cont(ctx, x), x->ne[0], height,
                                height);
            return ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        }
        Tensor* to_tokens(Tensor* x) {
            const int64_t channels = x->ne[2], length = x->ne[0] * x->ne[1];
            x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
            return ggml_reshape_2d(ctx, x, channels, length);
        }
        Tensor* depthwise(Tensor* x, int height, const std::string& base) {
            return ggml_add(ctx, x,
                            to_tokens(convolve(to_image(x, height),
                                               base + ".fn.dw", 1, 1, true)));
        }
        Tensor* windows(Tensor* x, int height, bool reverse) {
            constexpr int width = 12;
            const int count = height / width;
            std::vector<int32_t> order(height * height);
            for (int y = 0; y < height; ++y)
                for (int xx = 0; xx < height; ++xx) {
                    const int image = y * height + xx;
                    const int window =
                            ((y / width) * count + xx / width) * width * width +
                            (y % width) * width + xx % width;
                    order[reverse ? image : window] = reverse ? window : image;
                }
            Tensor* flat = ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0],
                                           height * height);
            x = ggml_get_rows(ctx, flat, indices(std::move(order)));
            return reverse ? ggml_reshape_2d(ctx, x, x->ne[0], height * height)
                           : ggml_reshape_3d(ctx, x, x->ne[0], width * width,
                                             count * count);
        }
        Tensor* vision_block(Tensor* x,
                             int height,
                             int count,
                             const std::string& base,
                             bool spatial) {
            x = depthwise(x, height, base + ".conv1");
            const std::string attn =
                    base + (spatial ? ".window_attn" : ".channel_attn");
            Tensor* y = norm(x, attn + ".norm");
            if (spatial) y = windows(y, height, false);
            Tensor* qkv = linear(y, attn + ".fn.qkv");
            const int dim = x->ne[0];
            Tensor* q = channels(qkv, 0, dim);
            Tensor* k = channels(qkv, dim, dim);
            Tensor* v = channels(qkv, 2 * dim, dim);
            if (spatial) {
                y = attention(q, k, v, count);
            } else {
                q = heads(q, count);
                k = heads(k, count);
                v = heads(v, count);
                q = ggml_scale(ctx, q, 1.f / std::sqrt(float(height * height)));
                q = ggml_cont(ctx, ggml_permute(ctx, q, 1, 0, 2, 3));
                k = ggml_cont(ctx, ggml_permute(ctx, k, 1, 0, 2, 3));
                Tensor* scores = ggml_soft_max(ctx, multiply(k, q));
                y = multiply(v, scores);
                y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3));
                y = ggml_reshape_2d(ctx, y, dim, height * height);
            }
            y = linear(y, attn + ".fn.proj");
            if (spatial) y = windows(y, height, true);
            x = ggml_add(ctx, x, y);
            x = depthwise(x, height, base + ".conv2");
            y = norm(x, base + ".ffn.norm");
            y = ggml_gelu_erf(ctx, linear(y, base + ".ffn.fn.net.fc1"));
            return ggml_add(ctx, x, linear(y, base + ".ffn.fn.net.fc2"));
        }
        Tensor* vision(Tensor* image, bool tracing) {
            const auto& vision = model.config["vision_config"];
            Tensor* x = image;
            int height = 768;
            for (int stage = 0; stage < 4; ++stage) {
                const std::string patch =
                        "vision_tower.convs." + std::to_string(stage);
                if (stage) {
                    x = norm(x, patch + ".norm");
                    x = to_image(x, height);
                }
                const int stride = vision["patch_stride"][stage].asInt();
                x = convolve(x, patch + ".proj", stride,
                             vision["patch_padding"][stage].asInt(), false);
                height = x->ne[0];
                require(x->ne[1] == height && height % 12 == 0,
                        "Florence processor produced an invalid image grid");
                x = to_tokens(x);
                if (!stage) x = norm(x, patch + ".norm");
                observe("patch" + std::to_string(stage), x, tracing);
                for (int block = 0; block < vision["depths"][stage].asInt();
                     ++block) {
                    const std::string base = "vision_tower.blocks." +
                                             std::to_string(stage) + "." +
                                             std::to_string(block);
                    x = vision_block(x, height,
                                     vision["num_heads"][stage].asInt(),
                                     base + ".spatial_block", true);
                    observe("stage" + std::to_string(stage) + ".block" +
                                    std::to_string(block) + ".spatial",
                            x, tracing);
                    x = vision_block(x, height,
                                     vision["num_groups"][stage].asInt(),
                                     base + ".channel_block", false);
                    observe("stage" + std::to_string(stage) + ".block" +
                                    std::to_string(block) + ".channel",
                            x, tracing);
                }
            }
            std::vector<int32_t> columns(height * height), rows(columns.size());
            for (int y = 0; y < height; ++y)
                for (int xx = 0; xx < height; ++xx) {
                    columns[y * height + xx] = xx;
                    rows[y * height + xx] = y;
                }
            Tensor* column = ggml_get_rows(
                    ctx, weight("image_pos_embed.column_embeddings.weight"),
                    indices(std::move(columns)));
            Tensor* row = ggml_get_rows(
                    ctx, weight("image_pos_embed.row_embeddings.weight"),
                    indices(std::move(rows)));
            x = ggml_add(ctx, x, ggml_concat(ctx, column, row, 0));
            Tensor* temporal = weight("visual_temporal_embed.pos_idx_to_embed");
            x = ggml_add(ctx, x,
                         f32(ggml_view_1d(ctx, temporal, temporal->ne[0], 0)));
            observe("image_positions", x, tracing);
            Tensor* mean =
                    ggml_mean(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)));
            mean = ggml_cont(ctx, ggml_transpose(ctx, mean));
            x = ggml_concat(ctx, mean, x, 1);
            Tensor* projection = ggml_cont(
                    ctx, ggml_transpose(ctx, weight("image_projection")));
            x = norm(multiply(projection, x), "image_proj_norm");
            observe("image_features", x, tracing);
            return x;
        }
        Tensor* language_attention(Tensor* query,
                                   Tensor* source,
                                   const std::string& base,
                                   int count,
                                   bool causal = false) {
            Tensor* q = linear(query, base + ".q_proj");
            Tensor* k = linear(source, base + ".k_proj");
            Tensor* v = linear(source, base + ".v_proj");
            return linear(attention(q, k, v, count, causal),
                          base + ".out_proj");
        }
        Tensor* language_embedding(const std::vector<int32_t>& tokens) {
            for (int32_t token : tokens)
                require(token >= 0 && token < 51289,
                        "Florence token is outside the vocabulary");
            return ggml_get_rows(ctx,
                                 weight("language_model.model.shared.weight"),
                                 indices(tokens));
        }
        Tensor* language_positions(Tensor* x, const std::string& base) {
            require(x->ne[1] <= 1024, "Florence position limit exceeded");
            std::vector<int32_t> positions(x->ne[1]);
            for (size_t index = 0; index < positions.size(); ++index)
                positions[index] = static_cast<int32_t>(index) + 2;
            x = ggml_add(
                    ctx, x,
                    ggml_get_rows(ctx, weight(base + ".embed_positions.weight"),
                                  indices(std::move(positions))));
            return norm(x, base + ".layernorm_embedding");
        }
        Tensor* language_encoder(Tensor* image,
                                 const std::vector<int32_t>& tokens,
                                 bool tracing) {
            const std::string base = "language_model.model.encoder";
            Tensor* x = ggml_concat(ctx, image, language_embedding(tokens), 1);
            x = language_positions(x, base);
            observe("encoder.embedding", x, tracing);
            const auto& text = model.config["text_config"];
            for (int layer = 0; layer < text["encoder_layers"].asInt();
                 ++layer) {
                const std::string name =
                        base + ".layers." + std::to_string(layer);
                Tensor* y = language_attention(
                        x, x, name + ".self_attn",
                        text["encoder_attention_heads"].asInt());
                x = norm(ggml_add(ctx, x, y), name + ".self_attn_layer_norm");
                y = linear(ggml_gelu_erf(ctx, linear(x, name + ".fc1")),
                           name + ".fc2");
                x = norm(ggml_add(ctx, x, y), name + ".final_layer_norm");
                observe("encoder.layer" + std::to_string(layer), x, tracing);
            }
            return x;
        }
        Tensor* language_decoder(Tensor* encoded,
                                 const std::vector<int32_t>& tokens,
                                 bool tracing) {
            const std::string base = "language_model.model.decoder";
            Tensor* x = language_positions(language_embedding(tokens), base);
            observe("decoder.embedding", x, tracing);
            const auto& text = model.config["text_config"];
            const int count = text["decoder_attention_heads"].asInt();
            for (int layer = 0; layer < text["decoder_layers"].asInt();
                 ++layer) {
                const std::string name =
                        base + ".layers." + std::to_string(layer);
                Tensor* y = language_attention(x, x, name + ".self_attn", count,
                                               true);
                x = norm(ggml_add(ctx, x, y), name + ".self_attn_layer_norm");
                y = language_attention(x, encoded, name + ".encoder_attn",
                                       count);
                x = norm(ggml_add(ctx, x, y),
                         name + ".encoder_attn_layer_norm");
                y = linear(ggml_gelu_erf(ctx, linear(x, name + ".fc1")),
                           name + ".fc2");
                x = norm(ggml_add(ctx, x, y), name + ".final_layer_norm");
                observe("decoder.layer" + std::to_string(layer), x, tracing);
            }
            x = ggml_cont(ctx, ggml_view_2d(ctx, x, x->ne[0], 1, x->nb[1],
                                            (x->ne[1] - 1) * x->nb[1]));
            x = multiply(weight("language_model.model.shared.weight"), x);
            Tensor* bias = weight("language_model.final_logits_bias");
            return ggml_add(ctx, x, ggml_reshape_1d(ctx, f32(bias), 51289));
        }
        Tensor* decoder_step(
                const std::vector<int32_t>& tokens,
                int position,
                const std::vector<int32_t>& parents,
                const std::vector<std::array<Tensor*, 2>>& previous,
                const std::vector<std::array<Tensor*, 2>>& current,
                const std::vector<std::array<Tensor*, 2>>& cross) {
            const int beams = tokens.size();
            const std::string base = "language_model.model.decoder";
            Tensor* x = language_embedding(tokens);
            Tensor* positions = ggml_get_rows(
                    ctx, weight(base + ".embed_positions.weight"),
                    indices(std::vector<int32_t>(beams, position + 2)));
            x = norm(ggml_add(ctx, x, positions),
                     base + ".layernorm_embedding");
            x = ggml_reshape_3d(ctx, x, 1024, 1, beams);
            for (int layer = 0; layer < 12; ++layer) {
                const std::string name =
                        base + ".layers." + std::to_string(layer);
                const std::string self = name + ".self_attn";
                Tensor* q = linear(x, self + ".q_proj");
                std::array<Tensor*, 2> projections = {
                        linear(x, self + ".k_proj"),
                        linear(x, self + ".v_proj")};
                std::array<Tensor*, 2> cached;
                for (int kind = 0; kind < 2; ++kind) {
                    Tensor* target = current[layer][kind];
                    // Reorder only the occupied prefix, on its owning backend.
                    // Two banks preserve parents shared by several new beams.
                    for (int beam = 0; beam < beams && position; ++beam) {
                        Tensor* source = previous[layer][kind];
                        Tensor* prefix = ggml_view_2d(
                                ctx, source, 1024, position, source->nb[1],
                                parents[beam] * source->nb[2]);
                        Tensor* destination = ggml_view_2d(
                                ctx, target, 1024, position, target->nb[1],
                                beam * target->nb[2]);
                        writes.push_back(ggml_cpy(ctx, prefix, destination));
                    }
                    Tensor* destination = ggml_view_3d(
                            ctx, target, 1024, 1, beams, target->nb[1],
                            target->nb[2], position * target->nb[1]);
                    Tensor* written =
                            ggml_cpy(ctx, projections[kind], destination);
                    writes.push_back(written);
                    cached[kind] =
                            ggml_view_3d(ctx, target, 1024, position + 1, beams,
                                         target->nb[1], target->nb[2], 0);
                }
                Tensor* y = linear(attention(q, cached[0], cached[1], 16),
                                   self + ".out_proj");
                x = norm(ggml_add(ctx, x, y), name + ".self_attn_layer_norm");
                const std::string encoder = name + ".encoder_attn";
                q = linear(x, encoder + ".q_proj");
                y = linear(attention(q, cross[layer][0], cross[layer][1], 16),
                           encoder + ".out_proj");
                x = norm(ggml_add(ctx, x, y),
                         name + ".encoder_attn_layer_norm");
                y = linear(ggml_gelu_erf(ctx, linear(x, name + ".fc1")),
                           name + ".fc2");
                x = norm(ggml_add(ctx, x, y), name + ".final_layer_norm");
            }
            x = multiply(weight("language_model.model.shared.weight"), x);
            return ggml_add(
                    ctx, x,
                    ggml_reshape_1d(
                            ctx,
                            f32(weight("language_model.final_logits_bias")),
                            51289));
        }
        std::vector<float> compute(Tensor* input,
                                   const std::vector<float>& data,
                                   Tensor* output,
                                   Observations* trace) {
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 20000, false);
            for (Tensor* write : writes)
                ggml_build_forward_expand(graph, write);
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
            for (const auto& item : observations) {
                ggml_set_output(item.second);
                ggml_build_forward_expand(graph, item.second);
            }
            require(ggml_backend_sched_alloc_graph(scheduler, graph),
                    "cannot allocate Florence inference graph");
            if (input)
                ggml_backend_tensor_set(input, data.data(), 0,
                                        data.size() * sizeof(float));
            for (const auto& item : index_inputs)
                ggml_backend_tensor_set(item.first, item.second.data(), 0,
                                        item.second.size() * sizeof(int32_t));
            require(ggml_backend_sched_graph_compute(scheduler, graph) ==
                            GGML_STATUS_SUCCESS,
                    "Florence graph computation failed");
            auto read = [](Tensor* tensor) {
                require(tensor->type == GGML_TYPE_F32,
                        "Florence output is not float32");
                std::vector<float> result(ggml_nelements(tensor));
                ggml_backend_tensor_get(tensor, result.data(), 0,
                                        result.size() * sizeof(float));
                return result;
            };
            if (trace)
                for (const auto& item : observations)
                    trace->insert_or_assign(item.first, read(item.second));
            return read(output);
        }
    };

    struct DecoderCache {
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        std::array<std::vector<std::array<Tensor*, 2>>, 2> self;
        std::vector<std::array<Tensor*, 2>> cross;

        DecoderCache(Impl& model, int length, int beams, int encoder_length) {
            ggml_init_params params{};
            params.no_alloc = true;
            params.mem_size = 80 * ggml_tensor_overhead();
            ctx = ggml_init(params);
            require(ctx, "cannot allocate Florence decoder cache descriptors");
            for (auto& bank : self) {
                bank.resize(12);
                for (auto& layer : bank)
                    for (Tensor*& tensor : layer)
                        tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024,
                                                    length, beams);
            }
            cross.resize(12);
            for (auto& layer : cross)
                for (Tensor*& tensor : layer)
                    tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024,
                                                encoder_length);
            buffer =
                    ggml_backend_alloc_ctx_tensors(ctx, model.backend.handle());
            if (!buffer) {
                ggml_free(ctx);
                ctx = nullptr;
                throw std::runtime_error(
                        "cannot allocate Florence decoder cache");
            }
        }
        ~DecoderCache() {
            if (buffer) ggml_backend_buffer_free(buffer);
            if (ctx) ggml_free(ctx);
        }
        void prepare(Impl& model, const std::vector<float>& encoded) {
            Graph graph(model);
            Tensor* input = ggml_new_tensor_2d(graph.ctx, GGML_TYPE_F32, 1024,
                                               encoded.size() / 1024);
            ggml_set_input(input);
            for (int layer = 0; layer < 12; ++layer) {
                const std::string base =
                        "language_model.model.decoder.layers." +
                        std::to_string(layer) + ".encoder_attn";
                for (int kind = 0; kind < 2; ++kind)
                    graph.writes.push_back(ggml_cpy(
                            graph.ctx,
                            graph.linear(input,
                                         base + (kind ? ".v_proj" : ".k_proj")),
                            cross[layer][kind]));
            }
            graph.compute(input, encoded, graph.writes.back(), nullptr);
        }
    };
};

Session::Session(const std::string& path,
                 const std::string& device,
                 int threads)
    : impl_(new Impl) {
    impl_->load(path, device, threads);
}
Session::~Session() = default;

std::vector<int32_t> Session::tokenize(const std::string& prompt) const {
    std::string normalized = prompt;
    for (const auto& token : impl_->tokenizer["added_tokens"])
        if (token["lstrip"].asBool())
            strip_added_token_space(normalized, token["content"].asString());
    const llama_vocab* vocab = llama_model_get_vocab(impl_->vocabulary_model);
    const int required =
            -llama_tokenize(vocab, normalized.data(), normalized.size(),
                            nullptr, 0, true, true);
    require(required >= 0, "cannot size Florence tokenization");
    std::vector<int32_t> result(required);
    const int count =
            llama_tokenize(vocab, normalized.data(), normalized.size(),
                           result.data(), result.size(), true, true);
    require(count >= 0, "cannot tokenize Florence prompt");
    result.resize(count);
    return result;
}

std::string Session::decode(const std::vector<int32_t>& tokens) const {
    const llama_vocab* vocab = llama_model_get_vocab(impl_->vocabulary_model);
    std::string text;
    for (const int32_t token : tokens) {
        std::vector<char> piece(64);
        int count = llama_token_to_piece(vocab, token, piece.data(),
                                         piece.size(), 0, true);
        if (count < 0) {
            piece.resize(-count);
            count = llama_token_to_piece(vocab, token, piece.data(),
                                         piece.size(), 0, true);
        }
        require(count >= 0, "cannot decode Florence output token");
        text.append(piece.data(), count);
    }
    return text;
}

std::string Session::prompt(const std::string& task,
                            const std::string& input) const {
    const auto& simple = impl_->tasks["task_prompts_without_inputs"];
    if (simple.isMember(task)) {
        require(input.empty(), "Florence task does not accept text input");
        return simple[task].asString();
    }
    const auto& parameterized = impl_->tasks["task_prompts_with_input"];
    require(parameterized.isMember(task), "unknown Florence task: " + task);
    std::string result = parameterized[task].asString();
    const auto position = result.find("{input}");
    require(position != std::string::npos, "invalid Florence task prompt");
    result.replace(position, 7, input);
    return result;
}

std::vector<float> Session::prepare_image(const img::Image& image) const {
    const auto resized = img::resize_u8_antialias(image, 768, 768,
                                                  img::ResampleFilter::Bicubic,
                                                  img::ResampleImpl::kPil13);
    std::vector<float> pixels(3 * 768 * 768);
    // The pinned JSON omits rescale_factor; CLIPImageProcessor defaults to
    // 1/255. An absent JSON value must not silently become zero.
    const double rescale =
            impl_->processor.get("rescale_factor", 1. / 255.).asDouble();
    for (int channel = 0; channel < 3; ++channel) {
        const float mean = impl_->processor["image_mean"][channel].asFloat();
        const float deviation =
                impl_->processor["image_std"][channel].asFloat();
        for (int index = 0; index < 768 * 768; ++index) {
            // CLIPImageProcessor rescales in float64 and rounds to float32
            // before applying the float32 channel normalization.
            const float scaled = static_cast<float>(
                    resized.rgb[index * 3 + channel] * rescale);
            pixels[channel * 768 * 768 + index] = (scaled - mean) / deviation;
        }
    }
    return pixels;
}

Prediction Session::postprocess(const std::string& raw,
                                const std::string& task,
                                int width,
                                int height) const {
    require(width > 0 && height > 0, "invalid Florence output image size");
    const auto& types = impl_->tasks["tasks_answer_post_processing_type"];
    require(types.isMember(task), "unknown Florence output task: " + task);
    std::string type = types[task].asString();
    Prediction result;
    std::string text = raw;
    erase_all(text, "<s>");
    if (type == "pure_text") {
        erase_all(text, "</s>");
        result.text = std::move(text);
        return result;
    }
    auto coordinates = [&](const std::string& sequence) {
        static const std::regex location(R"(<loc_(\d+)>)");
        std::vector<int> bins;
        for (std::sregex_iterator
                     it(sequence.begin(), sequence.end(), location),
             end;
             it != end; ++it)
            bins.push_back(std::stoi((*it)[1].str()));
        return bins;
    };
    auto points = [&](const std::vector<int>& bins) {
        std::vector<aicore_vision_language_point> values;
        for (size_t index = 0; index + 1 < bins.size(); index += 2)
            values.push_back(
                    {(bins[index] + 0.5f) * static_cast<float>(width / 1000.),
                     (bins[index + 1] + 0.5f) *
                             static_cast<float>(height / 1000.)});
        return values;
    };
    if (type == "ocr") {
        static const std::regex line(R"((.+?)(?:<loc_\d+>){8})");
        for (std::sregex_iterator it(text.begin(), text.end(), line), end;
             it != end; ++it) {
            const std::string match = it->str();
            const std::string label = (*it)[1].str();
            result.regions.push_back(
                    {AICORE_VISION_LANGUAGE_QUAD,
                     static_cast<uint32_t>(result.regions.size()), label,
                     points(coordinates(match.substr(label.size())))});
        }
        return result;
    }
    erase_all(text, "</s>");
    erase_all(text, "<pad>");
    if (type == "description_with_bboxes_or_polygons")
        type = raw.find("<poly>") == std::string::npos
                       ? "description_with_bboxes"
                       : "description_with_polygons";
    const bool polygons =
            type == "polygons" || type == "description_with_polygons";
    const bool empty_phrase = type == "polygons" || type == "bboxes";
    const std::regex phrases(
            (empty_phrase ? "" : "[^<]+") +
            std::string(polygons ? R"((?:<loc_\d+>|<sep>|<poly>|</poly>){4,})"
                                 : R"((?:<loc_\d+>){4,})"));
    const std::regex label_pattern(
            polygons
                    ? R"(^\s*(.*?)(?=<od>|</od>|<box>|</box>|<bbox>|</bbox>|<loc_|<poly>))"
                    : R"(^\s*(.*?)(?=<od>|</od>|<box>|</box>|<bbox>|</bbox>|<loc_))");
    static const std::regex box(R"((?:<loc_\d+>){4})");
    static const std::regex polygon_instance(R"(<poly>(.*?)</poly>)");
    static const std::regex polygon(R"(((?:<loc_\d+>)+)(?:<sep>|$))");
    static const std::set<std::string> blacklist = {
            "it",         "I",
            "me",         "mine",
            "you",        "your",
            "yours",      "he",
            "him",        "his",
            "she",        "her",
            "hers",       "they",
            "them",       "their",
            "theirs",     "one",
            "oneself",    "we",
            "us",         "our",
            "ours",       "its",
            "myself",     "yourself",
            "himself",    "herself",
            "itself",     "ourselves",
            "yourselves", "themselves",
            "this",       "that",
            "these",      "those",
            "who",        "whom",
            "whose",      "which",
            "what",       "all",
            "another",    "any",
            "anybody",    "anyone",
            "anything",   "each",
            "everybody",  "everyone",
            "everything", "few",
            "many",       "nobody",
            "none",       "several",
            "some",       "somebody",
            "someone",    "something",
            "each other", "one another",
            "the image",  "image",
            "images",     "the",
            "a",          "an",
            "a group",    "other objects",
            "lots",       "a set"};
    uint32_t group = 0;
    for (std::sregex_iterator it(text.begin(), text.end(), phrases), end;
         it != end; ++it) {
        std::string match = it->str();
        std::string stripped = match;
        if (polygons) {
            stripped =
                    std::regex_replace(stripped, std::regex(R"(^loc_\d+>)"), "",
                                       std::regex_constants::format_first_only);
        } else {
            // The pinned processor's second replace starts from the original
            // phrase, so only <obj> is actually removed here.
            const auto position = stripped.find("<obj>");
            if (position != std::string::npos) stripped.erase(position, 5);
        }
        std::smatch label_match;
        if (!std::regex_search(stripped, label_match, label_pattern)) continue;
        const std::string phrase = strip_phrase(label_match.str());
        const std::string label = polygons ? phrase : ascii_phrase(phrase);
        if (type == "phrase_grounding" && blacklist.count(phrase)) continue;
        if (!polygons) {
            for (std::sregex_iterator b(match.begin(), match.end(), box);
                 b != end; ++b)
                result.regions.push_back({AICORE_VISION_LANGUAGE_BOX, group++,
                                          label,
                                          points(coordinates(b->str()))});
            continue;
        }
        std::vector<std::string> instances;
        if (match.find("<poly>") != std::string::npos &&
            match.find("</poly>") != std::string::npos) {
            for (std::sregex_iterator p(match.begin(), match.end(),
                                        polygon_instance);
                 p != end; ++p)
                instances.push_back((*p)[1].str());
        } else {
            instances.push_back(match);
        }
        for (const auto& instance : instances) {
            const size_t begin = result.regions.size();
            for (std::sregex_iterator p(instance.begin(), instance.end(),
                                        polygon);
                 p != end; ++p)
                result.regions.push_back({AICORE_VISION_LANGUAGE_POLYGON, group,
                                          label,
                                          points(coordinates((*p)[1].str()))});
            if (result.regions.size() != begin) ++group;
        }
    }
    return result;
}

std::vector<float> Session::encode_image(const std::vector<float>& pixels,
                                         Observations* observations) {
    require(pixels.size() == 3 * 768 * 768,
            "Florence image input must be normalized CHW 768x768 RGB");
    auto lock = runtime::lock_backend_leases({impl_->backend, impl_->cpu});
    Impl::Graph graph(*impl_);
    Tensor* input =
            ggml_new_tensor_4d(graph.ctx, GGML_TYPE_F32, 768, 768, 3, 1);
    ggml_set_input(input);
    Tensor* output = graph.vision(input, observations != nullptr);
    return graph.compute(input, pixels, output, observations);
}

std::vector<float> Session::encode_text(
        const std::vector<float>& image_features,
        const std::vector<int32_t>& tokens,
        Observations* observations) {
    require(image_features.size() == 577 * 1024 && !tokens.empty() &&
                    tokens.size() <= 1024 - 577,
            "invalid Florence encoder image/text input");
    auto lock = runtime::lock_backend_leases({impl_->backend, impl_->cpu});
    Impl::Graph graph(*impl_);
    Tensor* input = ggml_new_tensor_2d(graph.ctx, GGML_TYPE_F32, 1024, 577);
    ggml_set_input(input);
    Tensor* output =
            graph.language_encoder(input, tokens, observations != nullptr);
    return graph.compute(input, image_features, output, observations);
}

std::vector<float> Session::decoder_logits(const std::vector<float>& encoded,
                                           const std::vector<int32_t>& tokens,
                                           Observations* observations) {
    require(!encoded.empty() && encoded.size() % 1024 == 0 &&
                    encoded.size() / 1024 <= 1024 && !tokens.empty() &&
                    tokens.size() <= 1024,
            "invalid Florence decoder encoder/prefix input");
    auto lock = runtime::lock_backend_leases({impl_->backend, impl_->cpu});
    Impl::Graph graph(*impl_);
    Tensor* input = ggml_new_tensor_2d(graph.ctx, GGML_TYPE_F32, 1024,
                                       encoded.size() / 1024);
    ggml_set_input(input);
    Tensor* output =
            graph.language_decoder(input, tokens, observations != nullptr);
    return graph.compute(input, encoded, output, observations);
}

std::vector<int32_t> Session::generate(const std::vector<float>& encoded,
                                       int max_new_tokens,
                                       int beams,
                                       Observations* observations) {
    require(!encoded.empty() && encoded.size() % 1024 == 0 &&
                    encoded.size() / 1024 <= 1024 && max_new_tokens > 0 &&
                    max_new_tokens <= 1024 && beams >= 1 && beams <= 16,
            "invalid Florence generation input/options");
    auto lock = runtime::lock_backend_leases({impl_->backend, impl_->cpu});
    Impl::DecoderCache cache(*impl_, max_new_tokens, beams,
                             encoded.size() / 1024);
    cache.prepare(*impl_, encoded);
    const auto& config = impl_->config["text_config"];
    const int32_t eos = config["eos_token_id"].asInt();
    const int32_t bos = config["forced_bos_token_id"].asInt();
    const int ngram = config["no_repeat_ngram_size"].asInt();
    const bool early = config["early_stopping"].asBool();
    struct Beam {
        std::vector<int32_t> tokens;
        float score;
    };
    std::vector<Beam> active(
            beams, Beam{{config["decoder_start_token_id"].asInt()}, -1e9f});
    active[0].score = 0;
    std::vector<Beam> finished;
    std::vector<int32_t> parents(beams);
    std::iota(parents.begin(), parents.end(), 0);
    auto add_finished = [&](const Beam& beam, float score, int length) {
        Beam candidate{beam.tokens, score / length};
        if (finished.size() == static_cast<size_t>(beams) &&
            candidate.score <= finished.front().score)
            return;
        finished.push_back(std::move(candidate));
        std::stable_sort(
                finished.begin(), finished.end(),
                [](const Beam& a, const Beam& b) { return a.score < b.score; });
        if (finished.size() > static_cast<size_t>(beams))
            finished.erase(finished.begin());
    };
    bool done = false;
    for (int step = 0; step < max_new_tokens; ++step) {
        require(!aicore_cancel_requested(), "cancelled");
        std::vector<int32_t> tokens;
        for (const auto& beam : active) tokens.push_back(beam.tokens.back());
        Impl::Graph graph(*impl_);
        Tensor* output = graph.decoder_step(tokens, step, parents,
                                            cache.self[1 - step % 2],
                                            cache.self[step % 2], cache.cross);
        std::vector<float> logits = graph.compute(nullptr, {}, output, nullptr);
        if (observations)
            observations->insert_or_assign(
                    "generation.step" + std::to_string(step), logits);
        struct Candidate {
            float score;
            int parent;
            int32_t token;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(beams * 51289);
        for (int beam = 0; beam < beams; ++beam) {
            float* scores = logits.data() + beam * 51289;
            const float maximum = *std::max_element(scores, scores + 51289);
            require(std::all_of(
                            scores, scores + 51289,
                            [](float value) { return std::isfinite(value); }),
                    "non-finite Florence logits");
            double sum = 0;
            for (int token = 0; token < 51289; ++token)
                sum += std::exp(double(scores[token] - maximum));
            const float normalizer = static_cast<float>(std::log(sum));
            for (int token = 0; token < 51289; ++token)
                scores[token] = (scores[token] - maximum) - normalizer;
            const auto& prefix = active[beam].tokens;
            if (ngram > 0 && prefix.size() + 1 >= static_cast<size_t>(ngram)) {
                for (size_t start = 0; start + ngram <= prefix.size(); ++start)
                    if (std::equal(prefix.begin() + start,
                                   prefix.begin() + start + ngram - 1,
                                   prefix.end() - (ngram - 1)))
                        scores[prefix[start + ngram - 1]] =
                                -std::numeric_limits<float>::infinity();
            }
            if (step == 0 || step == max_new_tokens - 1) {
                std::fill(scores, scores + 51289,
                          -std::numeric_limits<float>::infinity());
                scores[step == max_new_tokens - 1 ? eos : bos] = 0;
            }
            for (int32_t token = 0; token < 51289; ++token)
                candidates.push_back(
                        {scores[token] + active[beam].score, beam, token});
        }
        const int count = std::min<int>(2 * beams, candidates.size());
        // Only 2*beams candidates can contribute to the next beam state; a
        // partial sort avoids ordering the entire beams*vocabulary space.
        std::partial_sort(candidates.begin(), candidates.begin() + count,
                          candidates.end(),
                          [](const Candidate& a, const Candidate& b) {
                              if (a.score != b.score) return a.score > b.score;
                              if (a.parent != b.parent)
                                  return a.parent < b.parent;
                              return a.token < b.token;
                          });
        if (beams == 1) {
            const auto& candidate = candidates.front();
            active[0].tokens.push_back(candidate.token);
            active[0].score = candidate.score;
            if (candidate.token == eos) return active[0].tokens;
            continue;
        }
        std::vector<Beam> next;
        for (int rank = 0; rank < count && next.size() < size_t(beams);
             ++rank) {
            const auto& candidate = candidates[rank];
            if (candidate.token == eos) {
                if (rank < beams)
                    add_finished(active[candidate.parent], candidate.score,
                                 step + 1);
            } else {
                parents[next.size()] = candidate.parent;
                Beam beam = active[candidate.parent];
                beam.tokens.push_back(candidate.token);
                beam.score = candidate.score;
                next.push_back(std::move(beam));
            }
        }
        require(next.size() == static_cast<size_t>(beams),
                "Florence beam search has too few active candidates");
        active = std::move(next);
        done = finished.size() == static_cast<size_t>(beams) &&
               (early || finished.front().score >=
                                 candidates.front().score / (step + 1));
        if (done) break;
    }
    if (!done)
        for (const auto& beam : active)
            add_finished(beam, beam.score, beam.tokens.size() - 1);
    require(!finished.empty(), "Florence generation produced no hypothesis");
    auto result = finished.back().tokens;
    if (result.size() < static_cast<size_t>(max_new_tokens + 1))
        result.push_back(eos);
    return result;
}

const std::string& Session::device() const { return impl_->backend.device(); }

}  // namespace florence2
}  // namespace aicore
