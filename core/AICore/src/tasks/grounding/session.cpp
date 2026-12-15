// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/grounding/session.hpp"

#include <FileSystem.h>
#include <json/json.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "common/ggml_backend_registry.hpp"
#include "common/ggml_extend.hpp"
#include "common/source_math.hpp"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

namespace aicore {
namespace grounding {
namespace {
using Tensor = ggml_tensor;
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

Json::Value metadata(gguf_context* container, const char* key) {
    const auto id = gguf_find_key(container, key);
    require(id >= 0 && gguf_get_kv_type(container, id) == GGUF_TYPE_STRING,
            std::string("missing grounding metadata: ") + key);
    const std::string text = gguf_get_val_str(container, id);
    Json::CharReaderBuilder builder;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value value;
    std::string error;
    require(reader->parse(text.data(), text.data() + text.size(), &value,
                          &error),
            "invalid grounding metadata: " + error);
    return value;
}

void source_group_norm(
        Tensor* dst, const Tensor* src, int ith, int nth, void*) {
    const auto* input = static_cast<const float*>(src->data);
    auto* output = static_cast<float*>(dst->data);
    const int count = ggml_nelements(src) / 32;
    for (int group = ith; group < 32; group += nth)
        source_math::group_norm(input + group * count, output + group * count,
                                1, count);
}

// Preserve the exported graph's fused and unfused normalization profiles.
void source_norm(Tensor* dst,
                 const Tensor* source,
                 const Tensor* params,
                 int ith,
                 int nth,
                 void* profile) {
    const int columns = int(source->ne[0]);
    const int64_t rows = ggml_nelements(source) / columns;
    const float epsilon = *static_cast<const float*>(params->data);
    auto* output = static_cast<float*>(dst->data);
    const auto* input = static_cast<const float*>(source->data);
    for (int64_t row = ith; row < rows; row += nth) {
        const auto* values = input + row * columns;
        if (profile == reinterpret_cast<void*>(1)) {
            ggml_common::welford_normalize(values, output + row * columns,
                                           columns, epsilon);
            continue;
        }
        float mean = 0.f, variance = 0.f;
        if (profile == reinterpret_cast<void*>(3)) {
            source_math::reduce_rows(values, &mean, 1, columns);
            mean /= columns;
            std::vector<float> squared(columns);
            for (int col = 0; col < columns; ++col) {
                const float d = values[col] - mean;
                squared[col] = d * d;
            }
            source_math::reduce_rows(squared.data(), &variance, 1, columns);
            variance /= columns;
        } else if (profile == reinterpret_cast<void*>(2)) {
            for (int col = 0; col < columns; ++col) {
                mean += values[col];
                variance += values[col] * values[col];
            }
            mean /= columns;
            variance = variance / columns - mean * mean;
        } else {
            for (int col = 0; col < columns; ++col) mean += values[col];
            mean /= columns;
            for (int col = 0; col < columns; ++col) {
                const float difference = values[col] - mean;
                variance += difference * difference;
            }
            variance /= columns;
        }
        const float denominator = std::sqrt(variance + epsilon);
        for (int col = 0; col < columns; ++col)
            output[row * columns + col] = (values[col] - mean) / denominator;
    }
}

void source_nonlinear_map(
        Tensor* dst, const Tensor* src, int ith, int nth, void* log_mode) {
    const int64_t count = ggml_nelements(src);
    // The decoder's small Log is one source range. Distribute whole packets
    // so ggml worker boundaries do not introduce extra scalar logf tails.
    const int64_t packets = (count + 3) / 4;
    const int64_t first = log_mode ? std::min(count, packets * ith / nth * 4)
                                   : count * ith / nth;
    const int64_t last =
            log_mode ? std::min(count, packets * (ith + 1) / nth * 4)
                     : count * (ith + 1) / nth;
    const auto* input = static_cast<const float*>(src->data);
    auto* output = static_cast<float*>(dst->data);
    const int n = last - first;
    if (log_mode)
        source_math::log_rows(input + first, output + first, n);
    else
        source_math::logistic(input + first, output + first, n);
}

void maximum(Tensor* dst,
             const Tensor*,
             const Tensor* src,
             int ith,
             int nth,
             void*) {
    const auto* values = static_cast<const float*>(src->data);
    auto* result = static_cast<float*>(dst->data);
    const int64_t rows = ggml_nelements(dst);
    const int64_t columns = ggml_nelements(src) / rows;
    for (int64_t row = ith; row < rows; row += nth) {
        float value = -std::numeric_limits<float>::infinity();
        for (int64_t col = 0; col < columns; ++col)
            value = std::max(value, values[row * columns + col]);
        result[row] = value;
    }
}
}  // namespace

namespace {
void source_trig_map(
        Tensor* dst, const Tensor* src, int ith, int nth, void* mode) {
    const int64_t rows = ggml_nrows(src), n = src->ne[0];
    const int64_t begin = rows * ith / nth, end = rows * (ith + 1) / nth;
    source_math::trig_rows(static_cast<const float*>(src->data) + begin * n,
                           static_cast<float*>(dst->data) + begin * n,
                           (end - begin) * n, mode ? 1 : 0);
}
void source_grid_map(Tensor* dst, int ith, int nth, void* manual) {
    const Tensor* image = dst->src[0];
    const Tensor* grid = dst->src[1];
    source_math::grid(static_cast<const float*>(image->data),
                      static_cast<const float*>(grid->data),
                      static_cast<float*>(dst->data), image->ne[0],
                      image->ne[1], image->ne[2], dst->ne[0], dst->ne[1],
                      dst->ne[3], ith, nth, manual != nullptr);
}
// Multi-scale deformable attention from Deformable DETR, Copyright (c) 2020
// SenseTime; based on Deformable ConvNets, Copyright (c) 2018 Microsoft.
// Licensed under Apache-2.0.
// Keep the source extension's normalized coordinates and serial level/point
// reduction. GPU backends dispatch the same operator by its name tag.
void deform_attention_map(Tensor* dst, int ith, int nth, void*) {
    const auto* values = static_cast<const float*>(dst->src[0]->data);
    const auto* locations = static_cast<const float*>(dst->src[1]->data);
    const auto* weights = static_cast<const float*>(dst->src[2]->data);
    const auto* shapes = static_cast<const int32_t*>(dst->src[3]->data);
    const int channels = dst->ne[0], heads = dst->ne[1];
    const int levels = dst->src[3]->ne[1];
    const int points = dst->src[1]->ne[1] / levels;
    auto* output = static_cast<float*>(dst->data);
    for (int64_t index = ith; index < ggml_nelements(dst); index += nth) {
        const int channel = index % channels;
        const int sample = index / channels, head = sample % heads;
        int offset = sample * levels * points, start = 0;
        float sum = 0.f;
        for (int level = 0; level < levels; ++level) {
            const int width = shapes[2 * level], height = shapes[2 * level + 1];
            const int pixel_stride = heads * channels;
            const int row_stride = width * pixel_stride;
            const float* value =
                    values + start * pixel_stride + head * channels + channel;
            for (int point = 0; point < points; ++point, ++offset) {
                const float hm = locations[2 * offset + 1] * height;
                const float wm = locations[2 * offset] * width;
                const float h = hm - .5, w = wm - .5;
                if (!(h > -1 && w > -1 && h < height && w < width)) continue;
                const int h0 = std::floor(h), w0 = std::floor(w);
                const int h1 = h0 + 1, w1 = w0 + 1;
                const float lh = h - h0, lw = w - w0;
                const float hh = 1 - lh, hw = 1 - lw;
                const float v1 =
                        h0 >= 0 && w0 >= 0
                                ? value[h0 * row_stride + w0 * pixel_stride]
                                : 0.f;
                const float v2 =
                        h0 >= 0 && w1 < width
                                ? value[h0 * row_stride + w1 * pixel_stride]
                                : 0.f;
                const float v3 =
                        h1 < height && w0 >= 0
                                ? value[h1 * row_stride + w0 * pixel_stride]
                                : 0.f;
                const float v4 =
                        h1 < height && w1 < width
                                ? value[h1 * row_stride + w1 * pixel_stride]
                                : 0.f;
                const float a = hh * hw, b = hh * lw, c = lh * hw, d = lh * lw;
                float val = a * v1;
                val = std::fma(b, v2, val);
                val = std::fma(c, v3, val);
                val = std::fma(d, v4, val);
                sum = std::fma(val, weights[offset], sum);
            }
            start += width * height;
        }
        output[index] = sum;
    }
}
void source_sum_map(Tensor* dst, int ith, int nth, void*) {
    const Tensor* src = dst->src[0];
    const int rows = ggml_nrows(src), columns = src->ne[0];
    const int begin = rows * ith / nth, end = rows * (ith + 1) / nth;
    source_math::reduce_rows(
            static_cast<const float*>(src->data) + begin * columns,
            static_cast<float*>(dst->data) + begin, end - begin, columns);
}
}  // namespace
struct Session::Impl {
    gguf_context* container = nullptr;
    ggml_context* descriptors = nullptr;
    ggml_context* weights = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;
    runtime::BackendLease backend, cpu;
    std::map<std::string, Tensor*> tensors;
    llama_model* vocabulary = nullptr;
    bool onnx_source = false;
    bool quantized = false;
    bool swin_t = false;
    bool upn = false;
    int source_threads = 1;
    std::string family;
    Json::Value parameters;
    std::vector<std::string> words;

    ~Impl() {
        auto lock = runtime::lock_backend_leases({backend, cpu});
        if (vocabulary) llama_model_free(vocabulary);
        if (weight_buffer) ggml_backend_buffer_free(weight_buffer);
        if (weights) ggml_free(weights);
        if (descriptors) ggml_free(descriptors);
        if (container) gguf_free(container);
    }

    Tensor* get(std::string name) const {
        const auto& aliases = parameters["aliases"];
        for (int depth = 0; aliases.isMember(name) && depth < 16; ++depth)
            name = aliases[name].asString();
        const auto found = tensors.find(name);
        require(found != tensors.end(), "missing grounding tensor: " + name);
        return found->second;
    }

    void load(const std::string& path, const std::string& device, int threads) {
        source_threads = std::max(1, threads);
        gguf_init_params options{true, &descriptors};
        container = gguf_init_from_file(path.c_str(), options);
        require(container && descriptors, "cannot read grounding GGUF");
        const auto arch = gguf_find_key(container, "general.architecture");
        require(arch >= 0 && std::string(gguf_get_val_str(container, arch)) ==
                                     "grounded_detection",
                "GGUF is not a grounded detection model");
        const auto family = gguf_find_key(container, "grounding.family");
        require(family >= 0, "missing grounding family");
        const std::string name = gguf_get_val_str(container, family);
        require(name == "groundingdino-swint" ||
                        name == "groundingdino-swinb" ||
                        name == "groundingdino-fused" || name == "openvision" ||
                        name == "upn-large",
                "unsupported grounding family");
        this->family = name;
        upn = name == "upn-large";
        onnx_source = name != "openvision" && !upn;
        quantized =
                name == "groundingdino-swint" || name == "groundingdino-swinb";
        swin_t = name == "groundingdino-swint";
        parameters = metadata(container, "grounding.parameters");
        const auto tokenizer = metadata(container, "grounding.tokenizer");
        words.resize(upn ? 0 : 30522);
        for (const auto& word : tokenizer["model"]["vocab"].getMemberNames()) {
            const int id = tokenizer["model"]["vocab"][word].asInt();
            require(id >= 0 && id < int(words.size()),
                    "invalid grounding vocabulary id");
            words[id] = word;
        }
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
        require(weights, "cannot allocate grounding weight descriptors");
        for (int64_t i = 0; i < gguf_get_n_tensors(container); ++i) {
            const char* key = gguf_get_tensor_name(container, i);
            Tensor* source = ggml_get_tensor(descriptors, key);
            require(source, "missing grounding tensor descriptor");
            Tensor* tensor = ggml_dup_tensor(weights, source);
            ggml_set_name(tensor, key);
            tensors.emplace(key, tensor);
        }
        weight_buffer =
                ggml_backend_alloc_ctx_tensors(weights, backend.handle());
        require(weight_buffer, "cannot allocate grounding model weights");
        ggml_backend_buffer_set_usage(weight_buffer,
                                      GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto file = cloudViewer::utility::filesystem::OpenInputStream(
                path, std::ios::binary);
        require(file.good(), "cannot open grounding weights");
        std::vector<char> bytes;
        for (int64_t i = 0; i < gguf_get_n_tensors(container); ++i) {
            Tensor* tensor = get(gguf_get_tensor_name(container, i));
            bytes.resize(ggml_nbytes(tensor));
            file.seekg(gguf_get_data_offset(container) +
                       gguf_get_tensor_offset(container, i));
            require(bool(file.read(bytes.data(), bytes.size())),
                    "cannot read grounding tensor data");
            ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
        }
        if (upn) return;
        auto vocab_options = llama_model_default_params();
        vocab_options.vocab_only = true;
        llama_model_kv_override overrides[2]{};
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::strcpy(overrides[0].key, "general.architecture");
        std::strcpy(overrides[0].val_str, "bert");
        vocab_options.kv_overrides = overrides;
        vocabulary = llama_model_load_from_file(path.c_str(), vocab_options);
        require(vocabulary && llama_vocab_n_tokens(llama_model_get_vocab(
                                      vocabulary)) == 30522,
                "cannot load grounding WordPiece vocabulary");
    }

    struct Graph {
        Impl& model;
        ggml_context* ctx = nullptr;
        ggml_backend_sched_t scheduler = nullptr;
        std::vector<std::pair<Tensor*, std::vector<int32_t>>> index_inputs;
        std::vector<std::pair<Tensor*, std::vector<float>>> float_inputs;
        std::map<std::string, Tensor*> observations;
        bool trace_linear = false;
        std::map<Tensor*, std::pair<Tensor*, Tensor*>> quantized;

        explicit Graph(Impl& owner) : model(owner) {
            ggml_init_params params{};
            params.no_alloc = true;
            params.mem_size = 30000 * ggml_tensor_overhead() +
                              ggml_graph_overhead_custom(30000, false);
            ctx = ggml_init(params);
            require(ctx, "cannot allocate grounding graph descriptors");
            ggml_backend_t backends[] = {model.backend.handle(),
                                         model.cpu.handle()};
            scheduler = ggml_backend_sched_new(backends, nullptr,
                                               model.backend.is_cpu() ? 1 : 2,
                                               30000, false, true);
            if (!scheduler) {
                ggml_free(ctx);
                ctx = nullptr;
                throw std::runtime_error("cannot create grounding scheduler");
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
            require(w->ne[0] == x->ne[0], "grounding matrix shape mismatch");
            Tensor* result = ggml_mul_mat(ctx, w, x);
            ggml_prec_set_acc(result, GGML_PREC_F32);
            // CountGD uses F32 operands; F32 accumulation alone permits
            // Vulkan to convert those operands to F16.
            if (!model.onnx_source)
                ggml_mul_mat_set_hint(result, GGML_HINT_STRICT_F32);
            return result;
        }
        Tensor* floats(std::vector<float> data, int64_t n0, int64_t n1 = 1) {
            require(data.size() == size_t(n0 * n1), "invalid grounding input");
            Tensor* value = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
            ggml_set_input(value);
            float_inputs.emplace_back(value, std::move(data));
            return value;
        }
        Tensor* indices(std::vector<int32_t> data) {
            Tensor* value = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, data.size());
            ggml_set_input(value);
            index_inputs.emplace_back(value, std::move(data));
            return value;
        }
        std::pair<Tensor*, Tensor*> quantize(Tensor* input) {
            auto it = quantized.find(input);
            if (it != quantized.end()) return it->second;
            Tensor* source = ggml_cont(ctx, f32(input));
            Tensor* params = ggml_map_custom2(
                    ctx, floats({0.f, 0.f}, 2), source,
                    ggml_common::quantization_parameters, 1, nullptr);
            Tensor* quant = ggml_map_custom2(ctx, source, params,
                                             ggml_common::quantize_activation,
                                             GGML_N_TASKS_MAX, nullptr);
            const std::pair<Tensor*, Tensor*> result{quant, params};
            quantized.emplace(input, result);
            return result;
        }
        Tensor* project(Tensor* x,
                        const std::string& base,
                        bool floating = false) {
            Tensor* kernel = weight(base + (floating && model.quantized
                                                    ? ".floating.weight"
                                                    : ".weight"));
            if (!model.onnx_source) return multiply(kernel, x);
            if (floating || !model.quantized) {
                return ggml_common::source_mul_mat(ctx, f32(kernel), f32(x),
                                                   true);
            }
            const auto value = quantize(x);
            Tensor* result = multiply(kernel, value.first);
            Tensor* scale = ggml_view_1d(ctx, value.second, 1, 0);
            return ggml_mul(ctx, result,
                            ggml_mul(ctx, scale, weight(base + ".scale")));
        }
        Tensor* linear(Tensor* x,
                       const std::string& base,
                       bool floating = false) {
            Tensor* result = ggml_add(ctx, project(x, base, floating),
                                      f32(weight(base + ".bias")));
            return result;
        }
        Tensor* norm(Tensor* x, const std::string& base, float epsilon) {
            Tensor* normalized = nullptr;
            if (model.onnx_source) {
                const bool sequential =
                        base == "backbone.0.patch_embed.norm" ||
                        base == "backbone.0.layers.0.blocks.0.norm1" ||
                        base == "transformer.encoder.fusion_layers.0.layer_"
                                "norm_v";
                normalized = ggml_map_custom2(
                        ctx, ggml_cont(ctx, f32(x)), floats({epsilon}, 1),
                        source_norm, GGML_N_TASKS_MAX,
                        !model.quantized ? reinterpret_cast<void*>(1)
                        : base.rfind("bert.", 0) == 0
                                ? reinterpret_cast<void*>(2)
                        : (base.find(".layer_norm_l") != std::string::npos &&
                           base != "transformer.encoder.fusion_layers.0.layer_"
                                   "norm_l")
                                ? reinterpret_cast<void*>(3)
                        : sequential ? nullptr
                                     : reinterpret_cast<void*>(1));
            } else {
                normalized = ggml_norm(ctx, f32(x), epsilon);
                // UPN proposal ranks depend on PyTorch's F32 LayerNorm
                // reduction and affine rounding, including near-tied scores.
                if (model.upn)
                    ggml_norm_set_hint(normalized, GGML_HINT_STRICT_F32);
            }
            Tensor* result = ggml_add(
                    ctx,
                    ggml_mul(ctx, normalized, f32(weight(base + ".weight"))),
                    f32(weight(base + ".bias")));
            return result;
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
                          Tensor* mask = nullptr,
                          bool scale_query = false) {
            q = heads(q, count);
            k = heads(k, count);
            v = heads(v, count);
            const float scale = 1.f / std::sqrt(float(q->ne[0]));
            if (scale_query) q = ggml_scale(ctx, q, scale);
            Tensor* scores = source_matmul(k, q);
            if (!scale_query) scores = ggml_scale(ctx, scores, scale);
            if (mask) scores = ggml_add(ctx, scores, mask);
            Tensor* result = source_matmul(
                    ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3)),
                    source_soft_max(scores));
            result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
            return ggml_reshape_3d(ctx, result, result->ne[0] * result->ne[1],
                                   result->ne[2], result->ne[3]);
        }
        void observe(const std::string& name, Tensor* x, bool enabled) {
            if (enabled) observations.emplace(name, x);
        }
        Tensor* text(const std::vector<int32_t>& tokens, bool trace) {
            trace_linear = trace;
            const int length = tokens.size();
            require(length >= 2 && length <= 256 && tokens.front() == 101,
                    "invalid grounding text tokens");
            for (int id : tokens)
                require(id >= 0 && id < int(model.words.size()),
                        "invalid grounding token id");
            std::vector<int32_t> positions(length, 0);
            std::vector<float> mask(length * length,
                                    -std::numeric_limits<float>::max());
            for (int i = 0; i < length; ++i) mask[i * length + i] = 0.f;
            int previous = 0;
            for (int i = 0; i < length; ++i) {
                if (tokens[i] != 101 && tokens[i] != 102 && tokens[i] != 1012 &&
                    tokens[i] != 1029)
                    continue;
                if (i && i != length - 1) {
                    for (int row = previous + 1; row <= i; ++row) {
                        positions[row] = row - previous - 1;
                        for (int col = previous + 1; col <= i; ++col)
                            mask[row * length + col] = 0.f;
                    }
                }
                previous = i;
            }
            Tensor* embeddings = ggml_get_rows(
                    ctx, weight("bert.embeddings.word_embeddings.weight"),
                    indices(tokens));
            Tensor* types = ggml_get_rows(
                    ctx, weight("bert.embeddings.token_type_embeddings.weight"),
                    indices(std::vector<int32_t>(length, 0)));
            Tensor* pos = ggml_get_rows(
                    ctx, weight("bert.embeddings.position_embeddings.weight"),
                    indices(std::move(positions)));
            Tensor* x =
                    norm(ggml_add(ctx, ggml_add(ctx, embeddings, types), pos),
                         "bert.embeddings.LayerNorm", 1e-12f);
            observe("bert.embeddings", x, trace);
            Tensor* bias = floats(std::move(mask), length, length);
            for (int i = 0; i < 12; ++i) {
                const std::string base =
                        "bert.encoder.layer." + std::to_string(i);
                Tensor* q = linear(x, base + ".attention.self.query");
                Tensor* k = linear(x, base + ".attention.self.key");
                Tensor* v = linear(x, base + ".attention.self.value");
                Tensor* y = attention(q, k, v, 12, bias);
                y = linear(y, base + ".attention.output.dense");
                x = norm(ggml_add(ctx, x, y),
                         base + ".attention.output.LayerNorm", 1e-12f);
                y = linear(
                        source_gelu_op(linear(x, base + ".intermediate.dense")),
                        base + ".output.dense");
                x = norm(ggml_add(ctx, x, y), base + ".output.LayerNorm",
                         1e-12f);
                observe("bert.layer" + std::to_string(i), x, trace);
            }
            x = linear(x, "feat_map");
            observe("text_features", x, trace);
            return x;
        }
        Tensor* image_to_tokens(Tensor* x) {
            const int64_t channels = x->ne[2], length = x->ne[0] * x->ne[1];
            x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
            return ggml_reshape_2d(ctx, x, channels, length);
        }
        Tensor* tokens_to_image(Tensor* x, int width, int height) {
            x = ggml_reshape_3d(ctx, ggml_cont(ctx, x), x->ne[0], width,
                                height);
            return ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        }
        Tensor* convolve(Tensor* input,
                         const std::string& base,
                         int stride,
                         int padding) {
            Tensor* kernel = weight(base + ".weight");
            if (model.upn && !model.quantized &&
                base.rfind("input_proj.", 0) == 0) {
                Tensor* result =
                        ggml_conv_2d_direct(ctx, kernel, input, stride, stride,
                                            padding, padding, 1, 1);
                const int width = result->ne[0], height = result->ne[1];
                result = ggml_add(ctx, image_to_tokens(result),
                                  weight(base + ".bias"));
                return tokens_to_image(result, width, height);
            }
            Tensor* scale = nullptr;
            if (model.quantized) {
                const auto value = quantize(input);
                input = value.first;
                scale = ggml_mul(ctx, ggml_view_1d(ctx, value.second, 1, 0),
                                 weight(base + ".scale"));
            }
            Tensor* patches =
                    ggml_im2col(ctx, kernel, input, stride, stride, padding,
                                padding, 1, 1, true, GGML_TYPE_F32);
            const int width = patches->ne[1], height = patches->ne[2];
            Tensor* w =
                    ggml_reshape_2d(ctx, kernel, patches->ne[0], kernel->ne[3]);
            Tensor* x = ggml_reshape_2d(ctx, patches, patches->ne[0],
                                        width * height);
            Tensor* result = model.onnx_source && !model.quantized
                                     ? ggml_common::source_mul_mat(ctx, f32(w),
                                                                   f32(x), true)
                                     : multiply(w, x);
            if (scale) result = ggml_mul(ctx, result, scale);
            result = ggml_add(ctx, result, f32(weight(base + ".bias")));
            return tokens_to_image(result, width, height);
        }
        Tensor* channels(Tensor* x, int first, int count) {
            return ggml_view_3d(ctx, x, count, x->ne[1], x->ne[2], x->nb[1],
                                x->nb[2], first * x->nb[0]);
        }
        Tensor* window_partition(
                Tensor* x, int width, int height, int window, int shift) {
            const int padded_width = (width + window - 1) / window * window;
            const int padded_height = (height + window - 1) / window * window;
            std::vector<int32_t> order;
            order.reserve(padded_width * padded_height);
            for (int wy = 0; wy < padded_height; wy += window)
                for (int wx = 0; wx < padded_width; wx += window)
                    for (int dy = 0; dy < window; ++dy)
                        for (int dx = 0; dx < window; ++dx) {
                            const int y = (wy + dy + shift) % padded_height;
                            const int xx = (wx + dx + shift) % padded_width;
                            order.push_back(y < height && xx < width
                                                    ? y * width + xx
                                                    : width * height);
                        }
            x = ggml_get_rows(ctx, ggml_pad(ctx, x, 0, 1, 0, 0),
                              indices(std::move(order)));
            return ggml_reshape_3d(
                    ctx, x, x->ne[0], window * window,
                    padded_width * padded_height / (window * window));
        }
        Tensor* window_reverse(
                Tensor* x, int width, int height, int window, int shift) {
            const int padded_width = (width + window - 1) / window * window;
            const int padded_height = (height + window - 1) / window * window;
            std::vector<int32_t> order;
            order.reserve(width * height);
            for (int y = 0; y < height; ++y)
                for (int xx = 0; xx < width; ++xx) {
                    const int sy = (y - shift + padded_height) % padded_height;
                    const int sx = (xx - shift + padded_width) % padded_width;
                    order.push_back((sy / window * (padded_width / window) +
                                     sx / window) *
                                            window * window +
                                    sy % window * window + sx % window);
                }
            x = ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0],
                                x->ne[1] * x->ne[2]);
            return ggml_get_rows(ctx, x, indices(std::move(order)));
        }
        Tensor* window_bias(const std::string& base,
                            int block_index,
                            int window,
                            int heads_count) {
            if (model.onnx_source)
                return weight(
                        model.parameters["swin_relative_bias"][block_index]
                                .asString());
            Tensor* table = weight(base + ".attn.relative_position_bias_table");
            const int length = window * window;
            std::vector<int32_t> order;
            order.reserve(length * length);
            for (int q = 0; q < length; ++q)
                for (int k = 0; k < length; ++k) {
                    const int dy = q / window - k / window + window - 1;
                    const int dx = q % window - k % window + window - 1;
                    order.push_back(dy * (2 * window - 1) + dx);
                }
            table = ggml_get_rows(ctx, table, indices(std::move(order)));
            table = ggml_reshape_3d(ctx, table, heads_count, length, length);
            return ggml_cont(ctx, ggml_permute(ctx, table, 2, 0, 1, 3));
        }
        Tensor* shifted_mask(int width, int height, int window, int shift) {
            const int pw = (width + window - 1) / window * window;
            const int ph = (height + window - 1) / window * window;
            const int length = window * window;
            std::vector<float> values;
            values.reserve(pw * ph * length);
            auto category = [&](int y, int x) {
                return (y < ph - window  ? 0
                        : y < ph - shift ? 1
                                         : 2) *
                               3 +
                       (x < pw - window  ? 0
                        : x < pw - shift ? 1
                                         : 2);
            };
            for (int wy = 0; wy < ph; wy += window)
                for (int wx = 0; wx < pw; wx += window)
                    for (int q = 0; q < length; ++q)
                        for (int k = 0; k < length; ++k)
                            values.push_back(
                                    category(wy + q / window,
                                             wx + q % window) ==
                                                    category(wy + k / window,
                                                             wx + k % window)
                                            ? 0.f
                                            : -100.f);
            return ggml_reshape_4d(
                    ctx, floats(std::move(values), int64_t(pw) * ph * length),
                    length, length, 1, pw * ph / length);
        }
        Tensor* source_gelu_op(Tensor* x) {
            if (!model.onnx_source) {
                Tensor* result = ggml_gelu_erf(ctx, x);
                if (model.upn && !model.quantized)
                    ggml_elementwise_set_hint(result, GGML_HINT_STRICT_F32);
                return result;
            }
            return ggml_map_custom1(ctx, ggml_cont(ctx, x),
                                    ggml_common::source_gelu, GGML_N_TASKS_MAX,
                                    nullptr);
        }
        Tensor* source_soft_max(Tensor* x) {
            if (!model.onnx_source) {
                // Softmax reduces each contiguous row independently. Keep the
                // row count on the first launch axis, including dense Swin
                // feature maps with more than 65,535 query positions.
                Tensor* rows = ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0],
                                               ggml_nrows(x));
                Tensor* normalized = ggml_soft_max(ctx, rows);
                if (model.upn)
                    ggml_soft_max_set_hint(normalized, GGML_HINT_STRICT_F32);
                return ggml_reshape_4d(ctx, normalized, x->ne[0], x->ne[1],
                                       x->ne[2], x->ne[3]);
            }
            return ggml_map_custom1(ctx, ggml_cont(ctx, x),
                                    ggml_common::source_softmax,
                                    GGML_N_TASKS_MAX, nullptr);
        }
        Tensor* source_matmul(Tensor* a, Tensor* b) {
            if (!model.onnx_source) return multiply(a, b);
            return ggml_common::source_mul_mat(ctx, f32(a), f32(b));
        }
        Tensor* swin_block(Tensor* x,
                           int width,
                           int height,
                           int window,
                           int heads_count,
                           int shift,
                           const std::string& base,
                           int block_index) {
            Tensor* y = norm(x, base + ".norm1", 1e-5f);
            y = window_partition(y, width, height, window, shift);
            Tensor* qkv = linear(y, base + ".attn.qkv");
            const int channels_count = x->ne[0];
            Tensor* q = heads(channels(qkv, 0, channels_count), heads_count);
            Tensor* k = heads(channels(qkv, channels_count, channels_count),
                              heads_count);
            Tensor* v = heads(channels(qkv, 2 * channels_count, channels_count),
                              heads_count);
            const float attention_scale = 1.f / std::sqrt(float(q->ne[0]));
            if (!model.quantized) q = ggml_scale(ctx, q, attention_scale);
            Tensor* score_product = source_matmul(k, q);
            if (model.quantized)
                score_product = ggml_scale(ctx, score_product, attention_scale);
            Tensor* scores = ggml_add(
                    ctx, score_product,
                    window_bias(base, block_index, window, heads_count));
            if (shift)
                scores = ggml_add(ctx, scores,
                                  shifted_mask(width, height, window, shift));
            y = source_matmul(ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3)),
                              source_soft_max(scores));
            y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
            y = ggml_reshape_3d(ctx, y, channels_count, window * window,
                                y->ne[3]);
            y = linear(y, base + ".attn.proj");
            x = ggml_add(ctx, x,
                         window_reverse(y, width, height, window, shift));
            y = norm(x, base + ".norm2", 1e-5f);
            y = linear(source_gelu_op(linear(y, base + ".mlp.fc1")),
                       base + ".mlp.fc2");
            return ggml_add(ctx, x, y);
        }
        Tensor* patch_merge(Tensor* x,
                            int width,
                            int height,
                            const std::string& base) {
            const int nw = (width + 1) / 2, nh = (height + 1) / 2;
            Tensor* source = ggml_pad(ctx, x, 0, 1, 0, 0);
            Tensor* parts[4];
            for (int dx = 0; dx < 2; ++dx)
                for (int dy = 0; dy < 2; ++dy) {
                    std::vector<int32_t> order;
                    order.reserve(nw * nh);
                    for (int y = 0; y < nh; ++y)
                        for (int xx = 0; xx < nw; ++xx)
                            order.push_back(
                                    2 * y + dy < height && 2 * xx + dx < width
                                            ? (2 * y + dy) * width + 2 * xx + dx
                                            : width * height);
                    parts[dx * 2 + dy] = ggml_get_rows(
                            ctx, source, indices(std::move(order)));
                }
            x = ggml_concat(ctx, ggml_concat(ctx, parts[0], parts[1], 0),
                            ggml_concat(ctx, parts[2], parts[3], 0), 0);
            return project(norm(x, base + ".norm", 1e-5f), base + ".reduction");
        }
        std::vector<Tensor*> vision(Tensor* pixels, bool trace) {
            int width = pixels->ne[0], height = pixels->ne[1];
            if (width % 4 || height % 4)
                pixels = ggml_pad(ctx, pixels, (4 - width % 4) % 4,
                                  (4 - height % 4) % 4, 0, 0);
            Tensor* x = convolve(pixels, "backbone.0.patch_embed.proj", 4, 0);
            width = x->ne[0];
            height = x->ne[1];
            x = norm(image_to_tokens(x), "backbone.0.patch_embed.norm", 1e-5f);
            observe("swin.patch", x, trace);
            const int window = model.swin_t ? 7 : 12;
            const int depths[] = {2, 2, model.swin_t ? 6 : 18, 2};
            std::vector<Tensor*> outputs;
            int block_index = 0;
            for (int stage = 0; stage < 4; ++stage) {
                const std::string base =
                        "backbone.0.layers." + std::to_string(stage);
                for (int block = 0; block < depths[stage];
                     ++block, ++block_index) {
                    const std::string name =
                            base + ".blocks." + std::to_string(block);
                    x = swin_block(x, width, height, window,
                                   (model.upn      ? 6
                                    : model.swin_t ? 3
                                                   : 4)
                                           << stage,
                                   block % 2 ? window / 2 : 0, name,
                                   block_index);
                    observe("swin.stage" + std::to_string(stage) + ".block" +
                                    std::to_string(block),
                            x, trace);
                }
                if (stage || model.upn) {
                    Tensor* result =
                            norm(x, "backbone.0.norm" + std::to_string(stage),
                                 1e-5f);
                    observe("swin.output" + std::to_string(stage), result,
                            trace);
                    outputs.push_back(tokens_to_image(result, width, height));
                }
                if (stage != 3) {
                    x = patch_merge(x, width, height, base + ".downsample");
                    width = (width + 1) / 2;
                    height = (height + 1) / 2;
                    observe("swin.merge" + std::to_string(stage), x, trace);
                }
            }
            return outputs;
        }
        Tensor* mha(Tensor* query,
                    Tensor* key,
                    Tensor* value,
                    const std::string& base,
                    int count,
                    Tensor* mask = nullptr) {
            // The pinned floating export folds the first decoder value
            // projection into a constant because its learned input is fixed.
            const auto folded = model.tensors.find(base + ".v_proj.constant");
            Tensor* projected_value = folded == model.tensors.end()
                                              ? linear(value, base + ".v_proj")
                                              : f32(folded->second);
            require(projected_value->ne[1] == value->ne[1],
                    "folded grounding value projection shape mismatch");
            return linear(attention(linear(query, base + ".q_proj"),
                                    linear(key, base + ".k_proj"),
                                    projected_value, count, mask, model.upn),
                          base + ".out_proj");
        }
        Tensor* feed_forward(Tensor* x,
                             const std::string& base,
                             const std::string& normalization) {
            Tensor* y = linear(ggml_relu(ctx, linear(x, base + ".linear1")),
                               base + ".linear2");
            return norm(ggml_add(ctx, x, y), base + "." + normalization, 1e-5f);
        }
        Tensor* box_mlp(Tensor* x,
                        const std::string& base,
                        bool floating = false) {
            for (int i = 0; i < 3; ++i) {
                x = linear(x, base + ".layers." + std::to_string(i), floating);
                if (i != 2) x = ggml_relu(ctx, x);
            }
            return x;
        }
        void fuse(Tensor*& image, Tensor*& language, const std::string& base) {
            image = norm(image, base + ".layer_norm_v", 1e-5f);
            language = norm(language, base + ".layer_norm_l", 1e-5f);
            Tensor* q = heads(linear(image, base + ".attn.v_proj"), 4);
            q = ggml_scale(ctx, q, 1.f / std::sqrt(float(q->ne[0])));
            Tensor* k = heads(linear(language, base + ".attn.l_proj"), 4);
            Tensor* scores = source_matmul(k, q);
            Tensor* high = ggml_map_custom2(ctx, floats({0.f}, 1),
                                            ggml_cont(ctx, scores), maximum, 1,
                                            nullptr);
            scores = ggml_clamp(ctx, ggml_sub(ctx, scores, high), -50000.f,
                                50000.f);
            auto delta = [&](Tensor* value, Tensor* logits,
                             const std::string& projection) {
                value = heads(value, 4);
                value = ggml_cont(ctx, ggml_permute(ctx, value, 1, 0, 2, 3));
                Tensor* probability = source_soft_max(logits);
                Tensor* result = source_matmul(value, probability);
                result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
                result = ggml_reshape_2d(ctx, result, 1024, result->ne[2]);
                return linear(result, base + ".attn." + projection);
            };
            Tensor* dv = delta(linear(language, base + ".attn.values_l_proj"),
                               scores, "out_v_proj");
            Tensor* transposed =
                    ggml_cont(ctx, ggml_permute(ctx, scores, 1, 0, 2, 3));
            // Softmax subtracts the row maximum before exponentiation. The
            // source also clamps after this subtraction, so retain that step.
            Tensor* row_max = ggml_map_custom2(
                    ctx,
                    floats(std::vector<float>(transposed->ne[1] * 4),
                           transposed->ne[1] * 4),
                    transposed, maximum, GGML_N_TASKS_MAX, nullptr);
            row_max = ggml_reshape_3d(ctx, row_max, 1, transposed->ne[1], 4);
            transposed = ggml_clamp(ctx, ggml_sub(ctx, transposed, row_max),
                                    -50000.f, 50000.f);
            Tensor* dl = delta(linear(image, base + ".attn.values_v_proj"),
                               transposed, "out_l_proj");
            image = ggml_add(ctx, image,
                             ggml_mul(ctx, dv, f32(weight(base + ".gamma_v"))));
            language =
                    ggml_add(ctx, language,
                             ggml_mul(ctx, dl, f32(weight(base + ".gamma_l"))));
        }
        using Shapes = std::vector<std::array<int, 2>>;
        static float upn_valid_ratio(int extent) {
            // PyTorch CUDA scalar division multiplies by a rounded reciprocal.
            // Even an unpadded level can therefore have a ratio below one.
            return float(extent) * (1.f / extent);
        }
        Tensor* deformable(Tensor* query,
                           Tensor* memory,
                           Tensor* reference,
                           const Shapes& shapes,
                           const std::string& base) {
            const int nq = query->ne[1], levels = shapes.size();
            constexpr int heads_count = 8, points = 4, head_dim = 32;
            Tensor* offsets = linear(query, base + ".sampling_offsets");
            Tensor* weights = linear(query, base + ".attention_weights");
            weights = source_soft_max(ggml_reshape_3d(
                    ctx, weights, points * levels, heads_count, nq));
            Tensor* values = linear(memory, base + ".value_proj");
            Tensor* xy = ggml_reshape_4d(
                    ctx, ggml_cont(ctx, channels(reference, 0, 2)), 2, 1, nq,
                    1);
            Tensor* wh =
                    reference->ne[0] == 4
                            ? ggml_reshape_4d(
                                      ctx,
                                      ggml_cont(ctx, channels(reference, 2, 2)),
                                      2, 1, nq, 1)
                            : nullptr;
            if (model.upn) {
                std::vector<int32_t> dimensions;
                std::vector<float> normalizer, ratios;
                for (const auto& shape : shapes) {
                    require(shape[0] > 0 && shape[1] > 0,
                            "invalid UPN spatial shape");
                    dimensions.insert(dimensions.end(), {shape[0], shape[1]});
                    for (int point = 0; point < points; ++point) {
                        normalizer.insert(normalizer.end(),
                                          {float(shape[0]), float(shape[1])});
                        ratios.insert(ratios.end(),
                                      {upn_valid_ratio(shape[0]),
                                       upn_valid_ratio(shape[1])});
                    }
                }
                Tensor* ratio = floats(std::move(ratios), 2, points * levels);
                xy = ggml_mul(
                        ctx,
                        ggml_repeat_4d(ctx,
                                       ggml_reshape_4d(ctx, xy, 2, 1, 1, nq), 2,
                                       points * levels, 1, nq),
                        ratio);
                if (wh)
                    wh = ggml_mul(
                            ctx,
                            ggml_repeat_4d(
                                    ctx, ggml_reshape_4d(ctx, wh, 2, 1, 1, nq),
                                    2, points * levels, 1, nq),
                            ratio);
                Tensor* locations = ggml_reshape_4d(
                        ctx, offsets, 2, points * levels, heads_count, nq);
                if (wh) {
                    // The source rounds each operation: offset / P * wh * 0.5.
                    locations = ggml_scale(ctx, locations, 1.f / points);
                    locations = ggml_mul(ctx, locations, wh);
                    locations = ggml_scale(ctx, locations, .5f);
                } else {
                    locations = ggml_div(
                            ctx, locations,
                            floats(std::move(normalizer), 2, points * levels));
                    ggml_elementwise_set_hint(locations, GGML_HINT_STRICT_F32);
                }
                locations = ggml_add(ctx, locations, xy);
                Tensor* spatial_shapes = ggml_reshape_2d(
                        ctx, indices(std::move(dimensions)), 2, levels);
                Tensor* args[]{values, locations, weights, spatial_shapes};
                Tensor* sampled = ggml_custom_4d(
                        ctx, GGML_TYPE_F32, head_dim, heads_count, nq, 1, args,
                        4, deform_attention_map, GGML_N_TASKS_MAX, nullptr);
                ggml_set_name(sampled, "grounding_deform_attention");
                return linear(ggml_reshape_2d(ctx, sampled,
                                              head_dim * heads_count, nq),
                              base + ".output_proj");
            }
            Tensor* result = nullptr;
            Tensor* weighted_all = nullptr;
            int start = 0;
            for (int level = 0; level < levels; ++level) {
                const int width = shapes[level][0], height = shapes[level][1];
                Tensor* image =
                        ggml_view_2d(ctx, values, 256, width * height,
                                     values->nb[1], start * values->nb[1]);
                image = ggml_reshape_4d(ctx, ggml_cont(ctx, image), head_dim,
                                        heads_count, width, height);
                image = ggml_cont(ctx, ggml_permute(ctx, image, 2, 3, 0, 1));
                Tensor* grid = ggml_view_4d(
                        ctx, offsets, 2, points, heads_count, nq,
                        2 * sizeof(float), 2 * points * levels * sizeof(float),
                        offsets->nb[1], level * 2 * points * sizeof(float));
                grid = ggml_cont(ctx, ggml_permute(ctx, grid, 0, 1, 3, 2));
                if (wh)
                    grid = ggml_mul(ctx, ggml_scale(ctx, grid, .5f / points),
                                    wh);
                else
                    grid = ggml_div(ctx, grid,
                                    floats({float(width), float(height)}, 2));
                grid = ggml_scale_bias(ctx, ggml_add(ctx, grid, xy), 2.f, -1.f);
                Tensor* samples;
                if (model.onnx_source) {
                    Tensor* args[]{image, grid};
                    samples =
                            ggml_custom_4d(ctx, GGML_TYPE_F32, points, nq,
                                           head_dim, heads_count, args, 2,
                                           source_grid_map, GGML_N_TASKS_MAX,
                                           model.quantized && !model.swin_t
                                                   ? reinterpret_cast<void*>(1)
                                                   : nullptr);
                } else {
                    samples = ggml_grid_sample(ctx, image, grid);
                }
                Tensor* attention_weights = ggml_view_3d(
                        ctx, weights, points, heads_count, nq,
                        points * levels * sizeof(float),
                        points * levels * heads_count * sizeof(float),
                        level * points * sizeof(float));
                attention_weights = ggml_reshape_4d(
                        ctx,
                        ggml_cont(ctx, ggml_permute(ctx, attention_weights, 0,
                                                    2, 1, 3)),
                        points, nq, 1, heads_count);
                Tensor* weighted = ggml_mul(ctx, samples, attention_weights);
                if (model.onnx_source) {
                    weighted_all = weighted_all ? ggml_concat(ctx, weighted_all,
                                                              weighted, 0)
                                                : weighted;
                } else {
                    Tensor* sum = ggml_sum_rows(ctx, weighted);
                    sum = ggml_reshape_3d(ctx, sum, nq, head_dim, heads_count);
                    sum = ggml_cont(ctx, ggml_permute(ctx, sum, 2, 0, 1, 3));
                    sum = ggml_reshape_2d(ctx, sum, 256, nq);
                    result = result ? ggml_add(ctx, result, sum) : sum;
                }
                start += width * height;
            }
            if (model.onnx_source) {
                Tensor* args[]{weighted_all};
                Tensor* sum = ggml_custom_4d(
                        ctx, GGML_TYPE_F32, 1, weighted_all->ne[1],
                        weighted_all->ne[2], weighted_all->ne[3], args, 1,
                        source_sum_map, GGML_N_TASKS_MAX, nullptr);
                sum = ggml_reshape_3d(ctx, sum, nq, head_dim, heads_count);
                sum = ggml_cont(ctx, ggml_permute(ctx, sum, 2, 0, 1, 3));
                result = ggml_reshape_2d(ctx, sum, 256, nq);
            }
            return linear(result, base + ".output_proj");
        }
        Tensor* sine(Tensor* positions,
                     int features,
                     const std::vector<int>& order,
                     float temperature) {
            std::vector<float> frequency(features), even(features),
                    odd(features);
            for (int i = 0; i < features; ++i) {
                if (!model.onnx_source)
                    frequency[i] =
                            model.upn ? float(2 * (i / 2)) / features
                                      : std::pow(temperature,
                                                 float(2 * (i / 2)) / features);
                even[i] = i % 2 == 0;
                odd[i] = i % 2 != 0;
            }
            Tensor* divisor =
                    model.onnx_source
                            ? weight(temperature == 20.f
                                             ? "transformer.position.image_"
                                               "frequency"
                                     : features == 256 ? "transformer.position."
                                                         "text_frequency"
                                                       : "transformer.position."
                                                         "query_frequency")
                            : floats(std::move(frequency), features);
            // UPN constructs these frequencies on the selected device. Host
            // libm and CUDA powf differ at several F32 values.
            if (model.upn)
                divisor = ggml_pow(
                        ctx,
                        floats(std::vector<float>(features, temperature),
                               features),
                        divisor);
            Tensor* em = floats(std::move(even), features);
            Tensor* om = floats(std::move(odd), features);
            Tensor* result = nullptr;
            for (int axis : order) {
                Tensor* value = ggml_scale(
                        ctx, ggml_cont(ctx, channels(positions, axis, 1)),
                        6.2831853071795864769f);
                value = ggml_div(ctx,
                                 ggml_repeat_4d(ctx, value, features,
                                                positions->ne[1], 1, 1),
                                 divisor);
                if (model.upn)
                    ggml_elementwise_set_hint(value, GGML_HINT_STRICT_F32);
                Tensor* sin =
                        model.onnx_source
                                ? ggml_map_custom1(ctx, value, source_trig_map,
                                                   GGML_N_TASKS_MAX, nullptr)
                                : ggml_sin(ctx, value);
                Tensor* cos =
                        model.onnx_source
                                ? ggml_map_custom1(ctx, value, source_trig_map,
                                                   GGML_N_TASKS_MAX,
                                                   reinterpret_cast<void*>(1))
                                : ggml_cos(ctx, value);
                if (model.upn) {
                    ggml_elementwise_set_hint(sin, GGML_HINT_STRICT_F32);
                    ggml_elementwise_set_hint(cos, GGML_HINT_STRICT_F32);
                }
                value = ggml_add(ctx, ggml_mul(ctx, sin, em),
                                 ggml_mul(ctx, cos, om));
                result = result ? ggml_concat(ctx, result, value, 0) : value;
            }
            return result;
        }
        Tensor* source_sigmoid(Tensor* x) {
            if (model.upn) {
                Tensor* exponent = ggml_exp(ctx, ggml_scale(ctx, x, -1.f));
                ggml_elementwise_set_hint(exponent, GGML_HINT_STRICT_F32);
                Tensor* denominator =
                        ggml_add1(ctx, exponent, floats({1.f}, 1));
                Tensor* one = ggml_repeat(ctx, floats({1.f}, 1), exponent);
                Tensor* result = ggml_div(ctx, one, denominator);
                ggml_elementwise_set_hint(result, GGML_HINT_STRICT_F32);
                return result;
            }
            return model.onnx_source
                           ? ggml_map_custom1(ctx, ggml_cont(ctx, x),
                                              source_nonlinear_map,
                                              GGML_N_TASKS_MAX, nullptr)
                           : ggml_sigmoid(ctx, x);
        }
        Tensor* inverse_sigmoid(Tensor* x) {
            constexpr float epsilon = 1e-3f;
            x = ggml_clamp(ctx, x, 0.f, 1.f);
            Tensor* numerator = ggml_clamp(ctx, x, epsilon, 1.f);
            Tensor* denominator = ggml_clamp(
                    ctx, ggml_scale_bias(ctx, x, -1.f, 1.f), epsilon, 1.f);
            Tensor* ratio = ggml_div(ctx, numerator, denominator);
            Tensor* result =
                    model.onnx_source
                            ? ggml_map_custom1(ctx, ratio, source_nonlinear_map,
                                               GGML_N_TASKS_MAX,
                                               reinterpret_cast<void*>(1))
                            : ggml_log(ctx, ratio);
            if (model.upn) {
                ggml_elementwise_set_hint(ratio, GGML_HINT_STRICT_F32);
                ggml_elementwise_set_hint(result, GGML_HINT_STRICT_F32);
            }
            return result;
        }
        std::pair<Tensor*, Tensor*> detect(
                Tensor* pixels,
                std::vector<int32_t>& tokens,
                bool trace,
                const std::vector<std::array<float, 4>>& exemplars,
                bool fine_proposals) {
            Tensor* language =
                    model.upn ? weight(fine_proposals ? "transformer.fine_"
                                                        "grained_prompt.weight"
                                                      : "transformer.coarse_"
                                                        "grained_prompt.weight")
                              : text(tokens, trace);
            trace_linear = false;
            auto features = vision(pixels, trace);
            if (!exemplars.empty()) {
                require(!model.onnx_source,
                        "visual exemplars require an OpenVision model");
                Tensor* visual = nullptr;
                const int width = features[0]->ne[0];
                const int height = features[0]->ne[1];
                for (Tensor* feature : features) {
                    feature = ggml_interpolate(
                            ctx, feature, width, height, feature->ne[2], 1,
                            GGML_SCALE_MODE_BILINEAR |
                                    GGML_SCALE_FLAG_ALIGN_CORNERS);
                    visual = visual ? ggml_concat(ctx, visual, feature, 2)
                                    : feature;
                }
                visual = convolve(visual, "feature_map_proj", 1, 0);
                observe("exemplar.features", visual, trace);
                Tensor* embeddings = nullptr;
                for (const auto& box : exemplars) {
                    const float x = box[0] / 8.f - .5f;
                    const float y = box[1] / 8.f - .5f;
                    const float w = (box[2] - box[0]) / 8.f;
                    const float h = (box[3] - box[1]) / 8.f;
                    require(std::isfinite(x) && std::isfinite(y) &&
                                    std::isfinite(w) && std::isfinite(h) &&
                                    w > 0 && h > 0 && w <= pixels->ne[0] &&
                                    h <= pixels->ne[1],
                            "invalid visual exemplar rectangle");
                    const int nx = std::ceil(w), ny = std::ceil(h);
                    std::vector<float> positions;
                    positions.reserve(size_t(nx) * ny * 2);
                    for (int row = 0; row < ny; ++row)
                        for (int col = 0; col < nx; ++col) {
                            const float sx = x + w * (col + .5f) / nx;
                            const float sy = y + h * (row + .5f) / ny;
                            const bool valid = sx >= -1.f && sx <= width &&
                                               sy >= -1.f && sy <= height;
                            positions.push_back(
                                    valid ? 2.f *
                                                            (std::clamp(
                                                                     sx, 0.f,
                                                                     float(width -
                                                                           1)) +
                                                             .5f) /
                                                            width -
                                                    1.f
                                          : 3.f);
                            positions.push_back(
                                    valid ? 2.f *
                                                            (std::clamp(
                                                                     sy, 0.f,
                                                                     float(height -
                                                                           1)) +
                                                             .5f) /
                                                            height -
                                                    1.f
                                          : 3.f);
                        }
                    Tensor* grid = ggml_reshape_4d(
                            ctx, floats(std::move(positions), 2, nx * ny), 2,
                            nx, ny, 1);
                    Tensor* sample = ggml_grid_sample(ctx, visual, grid);
                    sample = ggml_mean(ctx, sample);
                    sample = ggml_mean(ctx,
                                       ggml_reshape_2d(ctx, sample, ny, 256));
                    sample = ggml_reshape_2d(ctx, sample, 256, 1);
                    embeddings =
                            embeddings ? ggml_concat(ctx, embeddings, sample, 1)
                                       : sample;
                }
                observe("exemplar.tokens", embeddings, trace);
                size_t insertion = 1;
                while (insertion < tokens.size() && tokens[insertion] != 1012 &&
                       tokens[insertion] != 1029 && tokens[insertion] != 102)
                    ++insertion;
                require(insertion < tokens.size() &&
                                tokens.size() + exemplars.size() <= 256,
                        "visual exemplars exceed the text context");
                Tensor* before = ggml_view_2d(ctx, language, 256, insertion,
                                              language->nb[1], 0);
                Tensor* after = ggml_view_2d(
                        ctx, language, 256, tokens.size() - insertion,
                        language->nb[1], insertion * language->nb[1]);
                language = ggml_concat(
                        ctx, ggml_concat(ctx, before, embeddings, 1), after, 1);
                tokens.insert(tokens.begin() + insertion, exemplars.size(),
                              1008);
            }
            Shapes shapes;
            Tensor* memory = nullptr;
            Tensor* image_position = nullptr;
            std::vector<float> centers, proposals, valid;
            const int levels = model.upn ? 5 : 4;
            for (int level = 0; level < levels; ++level) {
                const bool extra = level == levels - 1;
                Tensor* image =
                        convolve(features[extra ? level - 1 : level],
                                 "input_proj." + std::to_string(level) + ".0",
                                 extra ? 2 : 1, extra ? 1 : 0);
                observe("input_proj." + std::to_string(level) + ".convolution",
                        image_to_tokens(image), trace);
                const std::string gn =
                        "input_proj." + std::to_string(level) + ".1";
                Tensor* normalized =
                        model.onnx_source
                                ? ggml_map_custom1(ctx, ggml_cont(ctx, image),
                                                   source_group_norm,
                                                   GGML_N_TASKS_MAX, nullptr)
                                : ggml_group_norm(ctx, image, 32, 1e-5f);
                if (model.upn)
                    ggml_group_norm_set_hint(normalized, GGML_HINT_STRICT_F32);
                image = ggml_add(
                        ctx,
                        ggml_mul(ctx, normalized,
                                 ggml_reshape_3d(ctx,
                                                 f32(weight(gn + ".weight")), 1,
                                                 1, 256)),
                        ggml_reshape_3d(ctx, f32(weight(gn + ".bias")), 1, 1,
                                        256));
                const int width = image->ne[0], height = image->ne[1];
                shapes.push_back({width, height});
                image = image_to_tokens(image);
                observe("input_proj." + std::to_string(level), image, trace);
                memory = memory ? ggml_concat(ctx, memory, image, 1) : image;
                std::vector<float> coordinates;
                coordinates.reserve(width * height * 2);
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < width; ++x) {
                        coordinates.push_back((x + 1.f) / (width + 1e-6f));
                        coordinates.push_back((y + 1.f) / (height + 1e-6f));
                        const float cx = (x + .5f) / width,
                                    cy = (y + .5f) / height;
                        if (model.upn)
                            centers.insert(
                                    centers.end(),
                                    {(x + .5f) /
                                             (upn_valid_ratio(width) * width),
                                     (y + .5f) / (upn_valid_ratio(height) *
                                                  height)});
                        else
                            centers.insert(centers.end(), {cx, cy});
                        const float extent = .05f * (1 << level);
                        const bool ok = cx > .01f && cx < .99f && cy > .01f &&
                                        cy < .99f;
                        valid.push_back(ok ? 1.f : 0.f);
                        for (float v : {cx, cy, extent, extent}) {
                            const float ratio = v / (1.f - v);
                            proposals.push_back(model.onnx_source || model.upn
                                                        ? ratio
                                                        : std::log(ratio));
                        }
                    }
                Tensor* pos =
                        sine(floats(std::move(coordinates), 2, width * height),
                             128, {1, 0}, 20.f);
                pos = ggml_add(
                        ctx, pos,
                        ggml_get_rows(ctx, weight("transformer.level_embed"),
                                      indices({level})));
                observe("image_position.level" + std::to_string(level), pos,
                        trace);
                image_position =
                        image_position
                                ? ggml_concat(ctx, image_position, pos, 1)
                                : pos;
            }
            const int length = tokens.size(), spatial = memory->ne[1];
            if (model.onnx_source)
                source_math::log_rows(proposals.data(), proposals.data(),
                                      proposals.size(), model.source_threads);
            for (int i = 0; i < spatial; ++i)
                if (!valid[i])
                    std::fill_n(proposals.data() + 4 * i, 4,
                                std::numeric_limits<float>::infinity());
            std::vector<float> text_positions(length),
                    text_mask(length * length,
                              -std::numeric_limits<float>::infinity());
            int previous = 0;
            for (int i = 0; i < length; ++i) {
                text_mask[i * length + i] = 0.f;
                if (tokens[i] == 101 || tokens[i] == 102 || tokens[i] == 1012 ||
                    tokens[i] == 1029) {
                    if (i && i != length - 1)
                        for (int row = previous + 1; row <= i; ++row) {
                            text_positions[row] = row - previous - 1;
                            for (int col = previous + 1; col <= i; ++col)
                                text_mask[row * length + col] = 0.f;
                        }
                    previous = i;
                }
            }
            Tensor* text_position = nullptr;
            Tensor* phrase_mask = nullptr;
            if (!model.upn) {
                text_position =
                        sine(floats(std::move(text_positions), 1, length), 256,
                             {0}, 10000.f);
                phrase_mask = floats(std::move(text_mask), length, length);
            }
            Tensor* reference = floats(std::move(centers), 2, spatial);
            for (int layer = 0; layer < 6; ++layer) {
                const std::string index = std::to_string(layer);
                if (!model.upn) {
                    fuse(memory, language,
                         "transformer.encoder.fusion_layers." + index);
                    observe("encoder.fusion_image." + index, memory, trace);
                    observe("encoder.fusion_text." + index, language, trace);
                    const std::string text_base =
                            "transformer.encoder.text_layers." + index;
                    Tensor* qk = ggml_add(ctx, language, text_position);
                    language = norm(ggml_add(ctx, language,
                                             mha(qk, qk, language,
                                                 text_base + ".self_attn", 4,
                                                 phrase_mask)),
                                    text_base + ".norm1", 1e-5f);
                    language = feed_forward(language, text_base, "norm2");
                }
                const std::string image_base =
                        "transformer.encoder.layers." + index;
                memory = norm(ggml_add(ctx, memory,
                                       deformable(ggml_add(ctx, memory,
                                                           image_position),
                                                  memory, reference, shapes,
                                                  image_base + ".self_attn")),
                              image_base + ".norm1", 1e-5f);
                memory = feed_forward(memory, image_base, "norm2");
                observe("encoder.image." + index, memory, trace);
                observe("encoder.text." + index, language, trace);
            }
            Tensor* proposal_memory =
                    ggml_mul(ctx, memory, floats(std::move(valid), 1, spatial));
            observe("proposal.input", proposal_memory, trace);
            proposal_memory = linear(proposal_memory, "transformer.enc_output");
            observe("proposal.projected", proposal_memory, trace);
            proposal_memory =
                    norm(proposal_memory, "transformer.enc_output_norm", 1e-5f);
            observe("proposal.memory", proposal_memory, trace);
            Tensor* classes = source_matmul(language, proposal_memory);
            observe("proposal.classes", classes, trace);
            Tensor* scores =
                    model.upn ? ggml_reshape_1d(ctx, classes, spatial)
                              : ggml_map_custom2(
                                        ctx,
                                        floats(std::vector<float>(spatial),
                                               spatial),
                                        ggml_cont(ctx, classes), maximum,
                                        GGML_N_TASKS_MAX, nullptr);
            // Query embeddings are indexed by proposal rank. ggml_top_k
            // deliberately returns an unordered set; use descending argsort.
            Tensor* top = ggml_argsort_top_k(ctx, scores, 900);
            top = ggml_reshape_1d(ctx, ggml_cont(ctx, top), 900);
            Tensor* proposal_coordinates =
                    floats(std::move(proposals), 4, spatial);
            if (model.upn) {
                proposal_coordinates = ggml_log(ctx, proposal_coordinates);
                ggml_elementwise_set_hint(proposal_coordinates,
                                          GGML_HINT_STRICT_F32);
            }
            Tensor* boxes = ggml_add(
                    ctx,
                    box_mlp(proposal_memory, "transformer.enc_out_bbox_embed"),
                    proposal_coordinates);
            observe("proposal.boxes", boxes, trace);
            observe("proposal.top_indices", ggml_cast(ctx, top, GGML_TYPE_F32),
                    trace);
            reference = source_sigmoid(ggml_get_rows(ctx, boxes, top));
            observe("decoder.initial_reference", reference, trace);
            Tensor* output = f32(weight("transformer.tgt_embed.weight"));
            Tensor* final_boxes = nullptr;
            Tensor* hidden = nullptr;
            for (int layer = 0; layer < 6; ++layer) {
                Tensor* position_reference = reference;
                if (model.upn) {
                    const float rw = upn_valid_ratio(shapes.front()[0]),
                                rh = upn_valid_ratio(shapes.front()[1]);
                    position_reference = ggml_mul(ctx, reference,
                                                  floats({rw, rh, rw, rh}, 4));
                }
                Tensor* query_pos =
                        sine(position_reference, 128, {1, 0, 2, 3}, 10000.f);
                const bool floating = model.quantized && layer > 0;
                query_pos =
                        linear(ggml_relu(ctx, linear(query_pos,
                                                     "transformer.decoder.ref_"
                                                     "point_head.layers.0",
                                                     floating)),
                               "transformer.decoder.ref_point_head.layers.1",
                               floating);
                observe("decoder.query_position." + std::to_string(layer),
                        query_pos, trace);
                const std::string base =
                        "transformer.decoder.layers." + std::to_string(layer);
                Tensor* qk = ggml_add(ctx, output, query_pos);
                output = norm(
                        ggml_add(ctx, output,
                                 mha(qk, qk, output, base + ".self_attn", 8)),
                        base + ".norm2", 1e-5f);
                if (!model.upn)
                    output = norm(ggml_add(ctx, output,
                                           mha(ggml_add(ctx, output, query_pos),
                                               language, language,
                                               base + ".ca_text", 8)),
                                  base + ".catext_norm", 1e-5f);
                output = norm(
                        ggml_add(ctx, output,
                                 deformable(ggml_add(ctx, output, query_pos),
                                            memory, reference, shapes,
                                            base + ".cross_attn")),
                        base + ".norm1", 1e-5f);
                output = feed_forward(output, base, "norm3");
                if (layer == 5 || trace)
                    hidden = norm(output, "transformer.decoder.norm", 1e-5f);
                const std::string bbox =
                        "transformer.decoder.bbox_embed." +
                        std::to_string(model.onnx_source || model.upn ? 0
                                                                      : layer);
                Tensor* before = inverse_sigmoid(reference);
                if (layer == 5)
                    final_boxes = source_sigmoid(ggml_add(
                            ctx, box_mlp(hidden, bbox, model.quantized),
                            before));
                else
                    reference = source_sigmoid(ggml_add(
                            ctx, box_mlp(output, bbox, floating), before));
                observe("decoder.hidden." + std::to_string(layer), hidden,
                        trace);
                observe("decoder.reference." + std::to_string(layer), reference,
                        trace);
            }
            Tensor* class_language = language;
            if (model.quantized) {
                const auto value = quantize(language);
                class_language =
                        ggml_mul(ctx, value.first,
                                 ggml_view_1d(ctx, value.second, 1, 0));
            }
            observe("classifier.language", class_language, trace);
            return {final_boxes, source_matmul(class_language, hidden)};
        }
        std::vector<float> compute(Tensor* output, Observations* trace) {
            auto* graph = ggml_new_graph_custom(ctx, 30000, false);
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
            for (const auto& item : observations) {
                ggml_set_output(item.second);
                ggml_build_forward_expand(graph, item.second);
            }
            // Reciprocal approximations change ONNX positions before dynamic
            // quantization amplifies their rounding error. Retain source CPU
            // division alongside the other source arithmetic operators.
            if (model.onnx_source)
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    Tensor* node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_DIV)
                        ggml_backend_sched_set_tensor_backend(
                                scheduler, node, model.cpu.handle());
                }
            if (model.upn && !model.backend.is_cpu()) {
                for (const auto& item : index_inputs)
                    ggml_backend_sched_set_tensor_backend(
                            scheduler, item.first, model.backend.handle());
                for (const auto& item : float_inputs)
                    ggml_backend_sched_set_tensor_backend(
                            scheduler, item.first, model.backend.handle());
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    Tensor* node = ggml_graph_node(graph, i);
                    require(ggml_backend_supports_op(model.backend.handle(),
                                                     node),
                            std::string("UPN backend does not support ") +
                                    ggml_op_name(node->op));
                    ggml_backend_sched_set_tensor_backend(
                            scheduler, node, model.backend.handle());
                }
            }
            require(ggml_backend_sched_alloc_graph(scheduler, graph),
                    "cannot allocate grounding graph");
            if (model.upn && !model.backend.is_cpu())
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    Tensor* node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                        node->op == GGML_OP_RESHAPE ||
                        node->op == GGML_OP_PERMUTE ||
                        node->op == GGML_OP_TRANSPOSE)
                        continue;
                    require(ggml_backend_sched_get_tensor_backend(
                                    scheduler, node) == model.backend.handle(),
                            std::string("UPN requires CPU fallback: ") +
                                    ggml_op_name(node->op));
                }
            for (const auto& item : index_inputs)
                ggml_backend_tensor_set(item.first, item.second.data(), 0,
                                        item.second.size() * sizeof(int32_t));
            for (const auto& item : float_inputs)
                ggml_backend_tensor_set(item.first, item.second.data(), 0,
                                        item.second.size() * sizeof(float));
            require(ggml_backend_sched_graph_compute(scheduler, graph) ==
                            GGML_STATUS_SUCCESS,
                    "grounding graph computation failed");
            auto read = [](Tensor* tensor) {
                require(tensor->type == GGML_TYPE_F32,
                        "invalid grounding output");
                std::vector<float> values(ggml_nelements(tensor));
                ggml_backend_tensor_get(tensor, values.data(), 0,
                                        values.size() * sizeof(float));
                return values;
            };
            if (trace)
                for (const auto& item : observations)
                    trace->insert_or_assign(item.first, read(item.second));
            return read(output);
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
const std::string& Session::device() const { return impl_->backend.device(); }
bool Session::openvision() const { return impl_->family == "openvision"; }
const std::string& Session::family() const { return impl_->family; }

std::string Session::decode(const std::vector<int32_t>& tokens) const {
    std::string text;
    for (int id : tokens) {
        if (id <= 0 || id >= int(impl_->words.size()) || id == 100 ||
            id == 101 || id == 102 || id == 103)
            continue;
        const std::string& word = impl_->words[id];
        if (!text.empty() && word.rfind("##", 0) == 0)
            text += word.substr(2);
        else
            text += (text.empty() ? "" : " ") + word;
    }
    for (const auto& rule : {std::pair<const char*, const char*>{" .", "."},
                             {" ?", "?"},
                             {" !", "!"},
                             {" ,", ","},
                             {" ' ", "'"},
                             {" n't", "n't"},
                             {" 'm", "'m"},
                             {" 's", "'s"},
                             {" 've", "'ve"},
                             {" 're", "'re"}}) {
        size_t position = 0;
        while ((position = text.find(rule.first, position)) !=
               std::string::npos) {
            text.replace(position, std::strlen(rule.first), rule.second);
            position += std::strlen(rule.second);
        }
    }
    return text;
}

std::vector<int32_t> Session::tokenize(const std::string& caption,
                                       std::vector<int32_t>* word_ids) const {
    const auto* vocab = llama_model_get_vocab(impl_->vocabulary);
    int length = llama_tokenize(vocab, caption.data(), caption.size(), nullptr,
                                0, true, true);
    require(length < 0, "cannot size grounding tokens");
    std::vector<int32_t> tokens(-length);
    length = llama_tokenize(vocab, caption.data(), caption.size(),
                            tokens.data(), tokens.size(), true, true);
    require(length > 0, "cannot tokenize grounding caption");
    tokens.resize(length);
    // Hugging Face limits normalized words to 100 Unicode characters before
    // WordPiece lookup. llama's WPM has no such limit; reconstruct its word
    // groups before truncation so a long word becomes one [UNK], not pieces.
    std::vector<int32_t> limited;
    for (size_t first = 0; first < tokens.size();) {
        size_t last = first + 1;
        size_t characters = 0;
        do {
            const auto& word = impl_->words[tokens[last - 1]];
            const size_t prefix = word.rfind("##", 0) == 0 ? 2 : 0;
            characters += std::count_if(
                    word.begin() + prefix, word.end(),
                    [](unsigned char c) { return (c & 0xc0) != 0x80; });
            if (last >= tokens.size() ||
                impl_->words[tokens[last]].rfind("##", 0) != 0)
                break;
            ++last;
        } while (true);
        if (characters > 100)
            limited.push_back(100);
        else
            limited.insert(limited.end(), tokens.begin() + first,
                           tokens.begin() + last);
        first = last;
    }
    if (word_ids) {
        word_ids->clear();
        int word = -1;
        for (size_t i = 0; i < limited.size(); ++i) {
            // Only the automatically added outer markers lack a word index.
            // A literal [CLS], [SEP], [MASK] or [UNK] belongs to the input.
            if (i == 0 || i + 1 == limited.size()) {
                word_ids->push_back(-1);
                continue;
            }
            if (impl_->words[limited[i]].rfind("##", 0) != 0) ++word;
            word_ids->push_back(word);
        }
        word_ids->resize(std::min<size_t>(word_ids->size(), 256));
    }
    limited.resize(std::min<size_t>(limited.size(), 256));
    return limited;
}

std::vector<float> Session::encode_text(const std::vector<int32_t>& tokens,
                                        Observations* observations) {
    auto lock = runtime::lock_backend_leases({impl_->backend, impl_->cpu});
    Impl::Graph graph(*impl_);
    return graph.compute(graph.text(tokens, observations != nullptr),
                         observations);
}

std::vector<Feature> Session::encode_image(const std::vector<float>& pixels,
                                           int width,
                                           int height,
                                           Observations* observations) {
    require(width > 0 && height > 0 &&
                    pixels.size() == size_t(width) * height * 3,
            "invalid grounding image tensor");
    auto lock = runtime::lock_backend_leases({impl_->backend, impl_->cpu});
    Impl::Graph graph(*impl_);
    Tensor* input = ggml_reshape_3d(
            graph.ctx, graph.floats(pixels, int64_t(width) * height * 3), width,
            height, 3);
    const auto outputs = graph.vision(input, observations != nullptr);
    Observations trace;
    for (size_t i = 0; i < outputs.size(); ++i)
        graph.observations.emplace("swin.feature" + std::to_string(i),
                                   outputs[i]);
    graph.compute(outputs.back(), &trace);
    std::vector<Feature> result;
    for (size_t i = 0; i < outputs.size(); ++i)
        result.push_back({int(outputs[i]->ne[0]), int(outputs[i]->ne[1]),
                          int(outputs[i]->ne[2]),
                          trace.at("swin.feature" + std::to_string(i))});
    if (observations) *observations = std::move(trace);
    return result;
}

Prediction Session::detect(const std::vector<float>& pixels,
                           int width,
                           int height,
                           const std::vector<int32_t>& tokens,
                           Observations* observations,
                           const std::vector<std::array<float, 4>>& exemplars,
                           bool fine_proposals) {
    require(width > 0 && height > 0 &&
                    pixels.size() == size_t(width) * height * 3,
            "invalid grounding image tensor");
    auto lock = runtime::lock_backend_leases({impl_->backend, impl_->cpu});
    Impl::Graph graph(*impl_);
    Tensor* input = ggml_reshape_3d(
            graph.ctx, graph.floats(pixels, int64_t(width) * height * 3), width,
            height, 3);
    auto conditioned_tokens = tokens;
    const auto output =
            graph.detect(input, conditioned_tokens, observations != nullptr,
                         exemplars, fine_proposals);
    graph.observations["pred_boxes"] = output.first;
    graph.observations["pred_logits"] = output.second;
    Observations trace;
    graph.compute(output.second, &trace);
    Prediction result{trace.at("pred_boxes"), trace.at("pred_logits"),
                      impl_->upn ? 1 : int(conditioned_tokens.size()),
                      std::move(conditioned_tokens)};
    if (observations) *observations = std::move(trace);
    return result;
}

}  // namespace grounding
}  // namespace aicore
