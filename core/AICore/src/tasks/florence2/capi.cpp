// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "aicore/runtime_capi.h"
#include "aicore/vision_language_capi.h"
#include "common/capi_utils.hpp"
#include "common/ggml_backend_utils.hpp"
#include "common/model_cache.hpp"
#include "tasks/florence2/session.hpp"

struct aicore_vision_language_ctx {
    std::unique_ptr<aicore::florence2::Session> session;
    std::string error;
    aicore_pipeline_timings timings{};
};

namespace {
const aicore_vision_language_task_entry tasks[] = {
        {"caption", "<CAPTION>", "Caption", AICORE_VISION_LANGUAGE_IMAGE,
         AICORE_VISION_LANGUAGE_DESCRIPTION},
        {"detailed_cap", "<DETAILED_CAPTION>", "Detailed Caption",
         AICORE_VISION_LANGUAGE_IMAGE, AICORE_VISION_LANGUAGE_DESCRIPTION},
        {"more_detailed_cap", "<MORE_DETAILED_CAPTION>",
         "More Detailed Caption", AICORE_VISION_LANGUAGE_IMAGE,
         AICORE_VISION_LANGUAGE_DESCRIPTION},
        {"od", "<OD>", "Object Detection", AICORE_VISION_LANGUAGE_IMAGE,
         AICORE_VISION_LANGUAGE_REGIONS},
        {"region_proposal", "<REGION_PROPOSAL>", "Region Proposal",
         AICORE_VISION_LANGUAGE_IMAGE, AICORE_VISION_LANGUAGE_REGIONS},
        {"dense_region_cap", "<DENSE_REGION_CAPTION>", "Dense Region Caption",
         AICORE_VISION_LANGUAGE_IMAGE, AICORE_VISION_LANGUAGE_REGIONS},
        {"cap_to_pg", "<CAPTION_TO_PHRASE_GROUNDING>", "Phrase Grounding",
         AICORE_VISION_LANGUAGE_TEXT, AICORE_VISION_LANGUAGE_REGIONS},
        {"refer_exp_seg", "<REFERRING_EXPRESSION_SEGMENTATION>",
         "Referring Expression Segmentation", AICORE_VISION_LANGUAGE_TEXT,
         AICORE_VISION_LANGUAGE_REGIONS},
        {"region_to_seg", "<REGION_TO_SEGMENTATION>", "Region to Segmentation",
         AICORE_VISION_LANGUAGE_REGION, AICORE_VISION_LANGUAGE_REGIONS},
        {"ovd", "<OPEN_VOCABULARY_DETECTION>", "Open Vocabulary Detection",
         AICORE_VISION_LANGUAGE_TEXT, AICORE_VISION_LANGUAGE_REGIONS},
        {"region_to_cat", "<REGION_TO_CATEGORY>", "Region to Category",
         AICORE_VISION_LANGUAGE_REGION, AICORE_VISION_LANGUAGE_REGION_LABEL},
        {"region_to_desc", "<REGION_TO_DESCRIPTION>", "Region to Description",
         AICORE_VISION_LANGUAGE_REGION,
         AICORE_VISION_LANGUAGE_REGION_DESCRIPTION},
        {"ocr", "<OCR>", "OCR", AICORE_VISION_LANGUAGE_IMAGE,
         AICORE_VISION_LANGUAGE_DESCRIPTION},
        {"ocr_with_region", "<OCR_WITH_REGION>", "OCR with Region",
         AICORE_VISION_LANGUAGE_IMAGE, AICORE_VISION_LANGUAGE_REGIONS}};

const aicore_vision_language_preset_entry presets[] = {
        {"florence2-large-ft-f32.gguf", "Florence-2-large-ft", "f32",
         "ebcd6a3e38751ed02795b8db5d4a20cd6bed36aee3676c33eb3b0ae2b83422c7",
         3085492960ULL,
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "florence2_models/florence2-large-ft-f32.gguf"},
        {"florence2-large-ft-f16.gguf", "Florence-2-large-ft", "f16",
         "58b760a996cc09770e137b533dee27842dcbfd176b686b679bc6f03191431e63",
         1544632864ULL,
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "florence2_models/florence2-large-ft-f16.gguf"}};

template <typename T>
bool valid(const T* value) {
    return value && value->struct_size >= sizeof(T) &&
           value->abi_version == AICORE_VISION_LANGUAGE_ABI_VERSION;
}

struct OwnedResult {
    aicore_vision_language_result result{};
    aicore::florence2::Prediction prediction;
    std::string raw;
    std::vector<int32_t> tokens;
    std::vector<aicore_vision_language_region> regions;
};
}  // namespace

int aicore_vision_language_task_count(void) {
    return static_cast<int>(sizeof(tasks) / sizeof(tasks[0]));
}
const aicore_vision_language_task_entry* aicore_vision_language_task_at(
        int index) {
    return index >= 0 && index < aicore_vision_language_task_count()
                   ? &tasks[index]
                   : nullptr;
}
const aicore_vision_language_task_entry* aicore_vision_language_task_by_id(
        const char* id) {
    if (id)
        for (const auto& task : tasks)
            if (std::strcmp(id, task.id) == 0) return &task;
    return nullptr;
}
int aicore_vision_language_preset_count(void) {
    return static_cast<int>(sizeof(presets) / sizeof(presets[0]));
}
const aicore_vision_language_preset_entry* aicore_vision_language_preset_at(
        int index) {
    return index >= 0 && index < aicore_vision_language_preset_count()
                   ? &presets[index]
                   : nullptr;
}
char* aicore_vision_language_model_cache_dir(void) {
    try {
        return aicore::capi::dup_cstr(
                aicore::extract_model_dir("florence2_models"));
    } catch (...) {
        return nullptr;
    }
}
void aicore_vision_language_free_buffer(char* buffer) { std::free(buffer); }

aicore_vision_language_options aicore_vision_language_default_options(void) {
    aicore_vision_language_options result{};
    result.struct_size = sizeof(result);
    result.abi_version = AICORE_VISION_LANGUAGE_ABI_VERSION;
    result.device = "auto";
    return result;
}

aicore_vision_language_request aicore_vision_language_default_request(void) {
    aicore_vision_language_request result{};
    result.struct_size = sizeof(result);
    result.abi_version = AICORE_VISION_LANGUAGE_ABI_VERSION;
    result.task = "<CAPTION>";
    result.max_new_tokens = 1024;
    result.num_beams = 3;
    return result;
}

aicore_vision_language_ctx* aicore_vision_language_create(
        const aicore_vision_language_options* options) {
    std::unique_ptr<aicore_vision_language_ctx> ctx(
            new (std::nothrow) aicore_vision_language_ctx);
    if (!ctx) return nullptr;
    try {
        if (!valid(options) || !options->model_path || !*options->model_path)
            throw std::runtime_error(
                    "invalid vision-language options/model path");
        ctx->session = std::make_unique<aicore::florence2::Session>(
                options->model_path, options->device ? options->device : "auto",
                options->threads > 0
                        ? options->threads
                        : static_cast<int>(ggml_common::default_cpu_threads()));
    } catch (const std::exception& error) {
        ctx->error = error.what();
    } catch (...) {
        ctx->error = "unknown vision-language load error";
    }
    return ctx.release();
}

void aicore_vision_language_free(aicore_vision_language_ctx* ctx) {
    delete ctx;
}

int aicore_vision_language_ready(const aicore_vision_language_ctx* ctx) {
    return ctx && ctx->session;
}

const char* aicore_vision_language_last_error(
        const aicore_vision_language_ctx* ctx) {
    return ctx ? ctx->error.c_str() : "null vision-language context";
}

const char* aicore_vision_language_context_device(
        const aicore_vision_language_ctx* ctx) {
    return ctx && ctx->session ? ctx->session->device().c_str() : "";
}

int aicore_vision_language_infer_image(
        aicore_vision_language_ctx* ctx,
        const aicore_image_view* image,
        const aicore_vision_language_request* request,
        aicore_vision_language_result** output) {
    if (output) *output = nullptr;
    if (!ctx) return -1;
    ctx->timings = {};
    const auto start = aicore::capi::PipelineClock::now();
    try {
        if (!output || !ctx->session || !image || !valid(request) ||
            !request->task || request->max_new_tokens < 1 ||
            request->max_new_tokens > 1024 || request->num_beams < 1 ||
            request->num_beams > 16)
            throw std::runtime_error("invalid vision-language request/context");
        aicore::img::Image borrowed;
        if (!aicore::img::image_from_view(*image, borrowed))
            throw std::runtime_error("invalid image view/stride/format");
        if (aicore_cancel_requested()) throw std::runtime_error("cancelled");
        std::string input = request->text_input ? request->text_input : "";
        const std::string task = request->task;
        for (const auto& entry : tasks) {
            if (task != entry.token) continue;
            if (entry.input_kind == AICORE_VISION_LANGUAGE_TEXT &&
                input.empty())
                throw std::runtime_error(
                        "this task requires text conditioning");
            if (entry.input_kind == AICORE_VISION_LANGUAGE_REGION &&
                !request->has_region)
                throw std::runtime_error(
                        "this task requires region conditioning");
        }
        if (request->has_region) {
            if (request->region[0] >= request->region[2] ||
                request->region[1] >= request->region[3])
                throw std::runtime_error("region must have positive area");
            if (task != "<REGION_TO_CATEGORY>" &&
                task != "<REGION_TO_DESCRIPTION>" &&
                task != "<REGION_TO_SEGMENTATION>" && task != "<REGION_TO_OCR>")
                throw std::runtime_error("this task does not accept a region");
            if (!input.empty())
                throw std::runtime_error(
                        "region and text inputs are mutually exclusive");
            for (int coordinate = 0; coordinate < 4; ++coordinate) {
                const double value = request->region[coordinate];
                const int size = coordinate % 2 ? image->height : image->width;
                if (!std::isfinite(value) || value < 0 || value > size)
                    throw std::runtime_error(
                            "region coordinate outside the image");
                input += "<loc_" +
                         std::to_string(static_cast<int>(value * 999 / size)) +
                         ">";
            }
        }
        const auto tokens =
                ctx->session->tokenize(ctx->session->prompt(task, input));
        const auto pixels = ctx->session->prepare_image(borrowed);
        const auto prepared = aicore::capi::PipelineClock::now();
        const auto features = ctx->session->encode_image(pixels);
        if (aicore_cancel_requested()) throw std::runtime_error("cancelled");
        const auto encoded = ctx->session->encode_text(features, tokens);
        auto generated = ctx->session->generate(
                encoded, request->max_new_tokens, request->num_beams);
        const auto inferred = aicore::capi::PipelineClock::now();
        if (aicore_cancel_requested()) throw std::runtime_error("cancelled");
        auto owner = std::make_unique<OwnedResult>();
        owner->tokens = std::move(generated);
        owner->raw = ctx->session->decode(owner->tokens);
        owner->prediction = ctx->session->postprocess(
                owner->raw, task, image->width, image->height);
        for (const auto& region : owner->prediction.regions)
            owner->regions.push_back(
                    {region.geometry, region.group, region.label.c_str(),
                     region.points.data(), region.points.size()});
        const auto end = aicore::capi::PipelineClock::now();
        auto elapsed = [](auto begin, auto finish) {
            return std::chrono::duration<double, std::milli>(finish - begin)
                    .count();
        };
        ctx->timings = {AICORE_PIPELINE_TIMINGS_ABI_VERSION,
                        AICORE_TIMING_PREPROCESS | AICORE_TIMING_INFERENCE |
                                AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E,
                        elapsed(start, prepared),
                        elapsed(prepared, inferred),
                        elapsed(inferred, end),
                        0,
                        elapsed(start, end)};
        owner->result = {sizeof(aicore_vision_language_result),
                         AICORE_VISION_LANGUAGE_ABI_VERSION,
                         owner->prediction.text.c_str(),
                         owner->raw.c_str(),
                         owner->regions.data(),
                         owner->regions.size(),
                         owner->tokens.data(),
                         owner->tokens.size(),
                         ctx->timings,
                         owner.get()};
        *output = &owner.release()->result;
        ctx->error.clear();
        return 0;
    } catch (const std::exception& error) {
        ctx->error = error.what();
    } catch (...) {
        ctx->error = "unknown vision-language inference error";
    }
    return aicore_cancel_requested() ? 1 : -1;
}

void aicore_vision_language_result_free(aicore_vision_language_result* result) {
    if (result) delete static_cast<OwnedResult*>(result->private_owner);
}

int aicore_vision_language_last_pipeline_timings(
        const aicore_vision_language_ctx* ctx,
        aicore_pipeline_timings* output) {
    return ctx ? aicore::capi::copy_pipeline_timings(ctx->timings, output) : -1;
}

void aicore_vision_language_shutdown(void) { aicore_runtime_shutdown(); }
