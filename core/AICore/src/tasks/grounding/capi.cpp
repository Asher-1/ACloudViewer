// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "aicore/grounding_capi.h"
#include "aicore/runtime_capi.h"
#include "common/capi_utils.hpp"
#include "common/ggml_backend_utils.hpp"
#include "common/image_utils.hpp"
#include "common/model_cache.hpp"
#include "tasks/grounding/session.hpp"

struct aicore_grounding_ctx {
    std::unique_ptr<aicore::grounding::Session> session;
    std::string error;
    aicore_pipeline_timings timings{};
};

namespace {
using Clock = aicore::capi::PipelineClock;
const aicore_grounding_preset_entry presets[] = {
        {"groundingdino-swint-source-q8-f32.gguf", "groundingdino-swint",
         "GroundingDINO (SwinT-QInt8)", "source-q8/f32",
         "e288212da8bdb8e1a83dd96b9e8741b386a6814964994c211c3df270d725405b",
         695209888ULL, .3f,
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "grounding_models/groundingdino-swint-source-q8-f32.gguf"},
        {"groundingdino-swinb-source-q8-f32.gguf", "groundingdino-swinb",
         "GroundingDINO (SwinB-QInt8)", "source-q8/f32",
         "386f6faada47e797a601928de70b6cd3da0ca245b4e3c3815cfc8b39f17e1f72",
         964699616ULL, .3f,
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "grounding_models/groundingdino-swinb-source-q8-f32.gguf"},
        {"openvision-countgd-f32.gguf", "openvision", "Open Vision", "f32",
         "889189e105c3beed1aa7a5f174a1d5fb12d83e300e0d97b9addb196a6a6b8def",
         960311936ULL, .3f,
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "grounding_models/openvision-countgd-f32.gguf"},
        {"groundingdino-fused-f32.gguf", "groundingdino-fused",
         "GroundingDINO (original GroundingSAM)", "f32",
         "7b822ab8e922fbd2eb9e319f7a2ecf47d075badb4e625f62c8a09c4c544d9cf1",
         963273888ULL, .3f,
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "grounding_models/groundingdino-fused-f32.gguf"},
        {"upn-large-source-f32.gguf", "upn-large", "UPN (Swin-L)", "f32",
         "77c59f34a52ccc9ccd7737b273974277bf1659966925d281b0e0eea33a083de0",
         880430912ULL, .45f, nullptr}};

const aicore_grounding_pipeline_entry pipelines[] = {
        {"openvision", "Open Vision", "openvision-countgd-f32.gguf",
         "sam2.1_hiera_large_f16.gguf", "rectangle"},
        {"grounding-sam2", "GroundingSAM2",
         "groundingdino-swint-source-q8-f32.gguf",
         "sam2.1_hiera_large_f16.gguf", "polygon"},
        {"grounding-sam", "GroundingSAM", "groundingdino-fused-f32.gguf",
         "sam-hq-vit-l-source-q8-f32.gguf", "polygon"}};

template <typename T>
bool valid(const T* value) {
    return value && value->struct_size >= sizeof(T) &&
           value->abi_version == AICORE_GROUNDING_ABI_VERSION;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool special(int id) {
    return id == 101 || id == 102 || id == 1012 || id == 1029;
}

struct OwnedResult {
    aicore_grounding_result result{};
    aicore::grounding::Prediction prediction;
    std::vector<std::string> labels;
    std::vector<aicore_grounding_detection> detections;
};

using DetectionResult =
        std::unique_ptr<aicore_grounding_result,
                        decltype(&aicore_grounding_result_free)>;
using MaskResult = std::unique_ptr<aicore_sam3_seg_result,
                                   decltype(&aicore_sam3_seg_result_free)>;
struct OwnedSegments {
    aicore_grounding_segment_result result{};
    DetectionResult detection{nullptr, aicore_grounding_result_free};
    std::vector<MaskResult> masks;
    std::vector<aicore_grounding_segment> segments;
};

std::string trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\n\r\f\v");
    return value.substr(first, last - first + 1);
}

aicore::grounding::Feature prepare(const aicore::img::Image& source,
                                   bool openvision) {
    int width = 1200, height = 800;
    aicore::img::Image resized;
    if (openvision) {
        const int short_side = std::min(source.width, source.height);
        const int long_side = std::max(source.width, source.height);
        const int size =
                double(long_side) * 800 / short_side > 1333
                        ? int(std::nearbyint(1333. * short_side / long_side))
                        : 800;
        width = source.width <= source.height
                        ? size
                        : int(double(size) * source.width / source.height);
        height = source.height <= source.width
                         ? size
                         : int(double(size) * source.height / source.width);
        resized = aicore::img::resize_u8_antialias(
                source, width, height, aicore::img::ResampleFilter::Bilinear,
                aicore::img::ResampleImpl::kPil13);
    } else {
        resized.width = width;
        resized.height = height;
        resized.rgb.resize(size_t(width) * height * 3);
        aicore::img::cv_resize_linear_u8(source, resized.rgb.data(), width,
                                         height, 3);
    }
    constexpr double mean[] = {.485, .456, .406};
    constexpr double deviation[] = {.229, .224, .225};
    aicore::grounding::Feature output{width, height, 3, {}};
    output.values.resize(size_t(width) * height * 3);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const float unit = resized.channel(x, y, c) / 255.f;
                output.values[(size_t(c) * height + y) * width + x] =
                        openvision
                                ? (unit - float(mean[c])) / float(deviation[c])
                                : float((unit - mean[c]) / deviation[c]);
            }
    return output;
}

std::vector<int> filter_tokens(const std::string& caption,
                               const std::string& keywords,
                               const std::vector<int32_t>& word_ids) {
    std::vector<int> indices;
    if (keywords.empty()) {
        for (size_t i = 0; i < word_ids.size(); ++i) indices.push_back(int(i));
        return indices;
    }
    std::vector<std::string> words;
    std::istringstream input(caption);
    for (std::string word; input >> word;) words.push_back(word);
    std::vector<int> selected;
    size_t position = 0;
    std::istringstream list(keywords);
    for (std::string key; std::getline(list, key, ',');) {
        key = trim(key);
        const auto found =
                std::find(words.begin() + position, words.end(), key);
        require(found != words.end(),
                "only specify keywords in the input text");
        position = found - words.begin();
        selected.push_back(int(position));
    }
    for (size_t i = 0; i < word_ids.size(); ++i)
        if (std::find(selected.begin(), selected.end(), word_ids[i]) !=
            selected.end())
            indices.push_back(int(i));
    return indices;
}

void postprocess(OwnedResult& owner,
                 const aicore::grounding::Session& session,
                 const aicore_grounding_request& request,
                 const std::string& caption,
                 const std::vector<int32_t>& original,
                 int width,
                 int height) {
    const auto& prediction = owner.prediction;
    require(prediction.boxes.size() == 900 * 4 && prediction.token_count > 0 &&
                    prediction.token_count <= 256 &&
                    prediction.logits.size() ==
                            size_t(900 * prediction.token_count),
            "invalid grounding prediction dimensions");
    for (float value : prediction.boxes)
        require(std::isfinite(value) && value >= 0 && value <= 1,
                "invalid normalized grounding box");
    for (float value : prediction.logits)
        require(std::isfinite(value), "non-finite grounding logits");
    const auto filter =
            session.openvision()
                    ? filter_tokens(caption,
                                    request.keywords ? request.keywords : "",
                                    original)
                    : std::vector<int>{};
    const bool all = request.keywords && *request.keywords;
    owner.labels.reserve(900);
    owner.detections.reserve(900);
    for (int query = 0; query < 900; ++query) {
        std::vector<float> scores(prediction.token_count);
        for (int token = 0; token < prediction.token_count; ++token)
            scores[token] =
                    1.f /
                    (1.f +
                     std::exp(
                             -prediction.logits[query * prediction.token_count +
                                                token]));
        float score = 0.f;
        bool keep = all;
        if (session.openvision()) {
            // Upstream filters through the original tokenizer encoding even
            // after visual tokens have been inserted into the language tensor.
            for (int token : filter) {
                score = std::max(score, scores[token]);
                if (all)
                    keep = keep && scores[token] > request.box_threshold;
                else
                    keep = keep || scores[token] > request.box_threshold;
            }
        } else {
            score = *std::max_element(scores.begin(), scores.end());
            keep = score > request.box_threshold;
        }
        if (!keep) continue;
        std::string label = "AUTOLABEL_OBJECT";
        if (!session.openvision()) {
            std::vector<int32_t> phrase;
            for (int token = 1; token < std::min(prediction.token_count, 255);
                 ++token)
                if (scores[token] > request.text_threshold)
                    phrase.push_back(prediction.tokens[token]);
            label = session.decode(phrase);
            if (label.empty() || label.find("##") != std::string::npos) {
                float best = -std::numeric_limits<float>::infinity();
                int begin = -1, first = 0, last = 0;
                for (int token = 0; token < prediction.token_count; ++token) {
                    if (!special(prediction.tokens[token]) && begin < 0)
                        begin = token;
                    if (special(prediction.tokens[token]) && begin >= 0) {
                        const float maximum = *std::max_element(
                                scores.begin() + begin, scores.begin() + token);
                        if (maximum > best) {
                            best = maximum;
                            first = begin;
                            last = token;
                        }
                        begin = -1;
                    }
                }
                phrase.assign(prediction.tokens.begin() + first,
                              prediction.tokens.begin() + last);
                label = session.decode(phrase);
            }
        }
        const float* box = prediction.boxes.data() + query * 4;
        const double x1 = (double(box[0]) - double(box[2]) / 2) * width;
        const double y1 = (double(box[1]) - double(box[3]) / 2) * height;
        const double x2 = (double(box[0]) + double(box[2]) / 2) * width;
        const double y2 = (double(box[1]) + double(box[3]) / 2) * height;
        owner.labels.push_back(std::move(label));
        owner.detections.push_back(
                {owner.labels.back().c_str(),
                 score,
                 {float(std::trunc(x1)), float(std::trunc(y1)),
                  float(std::trunc(x2)), float(std::trunc(y2))}});
    }
}
}  // namespace

aicore_grounding_options aicore_grounding_default_options(void) {
    return {sizeof(aicore_grounding_options), AICORE_GROUNDING_ABI_VERSION,
            nullptr, "auto", 0};
}
aicore_grounding_request aicore_grounding_default_request(void) {
    return {sizeof(aicore_grounding_request),
            AICORE_GROUNDING_ABI_VERSION,
            "",
            "",
            .3f,
            .25f,
            nullptr,
            0};
}
aicore_grounding_proposal_request aicore_grounding_default_proposal_request(
        void) {
    return {sizeof(aicore_grounding_proposal_request),
            AICORE_GROUNDING_ABI_VERSION, AICORE_GROUNDING_PROPOSAL_COARSE,
            .45f, .25f};
}
aicore_grounding_ctx* aicore_grounding_create(
        const aicore_grounding_options* options) {
    auto ctx = std::unique_ptr<aicore_grounding_ctx>(
            new (std::nothrow) aicore_grounding_ctx);
    if (!ctx) return nullptr;
    try {
        require(valid(options) && options->model_path && *options->model_path,
                "invalid grounding options/model path");
        ctx->session = std::make_unique<aicore::grounding::Session>(
                options->model_path, options->device ? options->device : "auto",
                options->threads > 0 ? options->threads
                                     : int(ggml_common::default_cpu_threads()));
    } catch (const std::exception& error) {
        ctx->error = error.what();
    } catch (...) {
        ctx->error = "unknown grounding load error";
    }
    return ctx.release();
}
void aicore_grounding_free(aicore_grounding_ctx* ctx) { delete ctx; }
int aicore_grounding_ready(const aicore_grounding_ctx* ctx) {
    return ctx && ctx->session;
}
const char* aicore_grounding_last_error(const aicore_grounding_ctx* ctx) {
    return ctx ? ctx->error.c_str() : "null grounding context";
}
const char* aicore_grounding_context_device(const aicore_grounding_ctx* ctx) {
    return ctx && ctx->session ? ctx->session->device().c_str() : "";
}
const char* aicore_grounding_context_family(const aicore_grounding_ctx* ctx) {
    return ctx && ctx->session ? ctx->session->family().c_str() : "";
}
int aicore_grounding_infer_image(aicore_grounding_ctx* ctx,
                                 const aicore_image_view* image,
                                 const aicore_grounding_request* request,
                                 aicore_grounding_result** output) {
    if (output) *output = nullptr;
    if (!ctx) return -1;
    ctx->timings = {};
    const auto start = Clock::now();
    try {
        require(output && image && ctx->session && valid(request),
                "invalid grounding request/context");
        require(ctx->session->family() != "upn-large",
                "UPN requires a proposal request");
        require(std::isfinite(request->box_threshold) &&
                        request->box_threshold >= 0 &&
                        request->box_threshold <= 1 &&
                        std::isfinite(request->text_threshold) &&
                        request->text_threshold >= 0 &&
                        request->text_threshold <= 1,
                "grounding thresholds must be finite and within 0..1");
        require(request->exemplar_count <= 254 &&
                        (!request->exemplar_count || request->exemplars),
                "invalid grounding exemplar storage/count");
        const bool openvision = ctx->session->openvision();
        const std::string caption = trim(request->text ? request->text : "");
        require(!caption.empty() || (openvision && request->exemplar_count),
                "grounding requires text or OpenVision exemplars");
        require(openvision || (!request->exemplar_count &&
                               (!request->keywords || !*request->keywords)),
                "GroundingDINO accepts neither visual exemplars nor keywords");
        aicore::img::Image borrowed;
        require(aicore::img::image_from_view(*image, borrowed),
                "invalid grounding image view/stride/format");
        require(!aicore_cancel_requested(), "cancelled");
        std::vector<int32_t> word_ids;
        auto tokens = ctx->session->tokenize(
                openvision ? caption + " ."
                           : caption + (caption.back() == '.' ? "" : "."),
                &word_ids);
        auto pixels = prepare(borrowed, openvision);
        std::vector<std::array<float, 4>> exemplars;
        for (size_t i = 0; i < request->exemplar_count; ++i) {
            const auto& box = request->exemplars[i];
            require(std::isfinite(box.x1) && std::isfinite(box.y1) &&
                            std::isfinite(box.x2) && std::isfinite(box.y2) &&
                            box.x1 >= 0 && box.y1 >= 0 &&
                            box.x2 <= image->width && box.y2 <= image->height &&
                            box.x1 < box.x2 && box.y1 < box.y2,
                    "visual exemplar must have positive area within the image");
            exemplars.push_back({box.x1 * pixels.width / image->width,
                                 box.y1 * pixels.height / image->height,
                                 box.x2 * pixels.width / image->width,
                                 box.y2 * pixels.height / image->height});
        }
        require(tokens.size() + exemplars.size() <= 256,
                "visual exemplars exceed the grounding text context");
        if (openvision)
            filter_tokens(caption, request->keywords ? request->keywords : "",
                          word_ids);
        const auto prepared = Clock::now();
        auto owner = std::make_unique<OwnedResult>();
        owner->prediction =
                ctx->session->detect(pixels.values, pixels.width, pixels.height,
                                     tokens, nullptr, exemplars);
        const auto inferred = Clock::now();
        require(!aicore_cancel_requested(), "cancelled");
        postprocess(*owner, *ctx->session, *request, caption, word_ids,
                    image->width, image->height);
        const auto end = Clock::now();
        auto elapsed = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        ctx->timings = {AICORE_PIPELINE_TIMINGS_ABI_VERSION,
                        AICORE_TIMING_PREPROCESS | AICORE_TIMING_INFERENCE |
                                AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E,
                        elapsed(start, prepared),
                        elapsed(prepared, inferred),
                        elapsed(inferred, end),
                        0,
                        elapsed(start, end)};
        owner->result = {sizeof(aicore_grounding_result),
                         AICORE_GROUNDING_ABI_VERSION,
                         owner->detections.data(),
                         owner->detections.size(),
                         owner->prediction.tokens.data(),
                         owner->prediction.tokens.size(),
                         owner->prediction.boxes.data(),
                         owner->prediction.logits.data(),
                         900,
                         ctx->timings,
                         owner.get()};
        *output = &owner.release()->result;
        ctx->error.clear();
        return 0;
    } catch (const std::exception& error) {
        ctx->error = error.what();
    } catch (...) {
        ctx->error = "unknown grounding inference error";
    }
    return aicore_cancel_requested() ? 1 : -1;
}
void aicore_grounding_result_free(aicore_grounding_result* result) {
    if (result) delete static_cast<OwnedResult*>(result->private_owner);
}
int aicore_grounding_propose_image(
        aicore_grounding_ctx* ctx,
        const aicore_image_view* image,
        const aicore_grounding_proposal_request* request,
        aicore_grounding_result** output) {
    if (output) *output = nullptr;
    if (!ctx) return -1;
    ctx->timings = {};
    const auto start = Clock::now();
    try {
        require(output && image && ctx->session && valid(request) &&
                        ctx->session->family() == "upn-large",
                "invalid UPN proposal request/context");
        require((request->mode == AICORE_GROUNDING_PROPOSAL_COARSE ||
                 request->mode == AICORE_GROUNDING_PROPOSAL_FINE) &&
                        std::isfinite(request->score_threshold) &&
                        request->score_threshold >= 0 &&
                        request->score_threshold <= 1 &&
                        std::isfinite(request->iou_threshold) &&
                        request->iou_threshold >= 0 &&
                        request->iou_threshold <= 1,
                "invalid UPN mode/thresholds");
        aicore::img::Image borrowed;
        require(aicore::img::image_from_view(*image, borrowed),
                "invalid UPN image view/stride/format");
        require(!aicore_cancel_requested(), "cancelled");
        auto pixels = prepare(borrowed, true);
        const auto prepared = Clock::now();
        auto owner = std::make_unique<OwnedResult>();
        owner->prediction = ctx->session->detect(
                pixels.values, pixels.width, pixels.height, {}, nullptr, {},
                request->mode == AICORE_GROUNDING_PROPOSAL_FINE);
        const auto inferred = Clock::now();
        require(!aicore_cancel_requested(), "cancelled");
        const auto& prediction = owner->prediction;
        require(prediction.boxes.size() == 3600 &&
                        prediction.logits.size() == 900,
                "invalid UPN prediction dimensions");
        std::vector<float> scores(900);
        std::vector<aicore_grounding_rect> boxes(900);
        std::vector<int> order(900), kept;
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < 900; ++i) {
            require(std::isfinite(prediction.logits[i]),
                    "non-finite UPN logit");
            scores[i] = 1.f / (1.f + std::exp(-prediction.logits[i]));
            const float* b = prediction.boxes.data() + 4 * i;
            for (int j = 0; j < 4; ++j)
                require(std::isfinite(b[j]) && b[j] >= 0 && b[j] <= 1,
                        "invalid normalized UPN box");
            const float x1 = b[0] - b[2] / 2, y1 = b[1] - b[3] / 2;
            boxes[i] = {x1 * image->width, y1 * image->height,
                        (x1 + b[2]) * image->width,
                        (y1 + b[3]) * image->height};
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return scores[a] > scores[b]; });
        for (int i : order) {
            if (scores[i] < request->score_threshold) continue;
            const auto& a = boxes[i];
            bool suppressed = false;
            for (int j : kept) {
                if (request->iou_threshold == 0) break;
                const auto& b = boxes[j];
                const float intersection =
                        std::max(0.f,
                                 std::min(a.x2, b.x2) - std::max(a.x1, b.x1)) *
                        std::max(0.f,
                                 std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
                const float area = (a.x2 - a.x1) * (a.y2 - a.y1) +
                                   (b.x2 - b.x1) * (b.y2 - b.y1) - intersection;
                if (intersection > request->iou_threshold * area) {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed) continue;
            kept.push_back(i);
            owner->detections.push_back(
                    {"OBJECT",
                     std::nearbyint(scores[i] * 100.f) / 100.f,
                     {std::trunc(a.x1), std::trunc(a.y1), std::trunc(a.x2),
                      std::trunc(a.y2)}});
        }
        const auto end = Clock::now();
        auto elapsed = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        ctx->timings = {AICORE_PIPELINE_TIMINGS_ABI_VERSION,
                        AICORE_TIMING_PREPROCESS | AICORE_TIMING_INFERENCE |
                                AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E,
                        elapsed(start, prepared),
                        elapsed(prepared, inferred),
                        elapsed(inferred, end),
                        0,
                        elapsed(start, end)};
        owner->result = {sizeof(aicore_grounding_result),
                         AICORE_GROUNDING_ABI_VERSION,
                         owner->detections.data(),
                         owner->detections.size(),
                         nullptr,
                         0,
                         prediction.boxes.data(),
                         prediction.logits.data(),
                         900,
                         ctx->timings,
                         owner.get()};
        *output = &owner.release()->result;
        ctx->error.clear();
        return 0;
    } catch (const std::exception& error) {
        ctx->error = error.what();
    } catch (...) {
        ctx->error = "unknown UPN proposal error";
    }
    return aicore_cancel_requested() ? 1 : -1;
}
int aicore_grounding_segment_image(
        aicore_grounding_ctx* ctx,
        aicore_sam3_ctx* segmenter,
        const aicore_image_view* image,
        const aicore_grounding_segment_request* request,
        aicore_grounding_segment_result** output) {
    if (output) *output = nullptr;
    if (!ctx) return -1;
    ctx->timings = {};
    const auto start = Clock::now();
    try {
        require(output && image && ctx->session && segmenter &&
                        valid(request) && valid(&request->detection),
                "invalid grounding segmentation request/context");
        require((request->crop_to_box == 0 || request->crop_to_box == 1) &&
                        std::isfinite(request->crop_padding_ratio) &&
                        request->crop_padding_ratio >= 0,
                "invalid grounding crop options");
        require(!ctx->session->openvision() ||
                        (aicore_sam3_context_model_type(segmenter) ==
                                 AICORE_SAM3_MODEL_SAM2 &&
                         aicore_sam3_context_sam2_profile(segmenter) ==
                                 AICORE_SAM2_PROFILE_XANYLABELING),
                "OpenVision requires the SAM2 X-AnyLabeling execution profile");
        require(!aicore_cancel_requested(), "cancelled");
        aicore::img::Image rgb;
        require(aicore::img::image_from_view(*image, rgb),
                "invalid grounding image view/stride/format");
        if (rgb.channels != 3 || rgb.bgr) {
            std::vector<uint8_t> packed;
            require(aicore::capi::image_view_to_packed_rgb(*image, packed),
                    "cannot convert grounding input to RGB");
            rgb = {image->width, image->height, std::move(packed)};
        }
        const auto prepared = Clock::now();
        auto elapsed = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        constexpr uint32_t stages = AICORE_TIMING_PREPROCESS |
                                    AICORE_TIMING_INFERENCE |
                                    AICORE_TIMING_POSTPROCESS;
        aicore_pipeline_timings timings{};
        timings.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
        timings.valid_fields = stages | AICORE_TIMING_E2E;
        timings.preprocess_ms = elapsed(start, prepared);
        auto accumulate = [&](const aicore_pipeline_timings& child) {
            timings.valid_fields &= child.valid_fields;
            timings.preprocess_ms += child.preprocess_ms;
            timings.inference_ms += child.inference_ms;
            timings.postprocess_ms += child.postprocess_ms;
        };
        const bool detect =
                !trim(request->detection.text ? request->detection.text : "")
                         .empty() ||
                request->detection.exemplar_count;
        auto owner = std::make_unique<OwnedSegments>();
        if (detect) {
            aicore_grounding_result* raw = nullptr;
            const int status = aicore_grounding_infer_image(
                    ctx, image, &request->detection, &raw);
            owner->detection.reset(raw);
            require(status == 0 && raw, ctx->error.c_str());
            accumulate(raw->timings);
        } else {
            const auto& prompt = request->point_prompt;
            require(prompt.n_pos_points >= 0 && prompt.n_neg_points >= 0 &&
                            (!prompt.n_pos_points || prompt.pos_points) &&
                            (!prompt.n_neg_points || prompt.neg_points) &&
                            (prompt.n_pos_points || prompt.n_neg_points ||
                             prompt.use_box),
                    "direct segmentation requires points or a box");
            for (const auto& points :
                 {std::make_pair(prompt.pos_points, prompt.n_pos_points),
                  std::make_pair(prompt.neg_points, prompt.n_neg_points)})
                for (int index = 0; index < points.second; ++index)
                    require(std::isfinite(points.first[index].x) &&
                                    std::isfinite(points.first[index].y),
                            "segmentation points must be finite");
            if (prompt.use_box)
                require(std::isfinite(prompt.box.x0) &&
                                std::isfinite(prompt.box.y0) &&
                                std::isfinite(prompt.box.x1) &&
                                std::isfinite(prompt.box.y1) &&
                                prompt.box.x0 < prompt.box.x1 &&
                                prompt.box.y0 < prompt.box.y1,
                        "segmentation box must be finite with positive area");
        }
        const size_t count = detect ? owner->detection->detection_count : 1;
        const bool crop = !detect && request->crop_to_box &&
                          request->point_prompt.use_box;
        const aicore_image_view rgb_view{rgb.data(), rgb.width, rgb.height,
                                         rgb.stride(), AICORE_IMAGE_RGB8};
        owner->masks.reserve(count);
        owner->segments.reserve(count);
        for (size_t index = 0; index < count; ++index) {
            require(!aicore_cancel_requested(), "cancelled");
            auto prompt = request->point_prompt;
            if (detect) {
                prompt = {};
                prompt.use_box = 1;
                const auto& box = owner->detection->detections[index].box;
                prompt.box = {box.x1, box.y1, box.x2, box.y2};
            }
            prompt.multimask = 1;
            MaskResult masks(crop ? aicore_sam3_segment_pvs_crop_image_view(
                                            segmenter, &prompt, &rgb_view,
                                            request->crop_padding_ratio)
                                  : aicore_sam3_segment_pvs_image_view(
                                            segmenter, &prompt, &rgb_view),
                             aicore_sam3_seg_result_free);
            require(bool(masks), aicore_sam3_last_error(segmenter));
            require(!aicore_cancel_requested(), "cancelled");
            aicore_pipeline_timings child{};
            require(aicore_sam3_last_pipeline_timings(segmenter, &child) == 0,
                    "SAM returned no pipeline timing");
            accumulate(child);
            int best = -1;
            for (int candidate = 0;
                 candidate < aicore_sam3_seg_det_count(masks.get());
                 ++candidate) {
                const float score =
                        aicore_sam3_seg_det_iou_at(masks.get(), candidate);
                require(std::isfinite(score), "non-finite SAM mask score");
                if (best < 0 ||
                    score > aicore_sam3_seg_det_iou_at(masks.get(), best))
                    best = candidate;
            }
            require(best >= 0, "SAM returned no segmentation candidates");
            auto mask = aicore_sam3_seg_mask_at(masks.get(), best);
            require(mask.data && mask.width == rgb.width &&
                            mask.height == rgb.height &&
                            mask.row_stride_bytes >= size_t(mask.width),
                    "invalid SAM source-image mask");
            aicore_grounding_detection detection{"AUTOLABEL_OBJECT", 1.f, {}};
            if (detect)
                detection = owner->detection->detections[index];
            else {
                const auto box = aicore_sam3_seg_det_box_at(masks.get(), best);
                detection.box = {box.x0, box.y0, box.x1, box.y1};
            }
            owner->segments.push_back(
                    {detection, aicore_sam3_seg_det_iou_at(masks.get(), best),
                     mask});
            owner->masks.push_back(std::move(masks));
        }
        timings.e2e_ms = elapsed(start, Clock::now());
        if ((timings.valid_fields & stages) == stages)
            timings.postprocess_ms = timings.e2e_ms - timings.preprocess_ms -
                                     timings.inference_ms;
        timings.valid_fields |= AICORE_TIMING_E2E;
        ctx->timings = timings;
        owner->result = {sizeof(aicore_grounding_segment_result),
                         AICORE_GROUNDING_ABI_VERSION,
                         owner->segments.data(),
                         owner->segments.size(),
                         timings,
                         owner.get()};
        *output = &owner.release()->result;
        ctx->error.clear();
        return 0;
    } catch (const std::exception& error) {
        ctx->error = error.what();
    } catch (...) {
        ctx->error = "unknown grounding segmentation error";
    }
    ctx->timings = {};
    return aicore_cancel_requested() ? 1 : -1;
}
void aicore_grounding_segment_result_free(
        aicore_grounding_segment_result* result) {
    if (result) delete static_cast<OwnedSegments*>(result->private_owner);
}
int aicore_grounding_last_pipeline_timings(const aicore_grounding_ctx* ctx,
                                           aicore_pipeline_timings* output) {
    return ctx ? aicore::capi::copy_pipeline_timings(ctx->timings, output) : -1;
}
int aicore_grounding_preset_count(void) {
    return int(sizeof(presets) / sizeof(presets[0]));
}
const aicore_grounding_preset_entry* aicore_grounding_preset_at(int index) {
    return index >= 0 && index < aicore_grounding_preset_count()
                   ? &presets[index]
                   : nullptr;
}
int aicore_grounding_pipeline_count(void) {
    return int(sizeof(pipelines) / sizeof(pipelines[0]));
}
const aicore_grounding_pipeline_entry* aicore_grounding_pipeline_at(int index) {
    return index >= 0 && index < aicore_grounding_pipeline_count()
                   ? &pipelines[index]
                   : nullptr;
}
const aicore_grounding_pipeline_entry* aicore_grounding_pipeline_by_id(
        const char* id) {
    if (id)
        for (const auto& pipeline : pipelines)
            if (std::strcmp(id, pipeline.id) == 0) return &pipeline;
    return nullptr;
}
char* aicore_grounding_model_cache_dir(void) {
    try {
        return aicore::capi::dup_cstr(
                aicore::extract_model_dir("grounding_models"));
    } catch (...) {
        return nullptr;
    }
}
void aicore_grounding_free_buffer(char* buffer) { std::free(buffer); }
void aicore_grounding_shutdown(void) { aicore_runtime_shutdown(); }
