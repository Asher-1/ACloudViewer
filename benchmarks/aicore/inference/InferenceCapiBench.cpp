// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "aicore/aliked_capi.h"
#include "aicore/assets_capi.h"
#include "aicore/depth_capi.h"
#include "aicore/dfine_capi.h"
#include "aicore/facedetect_capi.h"
#include "aicore/lightglue_capi.h"
#include "aicore/ocr_capi.h"
#include "aicore/rfdetr_capi.h"
#include "aicore/rmbg_capi.h"
#include "aicore/sam3_capi.h"
#include "aicore/table_capi.h"
#include "aicore/tagging_capi.h"
#include "aicore/yolo_capi.h"
#include "benchmark_utilities/Config.h"
#include "benchmark_utilities/ProcessMetrics.h"

namespace cloudViewer {
namespace benchmarks {
namespace aicore {

void RecordRunCounters(benchmark::State& state,
                       double load_ms,
                       const std::vector<double>& samples) {
    auto stats = ComputeSampleStats(samples);
    state.counters["load_ms"] = load_ms;
    state.counters["p50_ms"] = stats.p50_ms;
    state.counters["p95_ms"] = stats.p95_ms;
    state.counters["cv_pct"] = stats.cv_pct;
    state.counters["iqr_ms"] = stats.iqr_ms;
    double total = std::accumulate(samples.begin(), samples.end(), 0.0);
    state.counters["fps"] = total > 0 ? 1000 * samples.size() / total : 0;
    state.counters["peak_rss_mib"] = CurrentPeakRssMiB();
}

// Every public task API shares the same sampling and image ownership protocol.
template <typename NewOptions,
          typename SetDevice,
          typename SetThreads,
          typename Load,
          typename FreeOptions,
          typename IsReady,
          typename FreeContext,
          typename Infer,
          typename Timings>
void RegisterModelBenchmark(const Config& config,
                            const char* task,
                            const std::string& model,
                            NewOptions new_options,
                            SetDevice set_device,
                            SetThreads set_threads,
                            Load load,
                            FreeOptions free_options,
                            IsReady is_ready,
                            FreeContext free_context,
                            Infer infer,
                            Timings timings) {
    if (model.empty()) return;
    const std::string name = std::string("AICore/") + task +
                             (config.image.empty() ? "/synthetic" : "/image");
    benchmark::RegisterBenchmark(name.c_str(), [=](benchmark::State& state) {
        auto* options = new_options();
        set_device(options, config.device.c_str());
        set_threads(options, config.threads);
        auto path = std::filesystem::path(model);
        if (path.is_relative() && !config.data_root.empty())
            path = std::filesystem::path(config.data_root) / path;
        auto load_start = std::chrono::steady_clock::now();
        auto* ctx = load(path.string().c_str(), options);
        double load_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - load_start)
                                 .count();
        free_options(options);
        std::unique_ptr<std::remove_pointer_t<decltype(ctx)>, FreeContext>
                context(ctx, free_context);
        if (!ctx || !is_ready(ctx)) {
            state.SkipWithError("Model load failed");
            return;
        }
        std::vector<uint8_t> synthetic(640 * 480 * 3);
        for (size_t i = 0; i < synthetic.size(); ++i)
            synthetic[i] = static_cast<uint8_t>((i * 17 + 23) % 256);
        uint8_t* decoded = nullptr;
        int32_t width = 640, height = 480;
        const int decode_status =
                config.image.empty()
                        ? 0
                        : aicore_yolo_load_path_rgb(config.image.c_str(),
                                                    &decoded, &width, &height);
        std::unique_ptr<uint8_t, decltype(&aicore_yolo_free_buffer)> pixels(
                decoded, aicore_yolo_free_buffer);
        if (decode_status != 0) {
            state.SkipWithError("Image decode failed");
            return;
        }
        aicore_image_view image{decoded ? decoded : synthetic.data(), width,
                                height, static_cast<size_t>(width) * 3,
                                AICORE_IMAGE_RGB8};
        for (int i = 0; i < 2; ++i) {
            if (infer(ctx, &image) != 0) {
                state.SkipWithError("Warmup failed");
                return;
            }
        }
        const std::array<unsigned, 4> fields{
                AICORE_TIMING_PREPROCESS, AICORE_TIMING_INFERENCE,
                AICORE_TIMING_POSTPROCESS, AICORE_TIMING_E2E};
        const std::array<const char*, 4> names{"preprocess_ms", "inference_ms",
                                               "postprocess_ms", "e2e_ms"};
        std::array<double, 4> sums{};
        std::array<int64_t, 4> counts{};
        std::vector<double> samples;
        for (auto _ : state) {
            auto started = std::chrono::steady_clock::now();
            if (infer(ctx, &image) != 0) {
                state.SkipWithError("Inference failed");
                break;
            }
            samples.push_back(
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - started)
                            .count());
            aicore_pipeline_timings timing{};
            if (timings(ctx, &timing) != 0) continue;
            const std::array<double, 4> values{
                    timing.preprocess_ms, timing.inference_ms,
                    timing.postprocess_ms, timing.e2e_ms};
            for (size_t i = 0; i < fields.size(); ++i) {
                if (timing.valid_fields & fields[i]) {
                    sums[i] += values[i];
                    ++counts[i];
                }
            }
        }
        RecordRunCounters(state, load_ms, samples);
        for (size_t i = 0; i < fields.size(); ++i)
            if (counts[i]) state.counters[names[i]] = sums[i] / counts[i];
    })->UseRealTime();
}

void RegisterInferenceCapiBenchmarks(const Config& requested) {
    Config config = requested;
    if (config.enable_models) {
        auto resolve = [&](const char* task, std::string& path, char* cache,
                           auto free_buffer, const char* role = "") {
            if (path.empty()) {
                uintmax_t smallest_size = 0;
                for (int i = 0; i < aicore_asset_catalog_count(); ++i) {
                    const auto* entry = aicore_asset_catalog_at(i);
                    if (std::string(entry->task) != task ||
                        std::filesystem::path(entry->relative_path)
                                        .filename()
                                        .string()
                                        .find(role) == std::string::npos)
                        continue;
                    auto candidate =
                            config.data_root.empty()
                                    ? std::filesystem::path(cache ? cache
                                                                  : "") /
                                              std::filesystem::path(
                                                      entry->relative_path)
                                                      .filename()
                                    : std::filesystem::path(config.data_root) /
                                              "extract" / entry->relative_path;
                    if (std::filesystem::is_regular_file(candidate)) {
                        const auto size = std::filesystem::file_size(candidate);
                        if (path.empty() || size < smallest_size) {
                            path = std::filesystem::absolute(candidate)
                                           .string();
                            smallest_size = size;
                        }
                    }
                }
                if (path.empty()) {
                    benchmark::RegisterBenchmark(
                            (std::string("AICore/") + task + "/missing-model" +
                             (std::string(role).empty()
                                      ? ""
                                      : std::string("-") + role))
                                    .c_str(),
                            [](benchmark::State& state) {
                                state.SkipWithError(
                                        "No cached native catalog model; "
                                        "supply an explicit model path");
                            });
                }
            }
            free_buffer(cache);
        };
        resolve("sam3", config.sam3_model, aicore_sam3_model_cache_dir(),
                aicore_sam3_free_buffer);
        resolve("table", config.table_model, aicore_table_model_cache_dir(),
                aicore_table_free_buffer);
        resolve("ocr", config.ocr_det_model, aicore_ocr_model_cache_dir(),
                aicore_ocr_free_buffer, "det");
        resolve("ocr", config.ocr_rec_model, aicore_ocr_model_cache_dir(),
                aicore_ocr_free_buffer, "rec");
        resolve("yolo", config.yolo_model, aicore_yolo_model_cache_dir(),
                aicore_yolo_free_buffer);
        resolve("rmbg", config.rmbg_model, aicore_rmbg_model_cache_dir(),
                aicore_rmbg_free_buffer);
        resolve("aliked", config.aliked_model, aicore_aliked_model_cache_dir(),
                aicore_aliked_free_buffer);
        resolve("lightglue", config.lightglue_model,
                aicore_lightglue_model_cache_dir(),
                aicore_lightglue_free_buffer, "lightglue");
        resolve("tagging", config.tagging_model,
                aicore_tagging_model_cache_dir(), aicore_tagging_free_buffer);
        resolve("depth", config.depth_model, aicore_depth_model_cache_dir(),
                aicore_depth_free_buffer);
        resolve("rfdetr", config.rfdetr_model, aicore_rfdetr_model_cache_dir(),
                aicore_rfdetr_free_buffer);
        resolve("dfine", config.dfine_model, aicore_dfine_model_cache_dir(),
                aicore_dfine_free_buffer);
        resolve("facedetect", config.facedetect_model,
                aicore_facedetect_model_cache_dir(),
                aicore_facedetect_free_buffer);
    }
    if (!config.lightglue_model.empty()) {
        benchmark::RegisterBenchmark(
                "AICore/lightglue/synthetic",
                [config](benchmark::State& state) {
                    auto* options = aicore_lightglue_options_new();
                    aicore_lightglue_options_set_device(options,
                                                        config.device.c_str());
                    aicore_lightglue_options_set_threads(options,
                                                         config.threads);
                    auto path = std::filesystem::path(config.lightglue_model);
                    if (path.is_relative() && !config.data_root.empty())
                        path = std::filesystem::path(config.data_root) / path;
                    auto start = std::chrono::steady_clock::now();
                    std::unique_ptr<aicore_lightglue_ctx,
                                    decltype(&aicore_lightglue_free)>
                            ctx(aicore_lightglue_load_opts(
                                        path.string().c_str(), options),
                                aicore_lightglue_free);
                    const double load_ms =
                            std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
                    aicore_lightglue_options_free(options);
                    if (!ctx || !aicore_lightglue_is_ready(ctx.get())) {
                        state.SkipWithError("LightGlue model load failed");
                        return;
                    }
                    aicore_lightglue_geometry geometry{};
                    if (aicore_lightglue_geometry_of(ctx.get(), &geometry) !=
                                0 ||
                        geometry.input_dim <= 0) {
                        state.SkipWithError(
                                "LightGlue model geometry unavailable");
                        return;
                    }
                    std::array<aicore_lightglue_keypoint, 128> points0{},
                            points1{};
                    std::vector<float> descriptors(128 * geometry.input_dim);
                    for (size_t i = 0; i < points0.size(); ++i) {
                        points0[i] = {float(i % 16 * 16 + 8),
                                      float(i / 16 * 32 + 8), 1.0f, 0.0f};
                        points1[i] = points0[i];
                        points1[i].x += 1.0f;
                        for (int j = 0; j < geometry.input_dim; ++j)
                            descriptors[i * geometry.input_dim + j] =
                                    float((i * 17 + j * 13) % 127) / 127.0f;
                    }
                    aicore_lightglue_features first{
                            points0.data(),     128, descriptors.data(),
                            geometry.input_dim, 256, 256};
                    aicore_lightglue_features second{
                            points1.data(),     128, descriptors.data(),
                            geometry.input_dim, 256, 256};
                    auto infer = [&]() {
                        aicore_lightglue_match* matches = nullptr;
                        int32_t count = 0;
                        const int status = aicore_lightglue_run_match(
                                ctx.get(), &first, &second, &matches, &count);
                        aicore_lightglue_free_matches(matches);
                        return status;
                    };
                    for (int i = 0; i < 2; ++i) {
                        if (infer() != 0) {
                            state.SkipWithError(
                                    aicore_lightglue_last_error(ctx.get()));
                            return;
                        }
                    }
                    std::vector<double> samples;
                    for (auto _ : state) {
                        start = std::chrono::steady_clock::now();
                        if (infer() != 0) {
                            state.SkipWithError(
                                    aicore_lightglue_last_error(ctx.get()));
                            break;
                        }
                        samples.push_back(
                                std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() -
                                        start)
                                        .count());
                    }
                    RecordRunCounters(state, load_ms, samples);
                })
                ->UseRealTime();
    }
    if (!config.tagging_model.empty()) {
        benchmark::RegisterBenchmark(
                "AICore/tagging/synthetic",
                [config](benchmark::State& state) {
                    auto path = std::filesystem::path(config.tagging_model);
                    if (path.is_relative() && !config.data_root.empty())
                        path = std::filesystem::path(config.data_root) / path;
                    const auto model_path = path.string();
                    auto options = aicore_tagging_default_options();
                    options.model_path = model_path.c_str();
                    options.device = config.device.c_str();
                    options.threads = config.threads;
                    options.generate_caption = 0;
                    auto start = std::chrono::steady_clock::now();
                    std::unique_ptr<aicore_tagging_ctx,
                                    decltype(&aicore_tagging_free)>
                            ctx(aicore_tagging_create(&options),
                                aicore_tagging_free);
                    const double load_ms =
                            std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
                    if (!ctx || !aicore_tagging_ready(ctx.get())) {
                        state.SkipWithError("Tagging model load failed");
                        return;
                    }
                    std::vector<uint8_t> pixels(384 * 384 * 3);
                    for (size_t i = 0; i < pixels.size(); ++i)
                        pixels[i] = uint8_t((i * 17 + 23) % 256);
                    aicore_image_view image{pixels.data(), 384, 384, 384 * 3,
                                            AICORE_IMAGE_RGB8};
                    auto request = aicore_tagging_default_request();
                    auto infer = [&]() {
                        aicore_tagging_result* result = nullptr;
                        const int status = aicore_tagging_infer_image(
                                ctx.get(), &image, &request, &result);
                        aicore_tagging_result_free(result);
                        return status;
                    };
                    for (int i = 0; i < 2; ++i) {
                        if (infer() != 0) {
                            state.SkipWithError(
                                    aicore_tagging_last_error(ctx.get()));
                            return;
                        }
                    }
                    std::vector<double> samples;
                    for (auto _ : state) {
                        start = std::chrono::steady_clock::now();
                        if (infer() != 0) {
                            state.SkipWithError(
                                    aicore_tagging_last_error(ctx.get()));
                            break;
                        }
                        samples.push_back(
                                std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() -
                                        start)
                                        .count());
                    }
                    RecordRunCounters(state, load_ms, samples);
                })
                ->UseRealTime();
    }
    RegisterModelBenchmark(
            config, "yolo", config.yolo_model, aicore_yolo_options_new,
            aicore_yolo_options_set_device, aicore_yolo_options_set_threads,
            aicore_yolo_load_opts, aicore_yolo_options_free,
            aicore_yolo_is_ready, aicore_yolo_free, aicore_yolo_detect_image,
            aicore_yolo_last_pipeline_timings);
    RegisterModelBenchmark(
            config, "rmbg", config.rmbg_model, aicore_rmbg_options_new,
            aicore_rmbg_options_set_device, aicore_rmbg_options_set_threads,
            aicore_rmbg_load_opts, aicore_rmbg_options_free,
            aicore_rmbg_is_ready, aicore_rmbg_free,
            [](auto* ctx, const aicore_image_view* image) {
                uint8_t* alpha = nullptr;
                int32_t width = 0, height = 0;
                const int status = aicore_rmbg_alpha_mat_image_view(
                        ctx, image, &alpha, &width, &height);
                aicore_rmbg_free_buffer(alpha);
                return status;
            },
            aicore_rmbg_last_pipeline_timings);
    RegisterModelBenchmark(
            config, "aliked", config.aliked_model, aicore_aliked_options_new,
            aicore_aliked_options_set_device, aicore_aliked_options_set_threads,
            aicore_aliked_load_opts, aicore_aliked_options_free,
            aicore_aliked_is_ready, aicore_aliked_free,
            [](auto* ctx, const aicore_image_view* image) {
                aicore_lightglue_features features{};
                const int status =
                        aicore_aliked_extract_image_view(ctx, image, &features);
                aicore_lightglue_free_features(&features);
                return status;
            },
            aicore_aliked_last_pipeline_timings);
    RegisterModelBenchmark(
            config, "depth", config.depth_model, aicore_depth_options_new,
            aicore_depth_options_set_device, aicore_depth_options_set_threads,
            aicore_depth_load_opts, aicore_depth_options_free,
            aicore_depth_is_ready, aicore_depth_free,
            [](auto* ctx, const aicore_image_view* image) {
                aicore_depth_dense_result result{};
                const int status =
                        aicore_depth_depth_image(ctx, image, &result);
                aicore_depth_dense_result_free(&result);
                return status;
            },
            aicore_depth_last_pipeline_timings);
    RegisterModelBenchmark(
            config, "rfdetr", config.rfdetr_model, aicore_rfdetr_options_new,
            aicore_rfdetr_options_set_device, aicore_rfdetr_options_set_threads,
            aicore_rfdetr_load_opts, aicore_rfdetr_options_free,
            aicore_rfdetr_is_ready, aicore_rfdetr_free,
            [](auto* ctx, const aicore_image_view* image) {
                return aicore_rfdetr_detect_image(ctx, image, 0.25f, 100);
            },
            aicore_rfdetr_last_pipeline_timings);
    RegisterModelBenchmark(
            config, "dfine", config.dfine_model, aicore_dfine_options_new,
            aicore_dfine_options_set_device, aicore_dfine_options_set_threads,
            aicore_dfine_load_opts, aicore_dfine_options_free,
            aicore_dfine_is_ready, aicore_dfine_free,
            [](auto* ctx, const aicore_image_view* image) {
                return aicore_dfine_detect_image(ctx, image, 0.0f, 0);
            },
            aicore_dfine_last_pipeline_timings);
    RegisterModelBenchmark(
            config, "facedetect", config.facedetect_model,
            aicore_facedetect_options_new, aicore_facedetect_options_set_device,
            aicore_facedetect_options_set_threads, aicore_facedetect_load_opts,
            aicore_facedetect_options_free, aicore_facedetect_is_ready,
            aicore_facedetect_free, aicore_facedetect_detect_image,
            aicore_facedetect_last_pipeline_timings);
    RegisterModelBenchmark(
            config, "sam3", config.sam3_model, aicore_sam3_options_new,
            aicore_sam3_options_set_device, aicore_sam3_options_set_threads,
            aicore_sam3_load_opts, aicore_sam3_options_free,
            aicore_sam3_is_ready, aicore_sam3_free,
            [](auto* ctx, const aicore_image_view* image) {
                return aicore_sam3_encode_image_view(ctx, image, 1);
            },
            aicore_sam3_last_pipeline_timings);
    auto table_timing = std::make_shared<aicore_pipeline_timings>();
    RegisterModelBenchmark(
            config, "table", config.table_model,
            []() {
                return new aicore_table_options{sizeof(aicore_table_options),
                                                AICORE_TABLE_ABI_VERSION};
            },
            [](auto* o, const char* d) { o->device = d; },
            [](auto* o, int t) { o->n_threads = t; },
            [](const char* path, auto* o) {
                o->model_path = path;
                return aicore_table_context_create(o);
            },
            [](auto* o) { delete o; }, aicore_table_context_ready,
            aicore_table_context_destroy,
            [table_timing](auto* ctx, const aicore_image_view* image) {
                auto* res =
                        aicore_table_run(ctx, image, nullptr, nullptr, nullptr);
                if (!res) return -1;
                *table_timing = aicore_table_timings(res);
                aicore_table_result_release(res);
                return 0;
            },
            [table_timing](auto*, auto* out) {
                *out = *table_timing;
                return 0;
            });
    auto ocr_timing = std::make_shared<aicore_pipeline_timings>();
    RegisterModelBenchmark(
            config, "ocr", config.ocr_det_model,
            []() {
                return new aicore_ocr_options{sizeof(aicore_ocr_options),
                                              AICORE_OCR_ABI_VERSION};
            },
            [](auto* o, const char* d) { o->device = d; },
            [](auto* o, int t) { o->n_threads = t; },
            [config](const char* path, auto* o) {
                auto rec = std::filesystem::path(config.ocr_rec_model);
                if (rec.is_relative() && !config.data_root.empty())
                    rec = std::filesystem::path(config.data_root) / rec;
                auto rec_path = rec.string();
                o->det_model_path = path;
                o->rec_model_path = rec_path.c_str();
                return aicore_ocr_context_create(o);
            },
            [](auto* o) { delete o; }, aicore_ocr_context_ready,
            aicore_ocr_context_destroy,
            [ocr_timing](auto* ctx, const aicore_image_view* image) {
                auto* res = aicore_ocr_run(ctx, image);
                if (!res) return -1;
                *ocr_timing = aicore_ocr_timings(res);
                aicore_ocr_result_release(res);
                return 0;
            },
            [ocr_timing](auto*, auto* out) {
                *out = *ocr_timing;
                return 0;
            });
}

}  // namespace aicore
}  // namespace benchmarks
}  // namespace cloudViewer
