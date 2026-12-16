// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <chrono>
#include <memory>
#include <vector>

#include "aicore/aliked_capi.h"
#include "aicore/assets_capi.h"
#include "aicore/backend_capi.h"
#include "aicore/depth_capi.h"
#include "aicore/dfine_capi.h"
#include "aicore/facedetect_capi.h"
#include "aicore/rfdetr_capi.h"
#include "aicore/rmbg_capi.h"
#include "aicore/runtime_capi.h"
#include "aicore/tracking_capi.h"
#include "aicore/yolo_capi.h"

namespace cloudViewer {
namespace benchmarks {
namespace aicore {

static void BM_AICore_BackendDeviceCount(benchmark::State& state) {
    for (auto _ : state) benchmark::DoNotOptimize(aicore_device_count());
}
BENCHMARK(BM_AICore_BackendDeviceCount);
static void BM_AICore_BackendDeviceAvailable(benchmark::State& state,
                                             const char* device) {
    for (auto _ : state)
        benchmark::DoNotOptimize(aicore_device_available(device));
}
BENCHMARK_CAPTURE(BM_AICore_BackendDeviceAvailable, CPU, "cpu");
static void BM_AICore_ModelDeviceInfoQuery(benchmark::State& state,
                                           aicore_model_kind family) {
    for (auto _ : state) {
        aicore_model_device_info info{};
        info.struct_size = sizeof(info);
        info.abi_version = 1;
        benchmark::DoNotOptimize(
                aicore_model_device_info_query(family, "cpu", &info));
    }
}
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, DEPTH, AICORE_MODEL_DEPTH);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  GAUSSIAN,
                  AICORE_MODEL_GAUSSIAN);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, ALIKED, AICORE_MODEL_ALIKED);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  LIGHTGLUE,
                  AICORE_MODEL_LIGHTGLUE);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  DEEPLSD,
                  AICORE_MODEL_DEEPLSD);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  FACEDETECT,
                  AICORE_MODEL_FACEDETECT);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, RFDETR, AICORE_MODEL_RFDETR);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, RMBG, AICORE_MODEL_RMBG);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, SAM3, AICORE_MODEL_SAM3);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  TRELLIS,
                  AICORE_MODEL_TRELLIS);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, YOLO, AICORE_MODEL_YOLO);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, GKD, AICORE_MODEL_GKD);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  LINGBOT,
                  AICORE_MODEL_LINGBOT);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, LOMA, AICORE_MODEL_LOMA);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, REID, AICORE_MODEL_REID);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  TAGGING,
                  AICORE_MODEL_TAGGING);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  RELATION,
                  AICORE_MODEL_RELATION);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery, DFINE, AICORE_MODEL_DFINE);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  VISION_LANGUAGE,
                  AICORE_MODEL_VISION_LANGUAGE);
BENCHMARK_CAPTURE(BM_AICore_ModelDeviceInfoQuery,
                  GROUNDING,
                  AICORE_MODEL_GROUNDING);

static void BM_AICore_TrackingHotPath(benchmark::State& state, int count) {
    aicore_tracking_config cfg{};
    if (aicore_tracking_config_init("bytetrack", &cfg) != 0) {
        state.SkipWithError("Tracking config failed");
        return;
    }
    std::unique_ptr<aicore_tracking_ctx, decltype(&aicore_tracking_free)> ctx(
            aicore_tracking_create(&cfg), aicore_tracking_free);
    if (!ctx) {
        state.SkipWithError("Tracking creation failed");
        return;
    }
    std::vector<aicore_tracking_detection> detections(count);
    aicore_tracking_input input{};
    input.struct_size = sizeof(input);
    input.abi_version = AICORE_TRACKING_ABI_VERSION;
    input.detections = detections.data();
    input.detection_count = detections.size();
    double total_ms = 0;
    size_t frame = 0;
    for (auto _ : state) {
        for (int i = 0; i < count; ++i)
            detections[i] = {float((i % 16) * 40 + 20 + (frame % 100) * .1),
                             float((i / 16) * 40 + 20),
                             24,
                             24,
                             -10,
                             .9f,
                             0,
                             i};
        ++frame;
        aicore_tracking_result result{};
        auto start = std::chrono::steady_clock::now();
        int status = aicore_tracking_update(ctx.get(), &input, &result);
        aicore_tracking_result_free(&result);
        total_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count();
        if (status != 0) {
            state.SkipWithError("Tracking update failed");
            break;
        }
    }
    state.counters["e2e_ms"] = total_ms / state.iterations();
    state.counters["fps"] =
            total_ms > 0 ? 1000 * state.iterations() / total_ms : 0;
    state.SetItemsProcessed(state.iterations() * count);
}
BENCHMARK_CAPTURE(BM_AICore_TrackingHotPath, Detections32, 32)->UseRealTime();
BENCHMARK_CAPTURE(BM_AICore_TrackingHotPath, Detections128, 128)->UseRealTime();
static void BM_AICore_AssetCatalogScan(benchmark::State& state) {
    for (auto _ : state) {
        for (int i = 0; i < aicore_asset_catalog_count(); ++i)
            benchmark::DoNotOptimize(aicore_asset_catalog_at(i));
    }
}
BENCHMARK(BM_AICore_AssetCatalogScan);
static void BM_AICore_ExampleCatalogJson(benchmark::State& state) {
    for (auto _ : state)
        benchmark::DoNotOptimize(aicore_example_catalog_json());
}
BENCHMARK(BM_AICore_ExampleCatalogJson);
static void BM_AICore_CancelTokenLifecycle(benchmark::State& state) {
    for (auto _ : state) {
        auto* token = aicore_cancel_token_new();
        aicore_cancel_token_request(token);
        benchmark::DoNotOptimize(aicore_cancel_token_requested(token));
        aicore_cancel_token_reset(token);
        aicore_cancel_token_free(token);
    }
}
BENCHMARK(BM_AICore_CancelTokenLifecycle);
static void BM_AICore_DeviceTaskLockUnlock(benchmark::State& state) {
    for (auto _ : state) {
        if (aicore_device_task_lock("cpu") != 0) {
            state.SkipWithError("device lock failed");
            break;
        }
        aicore_device_task_unlock();
    }
}
BENCHMARK(BM_AICore_DeviceTaskLockUnlock);
template <typename NewOptions,
          typename SetDevice,
          typename SetThreads,
          typename FreeOptions>
static void BM_AICore_OptionsLifecycle(benchmark::State& state,
                                       NewOptions create,
                                       SetDevice device,
                                       SetThreads threads,
                                       FreeOptions release) {
    for (auto _ : state) {
        auto* options = create();
        device(options, "cpu");
        threads(options, 4);
        benchmark::DoNotOptimize(options);
        release(options);
    }
}
BENCHMARK_CAPTURE(BM_AICore_OptionsLifecycle,
                  YOLO,
                  aicore_yolo_options_new,
                  aicore_yolo_options_set_device,
                  aicore_yolo_options_set_threads,
                  aicore_yolo_options_free);
BENCHMARK_CAPTURE(BM_AICore_OptionsLifecycle,
                  RMBG,
                  aicore_rmbg_options_new,
                  aicore_rmbg_options_set_device,
                  aicore_rmbg_options_set_threads,
                  aicore_rmbg_options_free);
BENCHMARK_CAPTURE(BM_AICore_OptionsLifecycle,
                  ALIKED,
                  aicore_aliked_options_new,
                  aicore_aliked_options_set_device,
                  aicore_aliked_options_set_threads,
                  aicore_aliked_options_free);
BENCHMARK_CAPTURE(BM_AICore_OptionsLifecycle,
                  DEPTH,
                  aicore_depth_options_new,
                  aicore_depth_options_set_device,
                  aicore_depth_options_set_threads,
                  aicore_depth_options_free);
BENCHMARK_CAPTURE(BM_AICore_OptionsLifecycle,
                  RFDETR,
                  aicore_rfdetr_options_new,
                  aicore_rfdetr_options_set_device,
                  aicore_rfdetr_options_set_threads,
                  aicore_rfdetr_options_free);
BENCHMARK_CAPTURE(BM_AICore_OptionsLifecycle,
                  DFINE,
                  aicore_dfine_options_new,
                  aicore_dfine_options_set_device,
                  aicore_dfine_options_set_threads,
                  aicore_dfine_options_free);
BENCHMARK_CAPTURE(BM_AICore_OptionsLifecycle,
                  FACEDETECT,
                  aicore_facedetect_options_new,
                  aicore_facedetect_options_set_device,
                  aicore_facedetect_options_set_threads,
                  aicore_facedetect_options_free);

}  // namespace aicore
}  // namespace benchmarks
}  // namespace cloudViewer
