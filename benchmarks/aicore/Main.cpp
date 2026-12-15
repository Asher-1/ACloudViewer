// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "aicore/backend_capi.h"
#include "aicore/runtime_capi.h"
#include "benchmark_utilities/Config.h"

namespace cloudViewer {
namespace benchmarks {
namespace aicore {

int Run(int argc, char** argv) {
    Config config;
    int kept = 1;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            auto value = [&]() { return arg.substr(arg.find('=') + 1); };
            if (arg == "--aicore-enable-models")
                config.enable_models = true;
            else if (arg.find("--aicore-device=") == 0)
                config.device = value();
            else if (arg.find("--aicore-threads=") == 0) {
                const auto text = value();
                size_t pos = 0;
                config.threads = std::stoi(text, &pos);
                if (pos != text.size())
                    throw std::runtime_error("threads must be an integer");
            } else if (arg.find("--aicore-data-root=") == 0)
                config.data_root = value();
            else if (arg.find("--aicore-yolo-model=") == 0)
                config.yolo_model = value();
            else if (arg.find("--aicore-rmbg-model=") == 0)
                config.rmbg_model = value();
            else if (arg.find("--aicore-aliked-model=") == 0)
                config.aliked_model = value();
            else if (arg.find("--aicore-lightglue-model=") == 0)
                config.lightglue_model = value();
            else if (arg.find("--aicore-tagging-model=") == 0)
                config.tagging_model = value();
            else if (arg.find("--aicore-depth-model=") == 0)
                config.depth_model = value();
            else if (arg.find("--aicore-rfdetr-model=") == 0)
                config.rfdetr_model = value();
            else if (arg.find("--aicore-dfine-model=") == 0)
                config.dfine_model = value();
            else if (arg.find("--aicore-facedetect-model=") == 0)
                config.facedetect_model = value();
            else if (arg.find("--aicore-sam3-model=") == 0)
                config.sam3_model = value();
            else if (arg.find("--aicore-table-model=") == 0)
                config.table_model = value();
            else if (arg.find("--aicore-ocr-det-model=") == 0)
                config.ocr_det_model = value();
            else if (arg.find("--aicore-ocr-rec-model=") == 0)
                config.ocr_rec_model = value();
            else if (arg.find("--aicore-image=") == 0)
                config.image = value();
            else
                argv[kept++] = argv[i];
        }
        if (config.threads < 1)
            throw std::runtime_error("threads must be positive");
        argc = kept;
        argv[argc] = nullptr;
        benchmark::Initialize(&argc, argv);
        if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
        auto context = [](const std::string& key, const std::string& value) {
            std::cout << key << ": " << value << std::endl;
            benchmark::AddCustomContext(key, value);
        };
        const char* host = std::getenv("HOSTNAME");
        if (!host) host = std::getenv("COMPUTERNAME");
        context("host", host ? host : "unknown");
        context("aicore_abi", std::to_string(aicore_backend_abi_version()));
        const char* order = aicore_auto_device_order();
        context("auto_device_order", order ? order : "");
        context("device", config.device);
        context("threads", std::to_string(config.threads));
        context("image", config.image.empty() ? "synthetic-rgb-640x480-v1"
                                              : config.image);
        for (int i = 0; i < aicore_device_count(); ++i) {
            const auto* device = aicore_device_at(i);
            if (device && device->id) {
                context("discovered_" + std::to_string(i), device->id);
            }
        }
        RegisterInferenceCapiBenchmarks(config);
        benchmark::RunSpecifiedBenchmarks();
        aicore_runtime_shutdown();
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        aicore_runtime_shutdown();
        return 1;
    }
    return 0;
}

}  // namespace aicore
}  // namespace benchmarks
}  // namespace cloudViewer

int main(int argc, char** argv) {
    return cloudViewer::benchmarks::aicore::Run(argc, argv);
}
