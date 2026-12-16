// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/io/PointCloudIO.h"

#include <benchmark/benchmark.h>

#include "cloudViewer/core/Tensor.h"
#include "cloudViewer/data/Dataset.h"
#include "cloudViewer/t/geometry/PointCloud.h"
#include "cloudViewer/t/io/PointCloudIO.h"

namespace cloudViewer {
namespace t {
namespace geometry {

// Each read case prepares its own file before timing so filters and device
// batches do not depend on a preceding write benchmark.

void IOWriteLegacyPointCloud(benchmark::State& state,
                             const std::string& output_file_path,
                             const bool write_ascii,
                             const bool write_compressed) {
    const std::string input_file_path = data::PLYPointCloud().GetPath();
    ccPointCloud pcd;
    cloudViewer::io::ReadPointCloud(input_file_path, pcd,
                                    {"auto", false, false, false});

    cloudViewer::io::WritePointCloud(
            output_file_path, pcd,
            cloudViewer::io::WritePointCloudOption(
                    write_ascii, write_compressed, false, {}));

    for (auto _ : state) {
        cloudViewer::io::WritePointCloud(
                output_file_path, pcd,
                cloudViewer::io::WritePointCloudOption(
                        write_ascii, write_compressed, false, {}));
    }
}

void IOReadLegacyPointCloud(benchmark::State& state,
                            const std::string& input_file_path,
                            const bool write_ascii,
                            const bool write_compressed) {
    ccPointCloud pcd;
    if (!cloudViewer::io::ReadPointCloud(data::PLYPointCloud().GetPath(), pcd,
                                         {"auto", false, false, false}) ||
        !cloudViewer::io::WritePointCloud(
                input_file_path, pcd,
                cloudViewer::io::WritePointCloudOption(
                        write_ascii, write_compressed, false, {}))) {
        state.SkipWithError("Failed to prepare legacy point-cloud input");
        return;
    }

    for (auto _ : state) {
        cloudViewer::io::ReadPointCloud(input_file_path, pcd,
                                        {"auto", false, false, false});
    }
}

void IOWriteTensorPointCloud(benchmark::State& state,
                             const std::string& output_file_path,
                             const bool write_ascii,
                             const bool write_compressed) {
    const std::string input_file_path = data::PLYPointCloud().GetPath();
    t::geometry::PointCloud pcd;
    t::io::ReadPointCloud(input_file_path, pcd, {"auto", false, false, false});

    t::io::WritePointCloud(output_file_path, pcd,
                           cloudViewer::io::WritePointCloudOption(
                                   write_ascii, write_compressed, false, {}));

    for (auto _ : state) {
        t::io::WritePointCloud(
                output_file_path, pcd,
                cloudViewer::io::WritePointCloudOption(
                        write_ascii, write_compressed, false, {}));
    }
}

void IOReadTensorPointCloud(benchmark::State& state,
                            const std::string& input_file_path,
                            const bool write_ascii,
                            const bool write_compressed) {
    t::geometry::PointCloud pcd;
    if (!t::io::ReadPointCloud(data::PLYPointCloud().GetPath(), pcd,
                               {"auto", false, false, false}) ||
        !t::io::WritePointCloud(
                input_file_path, pcd,
                cloudViewer::io::WritePointCloudOption(
                        write_ascii, write_compressed, false, {}))) {
        state.SkipWithError("Failed to prepare tensor point-cloud input");
        return;
    }

    for (auto _ : state) {
        t::io::ReadPointCloud(input_file_path, pcd,
                              {"auto", false, false, false});
    }
}

#define ENUM_BM_IO_EXTENSION_FORMAT(EXTENSION_NAME, FILE_NAME, FORMAT_NAME,    \
                                    ASCII, COMPRESSED)                         \
    BENCHMARK_CAPTURE(IOWriteLegacyPointCloud, EXTENSION_NAME##_##FORMAT_NAME, \
                      std::string("legacy_") + std::string(FILE_NAME), ASCII,  \
                      COMPRESSED)                                              \
            ->Unit(benchmark::kMillisecond);                                   \
    BENCHMARK_CAPTURE(IOReadLegacyPointCloud, EXTENSION_NAME##_##FORMAT_NAME,  \
                      std::string("legacy_") + std::string(FILE_NAME), ASCII,  \
                      COMPRESSED)                                              \
            ->Unit(benchmark::kMillisecond);                                   \
    BENCHMARK_CAPTURE(IOWriteTensorPointCloud, EXTENSION_NAME##_##FORMAT_NAME, \
                      std::string("tensor_") + std::string(FILE_NAME), ASCII,  \
                      COMPRESSED)                                              \
            ->Unit(benchmark::kMillisecond);                                   \
    BENCHMARK_CAPTURE(IOReadTensorPointCloud, EXTENSION_NAME##_##FORMAT_NAME,  \
                      std::string("tensor_") + std::string(FILE_NAME), ASCII,  \
                      COMPRESSED)                                              \
            ->Unit(benchmark::kMillisecond);

#define ENUM_BM_IO_EXTENSION(EXTENSION_NAME, EXTENSION)                        \
    ENUM_BM_IO_EXTENSION_FORMAT(                                               \
            EXTENSION_NAME, std::string("pcd_ascii") + std::string(EXTENSION), \
            ASCII_UNCOMPRESSED, true, false)                                   \
    ENUM_BM_IO_EXTENSION_FORMAT(                                               \
            EXTENSION_NAME, std::string("pcd_bin") + std::string(EXTENSION),   \
            BINARY_UNCOMPRESSED, false, false)                                 \
    ENUM_BM_IO_EXTENSION_FORMAT(                                               \
            EXTENSION_NAME,                                                    \
            std::string("pcd_bin_compressed") + std::string(EXTENSION),        \
            BINARY_COMPRESSED, false, true)

ENUM_BM_IO_EXTENSION(PCD, ".pcd")
ENUM_BM_IO_EXTENSION(PLY, ".ply")
ENUM_BM_IO_EXTENSION(PTS, ".pts")

}  // namespace geometry
}  // namespace t
}  // namespace cloudViewer
