// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/io/PointCloudIO.h"

#include <Logging.h>
#include <benchmark/benchmark.h>
#include <ecvPointCloud.h>

#include <limits>

namespace cloudViewer {
namespace benchmarks {

using cloudViewer::io::ReadPointCloud;
using cloudViewer::io::WritePointCloud;

namespace {

template <class T>
double AverageDistance(const std::vector<T> &a, const std::vector<T> &b) {
    if (a.size() != b.size()) {
        return std::numeric_limits<double>::infinity();
    }
    if (a.size() == 0) {
        return 0.;
    }
    double total = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        total += (a[i] - b[i]).norm();
    }
    return total / a.size();
}

enum class IsAscii : bool { BINARY = false, ASCII = true };
enum class Compressed : bool { UNCOMPRESSED = false, COMPRESSED = true };
enum class Compare : uint32_t {
    // Points are always compared
    NONE = 0,
    NORMALS = 1 << 0,
    COLORS = 1 << 1,
    NORMALS_AND_COLORS = NORMALS | COLORS
};
struct ReadWritePCArgs {
    std::string filename;
    IsAscii write_ascii;
    Compressed compressed;
    Compare compare;
};
std::vector<ReadWritePCArgs> g_pc_args({
        // PCD has ASCII, BINARY, and BINARY_COMPRESSED
        {"testau.pcd", IsAscii::ASCII, Compressed::UNCOMPRESSED,
         Compare::NORMALS_AND_COLORS},  // 0
        {"testbu.pcd", IsAscii::BINARY, Compressed::UNCOMPRESSED,
         Compare::NORMALS_AND_COLORS},  // 1
        {"testbc.pcd", IsAscii::BINARY, Compressed::COMPRESSED,
         Compare::NORMALS_AND_COLORS},  // 2
        {"testb.ply", IsAscii::BINARY, Compressed::UNCOMPRESSED,
         Compare::NORMALS_AND_COLORS},  // 3
        {"testa.ply", IsAscii::ASCII, Compressed::UNCOMPRESSED,
         Compare::NORMALS_AND_COLORS},  // 4
        {"test.pts", IsAscii::BINARY, Compressed::UNCOMPRESSED,
         Compare::COLORS},  // 5
        {"test.xyz", IsAscii::BINARY, Compressed::UNCOMPRESSED,
         Compare::NONE},  // 6
        {"test.xyzn", IsAscii::BINARY, Compressed::UNCOMPRESSED,
         Compare::NORMALS},  // 7
        {"test.xyzrgb", IsAscii::BINARY, Compressed::UNCOMPRESSED,
         Compare::COLORS},  // 8
});

class TestPCGrid0 {
    ccPointCloud pc_;
    int size_ = 0;
    const bool print_progress = false;

public:
    void Setup(int size) {
        if (size_ == size) return;
        utility::LogInfo("setup PCGrid size={}", size);
        pc_.clear();

        size_ = size;
        for (int i = 0; i < size; ++i) {
            // provide somewhat random numbers everywhere, so compression
            // doesn't get a free pass
            pc_.addEigenPoint({std::sin(i * .8969920581) * 1000.,
                               std::sin(i * .3898546778) * 1000.,
                               std::sin(i * .2509962463) * 1000.});
            pc_.addEigenNorm({std::sin(i * .4472367685),
                              std::sin(i * .9698787116),
                              std::sin(i * .7072878517)});
            // color needs to be [0,1]
            pc_.addEigenColor({std::fmod(i * .4241490710, 1.0),
                               std::fmod(i * .6468026221, 1.0),
                               std::fmod(i * .5376722873, 1.0)});
        }
    }

    bool WriteRead(int pc_args_id, bool validate = false) {
        const auto &args = g_pc_args[pc_args_id];
        const auto &pc = pc_;
        // we loose some precision when saving generated data
        if (!WritePointCloud(args.filename, pc,
                             {bool(args.write_ascii), bool(args.compressed),
                              print_progress})) {
            return false;
        }
        ccPointCloud pc2;
        if (!ReadPointCloud(args.filename, pc2,
                            {"auto", false, false, print_progress})) {
            return false;
        }
        if (!validate) return true;

        const double pointsMaxError =
                1e-3;  //.ply ascii has the highest error, others <1e-4
        if (!(AverageDistance(pc.getEigenPoints(), pc2.getEigenPoints()) <=
              pointsMaxError))
            return false;
        if (int(args.compare) & int(Compare::NORMALS)) {
            const double normalsMaxError =
                    1e-6;  //.ply ascii has the highest error, others <1e-7
            if (!(AverageDistance(pc.getEigenNormals(),
                                  pc2.getEigenNormals()) <= normalsMaxError))
                return false;
        }
        if (int(args.compare) & int(Compare::COLORS)) {
            const double colorsMaxError =
                    1e-2;  // colors are saved as uint8_t[3] in a lot of formats
            if (!(AverageDistance(pc.getEigenColors(), pc2.getEigenColors()) <=
                  colorsMaxError))
                return false;
        }
        return true;
    }
};

}  // namespace

static void BM_TestPCGrid0(::benchmark::State &state) {
    static TestPCGrid0 test_pc_grid0;
    // state.range(n) are arguments that are passed to us
    int pc_args_id = state.range(0);
    int size = state.range(1);
    test_pc_grid0.Setup(size);
    if (!test_pc_grid0.WriteRead(pc_args_id, true)) {
        state.SkipWithError("Point cloud I/O round-trip validation failed");
        return;
    }
    for (auto _ : state) {
        if (!test_pc_grid0.WriteRead(pc_args_id)) {
            state.SkipWithError("Point cloud I/O failed");
            break;
        }
    }
}
static void BM_TestPCGrid0_Args(benchmark::internal::Benchmark *b) {
    for (int j = 4 * 1024; j <= 256 * 1024; j *= 8) {
        for (int i = 0; i < int(g_pc_args.size()); ++i) {
            b->Args({i, j});
        }
    }
}

BENCHMARK(BM_TestPCGrid0)->MinTime(0.1)->Apply(BM_TestPCGrid0_Args);

}  // namespace benchmarks
}  // namespace cloudViewer
