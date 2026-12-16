// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
// PSAPI requires the Windows types to be declared first.
// clang-format off
#include <windows.h>
#include <psapi.h>
// clang-format on
#else
#include <sys/resource.h>
#endif

namespace cloudViewer {
namespace benchmarks {
inline double CurrentPeakRssMiB() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS info{};
    return GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info))
                   ? info.PeakWorkingSetSize / (1024.0 * 1024.0)
                   : 0.0;
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
#ifdef __APPLE__
    return usage.ru_maxrss / (1024.0 * 1024.0);
#else
    return usage.ru_maxrss / 1024.0;
#endif
#endif
}
struct SampleStats {
    double p50_ms, p95_ms, cv_pct, iqr_ms;
};
inline SampleStats ComputeSampleStats(std::vector<double> samples_ms) {
    if (samples_ms.empty()) return {};
    std::sort(samples_ms.begin(), samples_ms.end());
    auto percentile = [&](double q) {
        double index = (samples_ms.size() - 1) * q;
        auto lo = static_cast<size_t>(index);
        return samples_ms[lo] +
               (samples_ms[std::min(lo + 1, samples_ms.size() - 1)] -
                samples_ms[lo]) *
                       (index - lo);
    };
    double mean = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) /
                  samples_ms.size();
    double variance = 0;
    for (double value : samples_ms) variance += (value - mean) * (value - mean);
    return {percentile(.5), percentile(.95),
            mean ? std::sqrt(variance / samples_ms.size()) / std::abs(mean) *
                            100
                 : 0.0,
            percentile(.75) - percentile(.25)};
}
}  // namespace benchmarks
}  // namespace cloudViewer
