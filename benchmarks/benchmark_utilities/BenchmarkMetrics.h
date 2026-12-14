// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <benchmark/benchmark.h>

#include <chrono>
#include <numeric>
#include <vector>

#include "benchmark_utilities/ProcessMetrics.h"

namespace cloudViewer::benchmarks {
using Clock = std::chrono::steady_clock;
inline double Milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
            .count();
}
inline void RecordSamples(benchmark::State& state,
                          const std::vector<double>& samples,
                          int64_t items) {
    const auto stats = ComputeSampleStats(samples);
    state.counters["p50_ms"] = stats.p50_ms;
    state.counters["p95_ms"] = stats.p95_ms;
    state.counters["cv_pct"] = stats.cv_pct;
    state.counters["iqr_ms"] = stats.iqr_ms;
    state.counters["peak_rss_mib"] = CurrentPeakRssMiB();
    const double total = std::accumulate(samples.begin(), samples.end(), 0.0);
    state.counters["fps"] = total > 0 ? 1000 * samples.size() / total : 0;
    state.SetItemsProcessed(state.iterations() * items);
}
}  // namespace cloudViewer::benchmarks
