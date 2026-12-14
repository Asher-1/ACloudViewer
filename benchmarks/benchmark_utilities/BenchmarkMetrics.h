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
#include <utility>
#include <vector>

#include "benchmark_utilities/ProcessMetrics.h"

namespace cloudViewer::benchmarks {
using Clock = std::chrono::steady_clock;
inline double Milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
            .count();
}
inline void RecordSamples(benchmark::State& state,
                          std::vector<double>& samples,
                          int64_t items) {
    // Consume the retained samples instead of allocating a second full vector.
    // Preserve the original-order throughput sum before sorting statistics.
    const auto count = samples.size();
    const double total = std::accumulate(samples.begin(), samples.end(), 0.0);
    const auto stats = ComputeSampleStats(std::move(samples));
    state.counters["p50_ms"] = stats.p50_ms;
    state.counters["p95_ms"] = stats.p95_ms;
    state.counters["cv_pct"] = stats.cv_pct;
    state.counters["iqr_ms"] = stats.iqr_ms;
    state.counters["peak_rss_mib"] = CurrentPeakRssMiB();
    state.counters["fps"] = total > 0 ? 1000 * count / total : 0;
    state.SetItemsProcessed(state.iterations() * items);
}
}  // namespace cloudViewer::benchmarks
