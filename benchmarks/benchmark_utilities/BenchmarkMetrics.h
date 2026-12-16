// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <benchmark/benchmark.h>

#include <chrono>
#include <cstdint>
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
// Keep exact streaming moments and a bounded, uniformly sampled reservoir.
class SampleRecorder {
public:
    static constexpr size_t kMaxRetained = 4096;

    SampleRecorder() { retained_.reserve(kMaxRetained); }

    void Add(double ms) {
        ++count_;
        sum_ += ms;
        const double delta = ms - mean_;
        mean_ += delta / count_;
        m2_ += delta * (ms - mean_);
        if (retained_.size() < kMaxRetained) {
            retained_.push_back(ms);
        } else {
            // Rejection removes modulo bias from Algorithm R's index draw.
            const uint64_t threshold = -count_ % count_;
            uint64_t draw;
            do {
                rng_ = rng_ * 6364136223846793005ULL + 1442695040888963407ULL;
                // Mix the LCG output: its low bits alone have short periods.
                draw = rng_ ^ (rng_ >> 33);
                draw *= 0xff51afd7ed558ccdULL;
                draw ^= draw >> 33;
                draw *= 0xc4ceb9fe1a85ec53ULL;
                draw ^= draw >> 33;
            } while (draw < threshold);
            const uint64_t index = draw % count_;
            if (index < kMaxRetained) retained_[index] = ms;
        }
    }

    size_t RetainedCount() const { return retained_.size(); }

    void Record(benchmark::State& state, int64_t items) {
        const auto stats = ComputeSampleStats(std::move(retained_));
        state.counters["p50_ms"] = stats.p50_ms;
        state.counters["p95_ms"] = stats.p95_ms;
        state.counters["cv_pct"] =
                count_ && mean_ != 0
                        ? std::sqrt(m2_ / count_) / std::abs(mean_) * 100.0
                        : 0.0;
        state.counters["iqr_ms"] = stats.iqr_ms;
        state.counters["peak_rss_mib"] = CurrentPeakRssMiB();
        state.counters["fps"] = sum_ > 0 ? 1000.0 * count_ / sum_ : 0.0;
        state.SetItemsProcessed(state.iterations() * items);
    }

private:
    std::vector<double> retained_;
    uint64_t rng_ = 0x9e3779b97f4a7c15ULL;
    uint64_t count_ = 0;
    double sum_ = 0.0;
    double mean_ = 0.0;
    double m2_ = 0.0;
};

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
