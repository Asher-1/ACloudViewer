// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QPointF>
#include <QVector>
#include <cmath>
#include <stdexcept>

#include "benchmark_utilities/BenchmarkMetrics.h"

namespace cloudViewer::benchmarks::annotation {
inline void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename Operation>
void Measure(benchmark::State& state, int64_t items, Operation operation) {
    std::vector<double> samples;
    try {
        for (auto _ : state) {
            const auto start = Clock::now();
            operation();
            samples.push_back(Milliseconds(start));
        }
        RecordSamples(state, samples, items);
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
    }
}
inline QJsonObject MakeDocument(int count, int side = 1024) {
    QJsonArray shapes;
    for (int i = 0; i < count; ++i) {
        const double x = 10 + (i % 10) * (side / 11.0);
        const double y = 10 + ((i / 10) % 10) * (side / 11.0);
        QJsonArray points;
        for (int j = 0; j < 12; ++j) {
            const double angle = j * 6.283185307179586 / 12;
            points.append(QJsonArray{x + 8 * std::cos(angle),
                                     y + 8 * std::sin(angle)});
        }
        shapes.append(QJsonObject{{"label", i % 2 ? "car" : "person"},
                                  {"shape_type", "polygon"},
                                  {"points", points}});
    }
    return {{"imageWidth", side},
            {"imageHeight", side},
            {"imagePath", "benchmark.png"},
            {"shapes", shapes}};
}
inline QJsonObject ColorMap() {
    return {{"type", "grayscale"},
            {"colors", QJsonObject{{"car", 1}, {"person", 2}}}};
}
inline QVector<QPointF> CuboidPoints() {
    return {{100, 100}, {180, 100}, {180, 180}, {100, 180},
            {120, 80},  {200, 80},  {200, 160}, {120, 160}};
}
}  // namespace cloudViewer::benchmarks::annotation
