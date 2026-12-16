// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QJsonDocument>

#include "AnnotationCuboid.h"
#include "AnnotationExporter.h"
#include "AnnotationImporter.h"
#include "AnnotationMask.h"
#include "BenchmarkFixtures.h"
#include "MaskPolygon.h"

namespace cloudViewer::benchmarks::annotation {
namespace {
void BM_Annotation2D_MaskPolygonExtract(benchmark::State& state) {
    const int side = state.range(0);
    std::vector<uint8_t> mask(side * side, 0);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            if (x % 100 > 10 && x % 100 < 75 && y % 100 > 10 && y % 100 < 75)
                mask[y * side + x] = 1;
    Measure(state, side * side, [&] {
        auto polygons =
                refinedMaskPolygons(mask.data(), side, side, side, .001);
        Require(!polygons.isEmpty(), "No mask polygons extracted");
        for (const auto& polygon : polygons) {
            auto simplified = simplifyMaskPolygon(polygon, .001);
            benchmark::DoNotOptimize(simplified);
        }
    });
}
void BM_Annotation2D_ConvertMask(benchmark::State& state) {
    const auto document = MakeDocument(50, state.range(0));
    Measure(state, 50, [&] {
        auto result = convertMask(document, ColorMap());
        Require(result.error.isEmpty() && !result.image.isNull(),
                "Mask conversion failed");
        benchmark::DoNotOptimize(result);
    });
}
void BM_Annotation2D_ImportMask(benchmark::State& state) {
    const int side = state.range(0);
    const auto mask = convertMask(MakeDocument(50, side), ColorMap()).image;
    Measure(state, side * side, [&] {
        auto result =
                importMask(mask, ColorMap(), "benchmark.png", mask.size());
        Require(result.error.isEmpty() && result.count > 0,
                "Mask import failed");
        benchmark::DoNotOptimize(result);
    });
}
void BM_Annotation2D_ExportImportYolo(benchmark::State& state) {
    const int count = state.range(0);
    const auto document = MakeDocument(count);
    const QStringList classes{"car", "person"};
    Measure(state, count, [&] {
        const auto exported =
                convertYolo(document, classes, YoloFormat::Segments);
        const auto imported =
                importYolo(exported.text, classes, YoloFormat::Segments,
                           "benchmark.png", QSize(1024, 1024));
        Require(exported.error.isEmpty() && imported.error.isEmpty() &&
                        exported.count == count && imported.count == count,
                "YOLO round-trip failed");
        benchmark::DoNotOptimize(imported);
    });
}
void BM_Annotation2D_ExportImportCoco(benchmark::State& state) {
    const int count = state.range(0);
    QVector<CocoImage> images;
    for (int i = 0; i < count; ++i)
        images.append({QString("image-%1.png").arg(i), MakeDocument(20)});
    Measure(state, count * 20, [&] {
        const auto exported = convertCoco(images, {"car", "person"}, true);
        const auto imported = importCoco(
                QJsonDocument(exported.document).toJson(QJsonDocument::Compact),
                CocoFormat::Segments);
        Require(exported.error.isEmpty() && imported.error.isEmpty() &&
                        imported.count == count * 20,
                "COCO round-trip failed");
        benchmark::DoNotOptimize(imported);
    });
}
void BM_Annotation2D_CuboidGeometry(benchmark::State& state) {
    Measure(state, state.range(0), [&] {
        for (int i = 0; i < state.range(0); ++i) {
            auto points = CuboidPoints();
            auto face = annotationCuboid::hitFace(points, QPointF(190, 120));
            auto control =
                    annotationCuboid::nearestControl(points, points[0], 5);
            Require(face != annotationCuboid::Face::None && control >= 0,
                    "Cuboid hit test failed");
            Require(annotationCuboid::moveControl(points, control,
                                                  points[0] + QPointF(1, 1), 1),
                    "Cuboid control did not move");
            Require(annotationCuboid::moveFace(points, face, QPointF(1, 1), 1),
                    "Cuboid face did not move");
            benchmark::DoNotOptimize(points);
        }
    });
}
BENCHMARK(BM_Annotation2D_MaskPolygonExtract)
        ->Arg(512)
        ->Arg(1024)
        ->UseRealTime();
BENCHMARK(BM_Annotation2D_ConvertMask)->Arg(512)->Arg(1024)->UseRealTime();
BENCHMARK(BM_Annotation2D_ImportMask)->Arg(512)->Arg(1024)->UseRealTime();
BENCHMARK(BM_Annotation2D_ExportImportYolo)->Arg(200)->Arg(1000)->UseRealTime();
BENCHMARK(BM_Annotation2D_ExportImportCoco)->Arg(50)->Arg(200)->UseRealTime();
BENCHMARK(BM_Annotation2D_CuboidGeometry)->Arg(200)->Arg(1000)->UseRealTime();
}  // namespace
}  // namespace cloudViewer::benchmarks::annotation
