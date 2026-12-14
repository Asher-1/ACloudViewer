// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QTemporaryDir>

#include "BenchmarkFixtures.h"
#include "PointCloudCuboid.h"

namespace cloudViewer::benchmarks::annotation {
namespace {
QVector<PointCloudCuboid> MakeBoxes(int count) {
    QVector<PointCloudCuboid> boxes;
    for (int i = 0; i < count; ++i) {
        PointCloudCuboid box;
        box.id = i + 1;
        box.center = {{double(i % 25), double(i / 25), 0}};
        boxes.append(box);
    }
    return boxes;
}
void BM_Annotation3D_CuboidContainsAndFit(benchmark::State& state) {
    QVector<QVector4D> points;
    for (int i = 0; i < state.range(0); ++i)
        points.append(QVector4D((i % 100) * .02f - 1,
                                ((i / 100) % 100) * .01f - .5f, (i % 7) * .05f,
                                1));
    const PointCloudCuboid box;
    Measure(state, points.size(), [&] {
        int contained = 0;
        for (const auto& p : points)
            contained += box.contains({{p.x(), p.y(), p.z()}});
        PointCloudCuboid fitted;
        Require(box.fitted(points, &fitted) && contained > 0,
                "Cuboid fit failed");
        benchmark::DoNotOptimize(fitted);
        benchmark::DoNotOptimize(contained);
    });
}
void BM_Annotation3D_CuboidMeshBuild(benchmark::State& state) {
    const auto boxes = MakeBoxes(state.range(0));
    Measure(state, boxes.size(), [&] {
        PointCloudCuboidMesh mesh;
        Require(pointCloudCuboidMesh(boxes, boxes.front().id, {}, nullptr,
                                     false, &mesh) &&
                        mesh.faceVertices > 0,
                "Cuboid mesh generation failed");
        benchmark::DoNotOptimize(mesh);
    });
}
void BM_Annotation3D_CuboidSaveLoad(benchmark::State& state) {
    const auto boxes = MakeBoxes(state.range(0));
    QTemporaryDir directory;
    if (!directory.isValid()) {
        state.SkipWithError("Cannot create annotation directory");
        return;
    }
    const QString path = directory.filePath("cloud.cuboids.json");
    Measure(state, boxes.size(), [&] {
        QString error;
        QVector<PointCloudCuboid> loaded;
        Require(savePointCloudCuboids(path, "cloud.pcd", boxes, &error) &&
                        loadPointCloudCuboids(path, "cloud.pcd", &loaded,
                                              &error) &&
                        loaded == boxes,
                "Cuboid file round-trip failed");
    });
}
BENCHMARK(BM_Annotation3D_CuboidContainsAndFit)
        ->Arg(10000)
        ->Arg(50000)
        ->UseRealTime();
BENCHMARK(BM_Annotation3D_CuboidMeshBuild)->Arg(50)->Arg(250)->UseRealTime();
BENCHMARK(BM_Annotation3D_CuboidSaveLoad)->Arg(50)->Arg(250)->UseRealTime();
}  // namespace
}  // namespace cloudViewer::benchmarks::annotation
