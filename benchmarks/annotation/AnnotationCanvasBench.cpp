// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QApplication>
#include <QMouseEvent>
#include <QPixmap>

#include "AnnotationCanvas.h"
#include "BenchmarkFixtures.h"

namespace cloudViewer::benchmarks::annotation {
namespace {
void MeasureCanvas(benchmark::State& state, bool hover) {
    AnnotationCanvas canvas;
    canvas.resize(1280, 720);
    QImage image(1920, 1080, QImage::Format_RGB32);
    image.fill(QColor(35, 40, 45));
    canvas.setImage(image);
    QVector<AnnotationShape> shapes;
    for (int i = 0; i < state.range(0); ++i) {
        AnnotationShape shape;
        shape.label = QString("class-%1").arg(i % 5);
        const QPointF origin(20 + (i % 40) * 45, 20 + ((i / 40) % 23) * 43);
        if (i % 3 == 0) {
            shape.type = "rectangle";
            shape.points = {origin, origin + QPointF(30, 25)};
        } else if (i % 3 == 1) {
            shape.type = "polygon";
            shape.points = {origin, origin + QPointF(30, 0),
                            origin + QPointF(35, 20), origin + QPointF(5, 30)};
        } else {
            shape.type = "cuboid";
            shape.points = CuboidPoints();
            for (auto& p : shape.points) p += origin - QPointF(100, 100);
        }
        shapes.append(shape);
    }
    canvas.setShapes(shapes);
    canvas.show();
    QApplication::processEvents();
    QPixmap pixmap(1280, 720);
    canvas.render(&pixmap);
    int index = 0;
    Measure(state, shapes.size(), [&] {
        if (hover) {
            // Keep the image centered; default pan is zero after setImage.
            const double scale = .6 + .05 * (index % 3);
            canvas.setZoomFactor(scale);
            const auto origin = shapes[index % shapes.size()].points[0];
            const QPointF center =
                    (origin + QPointF(15, 12.5) - QPointF(960, 540)) * scale +
                    QPointF(640, 360);
            QMouseEvent event(QEvent::MouseMove, center, Qt::NoButton,
                              Qt::NoButton, Qt::NoModifier);
            QApplication::sendEvent(&canvas, &event);
            ++index;
        }
        canvas.render(&pixmap);
        benchmark::ClobberMemory();
    });
}
void BM_AnnotationCanvas_PaintShapes(benchmark::State& state) {
    MeasureCanvas(state, false);
}
void BM_AnnotationCanvas_ZoomAndHover(benchmark::State& state) {
    MeasureCanvas(state, true);
}
BENCHMARK(BM_AnnotationCanvas_PaintShapes)->Arg(200)->Arg(1000)->UseRealTime();
BENCHMARK(BM_AnnotationCanvas_ZoomAndHover)->Arg(500)->Arg(2000)->UseRealTime();
}  // namespace
}  // namespace cloudViewer::benchmarks::annotation
