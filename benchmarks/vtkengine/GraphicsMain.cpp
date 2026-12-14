// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QVTKOpenGLNativeWidget.h>
#include <benchmark/benchmark.h>

#include <QApplication>
#include <QSurfaceFormat>
#include <QSysInfo>
#include <charconv>
#include <iostream>
#include <string>

namespace cloudViewer::benchmarks::vtkengine {
int FacetCount = 200;
}

int main(int argc, char** argv) {
    using namespace cloudViewer::benchmarks::vtkengine;
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        std::string token(argv[i]);
        if (token.rfind("--vtk-facets=", 0) == 0) {
            const auto value = token.substr(13);
            const auto parsed = std::from_chars(
                    value.data(), value.data() + value.size(), FacetCount);
            if (parsed.ec != std::errc{} ||
                parsed.ptr != value.data() + value.size() || FacetCount <= 0) {
                std::cerr << "--vtk-facets requires a positive integer\n";
                return 1;
            }
        } else {
            argv[kept++] = argv[i];
        }
    }
    argc = kept;
    argv[argc] = nullptr;
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    QApplication app(argc, argv);
    benchmark::AddCustomContext("host",
                                QSysInfo::machineHostName().toStdString());
    benchmark::AddCustomContext("suite", "vtkengine");
    benchmark::AddCustomContext("mode", "graphics");
    benchmark::AddCustomContext("facets", std::to_string(FacetCount));
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
