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

#include "MainWindow.h"

MainWindow* MainWindow::TheInstance() { return nullptr; }
void MainWindow::copyPrimaryViewConfig(vtkGLView*, vtkGLView*) {}
void MainWindow::rebindToolsToActiveView(ecvGenericGLDisplay*) {}
ccHObject* MainWindow::dbRootObject() { return nullptr; }

int main(int argc, char** argv) {
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    QApplication app(argc, argv);
    benchmark::AddCustomContext("host",
                                QSysInfo::machineHostName().toStdString());
    benchmark::AddCustomContext("suite", "multiview");
    benchmark::AddCustomContext("mode", "graphics");
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
