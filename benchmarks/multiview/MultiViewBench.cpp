// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <ecvPointCloud.h>
#include <ecvViewLayoutProxy.h>
#include <ecvViewManager.h>
#include <vtkCamera.h>
#include <vtkCellArray.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkRenderer.h>

#include <QApplication>
#include <QElapsedTimer>
#include <QFrame>
#include <QJsonDocument>
#include <QMainWindow>
#include <QSettings>
#include <QTabWidget>
#include <QTemporaryDir>
#include <QThread>
#include <QVBoxLayout>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "Tools/SelectionTools/cvSelectionHighlighter.h"
#include "Tools/SelectionTools/cvSelectionPipeline.h"
#include "Visualization/VtkCameraLink.h"
#include "Visualization/VtkDisplayTools.h"
#include "Visualization/VtkVis.h"
#include "Visualization/vtkGLView.h"
#include "benchmark_utilities/BenchmarkMetrics.h"
#include "ecvMultiViewWidget.h"
#include "ecvTabbedMultiViewWidget.h"

namespace cloudViewer::benchmarks::multiview {
namespace {
void Require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void Pump() {
    QApplication::processEvents();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QApplication::processEvents();
}
struct LayoutFixture {
    ccHObject root{"multiview benchmark"};
    ccHObject* previousRoot = ecvViewManager::instance().globalDBRoot();
    QTemporaryDir settings;
    QMainWindow window;
    ecvTabbedMultiViewWidget* tabbed = nullptr;
    ecvMultiViewWidget* layout = nullptr;
    std::vector<vtkGLView*> views;
    LayoutFixture() {
        Require(settings.isValid(), "Cannot isolate layout settings");
        QCoreApplication::setOrganizationName("CloudViewerBenchmarks");
        QCoreApplication::setApplicationName("MultiView");
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           settings.path());
        auto& manager = ecvViewManager::instance();
        manager.initDisplayTools(new Visualization::VtkDisplayTools(), &window,
                                 false);
        tabbed = new ecvTabbedMultiViewWidget(&window);
        tabbed->setViewFactory(
                [this] { return vtkGLView::Create(&window, false, false); });
        tabbed->setFrameFactory(
                [](QWidget* widget, const QString&) -> QWidget* {
                    auto* frame = new QFrame;
                    auto* box = new QVBoxLayout(frame);
                    box->setContentsMargins(0, 0, 0, 0);
                    box->addWidget(widget);
                    return frame;
                });
        QObject::connect(tabbed, &ecvTabbedMultiViewWidget::viewClosing,
                         [](ecvGenericGLDisplay* view) {
                             ecvViewManager::instance().unregisterView(view);
                         });
        window.setCentralWidget(tabbed);
        window.resize(1200, 800);
        window.show();
        auto* first = vtkGLView::Create(&window, false, false);
        Require(first != nullptr, "Cannot create primary render view");
        tabbed->createTabWithView(first);
        layout = tabbed->currentMultiView();
        Require(layout && layout->layoutManager(), "Cannot create view layout");
        manager.registerLayout(layout->layoutManager());
        manager.setActiveView(first);
        views.push_back(first);
        auto* cloud = new ccPointCloud("shared benchmark cloud");
        Require(cloud->reserve(20000), "Cannot allocate shared scene");
        for (int i = 0; i < 20000; ++i)
            cloud->addPoint(CCVector3((i % 100) * .1f, ((i / 100) % 100) * .1f,
                                      (i / 10000) * .2f));
        cloud->setVisible(true);
        root.addChild(cloud);
        first->setSceneDB(&root);
        WaitReady();
        InitializeView(first);
    }
    ~LayoutFixture() {
        Visualization::VtkCameraLink::instance().clear();
        auto& manager = ecvViewManager::instance();
        for (auto* view : views) {
            view->setSceneDB(nullptr);
            manager.unregisterView(view);
        }
        if (layout) manager.unregisterLayout(layout->layoutManager());
        delete window.takeCentralWidget();
        Pump();
        manager.releaseDisplayTools();
        manager.setGlobalDBRoot(previousRoot);
    }
    static vtkRenderWindow* RenderWindow(vtkGLView* view) {
        return view->getVisualizer3D()->getRenderWindow();
    }
    static vtkCamera* Camera(vtkGLView* view) {
        return view->getVisualizer3D()->getCurrentRenderer()->GetActiveCamera();
    }
    void WaitReady() {
        QElapsedTimer timeout;
        timeout.start();
        while (true) {
            Pump();
            bool ready = true;
            for (auto* view : views) {
                auto* rw = vtkGenericOpenGLRenderWindow::SafeDownCast(
                        RenderWindow(view));
                ready &= rw && rw->GetReadyForRendering() &&
                         rw->GetSize()[0] > 0 && rw->GetSize()[1] > 0;
            }
            if (ready) return;
            Require(timeout.elapsed() < 10000,
                    "Render views did not become ready");
            QThread::msleep(1);
        }
    }
    void InitializeView(vtkGLView* view) {
        view->redraw(false, true);
        view->getVisualizer3D()->getCurrentRenderer()->ResetCamera();
        RenderWindow(view)->Render();
        RenderWindow(view)->WaitForCompletion();
    }
    void SplitTo(int count) {
        while (int(views.size()) < count) {
            const int n = views.size();
            auto* frame = views.back()->asWidget()->parentWidget();
            if (n % 2)
                layout->onSplitHorizontal(frame);
            else
                layout->onSplitVertical(frame);
            Pump();
            auto* view = vtkGLView::Create(&window, false, false);
            Require(view != nullptr, "Cannot create split render view");
            const int location = (1 << (n + 1)) - 2;
            Require(layout->layoutManager()->assignView(location, view),
                    "Cannot assign split view");
            views.push_back(view);
            view->setSceneDB(&root);
            WaitReady();
            InitializeView(view);
        }
        Require(layout->layoutManager()->viewCount() == count,
                "Split view count mismatch");
    }
    void CloseToOne() {
        auto& manager = ecvViewManager::instance();
        manager.setActiveView(views.front());
        while (views.size() > 1) {
            auto* view = views.back();
            views.pop_back();
            view->setSceneDB(nullptr);
            manager.unregisterView(view);
            layout->onCloseView(view->asWidget()->parentWidget());
            Pump();
        }
        Require(layout->layoutManager()->viewCount() == 1 &&
                        manager.viewCount() == 1,
                "Closing split views leaked registered views");
        WaitReady();
    }
    void RenderAll() {
        for (auto* view : views) {
            RenderWindow(view)->Render();
            RenderWindow(view)->WaitForCompletion();
        }
    }
};
enum class Operation { Split, Render, CameraLink, Selection, Save };
void MeasureLayout(benchmark::State& state, Operation operation) {
    try {
        LayoutFixture fixture;
        const int count = state.range(0);
        if (operation != Operation::Split) fixture.SplitTo(count);
        auto& links = Visualization::VtkCameraLink::instance();
        if (operation == Operation::CameraLink) {
            for (auto* view : fixture.views)
                links.registerView(view->getVisualizer3D());
            links.linkAll();
            Require(links.linkCount() > 0, "No camera links created");
        }
        vtkNew<vtkPolyData> poly;
        vtkNew<vtkPoints> points;
        vtkNew<vtkCellArray> vertices;
        cvSelectionData selection;
        std::vector<std::unique_ptr<cvSelectionHighlighter>> highlighters;
        if (operation == Operation::Selection) {
            QVector<qint64> ids;
            for (vtkIdType i = 0; i < 20000; ++i) {
                points->InsertNextPoint((i % 100) * .1, ((i / 100) % 100) * .1,
                                        i / 10000.0);
                vertices->InsertNextCell(1, &i);
                if (i < 2000) ids.append(i);
            }
            poly->SetPoints(points);
            poly->SetVerts(vertices);
            for (auto* view : fixture.views) {
                auto* vis = view->getVisualizer3D();
                Require(vis->addPointCloud(poly, "selection-source"),
                        "Cannot add selection source");
                auto highlighter = std::make_unique<cvSelectionHighlighter>();
                highlighter->setVisualizer(vis);
                highlighters.push_back(std::move(highlighter));
            }
            selection = cvSelectionData(ids, cvSelectionData::POINTS);
            cvActorSelectionInfo info;
            info.actor = fixture.views[0]->getVisualizer3D()->getActorById(
                    "selection-source");
            info.polyData = poly;
            info.sourceId = "selection-source";
            info.sourceIds = ids;
            info.selectedIds = ids;
            selection.addActorInfo(info);
        }
        std::vector<double> samples;
        for (auto _ : state) {
            const auto start = Clock::now();
            if (operation == Operation::Split) {
                fixture.SplitTo(count);
                fixture.RenderAll();
                fixture.CloseToOne();
            } else if (operation == Operation::Save) {
                const auto saved = fixture.tabbed->saveLayoutState();
                const auto bytes =
                        QJsonDocument(saved).toJson(QJsonDocument::Compact);
                const auto parsed = QJsonDocument::fromJson(bytes);
                Require(parsed.isObject() && parsed.object() == saved,
                        "Layout serialization round-trip failed");
                Require(fixture.layout->layoutManager()->setSplitFraction(0,
                                                                          0.25),
                        "Layout mutation failed");
                Require(fixture.tabbed->restoreLayoutState(parsed.object()),
                        "Layout restoration failed");
                Require(fixture.layout->layoutManager()->viewCount() == count &&
                                ecvViewManager::instance().viewCount() ==
                                        count &&
                                fixture.tabbed->saveLayoutState() == saved,
                        "Restored layout differs from saved state");
                benchmark::DoNotOptimize(parsed);
            } else {
                if (operation == Operation::Selection) {
                    for (size_t i = 0; i < fixture.views.size(); ++i) {
                        auto resolved =
                                cvSelectionPipeline::resolveSelectionForView(
                                        selection,
                                        fixture.views[i]->getVisualizer3D());
                        Require(resolved.ids().size() == 2000 &&
                                        highlighters[i]->highlightSelection(
                                                resolved),
                                "Cross-view selection highlighting failed");
                    }
                } else {
                    LayoutFixture::Camera(fixture.views[0])->Azimuth(1.0);
                }
                fixture.RenderAll();
                if (operation == Operation::CameraLink) {
                    auto* source = LayoutFixture::Camera(fixture.views[0]);
                    for (auto* view : fixture.views) {
                        auto* camera = LayoutFixture::Camera(view);
                        for (int i = 0; i < 3; ++i)
                            Require(std::abs(source->GetPosition()[i] -
                                             camera->GetPosition()[i]) < 1e-6 &&
                                            std::abs(
                                                    source->GetFocalPoint()[i] -
                                                    camera->GetFocalPoint()
                                                            [i]) < 1e-6,
                                    "Linked camera position or focal point "
                                    "diverged");
                    }
                }
            }
            samples.push_back(Milliseconds(start));
        }
        for (auto& highlighter : highlighters)
            highlighter->prepareForShutdown();
        state.counters["views"] = count;
        RecordSamples(state, samples, count);
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
    }
}
void BM_MultiView_SplitAndClose(benchmark::State& state) {
    MeasureLayout(state, Operation::Split);
}
void BM_MultiView_SynchronizedRender(benchmark::State& state) {
    MeasureLayout(state, Operation::Render);
}
void BM_MultiView_CameraLinkSync(benchmark::State& state) {
    MeasureLayout(state, Operation::CameraLink);
}
void BM_MultiView_CrossViewSelectionSync(benchmark::State& state) {
    MeasureLayout(state, Operation::Selection);
}
void BM_MultiView_LayoutSaveRestore(benchmark::State& state) {
    MeasureLayout(state, Operation::Save);
}
BENCHMARK(BM_MultiView_SplitAndClose)->Arg(2)->Arg(4)->UseRealTime();
BENCHMARK(BM_MultiView_SynchronizedRender)
        ->Arg(1)
        ->Arg(2)
        ->Arg(4)
        ->UseRealTime();
BENCHMARK(BM_MultiView_CameraLinkSync)->Arg(2)->Arg(4)->UseRealTime();
BENCHMARK(BM_MultiView_CrossViewSelectionSync)->Arg(2)->Arg(4)->UseRealTime();
BENCHMARK(BM_MultiView_LayoutSaveRestore)->Arg(4)->UseRealTime();
}  // namespace
}  // namespace cloudViewer::benchmarks::multiview
