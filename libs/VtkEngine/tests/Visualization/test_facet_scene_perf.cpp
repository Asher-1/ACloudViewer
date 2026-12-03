// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Controlled performance instrument for large facet scenes (the reported
/// 1142-facet interaction stall). It separates the cost of a completed render
/// frame (CPU wall time, including driver/GPU waits) from the full DB-tree
/// traversal redraw (what selection / property edits drive), so an
/// optimization can be attributed to the right stage with A/B evidence.
///
/// Heavy: skipped unless CLOUDVIEWER_TEST_RUN_HEAVY=1. Facet count comes from
/// ACV_PERF_FACETS (default 1000). Diagnostics (ACV_DIAGNOSTICS=1) print the
/// per-stage selfProbe / hideShow attribution inside each redraw.
///
/// Owner: CV_db ccFacet scene traversal, exercised through vtkGLView.

#include <CVLog.h>
#include <QVTKOpenGLNativeWidget.h>
#include <ecv2DLabel.h>
#include <ecvFacet.h>
#include <ecvHObject.h>
#include <ecvMesh.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvViewManager.h>
#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkCallbackCommand.h>
#include <vtkCamera.h>
#include <vtkCellPicker.h>
#include <vtkCommand.h>
#include <vtkDoubleArray.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkGlyph3DMapper.h>
#include <vtkHardwareSelector.h>
#include <vtkIdTypeArray.h>
#include <vtkImageData.h>
#include <vtkInformation.h>
#include <vtkMath.h>
#include <vtkMatrix4x4.h>
#include <vtkNew.h>
#include <vtkPlaneSource.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSelection.h>
#include <vtkSelectionNode.h>
#include <vtkShaderProperty.h>
#include <vtkUnsignedCharArray.h>
#include <vtkVersion.h>
#include <vtkWindowToImageFilter.h>

#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QImage>
#include <QMainWindow>
#include <QOpenGLContext>
#include <QOpenGLFunctions>
#include <QSurfaceFormat>
#include <QThread>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "CompositeBlockRegistry.h"
#include "VTKExtensions/InteractionStyle/vtkCustomInteractorStyle.h"
#include "Visualization/VtkDisplayTools.h"
#include "Visualization/vtkGLView.h"

namespace {

class PerfLog : public CVLog {
public:
    void logMessage(const QString& message, int) override {
        std::fprintf(stderr, "%s\n", qPrintable(message));
    }
};

struct ViewFixture {
    QMainWindow window;
    ccHObject* previousRoot = ecvViewManager::instance().globalDBRoot();
    std::unique_ptr<vtkGLView> view;
    ViewFixture() {
        ecvViewManager::instance().initDisplayTools(
                new Visualization::VtkDisplayTools(), &window, false);
        view.reset(vtkGLView::Create(&window, false, false));
    }
    ~ViewFixture() {
        view.reset();
        ecvViewManager::instance().releaseDisplayTools();
        ecvViewManager::instance().setGlobalDBRoot(previousRoot);
    }
};

ccFacet* MakeFacet(const CCVector3& center,
                   const CCVector3& normal,
                   ccPointCloud& cloud) {
    CCVector3 u = normal.cross(CCVector3(1, 0, 0));
    if (u.norm() < 1e-6f) u = normal.cross(CCVector3(0, 1, 0));
    u.normalize();
    CCVector3 v = normal.cross(u);
    cloud.reserve(4);
    cloud.addPoint(center + u + v);
    cloud.addPoint(center + u - v);
    cloud.addPoint(center - u - v);
    cloud.addPoint(center - u + v);
    ccFacet* facet = ccFacet::Create(&cloud);
    if (facet) {
        facet->showNormalVector(true);
        facet->setVisible(true);
        facet->setEnabled(true);
    }
    return facet;
}

void PrintQuantiles(const char* stage, std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    std::printf("[facet-perf] stage=%s samples=20 p50=%.3fms p95=%.3fms", stage,
                (samples[9] + samples[10]) / 2.0, samples[18]);
}

void Measure(const char* stage,
             const std::function<void()>& fn,
             vtkRenderWindow* window = nullptr,
             int expectedFrames = 1) {
    int frames = 0;
    vtkNew<vtkCallbackCommand> counter;
    counter->SetClientData(&frames);
    counter->SetCallback([](vtkObject*, unsigned long, void* data, void*) {
        ++*static_cast<int*>(data);
    });
    const auto observer =
            window ? window->AddObserver(vtkCommand::EndEvent, counter) : 0;
    std::vector<double> samples;
    for (int i = 0; i < 20; ++i) {
        const int framesBefore = frames;
        QElapsedTimer timer;
        timer.start();
        fn();
        samples.push_back(double(timer.nsecsElapsed()) / 1e6);
        if (window) EXPECT_EQ(frames - framesBefore, expectedFrames) << stage;
    }
    if (window) window->RemoveObserver(observer);
    PrintQuantiles(stage, samples);
    if (window) std::printf(" frames=%d", frames);
    std::printf("\n");
    std::fflush(stdout);
}

std::vector<unsigned char> Capture(vtkRenderWindow* window) {
    vtkNew<vtkWindowToImageFilter> capture;
    capture->SetInput(window);
    capture->SetInputBufferTypeToRGB();
    capture->ReadFrontBufferOff();
    capture->ShouldRerenderOff();
    capture->Update();
    auto* data = static_cast<unsigned char*>(
            capture->GetOutput()->GetScalarPointer());
    return {data, data + 3 * capture->GetOutput()->GetNumberOfPoints()};
}

void SaveCapture(const std::vector<unsigned char>& pixels,
                 vtkRenderWindow* window,
                 const QString& label) {
    const QString directory = qEnvironmentVariable("ACV_PERF_OUTPUT");
    if (directory.isEmpty()) return;
    QDir().mkpath(directory);
    QImage image(pixels.data(), window->GetSize()[0], window->GetSize()[1],
                 QImage::Format_RGB888);
    EXPECT_TRUE(
            image.mirrored().save(QDir(directory).filePath(label + ".png")));
}

// Mapper-only experiments over this synthetic scene's existing geometry.
// They do not change DB owners or exercise application picking/property edits.
void CompareBatches(Visualization::VtkVis* vis, ccHObject& root) {
    auto* ren = vis->getCurrentRenderer();
    vtkRenderWindow* window = vis->getRenderWindow();
    vtkNew<vtkCamera> camera;
    camera->DeepCopy(ren->GetActiveCamera());
    std::set<vtkActor*> facetSurfaces;
    for (unsigned i = 0; i < root.getChildrenNumber(); ++i) {
        if (!root.getChild(i)->isA(CV_TYPES::FACET)) continue;
        auto* facet = static_cast<ccFacet*>(root.getChild(i));
        facetSurfaces.insert(vis->getActorById(
                facet->getPolygon()->getViewId().toStdString()));
        facetSurfaces.insert(vis->getActorById(
                facet->getContour()->getViewId().toStdString()));
    }
    std::vector<vtkSmartPointer<vtkActor>> originals;
    auto* actors = ren->GetActors();
    actors->InitTraversal();
    while (auto* actor = actors->GetNextActor()) {
        auto* data =
                actor->GetMapper()
                        ? vtkPolyData::SafeDownCast(
                                  actor->GetMapper()->GetInputDataObject(0, 0))
                        : nullptr;
        if (actor->GetVisibility() && data &&
            (actor->GetUserTransform() || facetSurfaces.count(actor)))
            originals.emplace_back(actor);
    }
    if (originals.empty()) return;
    // This experiment compares opaque mapper submissions. Normalize the
    // renderer properties explicitly: scene appearance initialization can
    // override the entity's opacity before the first draw.
    for (const auto& actor : originals) {
        actor->GetProperty()->SetOpacity(1.0);
        actor->ForceOpaqueOn();
        actor->ForceTranslucentOff();
    }
    window->Render();
    const auto reference = Capture(window);
    SaveCapture(reference, window, "reference");
    VtkRendering::CompositeBlockRegistry composite;
    std::map<vtkPolyData*, std::vector<vtkActor*>> templates;
    std::vector<vtkActor*> surfaces;
    for (size_t i = 0; i < originals.size(); ++i) {
        auto* actor = originals[i].GetPointer();
        auto* data = vtkPolyData::SafeDownCast(
                actor->GetMapper()->GetInputDataObject(0, 0));
        ASSERT_EQ(nullptr, actor->GetBackfaceProperty());
        if (actor->GetUserTransform()) {
            ASSERT_EQ(0, actor->GetShaderProperty()
                                 ->GetNumberOfShaderReplacements());
            templates[data].push_back(actor);
        } else {
            surfaces.push_back(actor);
            const std::string group =
                    data->GetNumberOfLines() ? "contours" : "faces";
            auto* batch = composite.ensureGroup(group);
            batch->GetProperty()->DeepCopy(actor->GetProperty());
            batch->SetShaderProperty(actor->GetShaderProperty());
            batch->SetForceOpaque(actor->GetForceOpaque());
            batch->SetForceTranslucent(actor->GetForceTranslucent());
            // Copy mapper state without replacing the registry's input.
            batch->GetMapper()->vtkMapper::ShallowCopy(actor->GetMapper());
            const auto id = std::to_string(i);
            composite.setLeafBlock(id, group, data);
        }
    }
    std::vector<vtkSmartPointer<vtkActor>> glyphs;
    for (const auto& entry : templates) {
        vtkNew<vtkPolyData> instances;
        vtkNew<vtkPoints> points;
        vtkNew<vtkDoubleArray> rotations;
        rotations->SetName("rotation");
        rotations->SetNumberOfComponents(4);
        vtkNew<vtkDoubleArray> scales;
        scales->SetName("scale");
        scales->SetNumberOfComponents(3);
        vtkNew<vtkIdTypeArray> ids;
        ids->SetName("id");
        vtkNew<vtkUnsignedCharArray> colors;
        colors->SetName("color");
        colors->SetNumberOfComponents(4);
        for (size_t i = 0; i < entry.second.size(); ++i) {
            auto* actor = entry.second[i];
            auto* matrix = actor->GetMatrix();
            double position[3], scale[3], rotation[3][3];
            for (int col = 0; col < 3; ++col) {
                position[col] = matrix->GetElement(col, 3);
                scale[col] = 0;
                for (int row = 0; row < 3; ++row)
                    scale[col] += std::pow(matrix->GetElement(row, col), 2);
                scale[col] = std::sqrt(scale[col]);
                for (int row = 0; row < 3; ++row)
                    rotation[row][col] =
                            matrix->GetElement(row, col) / scale[col];
            }
            double quaternion[4];
            vtkMath::Matrix3x3ToQuaternion(rotation, quaternion);
            points->InsertNextPoint(position);
            rotations->InsertNextTuple(quaternion);
            scales->InsertNextTuple(scale);
            ids->InsertNextValue(static_cast<vtkIdType>(i));
            unsigned char rgba[4] = {0, 0, 0, 255};
            for (int c = 0; c < 3; ++c) {
                // Glyph colors replace BOTH ambient and diffuse. This
                // compatible-style experiment requires them to agree.
                EXPECT_DOUBLE_EQ(actor->GetProperty()->GetAmbientColor()[c],
                                 actor->GetProperty()->GetDiffuseColor()[c]);
                rgba[c] = static_cast<unsigned char>(std::lround(
                        actor->GetProperty()->GetDiffuseColor()[c] * 255));
            }
            colors->InsertNextTypedTuple(rgba);
        }
        instances->SetPoints(points);
        instances->GetPointData()->SetScalars(colors);
        for (vtkDataArray* array : {static_cast<vtkDataArray*>(rotations),
                                    static_cast<vtkDataArray*>(scales),
                                    static_cast<vtkDataArray*>(ids)})
            instances->GetPointData()->AddArray(array);
        vtkNew<vtkGlyph3DMapper> mapper;
        mapper->SetInputData(instances);
        mapper->SetSourceData(entry.first);
        mapper->SetOrientationModeToQuaternion();
        mapper->SetOrientationArray("rotation");
        mapper->SetScaleModeToScaleByVectorComponents();
        mapper->SetScaleArray("scale");
        // ScalarVisibilityOff still uses vtkProperty::GetColor(), the
        // weighted ambient/diffuse/specular composite, as glyph RGB in VTK.
        // Supply compatible ambient/diffuse RGB explicitly; keep specular
        // and other material state on the actor property.
        mapper->SetColorModeToDirectScalars();
        mapper->ScalarVisibilityOn();
        mapper->SetSelectionIdArray("id");
        mapper->UseSelectionIdsOn();
        auto actor = vtkSmartPointer<vtkActor>::New();
        actor->SetMapper(mapper);
        actor->GetProperty()->DeepCopy(entry.second.front()->GetProperty());
        actor->SetForceOpaque(entry.second.front()->GetForceOpaque());
        actor->SetForceTranslucent(entry.second.front()->GetForceTranslucent());
        glyphs.push_back(actor);
    }
    for (bool useComposite : {false, true}) {
        for (bool useGlyph : {false, true}) {
            const auto groups = composite.groupIds();
            if (useComposite) {
                for (auto* actor : surfaces) ren->RemoveActor(actor);
                for (const auto& group : groups)
                    ren->AddActor(composite.groupActor(group));
            }
            if (useGlyph) {
                for (const auto& entry : templates)
                    for (auto* actor : entry.second) ren->RemoveActor(actor);
                for (const auto& actor : glyphs) ren->AddActor(actor);
            }
            ren->GetActiveCamera()->DeepCopy(camera);
            vis->invalidateGeometryBounds();
            for (int i = 0; i < 3; ++i) window->Render();
            const auto candidate = Capture(window);
            SaveCapture(candidate, window,
                        QString("composite-%1-glyph-%2")
                                .arg(useComposite)
                                .arg(useGlyph));
            size_t different = 0;
            for (size_t i = 0; i < reference.size(); ++i)
                different +=
                        std::abs(int(reference[i]) - int(candidate[i])) > 8;
            std::printf(
                    "[facet-batch] composite=%d glyph=%d actors=%d "
                    "imageDiff=%.5f\n",
                    useComposite, useGlyph,
                    ren->GetActors()->GetNumberOfItems(),
                    double(different) / reference.size());
            EXPECT_LT(double(different) / reference.size(), 0.002);
            const auto label = std::string("mapper-composite-") +
                               (useComposite ? "1" : "0") + "-glyph-" +
                               (useGlyph ? "1" : "0");
            Measure(label.c_str(), [&] {
                ren->GetActiveCamera()->Azimuth(1.0);
                window->Render();
                window->WaitForCompletion();
            });
            if (useGlyph) {
                for (const auto& actor : glyphs) ren->RemoveActor(actor);
                for (const auto& entry : templates)
                    for (auto* actor : entry.second) ren->AddActor(actor);
            }
            if (useComposite) {
                for (const auto& group : groups)
                    ren->RemoveActor(composite.groupActor(group));
                for (auto* actor : surfaces) ren->AddActor(actor);
            }
        }
    }
    ren->GetActiveCamera()->DeepCopy(camera);
    vis->invalidateGeometryBounds();
}

void RunScene(bool mapperComparison, bool mixedScene = false) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Heavy perf instrument (CLOUDVIEWER_TEST_RUN_HEAVY=1)";
    if (ecvViewManager::instance().displayTools())
        GTEST_SKIP() << "Requires isolated display tools";

    int n = 1000;
    if (const char* e = std::getenv("ACV_PERF_FACETS")) n = std::atoi(e);
    if (n < 0) n = 0;
    if (mixedScene) n = 0;

    // A view detaches entities in its destructor: the scene must outlive it.
    std::vector<std::unique_ptr<ccPointCloud>> clouds;
    ccHObject root("facet-perf-root");
    root.setVisible(true);
    ViewFixture fixture;
    auto* view = fixture.view.get();
    ASSERT_NE(nullptr, view);

    // A background cloud mimics the source cloud the facets were detected on.
    auto* bigCloud = new ccPointCloud("perf-cloud");
    bigCloud->setVisible(true);
    bigCloud->reserve(50000);
    for (int i = 0; i < 50000; ++i) {
        bigCloud->addPoint(CCVector3((i % 100) * 0.1f, ((i / 100) % 100) * 0.1f,
                                     (i / 10000) * 0.1f));
    }
    root.addChild(bigCloud);

    std::vector<ccMesh*> meshes;
    if (mixedScene) {
        auto* mixed = new ccHObject("mixed mesh and point-cloud group");
        root.addChild(mixed);
        for (int i = 0; i < 7; ++i) {
            auto* vertices = new ccPointCloud("triangle vertices");
            vertices->setEnabled(false);
            vertices->setVisible(false);
            ASSERT_TRUE(vertices->reserve(3));
            const float x = static_cast<float>(i);
            vertices->addPoint(CCVector3(x, 0, 1));
            vertices->addPoint(CCVector3(x + 0.5f, 0, 1));
            vertices->addPoint(CCVector3(x, 0.5f, 1));
            auto* mesh = new ccMesh(vertices);
            mesh->addChild(vertices);
            ASSERT_TRUE(mesh->reserve(1));
            mesh->addTriangle(0, 1, 2);
            mesh->setVisible(true);
            mixed->addChild(mesh);
            meshes.push_back(mesh);
        }
        for (int i = 0; i < 32; ++i) {
            auto* group = new ccHObject("point-cloud group");
            mixed->addChild(group);
            for (int j = 0; j < 64; ++j) {
                auto* cloud = new ccPointCloud("hidden point cloud");
                ASSERT_TRUE(cloud->reserve(1));
                cloud->addPoint(CCVector3(i, j, 0));
                cloud->setEnabled(false);
                cloud->setVisible(false);
                group->addChild(cloud);
            }
        }
    }

    clouds.reserve(n);
    const int side = static_cast<int>(std::ceil(std::sqrt(double(n))));
    for (int i = 0; i < n; ++i) {
        clouds.emplace_back(new ccPointCloud("facet-src"));
        const float x = (i % side) * 0.5f;
        const float y = ((i / side) % side) * 0.5f;
        CCVector3 normal(0.1f * (i % 7), 0.2f * (i % 5), 1.0f);
        normal.normalize();
        ccFacet* facet = MakeFacet(CCVector3(x, y, 0), normal, *clouds.back());
        ASSERT_NE(nullptr, facet);
        root.addChild(facet);
    }

    view->setSceneDB(&root);
    ecvViewManager::instance().setActiveView(view);
    fixture.window.setCentralWidget(view->asWidget());
    if (!qEnvironmentVariableIsSet("ACV_PERF_SHOW_WINDOW")) {
        fixture.window.setAttribute(Qt::WA_ShowWithoutActivating);
        fixture.window.setWindowFlag(Qt::WindowTransparentForInput);
        fixture.window.setWindowOpacity(0);
    }
    view->asWidget()->show();
    fixture.window.resize(960, 720);
    fixture.window.show();

    auto* vis = view->getVisualizer3D();
    ASSERT_NE(nullptr, vis);
    vtkRenderer* ren = vis->getCurrentRenderer();
    vtkRenderWindow* rw = vis->getRenderWindow();
    ASSERT_NE(nullptr, ren);
    ASSERT_NE(nullptr, rw);
    auto* glWindow = vtkGenericOpenGLRenderWindow::SafeDownCast(rw);
    ASSERT_NE(nullptr, glWindow);
    QElapsedTimer readyTimer;
    readyTimer.start();
    while (!glWindow->GetReadyForRendering() && readyTimer.elapsed() < 10000) {
        QApplication::processEvents();
        QThread::msleep(1);
    }
    ASSERT_TRUE(glWindow->GetReadyForRendering());
    ASSERT_GT(rw->GetSize()[0], 0);
    ASSERT_GT(rw->GetSize()[1], 0);
    auto* widget = qobject_cast<QVTKOpenGLNativeWidget*>(view->asWidget());
    ASSERT_NE(nullptr, widget);
    widget->makeCurrent();
    auto* gl = widget->context()->functions();
    std::printf("[facet-perf] Qt=%s VTK=%s GL=%s size=%dx%d dpr=%.2f\n",
                qVersion(), vtkVersion::GetVTKVersion(),
                reinterpret_cast<const char*>(gl->glGetString(GL_RENDERER)),
                rw->GetSize()[0], rw->GetSize()[1],
                widget->devicePixelRatioF());

    // Warm up: build all actors / polydata, then fit the camera so every
    // instance is inside the frustum (worst-case render load).
    view->redraw(false, true);
    ren->ResetCamera();
    view->redraw(false, true);
    rw->Render();
    QApplication::processEvents();

    // Prove geometry reached the framebuffer, rather than timing an early
    // return or only the background/Qt overlays. Capture outside timing.
    std::vector<std::pair<vtkActor*, int>> visibility;
    auto* geometryActors = ren->GetActors();
    geometryActors->InitTraversal();
    while (auto* actor = geometryActors->GetNextActor()) {
        visibility.emplace_back(actor, actor->GetVisibility());
        actor->VisibilityOff();
    }
    rw->Render();
    const auto empty = Capture(rw);
    for (const auto& entry : visibility)
        entry.first->SetVisibility(entry.second);
    rw->Render();
    const auto filled = Capture(rw);
    ASSERT_EQ(empty.size(), filled.size());
    const auto visibleActors =
            std::count_if(visibility.begin(), visibility.end(),
                          [](const auto& entry) { return entry.second != 0; });
    std::printf(
            "[facet-perf] visibleActors=%zu draw=%d ibl=%d pixels=[%d,%d]\n",
            size_t(visibleActors), ren->GetDraw(),
            ren->GetUseImageBasedLighting(),
            int(*std::min_element(filled.begin(), filled.end())),
            int(*std::max_element(filled.begin(), filled.end())));
    size_t changedPixels = 0;
    for (size_t i = 0; i + 2 < filled.size(); i += 3) {
        if (std::abs(int(filled[i]) - int(empty[i])) > 8 ||
            std::abs(int(filled[i + 1]) - int(empty[i + 1])) > 8 ||
            std::abs(int(filled[i + 2]) - int(empty[i + 2])) > 8)
            ++changedPixels;
    }
    ASSERT_GT(changedPixels, 100u);

    const int actors = ren->GetActors()->GetNumberOfItems();
    const int entities = root.getChildCountRecursive();
    std::printf("[facet-perf] N=%d entities=%d actors=%d geometryPixels=%zu\n",
                n, entities, actors, changedPixels);
    for (const auto* mesh : meshes) {
        const auto id = mesh->getViewId().toStdString();
        auto* actor = vis->getActorById(id);
        ASSERT_NE(actor, nullptr);
        EXPECT_TRUE(actor->GetVisibility());
        EXPECT_FALSE(vis->isCompositeLeaf(id));
    }

    auto measureSceneSync = [&] {
        // Let each build traverse and synchronize via its production redraw.
        // Suppress only the final VTK render call. No Qt events are dispatched.
        glWindow->SetReadyForRendering(false);
        for (bool force : {false, true}) {
            Measure(
                    force ? "sync-force" : "sync-plain",
                    [&] { view->redraw(false, force); }, rw, 0);
        }
        glWindow->SetReadyForRendering(true);
    };
    if (mixedScene) {
        measureSceneSync();
        return;
    }

    vtkCamera* cam = ren->GetActiveCamera();
    vtkNew<vtkCamera> initialCamera;
    initialCamera->DeepCopy(cam);
    if (mapperComparison) {
        // Compare the production facet batches with the same leaves rebuilt
        // through the dedicated path, before the independent mapper probes.
        const auto batchImage = Capture(rw);
        const int batchActors = ren->GetActors()->GetNumberOfItems();
        size_t leaves = 0;
        for (unsigned i = 0; i < root.getChildrenNumber(); ++i) {
            if (!root.getChild(i)->isA(CV_TYPES::FACET)) continue;
            auto* facet = static_cast<ccFacet*>(root.getChild(i));
            leaves += vis->isCompositeLeaf(
                    facet->getPolygon()->getViewId().toStdString());
        }
        EXPECT_EQ(n >= 8 ? size_t(n) : 0u, leaves);
        Measure("production-facet-composite", [&] {
            cam->Azimuth(1.0);
            rw->Render();
            rw->WaitForCompletion();
        });
        cam->DeepCopy(initialCamera);
        for (unsigned i = 0; i < root.getChildrenNumber(); ++i) {
            if (!root.getChild(i)->isA(CV_TYPES::FACET)) continue;
            auto* facet = static_cast<ccFacet*>(root.getChild(i));
            for (const auto& id : {facet->getPolygon()->getViewId(),
                                   facet->getContour()->getViewId()}) {
                if (vis->isCompositeLeaf(id.toStdString())) {
                    ASSERT_NE(nullptr,
                              vis->evictCompositeLeaf(id.toStdString(), 0));
                }
            }
        }
        rw->Render();
        const auto dedicatedImage = Capture(rw);
        size_t different = 0;
        for (size_t i = 0; i < batchImage.size(); ++i)
            different +=
                    std::abs(int(batchImage[i]) - int(dedicatedImage[i])) > 8;
        std::printf("[facet-production] leaves=%zu actors=%d->%d diff=%.6f\n",
                    leaves, batchActors, ren->GetActors()->GetNumberOfItems(),
                    double(different) / batchImage.size());
        SaveCapture(batchImage, rw, "production-batch");
        SaveCapture(dedicatedImage, rw, "production-dedicated");
        EXPECT_LT(double(different) / batchImage.size(), 0.002);
        Measure("production-facet-dedicated", [&] {
            cam->Azimuth(1.0);
            rw->Render();
            rw->WaitForCompletion();
        });
        cam->DeepCopy(initialCamera);
        CompareBatches(vis, root);
        return;
    }
    std::vector<double> renderCallMs;
    std::vector<double> completionWaitMs;
    renderCallMs.reserve(20);
    completionWaitMs.reserve(20);
    Measure(
            "render-static",
            [&] {
                QElapsedTimer timer;
                timer.start();
                rw->Render();
                const auto rendered = timer.nsecsElapsed();
                rw->WaitForCompletion();
                const auto completed = timer.nsecsElapsed();
                renderCallMs.push_back(double(rendered) / 1e6);
                completionWaitMs.push_back(double(completed - rendered) / 1e6);
            },
            rw);
    PrintQuantiles("render-static-call", renderCallMs);
    std::printf("\n");
    PrintQuantiles("render-static-wait", completionWaitMs);
    std::printf("\n");
    Measure(
            "rotate-cached-clip",
            [&] {
                cam->Azimuth(1.0);
                rw->Render();
                rw->WaitForCompletion();
            },
            rw);
    cam->DeepCopy(initialCamera);
    Measure(
            "rotate-forced-bounds",
            [&] {
                cam->Azimuth(1.0);
                ren->ResetCameraClippingRange();
                rw->Render();
                rw->WaitForCompletion();
            },
            rw);
    cam->DeepCopy(initialCamera);
    measureSceneSync();
    Measure(
            "redraw-force",
            [&] {
                view->redraw(false, true);
                rw->WaitForCompletion();
            },
            rw);
    Measure(
            "redraw-plain",
            [&] {
                view->redraw(false, false);
                rw->WaitForCompletion();
            },
            rw);

    ccFacet* firstFacet = nullptr;
    for (unsigned i = 0; i < root.getChildrenNumber(); ++i) {
        if (root.getChild(i)->isKindOf(CV_TYPES::FACET)) {
            firstFacet = static_cast<ccFacet*>(root.getChild(i));
            break;
        }
    }
    if (firstFacet) {
        Measure(
                "setSelected+redraw",  // Excludes DB-tree/UI/plugin signals.
                [&] {
                    firstFacet->setSelected(!firstFacet->isSelected());
                    view->redraw(false, true);
                    rw->WaitForCompletion();
                },
                rw);
    }

    EXPECT_GT(actors, 0);
    if (firstFacet) firstFacet->setSelected(false);
    view->redraw(false, true);
    cam->DeepCopy(initialCamera);
}

}  // namespace

TEST(FacetScenePerf, InteractionStages) { RunScene(false); }

TEST(FacetScenePerf, MixedSceneSync) { RunScene(false, true); }

TEST(FacetScenePerf, OpaqueMapperAlternatives) { RunScene(true); }

TEST(FacetScenePerf, StipplingCoverageIsIndependentOfOpacity) {
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Requires the isolated graphics test process";
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    ccPointCloud cloud("mask-source");
    std::unique_ptr<ccFacet> facet(
            MakeFacet(CCVector3(0, 0, 0), CCVector3(0, 0, 1), cloud));
    ASSERT_NE(nullptr, facet);
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->SetSize(128, 128);
    window->SetMultiSamples(0);
    window->SetOffScreenRendering(1);
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);
    vis.setCenterAxesVisibility(false);
    auto* mesh = facet->getPolygon();
    CC_DRAW_CONTEXT context;
    context.viewID = mesh->getViewId();
    vis.drawMesh(context, mesh);
    const auto id = context.viewID.toStdString();
    auto* actor = vis.getActorById(id);
    ASSERT_NE(nullptr, actor);
    actor->GetProperty()->LightingOff();
    actor->GetProperty()->SetColor(0, 1, 0);
    actor->GetMapper()->ScalarVisibilityOff();
    vtkNew<vtkPlaneSource> rear;
    rear->SetOrigin(-2, -2, -0.25);
    rear->SetPoint1(2, -2, -0.25);
    rear->SetPoint2(-2, 2, -0.25);
    vtkNew<vtkPolyDataMapper> rearMapper;
    rearMapper->SetInputConnection(rear->GetOutputPort());
    vtkNew<vtkActor> rearActor;
    rearActor->SetMapper(rearMapper);
    rearActor->GetProperty()->LightingOff();
    rearActor->GetProperty()->SetColor(0, 0, 1);
    renderer->AddActor(rearActor);
    renderer->SetBackground(0, 0, 1);
    auto* camera = renderer->GetActiveCamera();
    camera->SetPosition(0, 0, 5);
    camera->SetFocalPoint(0, 0, 0);
    camera->ParallelProjectionOn();
    camera->SetParallelScale(2);
    renderer->ResetCameraClippingRange();
    vis.setMeshOpacity(1.0, id);
    vis.setMeshStippling(true, id);
    window->Render();
    const auto check = [&](bool stippled, int green, int blue) {
        const auto pixels = Capture(window);
        for (int y = 40; y < 88; ++y) {
            for (int x = 40; x < 88; ++x) {
                const int offset = 3 * (128 * y + x);
                const bool hole = stippled && ((x + y) % 2);
                ASSERT_NEAR(hole ? 0 : green, pixels[offset + 1], 2);
                ASSERT_NEAR(hole ? 255 : blue, pixels[offset + 2], 2);
            }
        }
    };
    check(true, 255, 0);
    // Object picking follows the mesh geometry, including decorative holes.
    vtkNew<vtkCellPicker> picker;
    for (int x : {62, 63}) {
        ASSERT_TRUE(picker->Pick(x, 62, 0, renderer));
        EXPECT_EQ(actor, picker->GetActor());
    }
    // Hardware selection instead follows the actual fragment coverage.
    vtkNew<vtkHardwareSelector> selector;
    selector->SetRenderer(renderer);
    for (unsigned x : {62u, 63u}) {
        selector->SetArea(x, 62, x, 62);
        vtkSmartPointer<vtkSelection> selection;
        selection.TakeReference(selector->Select());
        ASSERT_NE(nullptr, selection);
        ASSERT_EQ(1u, selection->GetNumberOfNodes());
        EXPECT_EQ(x % 2 ? rearActor.GetPointer() : actor,
                  selection->GetNode(0)->GetProperties()->Get(
                          vtkSelectionNode::PROP()));
    }
    EXPECT_DOUBLE_EQ(1.0, actor->GetProperty()->GetOpacity());
    const auto shaderTime = actor->GetShaderProperty()->GetMTime();
    vis.setMeshStippling(true, id);
    EXPECT_EQ(shaderTime, actor->GetShaderProperty()->GetMTime());
    vis.setMeshOpacity(0.35, id);
    vis.setMeshStippling(true, id);
    window->Render();
    check(true, 89, 166);
    EXPECT_DOUBLE_EQ(0.35, actor->GetProperty()->GetOpacity());
    vis.setMeshStippling(false, id);
    window->Render();
    check(false, 89, 166);
    vis.setMeshOpacity(1.0, id);
    vis.setMeshStippling(true, id);
    renderer->RemoveActor(rearActor);
    camera->SetPosition(0, 0, -5);
    renderer->ResetCameraClippingRange();
    window->Render();
    check(true, 255, 0);
    vis.setMeshRenderingMode(MESH_RENDERING_MODE::ECV_WIREFRAME_MODE, id);
    vis.setMeshStippling(true, id);
    EXPECT_EQ(0, actor->GetShaderProperty()->GetNumberOfShaderReplacements());
}

TEST(FacetScenePerf, ThreePointLabelKeepsTranslucentFill) {
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Requires the isolated graphics test process";
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    ccPointCloud cloud("label points");
    ASSERT_TRUE(cloud.reserve(3));
    cloud.addPoint(CCVector3(0, 0, 0));
    cloud.addPoint(CCVector3(1, 0, 0));
    cloud.addPoint(CCVector3(0, 1, 0));
    ViewFixture fixture;
    auto* view = fixture.view.get();
    cc2DLabel label;
    label.setVisible(true);
    label.setDisplay(view);
    for (unsigned i = 0; i < 3; ++i)
        ASSERT_TRUE(label.addPickedPoint(&cloud, i));
    CC_DRAW_CONTEXT context;
    view->getContext(context);
    context.visible = true;
    context.drawingFlags = CC_DRAW_3D | CC_DRAW_FOREGROUND;
    ecvViewManager::ScopedRenderOverride override(view);
    label.draw(context);
    auto* vis = view->getVisualizer3D();
    auto* actors = vis->getCurrentRenderer()->GetActors();
    unsigned fills = 0;
    actors->InitTraversal();
    while (auto* actor = actors->GetNextActor()) {
        auto id = vis->getIdByActor(actor);
        auto* object = vis->getSourceObject(id);
        if (id.find(label.getViewId().toStdString()) != 0 || !object ||
            !object->isA(CV_TYPES::MESH))
            continue;
        ++fills;
        EXPECT_DOUBLE_EQ(0.5, object->getOpacity());
        EXPECT_DOUBLE_EQ(0.5, actor->GetProperty()->GetOpacity());
    }
    EXPECT_EQ(1u, fills);
}

TEST(FacetScenePerf, StyledFacetBatchesKeepLeafAndViewIsolation) {
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Requires the isolated graphics test process";
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    std::vector<std::unique_ptr<ccPointCloud>> clouds;
    ccHObject root("styled-facets");
    std::vector<ccMesh*> meshes;
    for (int i = 0; i < 8; ++i) {
        clouds.emplace_back(new ccPointCloud("source"));
        auto* facet = MakeFacet(CCVector3(3 * i, 0, 0), CCVector3(0, 0, 1),
                                *clouds.back());
        ASSERT_NE(nullptr, facet);
        root.addChild(facet);
        meshes.push_back(facet->getPolygon());
    }
    vtkNew<vtkRenderer> ra, rb;
    vtkNew<vtkRenderWindow> wa, wb;
    wa->AddRenderer(ra);
    wb->AddRenderer(rb);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> sa, sb;
    Visualization::VtkVis a(ra, wa, sa), b(rb, wb, sb);
    CC_DRAW_CONTEXT context;
    context.drawingFlags |= CC_DRAW_MESH_SYNC;
    auto* eighthFacet = root.getChild(7);
    root.detachChild(eighthFacet);
    for (size_t i = 0; i < 7; ++i) {
        context.viewID = meshes[i]->getViewId();
        a.drawMesh(context, meshes[i]);
        EXPECT_FALSE(a.isCompositeLeaf(context.viewID.toStdString()));
    }
    a.endMeshSync();
    root.addChild(eighthFacet);
    for (auto* mesh : meshes) {
        context.viewID = mesh->getViewId();
        a.drawMesh(context, mesh);
        b.drawMesh(context, mesh);
        ASSERT_TRUE(a.isCompositeLeaf(context.viewID.toStdString()));
    }
    a.endMeshSync();
    b.endMeshSync();
    context.drawingFlags &= ~CC_DRAW_MESH_SYNC;
    const auto id0 = meshes[0]->getViewId().toStdString();
    const auto id1 = meshes[1]->getViewId().toStdString();
    const auto id2 = meshes[2]->getViewId().toStdString();
    auto* group = a.actorForRenderingProperties(id2);
    ASSERT_EQ(group, a.actorForRenderingProperties(id0));
    EXPECT_EQ(1, group->GetShaderProperty()->GetNumberOfShaderReplacements());
    a.setMeshStippling(false, id0);
    EXPECT_FALSE(a.isCompositeLeaf(id0));
    EXPECT_EQ(0, a.getActorById(id0)
                         ->GetShaderProperty()
                         ->GetNumberOfShaderReplacements());
    EXPECT_EQ(1, group->GetShaderProperty()->GetNumberOfShaderReplacements());
    EXPECT_TRUE(b.isCompositeLeaf(id0));
    a.hideShowActors(false, id1);
    a.setMeshOpacity(0.12, id1);
    EXPECT_FALSE(a.isCompositeLeaf(id1));
    EXPECT_NEAR(0.12, a.getActorById(id1)->GetProperty()->GetOpacity(), 1e-6);
    EXPECT_DOUBLE_EQ(1.0, group->GetProperty()->GetOpacity());
    EXPECT_DOUBLE_EQ(
            1.0,
            b.actorForRenderingProperties(id1)->GetProperty()->GetOpacity());
    ASSERT_NE(nullptr, a.getActorById(id1));
    EXPECT_FALSE(a.getActorById(id1)->GetVisibility());
    EXPECT_TRUE(a.hideShowActors(true, id1));
    EXPECT_TRUE(a.getActorById(id1)->GetVisibility());
    EXPECT_TRUE(a.getActorById(id1)->GetPickable());
    // Rejoin with a different stipple style, preserving the original family.
    meshes[0]->enableStippling(false);
    context.viewID = meshes[0]->getViewId();
    a.drawMesh(context, meshes[0]);
    EXPECT_TRUE(a.isCompositeLeaf(id0));
    EXPECT_NE(group, a.actorForRenderingProperties(id0));
    EXPECT_EQ(0, a.actorForRenderingProperties(id0)
                         ->GetShaderProperty()
                         ->GetNumberOfShaderReplacements());
    a.setObjectLightIntensity(root.getViewId().toStdString(), 0.4, 0, false);
    EXPECT_NEAR(0.18, group->GetProperty()->GetAmbient(), 1e-6);
    EXPECT_NEAR(0.18,
                a.actorForRenderingProperties(id0)->GetProperty()->GetAmbient(),
                1e-6);
    EXPECT_NEAR(0.3,
                b.actorForRenderingProperties(id2)->GetProperty()->GetAmbient(),
                1e-6);
    EXPECT_NEAR(0.18, a.getActorById(id1)->GetProperty()->GetAmbient(), 1e-6);
    a.setMeshOpacity(1.0, id1);
    context.viewID = meshes[1]->getViewId();
    a.drawMesh(context, meshes[1]);
    ASSERT_TRUE(a.isCompositeLeaf(id1));
    EXPECT_EQ(group, a.actorForRenderingProperties(id1));
    EXPECT_NEAR(0.4, a.getObjectLightIntensity(id1), 1e-6);
    a.setMeshOpacity(0.12, id1);
    ASSERT_NE(nullptr, a.getActorById(id1));
    EXPECT_NEAR(0.18, a.getActorById(id1)->GetProperty()->GetAmbient(), 1e-6);
    a.removeCompositeLeafEntity(id2, 0);
    EXPECT_FALSE(a.isCompositeLeaf(id2));
    EXPECT_TRUE(b.isCompositeLeaf(id2));
    EXPECT_TRUE(a.isCompositeLeaf(meshes[3]->getViewId().toStdString()));
    for (int i = 3; i < 8; ++i)
        a.removeCompositeLeafEntity(meshes[i]->getViewId().toStdString(), 0);
    // The last stippled leaf removes its group actor; the solid family and
    // the dedicated translucent leaf remain beside the center-axes actor.
    EXPECT_EQ(3, ra->GetActors()->GetNumberOfItems());
}

TEST(FacetScenePerf, ContourBatchesPreservePickingStylesAndLifetime) {
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Requires the isolated graphics test process";
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    std::vector<std::unique_ptr<ccPointCloud>> clouds;
    ccHObject root("contour-facets");
    std::vector<ccPolyline*> lines;
    vtkNew<vtkRenderer> ra, rb;
    vtkNew<vtkRenderWindow> wa, wb;
    wa->SetSize(640, 160);
    wa->SetMultiSamples(0);
    wa->AddRenderer(ra);
    wb->AddRenderer(rb);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> sa, sb;
    Visualization::VtkVis a(ra, wa, sa), b(rb, wb, sb);
    a.setCenterAxesVisibility(false);
    CC_DRAW_CONTEXT context;
    context.currentLineWidth = context.defaultLineWidth = 2;
    context.defaultPolylineColor = ecvColor::green;
    for (int i = 0; i < 8; ++i) {
        clouds.emplace_back(new ccPointCloud("source"));
        auto* facet = MakeFacet(CCVector3(3 * i, 0, 0), CCVector3(0, 0, 1),
                                *clouds.back());
        ASSERT_NE(nullptr, facet);
        root.addChild(facet);
        lines.push_back(facet->getContour());
        if (i == 6) {
            for (auto* line : lines) {
                context.viewID = line->getViewId();
                a.drawPolyline(context, line, true);
                EXPECT_FALSE(a.isCompositeLeaf(context.viewID.toStdString()));
            }
        }
    }
    for (auto* line : lines) {
        context.viewID = line->getViewId();
        a.drawPolyline(context, line, true);
        b.drawPolyline(context, line, true);
        ASSERT_TRUE(a.isCompositeLeaf(context.viewID.toStdString()));
        line->setRedraw(false);
    }
    const auto id0 = lines[0]->getViewId().toStdString();
    const auto id1 = lines[1]->getViewId().toStdString();
    auto* group = a.actorForRenderingProperties(id0);
    ASSERT_EQ(group, a.actorForRenderingProperties(id1));
    auto* camera = ra->GetActiveCamera();
    camera->SetPosition(10.5, 0, 40);
    camera->SetFocalPoint(10.5, 0, 0);
    camera->ParallelProjectionOn();
    camera->SetParallelScale(4);
    ra->ResetCameraClippingRange();
    wa->Render();
    ra->SetWorldPoint(1, 0, 0, 1);
    ra->WorldToDisplay();
    const double x = ra->GetDisplayPoint()[0];
    const double y = ra->GetDisplayPoint()[1];
    EXPECT_EQ(id0, a.cpuPickCompositeLeaf(x, y));
    EXPECT_EQ(id0, a.pickLeafViewId(x, y, group));
    EXPECT_TRUE(a.pickLeafViewId(0, 0, group).empty());
    // Both projection modes and scaled group coordinates use pixel tolerance.
    for (const bool parallel : {false, true}) {
        camera->SetParallelProjection(parallel);
        group->SetPosition(0.2, 0.3, 0);
        group->SetScale(0.8, 1.2, 1);
        ra->ResetCameraClippingRange();
        wa->Render();
        double local[4] = {0, 1, 0, 1}, world[4];
        group->GetMatrix()->MultiplyPoint(local, world);
        ra->SetWorldPoint(world);
        ra->WorldToDisplay();
        EXPECT_EQ(id0, a.cpuPickCompositeLeaf(ra->GetDisplayPoint()[0] + 2,
                                              ra->GetDisplayPoint()[1]));
    }
    group->SetPosition(0, 0, 0);
    group->SetScale(1, 1, 1);
    ra->ResetCameraClippingRange();
    // Hardware selection renders ID buffers; capture the normal scene.
    wa->Render();
    const auto image = Capture(wa);
    const auto block = a.representationActors(id0).front().block;
    const auto mapperTime = group->GetMapper()->GetMTime();
    context.viewID = lines[0]->getViewId();
    a.drawPolyline(context, lines[0], true);
    EXPECT_EQ(block, a.representationActors(id0).front().block);
    EXPECT_EQ(mapperTime, group->GetMapper()->GetMTime());

    a.setShapeUniqueColor(1, 0, 0, id0);
    a.hideShowActors(false, id0);
    EXPECT_NE(id0, a.cpuPickCompositeLeaf(x, y));
    a.setShapeOpacity(0.12, id0);
    auto* dedicated = a.getActorById(id0);
    ASSERT_NE(nullptr, dedicated);
    EXPECT_FALSE(a.isCompositeLeaf(id0));
    EXPECT_FALSE(dedicated->GetVisibility());
    EXPECT_DOUBLE_EQ(1.0, dedicated->GetProperty()->GetColor()[0]);
    EXPECT_DOUBLE_EQ(0.0, dedicated->GetProperty()->GetColor()[1]);
    EXPECT_NEAR(0.12, dedicated->GetProperty()->GetOpacity(), 1e-6);
    EXPECT_TRUE(b.isCompositeLeaf(id0));
    EXPECT_TRUE(a.isCompositeLeaf(id1));
    a.setLineWidth(5, id1);
    EXPECT_FALSE(a.isCompositeLeaf(id1));
    EXPECT_FLOAT_EQ(5, a.getActorById(id1)->GetProperty()->GetLineWidth());
    EXPECT_FLOAT_EQ(2, group->GetProperty()->GetLineWidth());

    // Restore original colors/style, then compare actual framebuffer output.
    a.setShapeUniqueColor(0, 1, 0, id0);
    a.setShapeOpacity(1, id0);
    a.hideShowActors(true, id0);
    a.setLineWidth(2, id1);
    wa->Render();
    const auto restored = Capture(wa);
    size_t different = 0;
    for (size_t i = 0; i < image.size(); ++i)
        different += std::abs(int(image[i]) - int(restored[i])) > 8;
    EXPECT_LT(double(different) / image.size(), 0.002);
    context.viewID = lines[0]->getViewId();
    a.drawPolyline(context, lines[0], true);
    EXPECT_TRUE(a.isCompositeLeaf(id0));
    EXPECT_EQ(nullptr, a.getActorById(id0));
    // Width changes rejoin a separate family; removing its final leaf must
    // remove its renderer actor as well as its registry entry.
    context.currentLineWidth = 5;
    context.viewID = lines[1]->getViewId();
    a.drawPolyline(context, lines[1], true);
    EXPECT_TRUE(a.isCompositeLeaf(id1));
    EXPECT_NE(group, a.actorForRenderingProperties(id1));
    a.removeCompositeLeafEntity(id1, 0);
    EXPECT_FALSE(a.isCompositeLeaf(id1));
    EXPECT_TRUE(b.isCompositeLeaf(id1));
    a.setObjectLightIntensity(root.getViewId().toStdString(), 0.4, 0, false);
    EXPECT_FALSE(group->GetProperty()->GetLighting());
    // Per-view translucent and ancestor-transform states stay dedicated.
    context.opacity = 0.35f;
    context.viewID = lines[2]->getViewId();
    a.drawPolyline(context, lines[2], true);
    EXPECT_FALSE(a.isCompositeLeaf(context.viewID.toStdString()));
    EXPECT_NEAR(0.35,
                a.getActorById(context.viewID.toStdString())
                        ->GetProperty()
                        ->GetOpacity(),
                1e-6);
    a.setObjectLightIntensity(context.viewID.toStdString(), 0.2, 0, false);
    EXPECT_FALSE(a.getActorById(context.viewID.toStdString())
                         ->GetProperty()
                         ->GetLighting());
    context.opacity = 1;
    context.hasGLTransAccum = true;
    context.viewID = lines[3]->getViewId();
    a.drawPolyline(context, lines[3], true);
    EXPECT_FALSE(a.isCompositeLeaf(context.viewID.toStdString()));
    for (auto* line : lines)
        a.removeCompositeLeafEntity(line->getViewId().toStdString(), 0);
    EXPECT_FALSE(a.hasCompositeGroup(root.getViewId().toStdString()));
}

TEST(FacetScenePerf, OrdinaryPolylineBatchesKeepTheirExistingStyleScope) {
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Requires the isolated graphics test process";
    std::vector<std::unique_ptr<ccPointCloud>> clouds;
    ccHObject root("ordinary-lines");
    root.setVisible(true);
    ViewFixture fixture;
    auto* view = fixture.view.get();
    std::vector<ccPolyline*> lines;
    for (int i = 0; i < 8; ++i) {
        clouds.emplace_back(new ccPointCloud("vertices"));
        ASSERT_TRUE(clouds.back()->reserve(2));
        clouds.back()->addPoint(CCVector3(i, 0, 0));
        clouds.back()->addPoint(CCVector3(i, 1, 0));
        auto* line = new ccPolyline(clouds.back().get());
        ASSERT_TRUE(line->addPointIndex(0, 2));
        line->setVisible(true);
        line->setWidth(2);
        root.addChild(line);
        lines.push_back(line);
    }
    view->setSceneDB(&root);
    root.setDisplay_recursive(view);
    CC_DRAW_CONTEXT context;
    view->getContext(context);
    context.visible = true;
    context.drawingFlags = CC_DRAW_3D | CC_DRAW_FOREGROUND;
    ecvViewManager::ScopedRenderOverride override(view);
    root.draw(context);
    auto* vis = view->getVisualizer3D();
    const auto id = lines[0]->getViewId().toStdString();
    ASSERT_TRUE(vis->isCompositeLeaf(id));
    auto* actor = vis->actorForRenderingProperties(id);
    ASSERT_EQ(actor, vis->actorForRenderingProperties(
                             lines[1]->getViewId().toStdString()));
    EXPECT_FLOAT_EQ(2, actor->GetProperty()->GetLineWidth());
    lines[0]->setRedraw(false);
    context.viewID = lines[0]->getViewId();
    context.currentLineWidth = 5;
    ecvViewManager::instance().displayTools()->draw(context, lines[0]);
    // A per-line context must not alter the material of its ordinary siblings.
    EXPECT_FLOAT_EQ(2, actor->GetProperty()->GetLineWidth());
}

TEST(FacetScenePerf, NameTraversalPreservesHiddenAndStructuralParents) {
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Requires the isolated graphics test process";
    class NamedCloud : public ccPointCloud {
    public:
        NamedCloud() : ccPointCloud("named") {}
        void drawNameIn3D() override { ++names; }
        int names = 0;
    };
    ccHObject folder("editable-folder");
    folder.lockVisibility(false);
    folder.setVisible(true);
    auto* named = new NamedCloud;
    folder.addChild(named);
    CC_DRAW_CONTEXT context;
    context.forceRedraw = true;
    context.drawingFlags = CC_DRAW_2D | CC_DRAW_FOREGROUND;
    auto draw = [&] {
        context.visible = true;
        folder.draw(context);
    };
    draw();
    EXPECT_EQ(named->names, 0);
    named->showNameIn3D(true);
    draw();
    EXPECT_EQ(named->names, 1);
    folder.setVisible(false);
    draw();
    EXPECT_EQ(named->names, 1);
    // Hidden structural shells must still allow their children's labels.
    folder.lockVisibility(true);
    draw();
    EXPECT_EQ(named->names, 2);
    named->setSelected(true);
    named->setVisible(false);
    draw();
    EXPECT_EQ(named->names, 2);
    named->setVisible(true);
    folder.setEnabled(false);
    draw();
    EXPECT_EQ(named->names, 2);
    folder.setEnabled(true);
    draw();
    EXPECT_EQ(named->names, 3);
    named->showNameIn3D(false);
    draw();
    EXPECT_EQ(named->names, 3);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY")) return RUN_ALL_TESTS();
#if defined(__linux__)
    if (qEnvironmentVariableIsEmpty("DISPLAY") &&
        qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        qputenv("QT_QPA_PLATFORM", "offscreen");
    }
#endif
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    QApplication app(argc, argv);
    PerfLog log;
    CVLog::RegisterInstance(&log);
    const int result = RUN_ALL_TESTS();
    CVLog::RegisterInstance(nullptr);
    return result;
}
