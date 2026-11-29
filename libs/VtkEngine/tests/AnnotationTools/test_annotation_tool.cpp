// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Annotation tool session contract.
///
/// Owner: Tools/AnnotationTools/VtkAnnotationTool. The data model itself is
/// gated by test_annotation.cpp; this file pins the tool's own rules: the pick
/// algebra (new / union / intersect / trim, plus the keyboard equivalents and
/// the Alt re-annotation override), the class-registry remap on reload, the
/// sidecar export/reload path derived from the input cloud, and the fail-closed
/// behaviour of a tool that has no view.
///
/// Picks are delivered through the real VtkVis signal that start() connects, so
/// the wiring is part of the gate rather than a direct call to a private slot.

#include <QVTKOpenGLNativeWidget.h>
#include <ecvPointCloud.h>
#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkNew.h>
#include <vtkPolyData.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>

#include <QApplication>
#include <QFile>
#include <QSurfaceFormat>
#include <QTemporaryDir>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "Converters/Cc2Vtk.h"
#include "Tools/AnnotationTools/VtkAnnotationTool.h"
#include "VTKExtensions/InteractionStyle/vtkCustomInteractorStyle.h"
#include "Visualization/VtkVis.h"

namespace {

constexpr int kPointCount = 8;
const char* const kClasses[] = {"Unlabeled", "car", "tree", "pole"};

// One process-wide QApplication, deliberately never destroyed: Qt's exit-time
// teardown must not run before the VTK/DB singletons.
void EnsureGui() {
    // QApplication keeps a reference to argc, so both it and argv must outlive
    // the call.
    static int argc = 1;
    static char name[] = "annotation-tool";
    static char* argv[] = {name, nullptr};
    if (QCoreApplication::instance()) return;
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    static QApplication* app = new QApplication(argc, argv);
    Q_UNUSED(app);
}

void RequireDisplay() {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
}

// A view with a live interactor plus an 8-point cloud whose sidecar files live
// in a temporary directory, exactly like a cloud opened from disk.
struct AnnotationScene {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    vtkNew<vtkRenderWindowInteractor> interactor;
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis;
    QTemporaryDir dir;
    ccPointCloud cloud{"annotation-scene"};
    std::unique_ptr<VtkAnnotationTool> tool;

    AnnotationScene() : vis(renderer, window, style) {
        window->SetSize(200, 200);
        window->SetMultiSamples(0);
        window->SetOffScreenRendering(1);
        window->AddRenderer(renderer);
        vis.setupInteractor(interactor, window);

        cloud.reserve(kPointCount);
        for (int i = 0; i < kPointCount; ++i)
            cloud.addPoint(CCVector3(i, i % 2, i % 3));
        cloud.setFullPath(dir.filePath("scene.ply"));

        // Register the origin actor under the DB view id, which is the id
        // setInputCloud/showOrigin/hideOrigin look up.
        auto poly = Converters::Cc2Vtk::PointCloudToPolyData(
                &cloud, false, false, false, false);
        vis.addPointCloud(poly, cloud.getViewId().toStdString());
    }

    ~AnnotationScene() {
        if (tool) tool->stop();
    }

    void makeTool(ecvGenericAnnotationTool::AnnotationMode mode) {
        tool = std::make_unique<VtkAnnotationTool>(&vis, mode);
        EXPECT_TRUE(tool->setInputCloud(&cloud));
        tool->initAnnotationLabels(
                {kClasses[0], kClasses[1], kClasses[2], kClasses[3]});
        tool->start();
    }

    void pick(const std::vector<int>& slice) {
        emit vis.interactorAreaPickedEvent(slice);
    }

    void clearKeys() {
        interactor->SetShiftKey(0);
        interactor->SetControlKey(0);
        interactor->SetAltKey(0);
    }

    // Box annotations enter the renderer without an id, so the box actor is the
    // one that is neither the origin cloud nor the recolored cloud. Call before
    // picking: the box widget adds actors of its own once enabled.
    vtkActor* boxActor() {
        vtkActor* origin = vis.getActorById(cloud.getViewId().toStdString());
        vtkActor* annotated = vis.getActorById("annotationCloud");
        vtkActor* found = nullptr;
        vtkActorCollection* actors = renderer->GetActors();
        for (actors->InitTraversal();
             vtkActor* actor = actors->GetNextActor();) {
            if (actor != origin && actor != annotated) found = actor;
        }
        return found;
    }

    void pickActor(vtkActor* actor) { emit vis.interactorPickedEvent(actor); }

    // Identity check: once a box is picked its widget contributes actors too,
    // so "is this annotation still rendered" must compare pointers.
    bool hasActor(vtkActor* target) {
        vtkActorCollection* actors = renderer->GetActors();
        for (actors->InitTraversal();
             vtkActor* actor = actors->GetNextActor();) {
            if (actor == target) return true;
        }
        return false;
    }

    void pressKey(const char* symKey) {
        emit vis.interactorKeyboardEvent(std::string(symKey));
    }

    std::string sidecar(const char* extension) const {
        return dir.filePath(QString("scene.") + extension).toStdString();
    }
};

// The label buffer is the tool's only public observable of a pick session.
std::vector<int> ExpectedLabels(const std::vector<int>& slice, int label) {
    std::vector<int> expected(kPointCount, 0);
    for (int index : slice) expected[static_cast<size_t>(index)] = label;
    return expected;
}

void ExpectLabels(VtkAnnotationTool& tool, const std::vector<int>& expected) {
    std::vector<int> actual;
    ASSERT_TRUE(tool.getCurrentAnnotations(actual));
    EXPECT_EQ(expected, actual);
}

}  // namespace

TEST(AnnotationTool, AViewlessToolFailsClosedInsteadOfCrashing) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    VtkAnnotationTool inert(nullptr, ecvGenericAnnotationTool::SEMANTICS);

    EXPECT_FALSE(inert.setInputCloud(&scene.cloud));
    EXPECT_FALSE(inert.setInputCloud(nullptr));
    std::vector<int> labels;
    EXPECT_FALSE(inert.getCurrentAnnotations(labels));

    // Every visibility/registry/teardown entry point must tolerate the missing
    // view; the annotation manager exists regardless of it.
    inert.initAnnotationLabels({kClasses[0], kClasses[1]});
    inert.showAnnotation();
    inert.hideAnnotation();
    inert.showOrigin();
    inert.hideOrigin();
    inert.updateCloud();
    inert.toggleInteractor();
    inert.changeAnnotationType(kClasses[1]);
    inert.selectExistedAnnotation(kClasses[1]);
    inert.exportAnnotations();
    inert.removeAnnotation();
    inert.reset();
    inert.stop();
}

TEST(AnnotationTool, UnionModeAccumulatesUnsortedPickSlices) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    // Pick slices arrive in selection order, not sorted: the union must still
    // cover exactly {1,2,3,4,5}.
    scene.pick({3, 1, 2});
    scene.tool->unionMode();
    scene.pick({5, 3, 4});
    scene.tool->changeAnnotationType(kClasses[1]);

    ExpectLabels(*scene.tool, ExpectedLabels({1, 2, 3, 4, 5}, 1));
}

TEST(AnnotationTool, UnionModeCountsDistinctPointsAgainstTheMinimum) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    // {2,1} union {3,2} is three distinct points, below the four-point minimum
    // for creating an annotation. An unsorted set_union emits the shared 2
    // twice, so a slice that counts duplicates would annotate anyway.
    scene.pick({2, 1});
    scene.tool->unionMode();
    scene.pick({3, 2});
    scene.tool->changeAnnotationType(kClasses[1]);

    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
}

TEST(AnnotationTool, IntersectModeKeepsOnlyTheOverlap) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3, 4, 5});
    scene.tool->intersectMode();
    scene.pick({2, 3, 4, 5, 6, 7});
    scene.tool->changeAnnotationType(kClasses[1]);

    ExpectLabels(*scene.tool, ExpectedLabels({2, 3, 4, 5}, 1));
}

TEST(AnnotationTool, TrimModeRemovesTheOverlap) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3, 4, 5});
    scene.tool->trimMode();
    scene.pick({4, 5, 6, 7});
    scene.tool->changeAnnotationType(kClasses[1]);

    ExpectLabels(*scene.tool, ExpectedLabels({0, 1, 2, 3}, 1));
}

TEST(AnnotationTool, KeyboardModifiersMatchTheToolbarModes) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    // Shift alone is union, Control alone is trim; no toolbar mode is set.
    scene.pick({3, 1, 2});
    scene.interactor->SetShiftKey(1);
    scene.pick({5, 3, 4});
    scene.clearKeys();
    scene.tool->changeAnnotationType(kClasses[1]);
    ExpectLabels(*scene.tool, ExpectedLabels({1, 2, 3, 4, 5}, 1));

    scene.tool->removeAnnotation();
    scene.pick({0, 1, 2, 3, 4, 5});
    scene.interactor->SetControlKey(1);
    scene.pick({4, 5, 6, 7});
    scene.clearKeys();
    scene.tool->changeAnnotationType(kClasses[2]);
    ExpectLabels(*scene.tool, ExpectedLabels({0, 1, 2, 3}, 2));
}

TEST(AnnotationTool, AltPickReannotatesAlreadyLabeledPoints) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    ExpectLabels(*scene.tool, ExpectedLabels({0, 1, 2, 3}, 1));

    // Without Alt the already-labeled points 2 and 3 are filtered out and the
    // remaining slice is too small to annotate; Alt overrides that filter.
    scene.interactor->SetAltKey(1);
    scene.pick({2, 3, 4, 5});
    scene.clearKeys();
    scene.tool->changeAnnotationType(kClasses[2]);

    // Points 0 and 1 keep the first annotation; 2 and 3 are relabeled.
    std::vector<int> expected = ExpectedLabels({2, 3, 4, 5}, 2);
    expected[0] = expected[1] = 1;
    ExpectLabels(*scene.tool, expected);
}

TEST(AnnotationTool, RetypingWithoutASelectionEditsTheLastAnnotation) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    // The selection is consumed by the creation, so this retypes the last
    // annotation instead of creating a second one.
    scene.tool->changeAnnotationType(kClasses[3]);

    ExpectLabels(*scene.tool, ExpectedLabels({0, 1, 2, 3}, 3));
}

TEST(AnnotationTool, SelectExistedAnnotationReclaimsTheSliceBeforeRemoval) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    scene.pick({4, 5, 6, 7});
    scene.tool->changeAnnotationType(kClasses[2]);

    // Reclaiming "car" removes its annotation (which owns the deletion) and
    // leaves the slice selected, so it can be retyped in one step.
    scene.tool->selectExistedAnnotation(kClasses[1]);
    scene.tool->changeAnnotationType(kClasses[3]);

    std::vector<int> expected = ExpectedLabels({4, 5, 6, 7}, 2);
    for (int i = 0; i < 4; ++i) expected[static_cast<size_t>(i)] = 3;
    ExpectLabels(*scene.tool, expected);

    // The reclaimed type no longer exists; asking for it again is a no-op.
    scene.tool->selectExistedAnnotation(kClasses[1]);
    ExpectLabels(*scene.tool, expected);
}

TEST(AnnotationTool, ShrinkingTheClassSetDropsOutOfRangeAnnotations) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[2]);  // type index 2
    ExpectLabels(*scene.tool, ExpectedLabels({0, 1, 2, 3}, 2));

    // The cached index no longer fits the new class set: the annotation must be
    // dropped and its points returned to the default label.
    scene.tool->initAnnotationLabels({kClasses[0], kClasses[1]});
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));

    std::vector<std::string> labels;
    scene.tool->getAnnotationLabels(labels);
    EXPECT_EQ(std::vector<std::string>({kClasses[0], kClasses[1]}), labels);
}

TEST(AnnotationTool, ClassFileDrivesTheLabelRegistry) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    const QString path = scene.dir.filePath("Custom.classes");
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::WriteOnly | QIODevice::Text));
    file.write("Unlabeled\ncone\n\n");
    file.close();

    EXPECT_TRUE(scene.tool->loadClassesFromFile(path.toStdString()));
    std::vector<std::string> labels;
    scene.tool->getAnnotationLabels(labels);
    EXPECT_EQ(std::vector<std::string>({"Unlabeled", "cone"}), labels);

    EXPECT_FALSE(scene.tool->loadClassesFromFile(
            scene.dir.filePath("missing.classes").toStdString()));
}

TEST(AnnotationTool, SemanticExportReloadsThroughSetInputCloud) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    // A sidecar class set makes the persisted indices deterministic.
    QFile classes(scene.dir.filePath("Classets.classes"));
    ASSERT_TRUE(classes.open(QIODevice::WriteOnly | QIODevice::Text));
    classes.write("Unlabeled\ncar\ntree\npole\n");
    classes.close();

    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);
    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    scene.pick({4, 5, 6, 7});
    scene.tool->changeAnnotationType(kClasses[3]);
    scene.tool->exportAnnotations();
    scene.tool->stop();
    scene.tool.reset();

    // A fresh session on the same cloud must pick up <base>.labels next to it.
    VtkAnnotationTool reloaded(&scene.vis, ecvGenericAnnotationTool::SEMANTICS);
    ASSERT_TRUE(reloaded.setInputCloud(&scene.cloud));
    std::vector<int> expected = ExpectedLabels({4, 5, 6, 7}, 3);
    for (int i = 0; i < 4; ++i) expected[static_cast<size_t>(i)] = 1;
    ExpectLabels(reloaded, expected);
    reloaded.stop();
}

TEST(AnnotationTool, BoundingBoxExportFitsThePickedPoints) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::BOUNDINGBOX);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    scene.tool->exportAnnotations();

    std::ifstream input(scene.sidecar("boxes"));
    ASSERT_TRUE(input.good());
    std::string type;
    double data[7] = {0, 0, 0, 0, 0, 0, 0};
    ASSERT_TRUE(input >> type);
    for (double& value : data) ASSERT_TRUE(input >> value);
    EXPECT_EQ(kClasses[1], type);
    // Points 0..3 span (0,0,0)..(3,1,2).
    EXPECT_NEAR(1.5, data[0], 1e-6);
    EXPECT_NEAR(0.5, data[1], 1e-6);
    EXPECT_NEAR(1.0, data[2], 1e-6);
    EXPECT_NEAR(3.0, data[3], 1e-6);
    EXPECT_NEAR(1.0, data[4], 1e-6);
    EXPECT_NEAR(2.0, data[5], 1e-6);
    EXPECT_NEAR(0.0, data[6], 1e-6);
}

TEST(AnnotationTool, OriginAndAnnotationVisibilityAreExclusive) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    vtkActor* origin =
            scene.vis.getActorById(scene.cloud.getViewId().toStdString());
    vtkActor* annotated = scene.vis.getActorById("annotationCloud");
    ASSERT_NE(nullptr, origin);
    ASSERT_NE(nullptr, annotated);

    // setInputCloud hides the origin so the recolored cloud is the visible one.
    EXPECT_EQ(0, origin->GetVisibility());
    EXPECT_EQ(1, annotated->GetVisibility());

    scene.tool->showOrigin();
    EXPECT_EQ(1, origin->GetVisibility());
    EXPECT_EQ(0, annotated->GetVisibility());

    scene.tool->hideOrigin();
    EXPECT_EQ(0, origin->GetVisibility());
    EXPECT_EQ(1, annotated->GetVisibility());
}

TEST(AnnotationTool, RemoveAnnotationClearsEveryLabel) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    scene.pick({4, 5, 6, 7});
    scene.tool->changeAnnotationType(kClasses[2]);

    scene.tool->removeAnnotation();
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
}

TEST(AnnotationTool, PickingABoxActorReportsAndEditsTheSelection) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::BOUNDINGBOX);

    int picked = 0;
    int missed = 0;
    QObject::connect(scene.tool.get(), &ecvGenericAnnotationTool::objectPicked,
                     [&](bool isPicked) { isPicked ? ++picked : ++missed; });

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    vtkActor* box = scene.boxActor();
    ASSERT_NE(nullptr, box);

    scene.pickActor(box);
    EXPECT_EQ(1, picked);
    EXPECT_EQ(0, missed);

    // With no pending selection, retyping edits the picked box.
    scene.tool->changeAnnotationType(kClasses[3]);
    scene.tool->exportAnnotations();
    std::ifstream input(scene.sidecar("boxes"));
    std::string type;
    ASSERT_TRUE(input >> type);
    EXPECT_EQ(kClasses[3], type);

    // Clicking empty space clears the pick, so retyping must no longer edit the
    // box: with neither a selection nor a picked box there is nothing to
    // retype.
    scene.pickActor(nullptr);
    scene.tool->changeAnnotationType(kClasses[2]);
    scene.tool->exportAnnotations();
    std::ifstream unchanged(scene.sidecar("boxes"));
    ASSERT_TRUE(unchanged >> type);
    EXPECT_EQ(kClasses[3], type);

    // A foreign actor is reported as "not an annotation".
    scene.pickActor(
            scene.vis.getActorById(scene.cloud.getViewId().toStdString()));
    EXPECT_EQ(1, picked);
    EXPECT_EQ(1, missed);
}

TEST(AnnotationTool, DeleteRemovesThePickedBoxAndIsRepeatable) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::BOUNDINGBOX);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    vtkActor* box = scene.boxActor();
    ASSERT_NE(nullptr, box);
    scene.pickActor(box);

    scene.pressKey("Delete");
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
    EXPECT_FALSE(scene.hasActor(box));

    // The removed box must not stay referenced as "picked"; a second Delete
    // dereferences it otherwise.
    scene.pressKey("Delete");
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
}

TEST(AnnotationTool, DeleteWithoutAPickedBoxLeavesTheCollectionAlone) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::BOUNDINGBOX);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);

    scene.pressKey("Delete");
    ExpectLabels(*scene.tool, ExpectedLabels({0, 1, 2, 3}, 1));
}

TEST(AnnotationTool, SemanticDeleteRemovesTheLastAnnotationOnly) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    scene.pick({4, 5, 6, 7});
    scene.tool->changeAnnotationType(kClasses[2]);

    scene.pressKey("Delete");
    ExpectLabels(*scene.tool, ExpectedLabels({0, 1, 2, 3}, 1));

    scene.pressKey("Delete");
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));

    // Empty collection: the key must warn, not index into an empty vector.
    scene.pressKey("Delete");
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
}

TEST(AnnotationTool, ReinputDropsThePickedBoxBeforeTheCollectionIsReplaced) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::BOUNDINGBOX);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    vtkActor* box = scene.boxActor();
    ASSERT_NE(nullptr, box);
    scene.pickActor(box);
    scene.tool->exportAnnotations();

    // setInputCloud reloads the sidecar, which deletes the whole collection --
    // including the annotation still referenced as picked. A .boxes sidecar
    // stores geometry only, so the reloaded annotation carries no point slice.
    ASSERT_TRUE(scene.tool->setInputCloud(&scene.cloud));
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
    EXPECT_NE(nullptr, scene.boxActor());

    scene.pickActor(nullptr);
    scene.pressKey("Delete");
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
}

TEST(AnnotationTool, StopReleasesTheSessionAndDisconnectsThePickSignals) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    ASSERT_TRUE(scene.vis.contains("annotationCloud"));

    scene.tool->stop();
    EXPECT_FALSE(scene.vis.contains("annotationCloud"));
    std::vector<int> labels;
    EXPECT_FALSE(scene.tool->getCurrentAnnotations(labels));
    EXPECT_EQ(1, scene.vis.getActorById(scene.cloud.getViewId().toStdString())
                         ->GetVisibility());

    // The area-pick signal is disconnected, so a late pick must be ignored.
    scene.pick({4, 5, 6, 7});
    scene.tool->changeAnnotationType(kClasses[2]);
    EXPECT_FALSE(scene.tool->getCurrentAnnotations(labels));
}

TEST(AnnotationTool, ResetKeepsTheCloudButDropsAnnotationsAndSelection) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    scene.pick({0, 1, 2, 3});
    scene.tool->changeAnnotationType(kClasses[1]);
    scene.pick({4, 5, 6, 7});  // pending selection, not yet an annotation

    scene.tool->reset();
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
    EXPECT_TRUE(scene.vis.contains("annotationCloud"));

    // The pending slice is gone: typing must not annotate the stale selection.
    scene.tool->changeAnnotationType(kClasses[2]);
    ExpectLabels(*scene.tool, ExpectedLabels({}, 0));
}

TEST(AnnotationTool, ToggleInteractorFlipsAreaPicking) {
    RequireDisplay();
    EnsureGui();
    AnnotationScene scene;
    scene.makeTool(ecvGenericAnnotationTool::SEMANTICS);

    // start() enables area picking; the tool's contract is to forward the
    // toggle to the view, which owns the rubber-band interaction.
    EXPECT_TRUE(scene.vis.isAreaPickingEnabled());
    scene.tool->toggleInteractor();
    EXPECT_FALSE(scene.vis.isAreaPickingEnabled());
    scene.tool->toggleInteractor();
    EXPECT_TRUE(scene.vis.isAreaPickingEnabled());

    // stop() hands point picking back to the view.
    scene.tool->stop();
    EXPECT_FALSE(scene.vis.isAreaPickingEnabled());
}