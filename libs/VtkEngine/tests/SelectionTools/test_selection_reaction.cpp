// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Selection reaction session contract.
///
/// Upstream counterpart: ParaView
/// Qt/ApplicationComponents/pqRenderViewSelectionReaction (ActiveReaction,
/// beginSelection/endSelection, updateEnableState, getSelectionModifier,
/// isCompatible). The owner adds one rule ParaView does not need: endSelection
/// defers observer teardown out of the VTK call stack, so a beginSelection that
/// runs before the deferred lambda fires must invalidate that stale cleanup.
///
/// Owner: Tools/SelectionTools/cvRenderViewSelectionReaction.

#include <vtkRenderWindowInteractor.h>

#include <QActionGroup>

#include "SelectionTestSupport.h"
#include "Tools/SelectionTools/cvRenderViewSelectionReaction.h"

using namespace cvSelectionTest;

namespace {

// The production surface is protected; a probe exposes it without adding a
// parallel API to the owner.
class ReactionProbe : public cvRenderViewSelectionReaction {
public:
    using cvRenderViewSelectionReaction::beginSelection;
    using cvRenderViewSelectionReaction::cvRenderViewSelectionReaction;
    using cvRenderViewSelectionReaction::endSelection;
    using cvRenderViewSelectionReaction::finalizeSelection;
    using cvRenderViewSelectionReaction::getSelectionModifier;
    using cvRenderViewSelectionReaction::isCompatible;
    using cvRenderViewSelectionReaction::isSelectingCells;
};

// One process-wide QApplication: the reaction builds a QPixmap cursor, and
// Qt's exit-time teardown must not run before the VTK/DB singletons.
void EnsureGui() {
    // QApplication keeps a reference to argc, so both it and argv must outlive
    // the call: the Xcb session manager reads arguments() from the event loop.
    static int argc = 1;
    static char name[] = "selection-reaction";
    static char* argv[] = {name, nullptr};
    if (QCoreApplication::instance()) return;
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    static QApplication* app = new QApplication(argc, argv);
    Q_UNUSED(app);
}

// A view with a live interactor, which beginSelection requires for every mode
// except the one-shot CLEAR/GROW/SHRINK commands.
struct ReactionScene {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    vtkNew<vtkRenderWindowInteractor> interactor;
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis;
    cvViewSelectionManager* manager = cvViewSelectionManager::instance();

    ReactionScene() : vis(renderer, window, style) {
        window->AddRenderer(renderer);
        // The reaction reads the interactor from VtkVis, so it must be
        // registered there rather than only bound to the window.
        vis.setupInteractor(interactor, window);
        manager->clearSelection();
        manager->setVisualizer(&vis);
    }
    ~ReactionScene() {
        cvRenderViewSelectionReaction::endActiveSelection();
        manager->clearSelection();
        manager->setVisualizer(nullptr);
    }
};

// The rectangle/polygon session owns exactly one SelectionChangedEvent
// observer on the style it installs. Interactor events are not a usable probe:
// vtkObject::HasObserver() also matches AnyEvent observers, so it reports true
// on a freshly set-up interactor with no session at all.
bool OwnsSelectionObserver(vtkInteractorObserver* style) {
    return style && style->HasObserver(vtkCommand::SelectionChangedEvent);
}

// endSelection defers its teardown with a zero-timer. processEvents() only
// registers a freshly created timer with the dispatcher, so firing it takes a
// real event-loop turn.
void RunDeferredTeardown() {
    QEventLoop loop;
    QTimer::singleShot(20, &loop, &QEventLoop::quit);
    loop.exec();
}

}  // namespace

TEST(SelectionReaction, OnlyOneReactionOwnsTheSelectionSession) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ReactionScene scene;
    QAction rectangle, polygon;
    rectangle.setCheckable(true);
    polygon.setCheckable(true);
    ReactionProbe first(&rectangle, SelectionMode::SELECT_SURFACE_POINTS);
    ReactionProbe second(&polygon,
                         SelectionMode::SELECT_SURFACE_POINTS_POLYGON);
    first.setVisualizer(&scene.vis);
    second.setVisualizer(&scene.vis);
    EXPECT_EQ(nullptr, cvRenderViewSelectionReaction::activeReaction());

    first.actionTriggered(true);
    ASSERT_TRUE(first.isActive());
    EXPECT_TRUE(rectangle.isChecked());
    EXPECT_TRUE(OwnsSelectionObserver(scene.interactor->GetInteractorStyle()));
    // Re-entering the active mode is a no-op, not a second observer set.
    first.beginSelection();
    EXPECT_TRUE(first.isActive());

    second.actionTriggered(true);
    EXPECT_FALSE(first.isActive());
    EXPECT_FALSE(rectangle.isChecked());
    ASSERT_TRUE(second.isActive());
    EXPECT_TRUE(polygon.isChecked());
    EXPECT_EQ(&second, cvRenderViewSelectionReaction::activeReaction());

    // Unchecking ends the session and hands the interactor back.
    second.actionTriggered(false);
    EXPECT_FALSE(second.isActive());
    EXPECT_FALSE(polygon.isChecked());
    EXPECT_EQ(nullptr, cvRenderViewSelectionReaction::activeReaction());
    EXPECT_EQ(scene.vis.get3DInteractorStyle(),
              scene.interactor->GetInteractorStyle());
}

TEST(SelectionReaction, RestartInvalidatesTheDeferredTeardown) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ReactionScene scene;
    QAction action;
    action.setCheckable(true);
    ReactionProbe reaction(&action, SelectionMode::SELECT_SURFACE_POINTS);
    reaction.setVisualizer(&scene.vis);

    reaction.actionTriggered(true);
    ASSERT_TRUE(reaction.isActive());
    reaction.endSelection();
    ASSERT_EQ(nullptr, cvRenderViewSelectionReaction::activeReaction());
    // endSelection queues its observer teardown; a new session started before
    // that lambda runs must not be torn down by it.
    reaction.beginSelection();
    ASSERT_TRUE(reaction.isActive());
    vtkSmartPointer<vtkInteractorStyle> restarted =
            vtkInteractorStyle::SafeDownCast(
                    scene.interactor->GetInteractorStyle());
    ASSERT_TRUE(OwnsSelectionObserver(restarted));

    RunDeferredTeardown();
    EXPECT_TRUE(reaction.isActive());
    EXPECT_TRUE(action.isChecked());
    EXPECT_TRUE(OwnsSelectionObserver(restarted));

    // With no new session, the deferred cleanup does run.
    reaction.endSelection();
    RunDeferredTeardown();
    EXPECT_FALSE(OwnsSelectionObserver(restarted));
}

TEST(SelectionReaction, DestroyingTheActiveReactionDropsTheStaticIdentity) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ReactionScene scene;
    QAction action;
    action.setCheckable(true);
    vtkSmartPointer<vtkInteractorStyle> sessionStyle;
    {
        ReactionProbe reaction(&action, SelectionMode::SELECT_SURFACE_POINTS);
        reaction.setVisualizer(&scene.vis);
        reaction.actionTriggered(true);
        ASSERT_EQ(&reaction, cvRenderViewSelectionReaction::activeReaction());
        sessionStyle = vtkInteractorStyle::SafeDownCast(
                scene.interactor->GetInteractorStyle());
        ASSERT_TRUE(OwnsSelectionObserver(sessionStyle));
    }
    EXPECT_EQ(nullptr, cvRenderViewSelectionReaction::activeReaction());
    EXPECT_FALSE(OwnsSelectionObserver(sessionStyle));
    // The static utility is safe with no session at all.
    cvRenderViewSelectionReaction::endActiveSelection();
}

TEST(SelectionReaction, EnableStateFollowsTheSelectionAndTheVisualizer) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ReactionScene scene;
    auto* manager = scene.manager;
    QAction clear, grow, shrink, polygon, rectangle;
    ReactionProbe clearReaction(&clear, SelectionMode::CLEAR_SELECTION);
    ReactionProbe growReaction(&grow, SelectionMode::GROW_SELECTION);
    ReactionProbe shrinkReaction(&shrink, SelectionMode::SHRINK_SELECTION);
    ReactionProbe polygonReaction(&polygon,
                                  SelectionMode::SELECT_SURFACE_POINTS_POLYGON);
    ReactionProbe rectangleReaction(&rectangle,
                                    SelectionMode::SELECT_SURFACE_POINTS);

    // One-shot commands need no view; they need a selection.
    EXPECT_FALSE(clear.isEnabled());
    EXPECT_FALSE(grow.isEnabled());
    EXPECT_FALSE(shrink.isEnabled());
    // Polygon shortcuts stay reachable before a view is bound.
    EXPECT_TRUE(polygon.isEnabled());
    EXPECT_FALSE(rectangle.isEnabled());

    auto actor = MakeSelectionActor(0, 0.0);
    auto* poly = vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
    manager->setCurrentSelection(
            MakeSelection({0}, cvSelectionData::POINTS, actor, poly, 0, {0}));
    clearReaction.updateEnableState();
    growReaction.updateEnableState();
    shrinkReaction.updateEnableState();
    EXPECT_TRUE(clear.isEnabled());
    EXPECT_TRUE(grow.isEnabled());
    EXPECT_FALSE(shrink.isEnabled()) << "no layer has been grown yet";

    rectangleReaction.setVisualizer(&scene.vis);
    EXPECT_TRUE(rectangle.isEnabled());
    rectangleReaction.setVisualizer(nullptr);
    EXPECT_FALSE(rectangle.isEnabled());

    // CLEAR is a one-shot command: it runs and leaves no active session.
    clearReaction.actionTriggered(false);
    EXPECT_TRUE(manager->currentSelection().isEmpty());
    EXPECT_EQ(nullptr, cvRenderViewSelectionReaction::activeReaction());
    clearReaction.updateEnableState();
    EXPECT_FALSE(clear.isEnabled());
}

TEST(SelectionReaction, ModifierResolutionPrefersTheKeyboardOverTheToolbar) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ReactionScene scene;
    auto* manager = scene.manager;
    QAction action;
    QActionGroup modifiers(&action);
    QAction addition;
    addition.setCheckable(true);
    addition.setData(static_cast<int>(SelectionModifier::SELECTION_ADDITION));
    modifiers.addAction(&addition);
    ReactionProbe reaction(&action, SelectionMode::SELECT_SURFACE_POINTS,
                           &modifiers);
    reaction.setVisualizer(&scene.vis);

    addition.setChecked(true);
    manager->setSelectionModifier(SelectionModifier::SELECTION_DEFAULT);
    EXPECT_EQ(static_cast<int>(SelectionModifier::SELECTION_ADDITION),
              reaction.getSelectionModifier());
    EXPECT_EQ(SelectionModifier::SELECTION_ADDITION,
              manager->getCurrentModifier());

    // Ctrl/Shift override the toolbar and are published back to the manager.
    struct Key {
        int control;
        int shift;
        SelectionModifier expected;
    };
    const Key keys[] = {
            {1, 0, SelectionModifier::SELECTION_ADDITION},
            {0, 1, SelectionModifier::SELECTION_SUBTRACTION},
            {1, 1, SelectionModifier::SELECTION_TOGGLE},
    };
    for (const Key& key : keys) {
        SCOPED_TRACE(static_cast<int>(key.expected));
        scene.interactor->SetControlKey(key.control);
        scene.interactor->SetShiftKey(key.shift);
        EXPECT_EQ(static_cast<int>(key.expected),
                  reaction.getSelectionModifier());
        EXPECT_EQ(key.expected, manager->getCurrentModifier());
    }
    // Releasing both keys hands the decision back to the toolbar; the manager
    // is reset to DEFAULT here because a resolved modifier is published to it.
    scene.interactor->SetControlKey(0);
    scene.interactor->SetShiftKey(0);
    manager->setSelectionModifier(SelectionModifier::SELECTION_DEFAULT);
    EXPECT_EQ(static_cast<int>(SelectionModifier::SELECTION_ADDITION),
              reaction.getSelectionModifier());
    EXPECT_EQ(SelectionModifier::SELECTION_ADDITION,
              manager->getCurrentModifier());
}

TEST(SelectionReaction, CompatibilityIsPerFieldAssociationFamily) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    QAction action;
    ReactionProbe cells(&action, SelectionMode::SELECT_SURFACE_CELLS);
    EXPECT_TRUE(cells.isCompatible(SelectionMode::SELECT_SURFACE_CELLS));
    EXPECT_TRUE(cells.isCompatible(SelectionMode::SELECT_FRUSTUM_CELLS));
    EXPECT_TRUE(
            cells.isCompatible(SelectionMode::SELECT_SURFACE_CELLS_POLYGON));
    EXPECT_FALSE(cells.isCompatible(SelectionMode::SELECT_SURFACE_POINTS));
    EXPECT_FALSE(cells.isCompatible(SelectionMode::SELECT_FRUSTUM_POINTS));
    EXPECT_TRUE(cells.isSelectingCells());

    ReactionProbe points(&action, SelectionMode::SELECT_FRUSTUM_POINTS);
    EXPECT_TRUE(points.isCompatible(SelectionMode::SELECT_SURFACE_POINTS));
    EXPECT_TRUE(
            points.isCompatible(SelectionMode::SELECT_SURFACE_POINTS_POLYGON));
    EXPECT_FALSE(points.isCompatible(SelectionMode::SELECT_SURFACE_CELLS));
    EXPECT_FALSE(points.isSelectingCells());
}

TEST(SelectionReaction, FinalizeCombinesModifiersAndKeepsEmptyPicksNoOp) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ReactionScene scene;
    auto* manager = scene.manager;
    QAction action;
    ReactionProbe reaction(&action, SelectionMode::SELECT_SURFACE_POINTS);
    reaction.setVisualizer(&scene.vis);
    QVector<cvSelectionData> published;
    auto connection = QObject::connect(
            &reaction, &cvRenderViewSelectionReaction::selectionFinished,
            [&](const cvSelectionData& value) { published.append(value); });

    const auto base = IdSelection({0, 1}, cvSelectionData::POINTS);
    const auto incoming = IdSelection({1, 2}, cvSelectionData::POINTS);
    manager->setCurrentSelection(base);

    // An empty pick never clears: CLEAR_SELECTION owns that gesture.
    reaction.finalizeSelection(
            cvSelectionData(),
            static_cast<int>(SelectionModifier::SELECTION_DEFAULT), "empty");
    EXPECT_TRUE(published.isEmpty());
    EXPECT_EQ(IdSet(base), IdSet(manager->currentSelection()));

    struct Case {
        SelectionModifier modifier;
        QSet<qint64> expected;
    };
    const Case cases[] = {
            {SelectionModifier::SELECTION_ADDITION, {0, 1, 2}},
            {SelectionModifier::SELECTION_SUBTRACTION, {0}},
            {SelectionModifier::SELECTION_TOGGLE, {0, 2}},
            {SelectionModifier::SELECTION_DEFAULT, {1, 2}},
    };
    for (const Case& item : cases) {
        SCOPED_TRACE(static_cast<int>(item.modifier));
        published.clear();
        manager->setCurrentSelection(base);
        reaction.finalizeSelection(incoming, static_cast<int>(item.modifier),
                                   "combine");
        ASSERT_EQ(1, published.size());
        EXPECT_EQ(item.expected, IdSet(published.front()));
        EXPECT_EQ(item.expected, IdSet(manager->currentSelection()));
    }
    QObject::disconnect(connection);
}