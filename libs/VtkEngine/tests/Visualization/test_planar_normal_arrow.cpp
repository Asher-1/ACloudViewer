// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Regression gate for the planar-entity normal arrow pose and retained
/// rendering.
///
/// The facet/plane normal arrow is a shared unit template posed through
/// CC_DRAW_CONTEXT::transformInfo. Two writers used to race for the actor's
/// UserTransform: transformEntities wrote the correct pose, then the trailing
/// GL-trans pass in VtkDisplayTools::draw reset it to identity — the arrow
/// rendered as a tiny stick at the world origin, detached from its facet.
/// The arrow must also survive plain redraws without being rebuilt (retained
/// mode), and disappear when the normal is hidden.
///
/// Owner: CV_db ccPlanarEntityInterface, exercised through vtkGLView.

#include <QVTKOpenGLNativeWidget.h>
#include <ecvFacet.h>
#include <ecvHObject.h>
#include <ecvPlane.h>
#include <ecvPointCloud.h>
#include <ecvRepresentationManager.h>
#include <ecvViewManager.h>
#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkLinearTransform.h>
#include <vtkProperty.h>
#include <vtkRenderer.h>

#include <QApplication>
#include <QMainWindow>
#include <QSurfaceFormat>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

#include "Visualization/VtkDisplayTools.h"
#include "Visualization/vtkGLView.h"

namespace {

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

// Builds a square facet centered at `center` with the given unit normal.
ccFacet* MakeFacet(const CCVector3& center,
                   const CCVector3& normal,
                   ccPointCloud& cloud) {
    CCVector3 u = normal.cross(CCVector3(1, 0, 0));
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

// World position of every actor that carries a UserTransform (the arrow
// instances). Ordinary facet/contour actors have none.
std::vector<std::pair<vtkActor*, CCVector3>> PosedActors(vtkRenderer* ren) {
    std::vector<std::pair<vtkActor*, CCVector3>> out;
    vtkActorCollection* actors = ren->GetActors();
    actors->InitTraversal();
    while (vtkActor* actor = actors->GetNextActor()) {
        vtkLinearTransform* t = actor->GetUserTransform();
        if (!t) continue;
        double p[3] = {0, 0, 0};
        t->TransformPoint(p, p);
        out.emplace_back(actor, CCVector3(static_cast<float>(p[0]),
                                          static_cast<float>(p[1]),
                                          static_cast<float>(p[2])));
    }
    return out;
}

bool Near(const CCVector3& a, const CCVector3& b, float tol = 1e-3f) {
    return (a - b).norm() < tol;
}

}  // namespace

TEST(PlanarNormalArrow, PoseFollowsFacetAndSurvivesRedraw) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    if (ecvViewManager::instance().displayTools())
        GTEST_SKIP() << "Requires isolated display tools";

    // The reported case: facet far from the origin with a tilted normal.
    const CCVector3 center(2.14628f, 1.9161f, 1.57332f);
    CCVector3 normal(0.249657f, 0.542017f, 0.802427f);
    normal.normalize();
    const CCVector3 center2 = center + CCVector3(5, 0, 0);

    ccPointCloud cloud1("arrow-source-1"), cloud2("arrow-source-2");
    ccHObject root("arrow-pose-root");
    ViewFixture fixture;
    auto* view = fixture.view.get();
    ASSERT_NE(nullptr, view);
    ccFacet* facet1 = MakeFacet(center, normal, cloud1);
    ccFacet* facet2 = MakeFacet(center2, normal, cloud2);
    ASSERT_NE(nullptr, facet1);
    ASSERT_NE(nullptr, facet2);
    ASSERT_GT(facet1->getSurface(), 0)
            << "The area-based arrow fixture requires CGAL triangulation";
    ASSERT_GT(facet2->getSurface(), 0);
    // Distinct contour colors: each arrow must carry its OWN facet's color,
    // not the shared template's last-writer color.
    facet1->setColor(ecvColor::Rgb(255, 0, 0));
    facet2->setColor(ecvColor::Rgb(0, 0, 255));
    root.addChild(facet1);
    root.addChild(facet2);
    view->setSceneDB(&root);
    ecvViewManager::instance().setActiveView(view);
    fixture.window.resize(640, 480);
    fixture.window.show();
    QApplication::processEvents();

    auto* vis = view->getVisualizer3D();
    ASSERT_NE(nullptr, vis);
    vtkRenderer* ren = vis->getCurrentRenderer();
    ASSERT_NE(nullptr, ren);

    facet1->setOpacity(0.12f);
    view->setObjectLightIntensity(facet1->getViewId(), 0.4, false);
    view->setObjectLightIntensity(facet2->getViewId(), 0.8, false);

    // Expected arrow centers: the unit cylinder spans local z [-0.45, 0.45]
    // and is shifted by 0.45*scale along the normal; the cone by 0.9*scale.
    const float scale1 = std::sqrt(facet1->getSurface());
    const float scale2 = std::sqrt(facet2->getSurface());
    const CCVector3 body1 = center + (0.45f * scale1) * normal;
    const CCVector3 head1 = center + (0.9f * scale1) * normal;
    const CCVector3 body2 = center2 + (0.45f * scale2) * normal;
    const CCVector3 head2 = center2 + (0.9f * scale2) * normal;

    view->redraw(false, true);
    auto posed = PosedActors(ren);
    ASSERT_EQ(4u, posed.size()) << "one body + one head per facet";
    int matched = 0;
    for (const auto& entry : posed) {
        const bool first =
                Near(entry.second, body1) || Near(entry.second, head1);
        const bool second =
                Near(entry.second, body2) || Near(entry.second, head2);
        if (!first && !second) continue;
        ++matched;
        EXPECT_NEAR(first ? 0.12 : 1.0,
                    entry.first->GetProperty()->GetOpacity(), 1e-6);
        EXPECT_NEAR(0.1 + (first ? 0.4 : 0.8) * 0.2,
                    entry.first->GetProperty()->GetAmbient(), 1e-6);
        EXPECT_NEAR((first ? 0.4 : 0.8) * 0.7,
                    entry.first->GetProperty()->GetDiffuse(), 1e-6);
        // GetColor() recomputes the ambient+diffuse+specular composite; the
        // per-entity tint lives in the diffuse color SetColor writes.
        double rgb[3] = {0, 0, 0};
        entry.first->GetProperty()->GetDiffuseColor(rgb);
        const double expect[3] = {first ? 1.0 : 0.0, 0.0, first ? 0.0 : 1.0};
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(expect[c], rgb[c], 1e-2)
                    << "arrow keeps its own facet's contour color";
        }
    }
    EXPECT_EQ(4, matched)
            << "every arrow sits on its own facet, not the origin";

    // Retained mode: a plain redraw keeps the SAME actors at the SAME pose
    // (the old code deleted and rebuilt them every frame).
    view->redraw(false, false);
    auto posedAgain = PosedActors(ren);
    ASSERT_EQ(posed.size(), posedAgain.size());
    for (size_t i = 0; i < posed.size(); ++i) {
        EXPECT_EQ(posed[i].first, posedAgain[i].first);
        EXPECT_TRUE(Near(posed[i].second, posedAgain[i].second));
    }

    // Slider previews update the retained instances without a draw-tree pass.
    facet1->setNormalVectorOpacity(view, 0.37);
    facet1->setNormalVectorLightIntensity(view, 0.2);
    for (const auto& entry : posedAgain) {
        const bool first =
                Near(entry.second, body1) || Near(entry.second, head1);
        EXPECT_NEAR(first ? 0.37 : 1.0,
                    entry.first->GetProperty()->GetOpacity(), 1e-6);
        EXPECT_NEAR(0.1 + (first ? 0.2 : 0.8) * 0.2,
                    entry.first->GetProperty()->GetAmbient(), 1e-6);
    }

    // Both views display the same entities. Keep the first view active to
    // prove explicit calls to the second cannot fall back to the active one.
    {
        std::unique_ptr<vtkGLView> other(
                vtkGLView::Create(&fixture.window, false, false));
        other->setSceneDB(&root);
        root.addToDisplay_recursive(view);
        root.addToDisplay_recursive(other.get());
        auto* rep = ecvRepresentationManager::instance().ensureRepresentation(
                facet1, other.get());
        auto properties = rep->properties();
        properties.opacity = 0.73f;
        rep->setProperties(properties);
        other->setObjectLightIntensity(facet1->getViewId(), 0.9, false);
        facet1->setRedraw(true);
        facet2->setRedraw(true);
        other->redraw(false, true);
        auto secondView =
                PosedActors(other->getVisualizer3D()->getCurrentRenderer());
        ASSERT_EQ(4u, secondView.size());
        for (const auto& entry : secondView) {
            const bool first =
                    Near(entry.second, body1) || Near(entry.second, head1);
            EXPECT_NEAR(first ? 0.73 : 1.0,
                        entry.first->GetProperty()->GetOpacity(), 1e-6);
            EXPECT_NEAR(0.1 + (first ? 0.9 : 1.0) * 0.2,
                        entry.first->GetProperty()->GetAmbient(), 1e-6);
        }
        facet1->setNormalVectorOpacity(other.get(), 0.66);
        facet1->setNormalVectorLightIntensity(other.get(), 0.1);
        for (const auto& entry : posedAgain) {
            const bool first =
                    Near(entry.second, body1) || Near(entry.second, head1);
            EXPECT_NEAR(first ? 0.37 : 1.0,
                        entry.first->GetProperty()->GetOpacity(), 1e-6);
            EXPECT_NEAR(0.1 + (first ? 0.2 : 0.8) * 0.2,
                        entry.first->GetProperty()->GetAmbient(), 1e-6);
        }
    }

    // Hiding the normal removes exactly that facet's arrow actors.
    facet1->showNormalVector(false);
    facet1->setRedraw(true);
    view->redraw(false, true);
    auto remaining = PosedActors(ren);
    ASSERT_EQ(2u, remaining.size());
    for (const auto& entry : remaining) {
        EXPECT_TRUE(Near(entry.second, body2) || Near(entry.second, head2));
    }

    root.removeAllChildren();
}

TEST(PlanarNormalArrow, PlaneUsesTheSameInstanceAppearanceContract) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    ccHObject root("plane-arrow-root");
    ViewFixture fixture;
    auto* view = fixture.view.get();
    auto* plane = new ccPlane(2, 3);
    root.addChild(plane);
    plane->setVisible(true);
    plane->setEnabled(true);
    plane->showNormalVector(true);
    plane->setOpacity(0.26f);
    view->setSceneDB(&root);
    ecvViewManager::instance().setActiveView(view);
    view->setObjectLightIntensity(plane->getViewId(), 0.6, false);
    view->redraw(false, true);
    auto arrows = PosedActors(view->getVisualizer3D()->getCurrentRenderer());
    ASSERT_EQ(2u, arrows.size());
    for (const auto& entry : arrows) {
        EXPECT_NEAR(0.26, entry.first->GetProperty()->GetOpacity(), 1e-6);
        EXPECT_NEAR(0.22, entry.first->GetProperty()->GetAmbient(), 1e-6);
    }
    plane->setNormalVectorOpacity(view, 0.48);
    for (const auto& entry : arrows)
        EXPECT_NEAR(0.48, entry.first->GetProperty()->GetOpacity(), 1e-6);
    root.removeAllChildren();
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) return RUN_ALL_TESTS();
#endif
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    QApplication app(argc, argv);
    return RUN_ALL_TESTS();
}
