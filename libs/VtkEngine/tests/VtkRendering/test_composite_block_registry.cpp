// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Regression gate for the composite aggregation data layer — the structure
/// behind the massive-actor acceleration. Every case pins an invariant that
/// historically broke in the field (attribute revival on replace, hole reuse
/// after delete, group teardown on the last leaf) so the DB-tree
/// show/hide/delete/add pipes cannot silently regress again.
///
/// The selection gates live in their own per-topic files next to this one,
/// mirroring upstream VTK's one-subject-per-file Testing/Cxx layout.

#include "SelectionTestSupport.h"

using namespace cvSelectionTest;

class CompositeBlockRegistryTest : public ::testing::Test {
protected:
    void SetUp() override {
        group_ = "container#lw1";
        for (int i = 0; i < 3; ++i) {
            leaves_.push_back("leaf" + std::to_string(i));
        }
    }

    std::string group_;
    std::vector<std::string> leaves_;
    VtkRendering::CompositeBlockRegistry registry_;
};

TEST_F(CompositeBlockRegistryTest, RegisterAndReverseLookup) {
    for (int i = 0; i < 3; ++i) {
        registry_.setLeafBlock(leaves_[i], group_, MakeSingleVertexPolyData(i));
    }
    EXPECT_EQ(3, registry_.leafSlotCount(group_));
    EXPECT_TRUE(registry_.hasGroup(group_));
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(registry_.containsLeaf(leaves_[i]));
        EXPECT_EQ(group_, registry_.groupOfLeaf(leaves_[i]));
        EXPECT_EQ(leaves_[i], registry_.leafAtFlatIndex(group_, i));
    }
}

TEST_F(CompositeBlockRegistryTest, VisibilityTogglePerBlock) {
    for (int i = 0; i < 3; ++i) {
        registry_.setLeafBlock(leaves_[i], group_, MakeSingleVertexPolyData(i));
    }
    registry_.setLeafVisibility(leaves_[1], false);
    EXPECT_FALSE(registry_.blockVisible(group_, 1));
    EXPECT_TRUE(registry_.blockVisible(group_, 0));
    EXPECT_TRUE(registry_.blockVisible(group_, 2));
    registry_.setLeafVisibility(leaves_[1], true);
    EXPECT_TRUE(registry_.blockVisible(group_, 1));
}

// A hidden leaf whose geometry is re-registered (redraw replace) must STAY
// hidden: setLeafBlock migrates per-leaf display attributes. Reviving the
// hidden state here is the exact "ghost geometry" regression class.
TEST_F(CompositeBlockRegistryTest, ReplaceMigratesVisibility) {
    registry_.setLeafBlock(leaves_[0], group_, MakeSingleVertexPolyData(0));
    registry_.setLeafVisibility(leaves_[0], false);
    registry_.setLeafBlock(leaves_[0], group_, MakeSingleVertexPolyData(5));
    EXPECT_TRUE(registry_.containsLeaf(leaves_[0]));
    EXPECT_FALSE(registry_.blockVisible(group_, 0));
}

TEST_F(CompositeBlockRegistryTest, RemoveCreatesReusableHole) {
    for (int i = 0; i < 3; ++i) {
        registry_.setLeafBlock(leaves_[i], group_, MakeSingleVertexPolyData(i));
    }
    std::string emptied;
    EXPECT_TRUE(registry_.removeLeaf(leaves_[1], &emptied));
    EXPECT_TRUE(emptied.empty());  // two leaves remain: group survives
    EXPECT_FALSE(registry_.containsLeaf(leaves_[1]));
    EXPECT_EQ(std::string(), registry_.leafAtFlatIndex(group_, 1));

    // A new leaf reuses the hole (same flat slot), born visible.
    registry_.setLeafBlock("leafNew", group_, MakeSingleVertexPolyData(9));
    EXPECT_EQ(3, registry_.leafSlotCount(group_));
    EXPECT_EQ("leafNew", registry_.leafAtFlatIndex(group_, 1));
    EXPECT_TRUE(registry_.blockVisible(group_, 1));
}

TEST_F(CompositeBlockRegistryTest, LastLeafDestroysGroup) {
    registry_.setLeafBlock(leaves_[0], group_, MakeSingleVertexPolyData(0));
    std::string emptied;
    EXPECT_TRUE(registry_.removeLeaf(leaves_[0], &emptied));
    EXPECT_EQ(group_, emptied);
    EXPECT_FALSE(registry_.hasGroup(group_));
    EXPECT_EQ(0, registry_.leafSlotCount(group_));
}

TEST_F(CompositeBlockRegistryTest, PrefixCleanupRemovesGroupFamilies) {
    registry_.setLeafBlock(leaves_[0], group_, MakeSingleVertexPolyData(0));
    registry_.setLeafBlock(leaves_[1], "container#lw2",
                           MakeSingleVertexPolyData(1));
    EXPECT_TRUE(registry_.hasCompositeGroupWithPrefix("container"));
    EXPECT_EQ(2, registry_.removeCompositeGroupsByPrefix("container"));
    EXPECT_FALSE(registry_.hasGroup(group_));
    EXPECT_FALSE(registry_.hasGroup("container#lw2"));
    EXPECT_FALSE(registry_.containsLeaf(leaves_[0]));
}

// The change-detecting push (steady-pass de-churn) contract: an UNSET block
// reads back as visible, so the first hide is a real change, repeats are
// no-ops, and unknown leaves report no change. Pinning the read-back
// default here — the whole O(changed) steady-pass optimization rests on it.
TEST_F(CompositeBlockRegistryTest, SetVisibilityIfChangedSemantics) {
    registry_.setLeafBlock(leaves_[0], group_, MakeSingleVertexPolyData(0));

    // Fresh leaf: unset reads visible, so hiding IS a change.
    EXPECT_TRUE(registry_.setLeafVisibilityIfChanged(leaves_[0], false));
    EXPECT_FALSE(registry_.blockVisible(group_, 0));

    // Repeating the same state is a no-op (the steady-pass skip).
    EXPECT_FALSE(registry_.setLeafVisibilityIfChanged(leaves_[0], false));
    EXPECT_FALSE(registry_.blockVisible(group_, 0));

    // Flipping back is a change again.
    EXPECT_TRUE(registry_.setLeafVisibilityIfChanged(leaves_[0], true));
    EXPECT_TRUE(registry_.blockVisible(group_, 0));
    EXPECT_FALSE(registry_.setLeafVisibilityIfChanged(leaves_[0], true));

    // Unknown leaves report no change and must not create anything.
    EXPECT_FALSE(registry_.setLeafVisibilityIfChanged("ghost", false));
    EXPECT_FALSE(registry_.containsLeaf("ghost"));
}

// Line-family aggregation contract (#plw group family): the replay
// suspension evicts sensor groups by the "#lw" SUBSTRING, so the
// polyline/lineset family MUST NOT collide with it — a "#plw" group id
// contains no "#lw" substring (static lines keep aggregating through
// replays), while the container-scoped prefix teardown still reaches both
// families.
TEST_F(CompositeBlockRegistryTest, LineFamilyGroupIsolatedFromSensorFamily) {
    registry_.setLeafBlock("lineLeaf", "container#plw2",
                           MakeSingleVertexPolyData(0));
    registry_.setLeafBlock(leaves_[0], "container#lw1",
                           MakeSingleVertexPolyData(1));

    // The replay eviction filter (groupId.find("#lw") == npos → skip) must
    // NOT match the line family. If this ever fires, a rename of the
    // group-family suffix would let replays evict aggregated lines while
    // their dedicated actors no longer exist — lines would vanish.
    EXPECT_EQ(std::string::npos, std::string("container#plw2").find("#lw"));

    // Container-scoped teardown reaches BOTH families (leaf-level removal
    // and folder deletion share this path; the prefix is the bare container
    // viewID — groupKeyMatchesPrefix requires the next char to be '#', so
    // sibling containers that share a name stem stay untouched).
    EXPECT_EQ(2, registry_.groupIdsWithPrefix("container").size());
    EXPECT_EQ(2, registry_.removeCompositeGroupsByPrefix("container"));
    EXPECT_FALSE(registry_.containsLeaf("lineLeaf"));
    EXPECT_FALSE(registry_.containsLeaf(leaves_[0]));
    EXPECT_FALSE(registry_.hasGroup("container#plw2"));
    EXPECT_FALSE(registry_.hasGroup("container#lw1"));
}

TEST_F(CompositeBlockRegistryTest, LeafBlockTracksReplacementAndRemoval) {
    auto first = MakeSingleVertexPolyData(0);
    auto replacement = MakeSingleVertexPolyData(1);
    registry_.setLeafBlock(leaves_[0], group_, first);
    EXPECT_EQ(first.GetPointer(), registry_.leafBlock(leaves_[0]));
    registry_.setLeafBlock(leaves_[0], group_, replacement);
    EXPECT_EQ(replacement.GetPointer(), registry_.leafBlock(leaves_[0]));
    registry_.removeLeaf(leaves_[0]);
    EXPECT_EQ(nullptr, registry_.leafBlock(leaves_[0]));
    EXPECT_EQ(nullptr, registry_.leafBlock("unregistered"));
}

// This is deliberately in the existing gate: real view/source resolution,
// not a second test-only cutter. Run under xvfb-run on Linux.
TEST(CompositeSliceRegression, NestedAndPartitionedRepresentationState) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    int argc = 1;
    char name[] = "composite-slice";
    char* argv[] = {name, nullptr};
    std::unique_ptr<QApplication> app;
    if (!QCoreApplication::instance()) {
        QSurfaceFormat::setDefaultFormat(
                QVTKOpenGLNativeWidget::defaultFormat());
        app = std::make_unique<QApplication>(argc, argv);
    }
    ASSERT_NE(nullptr,
              qobject_cast<QApplication*>(QCoreApplication::instance()));
    if (ecvViewManager::instance().displayTools())
        GTEST_SKIP() << "Requires isolated display tools";
    ccPointCloud entity("composite source");
    entity.setVisible(true);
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
    } fixture;
    auto* view = fixture.view.get();
    auto* vis = view->getVisualizer3D();
    auto* renderer = vis->getCurrentRenderer();
    const auto id = entity.getViewId().toStdString();
    vtkNew<vtkCubeSource> cube;
    cube->Update();
    vtkNew<vtkPolyData> first, second;
    first->ShallowCopy(cube->GetOutput());
    second->DeepCopy(first);
    for (vtkIdType i = 0; i < second->GetNumberOfPoints(); ++i) {
        double point[3];
        second->GetPoint(i, point);
        point[0] += 3;
        second->GetPoints()->SetPoint(i, point);
    }
    vtkNew<vtkDoubleArray> heat;
    heat->SetName("heat");
    heat->SetNumberOfTuples(first->GetNumberOfPoints());
    heat->FillComponent(0, 15);
    first->GetPointData()->SetScalars(heat);
    second->GetPointData()->SetScalars(heat);
    ASSERT_TRUE(vis->addPointCloud(first, id));
    vis->setCurrentSourceObject(&entity, id);
    auto* source = vis->getActorById(id);
    ASSERT_NE(nullptr, source);
    source->SetPosition(2, 0, 0);
    source->GetProperty()->SetOpacity(0.8);
    vtkNew<vtkPlane> otherPlane;
    otherPlane->SetNormal(0, 1, 0);
    vtkNew<vtkLookupTable> table;
    table->SetRange(10, 20);
    table->Build();

    for (bool partitioned : {false, true}) {
        SCOPED_TRACE(partitioned ? "partitioned" : "nested multiblock");
        vtkSmartPointer<vtkCompositeDataSet> root;
        vtkSmartPointer<vtkDataObject> branch;
        if (partitioned) {
            vtkNew<vtkPartitionedDataSetCollection> collection;
            vtkNew<vtkPartitionedDataSet> partitions;
            partitions->SetPartition(0, first);
            partitions->SetPartition(1, second);
            partitions->SetNumberOfPartitions(3);  // empty leaf
            collection->SetPartitionedDataSet(0, partitions);
            root = collection;
            branch = partitions;
        } else {
            vtkNew<vtkMultiBlockDataSet> blocks, nested;
            nested->SetBlock(0, first);
            nested->SetBlock(1, second);
            vtkNew<vtkTable> nonGeometry;
            nested->SetBlock(2, nonGeometry);
            blocks->SetBlock(0, nested);
            root = blocks;
            branch = nested;
        }
        vtkNew<vtkCompositeDataDisplayAttributes> attrs;
        attrs->SetBlockVisibility(branch, false);
        attrs->SetBlockVisibility(first, true);
        attrs->SetBlockVisibility(second, true);
        attrs->SetBlockOpacity(branch, 0.4);
        attrs->SetBlockOpacity(first, 0.25);
        const double red[3] = {1, 0, 0};
        attrs->SetBlockColor(first, red);
        vtkSmartPointer<vtkMapper> mapper;
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 3, 0)
        if (partitioned) {
            vtkNew<vtkCompositePolyDataMapper> composite;
            composite->SetCompositeDataDisplayAttributes(attrs);
            attrs->SetBlockArrayName(branch, "heat");
            attrs->SetBlockScalarMode(branch,
                                      VTK_SCALAR_MODE_USE_POINT_FIELD_DATA);
            mapper = composite;
        } else
#endif
        {
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 5, 0)
            vtkNew<vtkCompositePolyDataMapper> composite;
#else
            vtkNew<vtkCompositePolyDataMapper2> composite;
#endif
            composite->SetCompositeDataDisplayAttributes(attrs);
            mapper = composite;
        }
        mapper->SetInputDataObject(root);
        mapper->SetLookupTable(table);
        mapper->SetScalarRange(10, 20);
        mapper->AddClippingPlane(otherPlane);
        source->SetMapper(mapper);
        // No manager representation is needed for a canonical source object.
        auto* lod = vtkPVLODActor::SafeDownCast(source);
        vtkNew<vtkPolyDataMapper> lowResolution;
        if (lod) {
            lowResolution->SetInputData(first);  // deliberately omits leaf 2
            lod->SetLODMapper(lowResolution);
            lod->SetEnableLOD(1);
        }
        view->enableSliceMode(true);
        auto local = vtkSmartPointer<vtkMapper>(
                lod ? lod->GetFullResolutionMapper() : source->GetMapper());
        if (lod) {
            EXPECT_EQ(0, lowResolution->GetNumberOfClippingPlanes());
            EXPECT_EQ(1, lod->GetLODMapper()->GetNumberOfClippingPlanes());
        }
        EXPECT_NE(mapper.GetPointer(), local.GetPointer());
        EXPECT_EQ(1, mapper->GetNumberOfClippingPlanes());
        EXPECT_EQ(2, local->GetNumberOfClippingPlanes());
        std::set<vtkActor*> original;
        auto* actors = renderer->GetActors();
        actors->InitTraversal();
        while (auto* actor = actors->GetNextActor()) original.insert(actor);
        auto cuts = [&]() {
            std::vector<vtkActor*> result;
            actors = renderer->GetActors();
            actors->InitTraversal();
            while (auto* actor = actors->GetNextActor())
                if (!original.count(actor)) result.push_back(actor);
            return result;
        };
        view->setMultiSlicePositions(2, {0});  // world Z, not camera XY enum
        ASSERT_EQ(2, cuts().size());
        bool firstSeen = false, secondSeen = false;
        for (auto* cut : cuts()) {
            EXPECT_FALSE(cut->GetPickable());
            EXPECT_EQ(2, cut->GetMapper()->GetNumberOfClippingPlanes());
            EXPECT_NE(table.GetPointer(), cut->GetMapper()->GetLookupTable());
            if (cut->GetBounds()[0] < 3) {
                firstSeen = true;
                EXPECT_NEAR(1.5, cut->GetBounds()[0], 1e-6);
                EXPECT_DOUBLE_EQ(0.25, cut->GetProperty()->GetOpacity());
                EXPECT_DOUBLE_EQ(1, cut->GetProperty()->GetDiffuseColor()[0]);
                if (!partitioned)
                    EXPECT_FALSE(cut->GetMapper()->GetScalarVisibility());
            } else {
                secondSeen = true;
                EXPECT_NEAR(4.5, cut->GetBounds()[0], 1e-6);
                EXPECT_DOUBLE_EQ(0.4, cut->GetProperty()->GetOpacity());
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 3, 0)
                if (partitioned) {
                    EXPECT_STREQ("heat", cut->GetMapper()->GetArrayName());
                    EXPECT_EQ(VTK_SCALAR_MODE_USE_POINT_FIELD_DATA,
                              cut->GetMapper()->GetScalarMode());
                }
#endif
            }
        }
        EXPECT_TRUE(firstSeen && secondSeen);
        attrs->SetBlockVisibility(second, false);
        source->SetPosition(3, 0, 0);
        view->updateScene();
        ASSERT_EQ(1, cuts().size());
        EXPECT_NEAR(2.5, cuts()[0]->GetBounds()[0], 1e-6);
        auto* representation =
                ecvRepresentationManager::instance().ensureRepresentation(
                        &entity, view);
        representation->setVisible(false);
        view->updateScene();
        EXPECT_TRUE(cuts().empty());
        representation->setVisible(true);
        view->updateScene();
        ASSERT_EQ(1, cuts().size());
        source->VisibilityOff();
        view->updateScene();
        EXPECT_TRUE(cuts().empty());
        EXPECT_EQ(1, local->GetNumberOfClippingPlanes());
        view->enableSliceMode(false);
        if (lod) {
            EXPECT_EQ(0, lod->GetLODMapper()->GetNumberOfClippingPlanes());
            lod->SetEnableLOD(0);
            lod->SetLODMapper(nullptr);
        }
        EXPECT_EQ(1, local->GetNumberOfClippingPlanes());
        EXPECT_EQ(otherPlane.GetPointer(),
                  local->GetClippingPlanes()->GetItem(0));
        EXPECT_DOUBLE_EQ(10, table->GetRange()[0]);
        EXPECT_DOUBLE_EQ(20, table->GetRange()[1]);
        view->clearMultiSlicePositions();
        source->VisibilityOn();
        source->SetPosition(2, 0, 0);
    }
}
