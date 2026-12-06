# Unified unit-test entry for libs/VtkEngine.
#
# Layout mirrors the production owners: tests/<Owner>/test_<subject>.cpp owns
# the regression gate for libs/VtkEngine/<Owner>. Shared fixtures live at this
# root (SelectionTestSupport.h). One executable per subject, mirroring upstream
# VTK's per-module Testing/Cxx layout: a picking failure must not be reported
# as an algebra failure.
#
# Gated behind VTKENGINE_BUILD_TESTS so CI stays unaffected by default.
# `cmake --build <build> --target vtkengine-tests` builds every gate;
# `ctest --test-dir <build>` runs them.

enable_testing()
if (NOT TARGET gtest_main)
    include(${CloudViewer_3RDPARTY_DIR}/googletest/googletest.cmake)
endif ()

set(VTK_ENGINE_TEST_OWNERS AnnotationTools Converters SelectionTools VtkRendering
                           VtkUtils Visualization)
set(VTK_ENGINE_TESTS_AnnotationTools
    annotation
    annotation_box_widget
    annotation_tool)
set(VTK_ENGINE_TESTS_Converters
    cc2vtk_polyline_rgba)
set(VTK_ENGINE_TESTS_SelectionTools
    selection_algebra
    selection_filter
    selection_picking
    selection_pipeline
    selection_highlighter
    selection_exporter
    selection_reaction)
set(VTK_ENGINE_TESTS_VtkRendering
    composite_block_registry
    lod_actor_bounds)
set(VTK_ENGINE_TESTS_VtkUtils
    property_appearance)
set(VTK_ENGINE_TESTS_Visualization
    picking_target_lifetime
    planar_normal_arrow
    facet_scene_perf
    image_vis_occlusion)

set(VTK_ENGINE_TEST_TARGETS "")
foreach(owner IN LISTS VTK_ENGINE_TEST_OWNERS)
    foreach(subject IN LISTS VTK_ENGINE_TESTS_${owner})
        add_executable(test_${subject} ${owner}/test_${subject}.cpp)
        # Qt was built with -reduce-relocations: every target touching Qt
        # headers must compile with -fPIC (-fPIE is NOT enough, per qglobal.h).
        set_target_properties(test_${subject} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
        if(NOT MSVC)
            target_compile_options(test_${subject} PRIVATE -fPIC)
        endif()
        set(test_main gtest_main)
        if(subject STREQUAL "facet_scene_perf")
            set(test_main gtest)
        endif()
        target_link_libraries(test_${subject} PRIVATE
            QVTK_ENGINE_LIB
            3rdparty_vtk
            ${test_main})
        target_include_directories(test_${subject} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_CURRENT_SOURCE_DIR}/../VtkRendering/Core
            ${CMAKE_CURRENT_SOURCE_DIR}/../VtkUtils)
        cloudviewer_add_test(NAME ${subject} COMMAND test_${subject})
        cloudviewer_set_bin_runtime_output_directory(test_${subject})
        cloudviewer_set_plugin_test_env(${subject})
        if(subject STREQUAL "facet_scene_perf")
            # QOpenGLWidget needs the native QPA (xcb under the Linux CI Xvfb).
            # The unified CI profile sets offscreen for ordinary widget tests.
            set_property(TEST ${subject} APPEND PROPERTY
                ENVIRONMENT_MODIFICATION "QT_QPA_PLATFORM=unset:")
        endif()
        list(APPEND VTK_ENGINE_TEST_TARGETS test_${subject})
    endforeach()
endforeach()

add_custom_target(vtkengine-tests DEPENDS ${VTK_ENGINE_TEST_TARGETS})
