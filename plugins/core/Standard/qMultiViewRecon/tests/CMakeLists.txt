
# The plugin's BA source property (ACV_COLMAP_ENGINE_MACROS +
# -UEIGEN_MAX_ALIGN_BYTES + MULTIVIEWRECON_WITH_BA) is attached to the SOURCE
# path, and source properties reach every target in this directory. Targets
# that compile MultiViewReconBundleAdjust.cpp therefore either link the 3D
# Reconstruction library or must not see the BA branch at all; without the
# library the property is never set and the file compiles to its stub.
function( mvr_ba_link_colmap TARGET_NAME )
    if( TARGET ${COLMAP_LIB_NAME} )
        target_include_directories( ${TARGET_NAME} PRIVATE
            ${CLOUDVIEWER_EXTERNAL_INSTALL_DIR}/include
            ${COLMAP_SOURCE_DIR}/src
            ${COLMAP_SOURCE_DIR}/lib )
        target_link_libraries( ${TARGET_NAME} PRIVATE ${COLMAP_LIB_NAME} )
    endif()
endfunction()

add_executable( test_qmultiviewrecon_helpers test_multi_view_recon_helpers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconModelCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconPi4Sampling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconLoopSlam.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconLoopExport.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconLoopFilter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconReconstruction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconEvaluation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconBundleAdjust.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconSceneMeta.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconSceneExport.cpp
)

target_include_directories( test_qmultiviewrecon_helpers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/core/AICore/include
)

find_package( Threads REQUIRED )

target_link_libraries( test_qmultiviewrecon_helpers PRIVATE
    CVCoreLib
    AICore
    3rdparty_googletest
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Threads::Threads
)

if( NOT MSVC )
    target_compile_options( test_qmultiviewrecon_helpers PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( test_qmultiviewrecon_helpers PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( test_qmultiviewrecon_helpers PRIVATE "-no-pie" )
    endif()
endif()

# MultiViewReconSceneExport.cpp (pi4_scene_v1 ZIP writer) needs the same
# bundled zlib the plugin links (deflate + crc32).
if( TARGET 3rdparty_zlib )
    target_link_libraries( test_qmultiviewrecon_helpers PRIVATE 3rdparty_zlib )
else()
    find_package( ZLIB REQUIRED )
    target_link_libraries( test_qmultiviewrecon_helpers PRIVATE ZLIB::ZLIB )
endif()
# The Pi4 video sampler (MultiViewReconPi4Sampling.cpp) shares the plugin's
# optional OpenCV decoder; its video-branch test runs only with it.
if( TARGET video_base )
    target_link_libraries( test_qmultiviewrecon_helpers PRIVATE video_base )
endif()

mvr_ba_link_colmap( test_qmultiviewrecon_helpers )
cloudviewer_set_bin_runtime_output_directory( test_qmultiviewrecon_helpers )
cloudviewer_add_test( NAME test_qmultiviewrecon_helpers COMMAND test_qmultiviewrecon_helpers )
cloudviewer_set_plugin_test_env(test_qmultiviewrecon_helpers)

# Pi4 page sample workflow (official example catalog -> shared Pi4Examples
# cache -> autofill / Use-test-data run; cache-miss, failure, closed-consumer
# and retained-ZIP repair paths) on the REAL MultiViewReconDialog. The offline
# cases run on a synthetic member set; `--sample-cache ROOT` is the explicit
# real cold-download validation (absent data root, not a ctest).
add_executable( test_qmultiviewrecon_dialog test_multi_view_recon_dialog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MultiViewReconDialog.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconDialog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconModelCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconBundleAdjust.cpp
)
set_target_properties( test_qmultiviewrecon_dialog PROPERTIES AUTOMOC ON )
target_include_directories( test_qmultiviewrecon_dialog PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
)
target_compile_definitions( test_qmultiviewrecon_dialog PRIVATE AICore_ENABLED )
# The pi4 Video-mode preview embeds the shared VideoPlaybackWidget; link the
# same optional video_base the plugin uses (propagates HAS_OPENCV_FACE_CAPTURE
# and the widget include path). Without it the preview compiles out.
if( TARGET video_base )
    target_link_libraries( test_qmultiviewrecon_dialog PRIVATE video_base )
endif()
target_link_libraries( test_qmultiviewrecon_dialog PRIVATE
    AICore
    CVPluginAPI
    CVCoreLib
    3rdparty_googletest
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Qt${QT_VERSION_MAJOR}::Widgets
    Qt${QT_VERSION_MAJOR}::Network
    Threads::Threads
)
if( NOT MSVC )
    target_compile_options( test_qmultiviewrecon_dialog PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( test_qmultiviewrecon_dialog PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( test_qmultiviewrecon_dialog PRIVATE "-no-pie" )
    endif()
endif()
mvr_ba_link_colmap( test_qmultiviewrecon_dialog )
cloudviewer_set_bin_runtime_output_directory( test_qmultiviewrecon_dialog )
if( COMMAND aicore_register_test )
    aicore_register_test( NAME test_qmultiviewrecon_dialog TARGET test_qmultiviewrecon_dialog
        LABELS "capi;qmultiviewrecon;cvpluginapi" )
else()
    cloudviewer_add_test( NAME test_qmultiviewrecon_dialog COMMAND test_qmultiviewrecon_dialog )
endif()
cloudviewer_set_plugin_test_env_offscreen( test_qmultiviewrecon_dialog )

# Scene-studio staging regression: setScene paints before the plugin's
# addToDB, so the DB-liveness gate must not detach the dock at birth (grey
# playback toolbar after every pi4 run). Hermetic: synthetic two-frame
# scene + the shared app-interface mock, no assets.
add_executable( test_qmultiviewrecon_studio test_multi_view_recon_studio.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MultiViewReconSceneStudio.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconSceneStudio.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MultiViewReconSceneOverlay.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconSceneOverlay.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconSceneExport.cpp
)
set_target_properties( test_qmultiviewrecon_studio PROPERTIES AUTOMOC ON )
target_include_directories( test_qmultiviewrecon_studio PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
    ${CMAKE_SOURCE_DIR}/plugins/core/Standard/qMPlane/tests/mocks
    ${CMAKE_SOURCE_DIR}/tests
)
target_link_libraries( test_qmultiviewrecon_studio PRIVATE
    CVCoreLib
    CV_DB_LIB
    QVTK_ENGINE_LIB
    CVPluginAPI
    AICore
    3rdparty_googletest
    gmock
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Qt${QT_VERSION_MAJOR}::Widgets
    Threads::Threads
)
if( TARGET 3rdparty_zlib )
    target_link_libraries( test_qmultiviewrecon_studio PRIVATE 3rdparty_zlib )
else()
    find_package( ZLIB REQUIRED )
    target_link_libraries( test_qmultiviewrecon_studio PRIVATE ZLIB::ZLIB )
endif()
if( NOT MSVC )
    target_compile_options( test_qmultiviewrecon_studio PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( test_qmultiviewrecon_studio PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( test_qmultiviewrecon_studio PRIVATE "-no-pie" )
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory( test_qmultiviewrecon_studio )
cloudviewer_add_test( NAME test_qmultiviewrecon_studio COMMAND test_qmultiviewrecon_studio )
cloudviewer_set_plugin_test_env_offscreen( test_qmultiviewrecon_studio )

# DB-tree export contract of the real plugin (QPluginLoader + mock app):
# MoGe-2/MoGe-3 cloud/depth/mask (+ MoGe-3 normals) and intrinsics metadata
# vs the posed-model depth/conf/camera folders.
add_executable( test_qmultiviewrecon_db_export test_multi_view_recon_db_export.cpp
)
set_target_properties( test_qmultiviewrecon_db_export PROPERTIES AUTOMOC ON )
target_include_directories( test_qmultiviewrecon_db_export PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginStub/include
    ${CMAKE_SOURCE_DIR}/libs/CV_db/include
    ${CMAKE_SOURCE_DIR}/plugins/core/Standard/qMPlane/tests/mocks
)
target_link_libraries( test_qmultiviewrecon_db_export PRIVATE
    CV_DB_LIB
    CVCoreLib
    CVPluginAPI
    CVPluginStub
    AICore
    3rdparty_googletest
    gmock
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Qt${QT_VERSION_MAJOR}::Widgets
    Threads::Threads
)
if( NOT MSVC )
    target_compile_options( test_qmultiviewrecon_db_export PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( test_qmultiviewrecon_db_export PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( test_qmultiviewrecon_db_export PRIVATE "-no-pie" )
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory( test_qmultiviewrecon_db_export )
cloudviewer_add_test( NAME test_qmultiviewrecon_db_export
    COMMAND test_qmultiviewrecon_db_export QMULTIVIEWRECON_PLUGIN
    LABELS "capi;qmultiviewrecon;cvpluginapi" )
cloudviewer_set_plugin_test_env_offscreen( test_qmultiviewrecon_db_export )

# GUI/headless closure harness: the REAL MultiViewReconWorker (dialog thread)
# writing the merged cloud in the headless CLOUD_PLY byte layout. Driven by
# check_gui_headless_parity.py against -MULTI_VIEW_RECONSTRUCT (needs a
# GGUF + images, so not a ctest). The pi4 page options (--video/--tracking/
# --scene-zip/--raw-dir) share the plugin's scene and export sources.
add_executable( multi_view_recon_worker_parity_harness worker_parity_harness.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MultiViewReconWorker.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconWorker.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconModelCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconPi4Sampling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconLoopSlam.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconReconstruction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconEvaluation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconBundleAdjust.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconSceneMeta.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconSceneExport.cpp
)
set_target_properties( multi_view_recon_worker_parity_harness PROPERTIES AUTOMOC ON )
target_include_directories( multi_view_recon_worker_parity_harness PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
)
target_compile_definitions( multi_view_recon_worker_parity_harness PRIVATE AICore_ENABLED )
target_link_libraries( multi_view_recon_worker_parity_harness PRIVATE
    AICore
    CVCoreLib
    # MultiViewReconGeometry.cpp includes <Eigen/Dense>; the project provider
    # retains the same include/dependency contract for system and vendored Eigen.
    3rdparty_eigen3
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Qt${QT_VERSION_MAJOR}::Concurrent
    Threads::Threads
)
# Same optional closures as the plugin: the shared video decoder (video
# sampling) and the bundled zlib (pi4_scene_v1 ZIP writer).
if( TARGET video_base )
    target_link_libraries( multi_view_recon_worker_parity_harness PRIVATE video_base )
endif()
if( TARGET 3rdparty_zlib )
    target_link_libraries( multi_view_recon_worker_parity_harness PRIVATE 3rdparty_zlib )
else()
    find_package( ZLIB REQUIRED )
    target_link_libraries( multi_view_recon_worker_parity_harness PRIVATE ZLIB::ZLIB )
endif()
if( NOT MSVC )
    target_compile_options( multi_view_recon_worker_parity_harness PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( multi_view_recon_worker_parity_harness PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( multi_view_recon_worker_parity_harness PRIVATE "-no-pie" )
    endif()
endif()
mvr_ba_link_colmap( multi_view_recon_worker_parity_harness )
cloudviewer_set_bin_runtime_output_directory( multi_view_recon_worker_parity_harness )

# Optional bundle-adjustment post-processing contract (hermetic: a synthetic
# ray-cast pinhole scene, no model / images / GPU). Needs the 3D
# Reconstruction library, so the target exists only when ColmapLib does; the
# stage itself compiles to a stub otherwise and every case skips.
if( TARGET ${COLMAP_LIB_NAME} )
    set( _MVR_BA_TEST_SRC
         ${CMAKE_CURRENT_SOURCE_DIR}/../src/MultiViewReconBundleAdjust.cpp )
    add_executable( test_qmultiviewrecon_ba test_multi_view_recon_ba.cpp
        ${_MVR_BA_TEST_SRC}
    )
    target_include_directories( test_qmultiviewrecon_ba PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
        ${CLOUDVIEWER_EXTERNAL_INSTALL_DIR}/include
        ${COLMAP_SOURCE_DIR}/src
        ${COLMAP_SOURCE_DIR}/lib
    )
    if( DEFINED ACV_COLMAP_ENGINE_MACROS AND ACV_COLMAP_ENGINE_MACROS )
        set_property( SOURCE ${_MVR_BA_TEST_SRC} APPEND PROPERTY
            COMPILE_DEFINITIONS "${ACV_COLMAP_ENGINE_MACROS}" )
    endif()
    set_property( SOURCE ${_MVR_BA_TEST_SRC} APPEND PROPERTY
        COMPILE_DEFINITIONS "MULTIVIEWRECON_WITH_BA" )
    if( MSVC )
        set_property( SOURCE ${_MVR_BA_TEST_SRC} APPEND PROPERTY
            COMPILE_OPTIONS "/UEIGEN_MAX_ALIGN_BYTES" )
    else()
        set_property( SOURCE ${_MVR_BA_TEST_SRC} APPEND PROPERTY
            COMPILE_OPTIONS "-UEIGEN_MAX_ALIGN_BYTES" )
    endif()
    if( RECONSTRUCTION_CASPAR_ENABLED AND CUDA_ENABLED )
        set_property( SOURCE ${_MVR_BA_TEST_SRC} APPEND PROPERTY
            COMPILE_DEFINITIONS "MULTIVIEWRECON_BA_CASPAR" )
    endif()
    target_link_libraries( test_qmultiviewrecon_ba PRIVATE
        ${COLMAP_LIB_NAME}
        AICore
        CVCoreLib
        3rdparty_eigen3
        3rdparty_googletest
        Threads::Threads
    )
    if( NOT MSVC )
        target_compile_options( test_qmultiviewrecon_ba PRIVATE -Wall -Wextra -fPIC )
        set_target_properties( test_qmultiviewrecon_ba PROPERTIES
            POSITION_INDEPENDENT_CODE ON )
        if( UNIX AND NOT APPLE )
            target_link_options( test_qmultiviewrecon_ba PRIVATE "-no-pie" )
        endif()
    endif()
    cloudviewer_set_bin_runtime_output_directory( test_qmultiviewrecon_ba )
    # ctest name == CMake target name (a mismatch once broke the gate).
    cloudviewer_add_test( NAME test_qmultiviewrecon_ba
        COMMAND test_qmultiviewrecon_ba )
    cloudviewer_set_plugin_test_env( test_qmultiviewrecon_ba )
endif()
