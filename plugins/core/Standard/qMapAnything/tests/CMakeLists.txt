add_executable( test_qmapanything_helpers test_map_anything_helpers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingModelCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingPi4Sampling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingReconstruction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingSceneMeta.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingSceneExport.cpp
)

target_include_directories( test_qmapanything_helpers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/core/AICore/include
)

find_package( Threads REQUIRED )

target_link_libraries( test_qmapanything_helpers PRIVATE
    CVCoreLib
    AICore
    3rdparty_googletest
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Threads::Threads
)

if( NOT MSVC )
    target_compile_options( test_qmapanything_helpers PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( test_qmapanything_helpers PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( test_qmapanything_helpers PRIVATE "-no-pie" )
    endif()
endif()

# MapAnythingSceneExport.cpp (pi4_scene_v1 ZIP writer) needs the same
# bundled zlib the plugin links (deflate + crc32).
if( TARGET 3rdparty_zlib )
    target_link_libraries( test_qmapanything_helpers PRIVATE 3rdparty_zlib )
else()
    find_package( ZLIB REQUIRED )
    target_link_libraries( test_qmapanything_helpers PRIVATE ZLIB::ZLIB )
endif()
# The Pi4 video sampler (MapAnythingPi4Sampling.cpp) shares the plugin's
# optional OpenCV decoder; its video-branch test runs only with it.
if( TARGET video_base )
    target_link_libraries( test_qmapanything_helpers PRIVATE video_base )
endif()

cloudviewer_set_bin_runtime_output_directory( test_qmapanything_helpers )
cloudviewer_add_test( NAME test_qmapanything_helpers COMMAND test_qmapanything_helpers )
cloudviewer_set_plugin_test_env(test_qmapanything_helpers)

# Pi4 page sample workflow (official example catalog -> shared Pi4Examples
# cache -> autofill / Use-test-data run; cache-miss, failure, closed-consumer
# and retained-ZIP repair paths) on the REAL MapAnythingDialog. The offline
# cases run on a synthetic member set; `--sample-cache ROOT` is the explicit
# real cold-download validation (absent data root, not a ctest).
add_executable( test_qmapanything_dialog test_map_anything_dialog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MapAnythingDialog.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingDialog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingModelCatalog.cpp
)
set_target_properties( test_qmapanything_dialog PROPERTIES AUTOMOC ON )
target_include_directories( test_qmapanything_dialog PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
)
target_compile_definitions( test_qmapanything_dialog PRIVATE AICore_ENABLED )
# The pi4 Video-mode preview embeds the shared VideoPlaybackWidget; link the
# same optional video_base the plugin uses (propagates HAS_OPENCV_FACE_CAPTURE
# and the widget include path). Without it the preview compiles out.
if( TARGET video_base )
    target_link_libraries( test_qmapanything_dialog PRIVATE video_base )
endif()
target_link_libraries( test_qmapanything_dialog PRIVATE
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
    target_compile_options( test_qmapanything_dialog PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( test_qmapanything_dialog PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( test_qmapanything_dialog PRIVATE "-no-pie" )
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory( test_qmapanything_dialog )
if( COMMAND aicore_register_test )
    aicore_register_test( NAME test_qmapanything_dialog TARGET test_qmapanything_dialog
        LABELS "capi;qmapanything;cvpluginapi" )
else()
    cloudviewer_add_test( NAME test_qmapanything_dialog COMMAND test_qmapanything_dialog )
endif()
cloudviewer_set_plugin_test_env_offscreen( test_qmapanything_dialog )

# Scene-studio staging regression: setScene paints before the plugin's
# addToDB, so the DB-liveness gate must not detach the dock at birth (grey
# playback toolbar after every pi4 run). Hermetic: synthetic two-frame
# scene + the shared app-interface mock, no assets.
add_executable( test_qmapanything_studio test_map_anything_studio.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MapAnythingSceneStudio.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingSceneStudio.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MapAnythingSceneOverlay.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingSceneOverlay.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingSceneExport.cpp
)
set_target_properties( test_qmapanything_studio PROPERTIES AUTOMOC ON )
target_include_directories( test_qmapanything_studio PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
    ${CMAKE_SOURCE_DIR}/plugins/core/Standard/qMPlane/tests/mocks
    ${CMAKE_SOURCE_DIR}/tests
)
target_link_libraries( test_qmapanything_studio PRIVATE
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
    target_link_libraries( test_qmapanything_studio PRIVATE 3rdparty_zlib )
else()
    find_package( ZLIB REQUIRED )
    target_link_libraries( test_qmapanything_studio PRIVATE ZLIB::ZLIB )
endif()
if( NOT MSVC )
    target_compile_options( test_qmapanything_studio PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( test_qmapanything_studio PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( test_qmapanything_studio PRIVATE "-no-pie" )
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory( test_qmapanything_studio )
cloudviewer_add_test( NAME test_qmapanything_studio COMMAND test_qmapanything_studio )
cloudviewer_set_plugin_test_env_offscreen( test_qmapanything_studio )

# GUI/headless closure harness: the REAL MapAnythingWorker (dialog thread)
# writing the merged cloud in the headless CLOUD_PLY byte layout. Driven by
# check_gui_headless_parity.py against -MAP_ANYTHING_RECONSTRUCT (needs a
# GGUF + images, so not a ctest). The pi4 page options (--video/--tracking/
# --scene-zip/--raw-dir) share the plugin's scene and export sources.
add_executable( map_anything_worker_parity_harness worker_parity_harness.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/MapAnythingWorker.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingWorker.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingModelCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingPi4Sampling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingReconstruction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingSceneMeta.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/MapAnythingSceneExport.cpp
)
set_target_properties( map_anything_worker_parity_harness PROPERTIES AUTOMOC ON )
target_include_directories( map_anything_worker_parity_harness PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
)
target_compile_definitions( map_anything_worker_parity_harness PRIVATE AICore_ENABLED )
target_link_libraries( map_anything_worker_parity_harness PRIVATE
    AICore
    CVCoreLib
    # MapAnythingGeometry.cpp includes <Eigen/Dense>; the project provider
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
    target_link_libraries( map_anything_worker_parity_harness PRIVATE video_base )
endif()
if( TARGET 3rdparty_zlib )
    target_link_libraries( map_anything_worker_parity_harness PRIVATE 3rdparty_zlib )
else()
    find_package( ZLIB REQUIRED )
    target_link_libraries( map_anything_worker_parity_harness PRIVATE ZLIB::ZLIB )
endif()
if( NOT MSVC )
    target_compile_options( map_anything_worker_parity_harness PRIVATE -Wall -Wextra -fPIC )
    set_target_properties( map_anything_worker_parity_harness PROPERTIES
        POSITION_INDEPENDENT_CODE ON )
    if( UNIX AND NOT APPLE )
        target_link_options( map_anything_worker_parity_harness PRIVATE "-no-pie" )
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory( map_anything_worker_parity_harness )
