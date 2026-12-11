if(NOT TARGET 3rdparty_googletest)
    message(STATUS "qYOLO tests: googletest not available — skipping")
    return()
endif()

add_executable(test_qyolo_helpers test_yolo_helpers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/YOLOModelCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/YOLOLiveInferWorker.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/YOLOLiveInferWorker.h
)
set_target_properties(test_qyolo_helpers PROPERTIES AUTOMOC ON)
target_compile_definitions(test_qyolo_helpers PRIVATE AICore_ENABLED)

target_include_directories(test_qyolo_helpers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
)

find_package(Threads REQUIRED)

target_link_libraries(test_qyolo_helpers PRIVATE
    CVCoreLib
    AICore
    tracking_base
    3rdparty_googletest
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Qt${QT_VERSION_MAJOR}::Sql
    Qt${QT_VERSION_MAJOR}::Widgets
    Threads::Threads
)

if(NOT MSVC)
    target_compile_options(test_qyolo_helpers PRIVATE -Wall -Wextra -fPIC)
    set_target_properties(test_qyolo_helpers PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    # Apple ld64 warns "argument unused" for -no-pie; keep it GNU-only.
    if(UNIX AND NOT APPLE)
        target_link_options(test_qyolo_helpers PRIVATE "-no-pie")
    endif()
endif()

cloudviewer_set_bin_runtime_output_directory(test_qyolo_helpers)
cloudviewer_add_test(NAME test_qyolo_helpers COMMAND test_qyolo_helpers
    --gtest_filter=-YOLOLiveModel.*)
cloudviewer_set_plugin_test_env(test_qyolo_helpers)
cloudviewer_add_test(NAME test_qyolo_live_reid COMMAND test_qyolo_helpers
    --gtest_filter=YOLOLiveModel.*)
set_tests_properties(test_qyolo_live_reid PROPERTIES
    LABELS "model" SKIP_RETURN_CODE 77)
cloudviewer_set_plugin_test_env(test_qyolo_live_reid)

# Shared AICore tracking through the plugin compatibility transport.
add_executable(test_qyolo_tracker test_qyolo_tracker.cpp)

target_include_directories(test_qyolo_tracker PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(test_qyolo_tracker PRIVATE
    tracking_base
    3rdparty_googletest
    Threads::Threads
)


if(NOT MSVC)
    target_compile_options(test_qyolo_tracker PRIVATE -Wall -Wextra -fPIC)
    set_target_properties(test_qyolo_tracker PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    if(UNIX AND NOT APPLE)
        target_link_options(test_qyolo_tracker PRIVATE "-no-pie")
    endif()
endif()

cloudviewer_set_bin_runtime_output_directory(test_qyolo_tracker)
cloudviewer_add_test(NAME test_qyolo_tracker COMMAND test_qyolo_tracker)
cloudviewer_set_plugin_test_env(test_qyolo_tracker)

# Track-parity harness (official-runtime field-by-field comparison; driven by
# tests/track_parity_check.py, not a ctest).
add_executable(track_parity_harness track_parity_harness.cpp)
target_include_directories(track_parity_harness PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(track_parity_harness PRIVATE tracking_base 3rdparty_googletest
    Threads::Threads)
if(NOT MSVC)
    target_compile_options(track_parity_harness PRIVATE -Wall -Wextra -fPIC)
    set_target_properties(track_parity_harness PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    if(UNIX AND NOT APPLE)
        target_link_options(track_parity_harness PRIVATE "-no-pie")
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory(track_parity_harness)
