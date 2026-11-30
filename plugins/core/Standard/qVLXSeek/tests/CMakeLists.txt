add_executable(test_qvlxseek_dialog test_vlxseek_dialog.cpp
    ../src/VLXSeekDialog.cpp ../src/VLXSeekModelCatalog.cpp
    ../src/VLXSeekWorker.cpp ../include/VLXSeekDialog.h
    ../include/VLXSeekWorker.h)
set_target_properties(test_qvlxseek_dialog PROPERTIES AUTOMOC ON
    CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
target_include_directories(test_qvlxseek_dialog PRIVATE ../include)
target_compile_definitions(test_qvlxseek_dialog PRIVATE AICore_ENABLED)
target_link_libraries(test_qvlxseek_dialog PRIVATE
    AICore CVPluginAPI Qt::Core Qt::Gui Qt::Widgets Qt::Network gtest)
if(NOT MSVC)
    target_compile_options(test_qvlxseek_dialog PRIVATE -fPIC)
    if(NOT APPLE)
        target_link_options(test_qvlxseek_dialog PRIVATE -no-pie)
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory(test_qvlxseek_dialog)
if(COMMAND aicore_register_test)
    aicore_register_test(NAME test_qvlxseek_dialog
        TARGET test_qvlxseek_dialog LABELS "cvpluginapi;vlxseek;capi")
else()
    cloudviewer_add_test(NAME test_qvlxseek_dialog COMMAND test_qvlxseek_dialog)
endif()
cloudviewer_set_plugin_test_env_offscreen(test_qvlxseek_dialog)

# Real-asset smoke for the persistent-worker context cache (modelLoadMs==0
# on the second run). Skips honestly (exit 77) without the three-model set.
add_executable(test_qvlxseek_ctx_reuse test_vlxseek_ctx_reuse.cpp
    ../src/VLXSeekWorker.cpp ../src/VLXSeekModelCatalog.cpp
    ../include/VLXSeekWorker.h)
set_target_properties(test_qvlxseek_ctx_reuse PROPERTIES AUTOMOC ON
    CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
target_include_directories(test_qvlxseek_ctx_reuse PRIVATE ../include)
target_compile_definitions(test_qvlxseek_ctx_reuse PRIVATE AICore_ENABLED)
target_link_libraries(test_qvlxseek_ctx_reuse PRIVATE
    AICore CVPluginAPI Qt::Core Qt::Gui Qt::Network)
if(NOT MSVC)
    target_compile_options(test_qvlxseek_ctx_reuse PRIVATE -fPIC)
    if(NOT APPLE)
        target_link_options(test_qvlxseek_ctx_reuse PRIVATE -no-pie)
    endif()
endif()
cloudviewer_set_bin_runtime_output_directory(test_qvlxseek_ctx_reuse)
# Real-asset process probe (plain main(), exit 77 skip), not a GoogleTest
# unit: declare the integration kind required by the root test catalog.
set_property(TARGET test_qvlxseek_ctx_reuse PROPERTY CLOUDVIEWER_TEST_KIND integration)
if(COMMAND aicore_register_test)
    aicore_register_test(NAME test_qvlxseek_ctx_reuse
        TARGET test_qvlxseek_ctx_reuse LABELS "cvpluginapi;vlxseek;capi")
else()
    add_test(NAME test_qvlxseek_ctx_reuse COMMAND test_qvlxseek_ctx_reuse)
endif()
cloudviewer_set_plugin_test_env_offscreen(test_qvlxseek_ctx_reuse)
# The probe exits 77 when the three-model asset set is absent; CTest must
# report that as a skip, not a failure (aicore_register_test does not set it).
set_tests_properties(test_qvlxseek_ctx_reuse PROPERTIES SKIP_RETURN_CODE 77)

if(NOT TARGET 3rdparty_googletest)
    message(STATUS "qVLXSeek tests: googletest not available — skipping")
    return()
endif()

add_executable(test_qvlxseek_helpers test_vlxseek_helpers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/VLXSeekModelCatalog.cpp
)

target_include_directories(test_qvlxseek_helpers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/core/AICore/include
    ${CMAKE_SOURCE_DIR}/core/include
)

find_package(Threads REQUIRED)

target_link_libraries(test_qvlxseek_helpers PRIVATE
    CVCoreLib
    AICore
    3rdparty_googletest
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Threads::Threads
)

if(NOT MSVC)
    target_compile_options(test_qvlxseek_helpers PRIVATE -Wall -Wextra -fPIC)
    set_target_properties(test_qvlxseek_helpers PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    target_link_options(test_qvlxseek_helpers PRIVATE "-no-pie")
endif()

cloudviewer_set_bin_runtime_output_directory(test_qvlxseek_helpers)
cloudviewer_add_test(NAME test_qvlxseek_helpers COMMAND test_qvlxseek_helpers)
cloudviewer_set_plugin_test_env(test_qvlxseek_helpers)

# Cold-start evidence for the shared VlxSeek test-data chain (download ->
# digest verification -> extraction -> demo fill). Needs the site proxy for
# the first download; skips honestly without one.
add_executable(test_qvlxseek_testdata test_vlxseek_testdata.cpp)

target_include_directories(test_qvlxseek_testdata PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/core/AICore/include
)

find_package(Threads REQUIRED)

target_link_libraries(test_qvlxseek_testdata PRIVATE
    CVCoreLib
    CVPluginAPI
    AICore
    3rdparty_googletest
    Qt${QT_VERSION_MAJOR}::Core
    Qt${QT_VERSION_MAJOR}::Gui
    Qt${QT_VERSION_MAJOR}::Network
    Threads::Threads
)

if(NOT MSVC)
    target_compile_options(test_qvlxseek_testdata PRIVATE -Wall -Wextra -fPIC)
    set_target_properties(test_qvlxseek_testdata PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    target_link_options(test_qvlxseek_testdata PRIVATE "-no-pie")
endif()

cloudviewer_set_bin_runtime_output_directory(test_qvlxseek_testdata)
cloudviewer_add_test(NAME test_qvlxseek_testdata COMMAND test_qvlxseek_testdata)
set_property(TEST test_qvlxseek_testdata APPEND PROPERTY LABELS "network")
cloudviewer_set_plugin_test_env(test_qvlxseek_testdata)
