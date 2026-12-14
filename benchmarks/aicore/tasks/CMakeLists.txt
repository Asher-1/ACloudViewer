# Task acceptance tools belong to the opt-in benchmark closure, never CTest.
set(_aicore_benchmark_sources
    ocr/bench_ocr.cpp
    table/bench_table.cpp
    openpcdet/bench_openpcdet_perf.cpp
    rmbg/bench_rmbg_capi_performance.cpp
    yolo/bench_yolo_capi_performance.cpp)
if((TARGET Qt::Core AND TARGET Qt::Gui) OR
   (TARGET Qt6::Core AND TARGET Qt6::Gui) OR
   (TARGET Qt5::Core AND TARGET Qt5::Gui))
    list(APPEND _aicore_benchmark_sources
        sam3/bench_sam3_backend_acceptance.cpp
        sam3d/bench_sam3d_backend_acceptance.cpp)
else()
    message(STATUS "Skipping bench_sam3_backend_acceptance and bench_sam3d_backend_acceptance: Qt Core/Gui targets are unavailable")
endif()
if(TARGET AICore_test)
    list(APPEND _aicore_benchmark_sources rfdetr/bench_rfdetr_perf.cpp)
endif()
set(_aicore_benchmark_targets)
foreach(source IN LISTS _aicore_benchmark_sources)
    get_filename_component(target "${source}" NAME_WE)
    add_executable(${target} ${source})
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_link_libraries(${target} PRIVATE cloudviewer_benchmark_utilities)
    if(target STREQUAL "bench_rfdetr_perf")
        # Whitebox tool: use the static implementation, without the shared
        # C API's runtime dependencies or its permissive DSO link options.
        target_link_libraries(${target} PRIVATE AICore_test)
    else()
        target_link_libraries(${target} PRIVATE AICore)
        if(TARGET AICore_capi_link)
            target_link_libraries(${target} PRIVATE AICore_capi_link)
        endif()
    endif()
    cloudviewer_set_benchmark_runtime_layout(${target})
    cloudviewer_add_benchmark(NAME ${target} SUITE aicore KIND tool
        COMMAND ${target} LABELS cpp acceptance real-model)
    list(APPEND _aicore_benchmark_targets ${target})
endforeach()
foreach(target bench_sam3_backend_acceptance bench_sam3d_backend_acceptance)
    if(NOT TARGET ${target})
        continue()
    endif()
    if(TARGET Qt::Core AND TARGET Qt::Gui)
        target_link_libraries(${target} PRIVATE Qt::Core Qt::Gui)
    elseif(TARGET Qt6::Core AND TARGET Qt6::Gui)
        target_link_libraries(${target} PRIVATE Qt6::Core Qt6::Gui)
    elseif(TARGET Qt5::Core AND TARGET Qt5::Gui)
        target_link_libraries(${target} PRIVATE Qt5::Core Qt5::Gui)
    endif()
endforeach()
if(TARGET bench_sam3_backend_acceptance AND TARGET AICore_sam3_diagnostics)
    target_include_directories(bench_sam3_backend_acceptance PRIVATE
        "${PROJECT_SOURCE_DIR}/core/AICore/src/tasks/sam3")
    target_link_libraries(bench_sam3_backend_acceptance PRIVATE
        AICore_sam3_diagnostics)
    target_compile_definitions(bench_sam3_backend_acceptance PRIVATE
        AICORE_SAM3_DIAGNOSTICS_AVAILABLE)
endif()
if(WIN32)
    target_link_libraries(bench_yolo_capi_performance PRIVATE 3rdparty_dirent)
endif()
if(TARGET bench_rfdetr_perf)
    target_include_directories(bench_rfdetr_perf PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../core/AICore/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../core/AICore/src/tasks/rfdetr")
    aicore_apply_compile_definitions(bench_rfdetr_perf)
endif()
set_property(GLOBAL PROPERTY AICORE_BENCHMARK_TARGETS ${_aicore_benchmark_targets})
