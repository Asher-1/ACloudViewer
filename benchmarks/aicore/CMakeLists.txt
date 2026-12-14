add_executable(benchmarks_aicore Main.cpp)
target_compile_features(benchmarks_aicore PRIVATE cxx_std_17)
target_link_libraries(benchmarks_aicore PRIVATE AICore benchmark::benchmark
    cloudviewer_benchmark_utilities)
if(TARGET AICore_capi_link)
    target_link_libraries(benchmarks_aicore PRIVATE AICore_capi_link)
endif()
cloudviewer_set_benchmark_runtime_layout(benchmarks_aicore)
add_subdirectory(runtime)
add_subdirectory(inference)
add_subdirectory(tasks)
cloudviewer_add_benchmark(NAME aicore_cpp_micro SUITE aicore KIND micro
    COMMAND benchmarks_aicore LABELS cpp google-benchmark)
get_property(targets GLOBAL PROPERTY AICORE_VALIDATION_TARGETS)
get_property(task_targets GLOBAL PROPERTY AICORE_BENCHMARK_TARGETS)
list(APPEND targets ${task_targets})
foreach(target test_ocr_runtime test_table_runtime anycalib_parity_probe reid_probe)
    if(TARGET ${target})
        list(APPEND targets ${target})
    endif()
endforeach()
list(REMOVE_DUPLICATES targets)
cloudviewer_add_benchmark(NAME aicore_cpp_gate SUITE aicore KIND gate
    BUILD_TARGETS ${targets} DESCRIPTION "Single-owner numerical and matrix gate")
cloudviewer_add_benchmark(NAME aicore_python_bench SUITE aicore KIND python
    DESCRIPTION "Installed cloudViewer.aicore public recipes and catalogs")
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_EXECUTABLE AND NOT CMAKE_CROSSCOMPILING)
    get_property(runtime_env GLOBAL PROPERTY AICORE_VALIDATION_RUNTIME_ENV)
    set(AICORE_VALIDATION_REFERENCES "" CACHE STRING
        "Semicolon list of NAME=PATH independent upstream references")
    set(reference_args)
    foreach(reference IN LISTS AICORE_VALIDATION_REFERENCES)
        list(APPEND reference_args --reference "${reference}")
    endforeach()
    set(device "${AICORE_TEST_DEVICE}")
    if(NOT device)
        set(device cpu)
    endif()
    set(extra)
    if(AICORE_TEST_ASSET_ROOT)
        list(APPEND extra --assets "${AICORE_TEST_ASSET_ROOT}")
    endif()
    add_custom_target(aicore-validate-all
        COMMAND "${CMAKE_COMMAND}" -E env "AICORE_BUILD_CONFIG=$<CONFIG>"
            ${runtime_env} "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/gates/validate_all.py"
            --build "${CMAKE_BINARY_DIR}" --backend "${device}"
            --timeout 14400 ${extra} ${reference_args}
            --output "${CMAKE_BINARY_DIR}/benchmarks/aicore_validation.json"
        DEPENDS ${targets} WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        COMMENT "Running the manifest-declared AICore numerical regression gate"
        USES_TERMINAL VERBATIM)
    if(TARGET test_yolo_capi_parity)
        add_custom_target(aicore-yolo-model-matrix
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tasks/yolo/run_yolo_model_matrix.py"
                --benchmark "$<TARGET_FILE:bench_yolo_capi_performance>"
                --parity "$<TARGET_FILE:test_yolo_capi_parity>"
                --report "${CMAKE_BINARY_DIR}/benchmarks/yolo_model_matrix.json"
            DEPENDS bench_yolo_capi_performance test_yolo_capi_parity
            USES_TERMINAL VERBATIM)
        cloudviewer_add_benchmark(NAME aicore_yolo_model_matrix SUITE aicore
            KIND matrix BUILD_TARGETS bench_yolo_capi_performance test_yolo_capi_parity
            DESCRIPTION "Same-model YOLO backend latency and numerical parity matrix")
    endif()
    cloudviewer_add_benchmark(NAME aicore_ggml_upgrade SUITE aicore KIND tool
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/gates/ggml_upgrade_verify.py"
        DESCRIPTION "Focused ggml upgrade diagnostics; unified upgrade mode runs the complete gate")
endif()
