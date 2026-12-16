add_executable(benchmarks)

# Heavy verification binary (500MB+ linked against the full library): keep it
# out of bin/ next to the grouped test runner in bin/cloudviewer_test/.
set_target_properties(benchmarks PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/cloudviewer_test")

add_subdirectory(benchmark_utilities)
add_subdirectory(core)
add_subdirectory(geometry)
add_subdirectory(io)
add_subdirectory(pipelines)
add_subdirectory(t/geometry)
add_subdirectory(t/io)
add_subdirectory(t/pipelines)

target_link_libraries(benchmarks PRIVATE CloudViewer::CloudViewer)

if (BUILD_CUDA_MODULE)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(benchmarks PRIVATE CUDA::cudart)
endif()

cloudViewer_show_and_abort_on_warning(benchmarks)
cloudViewer_set_global_properties(benchmarks)
cloudViewer_link_3rdparty_libraries(benchmarks)

# fix that You must build your code with position independent
# code if Qt was built with -reduce-relocations
cloudViewer_set_targets_independent(benchmarks)

if (BUILD_CUDA_MODULE)
    target_include_directories(benchmarks SYSTEM PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

if (WITH_IPP)
    target_compile_definitions(benchmarks PRIVATE IPP_CONDITIONAL_TEST_STR=) # Empty string (test not disabled)
else()
    target_compile_definitions(benchmarks PRIVATE IPP_CONDITIONAL_TEST_STR=DISABLED_)
endif()

target_sources(benchmarks PRIVATE
    Main.cpp
)
target_link_libraries(benchmarks PRIVATE benchmark::benchmark)
target_include_directories(benchmarks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${PROJECT_SOURCE_DIR}/libs/cloudViewer)
cloudviewer_add_benchmark(NAME cvviewer_micro SUITE cvviewer KIND micro
    COMMAND benchmarks LABELS cpp google-benchmark headless core geometry io pipelines tensor
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DESCRIPTION "Open3D-style CVViewer C++ Google Benchmark micro-suite")
