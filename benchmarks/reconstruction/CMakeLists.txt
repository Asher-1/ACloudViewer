# Match ColmapLib's Eigen layout rather than the application's PCL override.
get_directory_property(RECONSTRUCTION_BENCHMARK_DEFS COMPILE_DEFINITIONS)
list(REMOVE_ITEM RECONSTRUCTION_BENCHMARK_DEFS "EIGEN_MAX_ALIGN_BYTES=0")
set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS
    "${RECONSTRUCTION_BENCHMARK_DEFS}")

add_executable(benchmarks_reconstruction Main.cpp TriangulationBench.cpp
    CostFunctionBench.cpp BundleAdjustmentBench.cpp)
target_include_directories(benchmarks_reconstruction PRIVATE
    ${PROJECT_SOURCE_DIR}/core/include
    ${PROJECT_SOURCE_DIR}/libs/Reconstruction/src)
target_link_libraries(benchmarks_reconstruction PRIVATE ColmapLib
    3rdparty_eigen3 3rdparty_glog benchmark::benchmark cloudviewer_benchmark_utilities)
cloudviewer_set_benchmark_runtime_layout(benchmarks_reconstruction)
cloudviewer_add_benchmark(NAME reconstruction_cpp_micro SUITE reconstruction KIND micro
    COMMAND benchmarks_reconstruction
    LABELS cpp google-benchmark headless reconstruction triangulation reprojection bundle-adjustment
    DESCRIPTION "COLMAP triangulation, reprojection cost functions and synthetic bundle adjustment")
