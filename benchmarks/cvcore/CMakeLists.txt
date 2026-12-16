add_executable(benchmarks_cvcore Main.cpp CVCoreBench.cpp)
target_include_directories(benchmarks_cvcore PRIVATE ${PROJECT_SOURCE_DIR}/core/include)
target_link_libraries(benchmarks_cvcore PRIVATE CVCoreLib benchmark::benchmark cloudviewer_benchmark_utilities)
cloudviewer_set_benchmark_runtime_layout(benchmarks_cvcore)
cloudviewer_add_benchmark(NAME cvcore_cpp_micro SUITE cvcore KIND micro
    COMMAND benchmarks_cvcore
    LABELS cpp google-benchmark headless cvcore octree sampling normals distance
    DESCRIPTION "CVCoreLib octree, sampling, local geometry/normals and cloud-to-cloud distance microbenchmarks")
