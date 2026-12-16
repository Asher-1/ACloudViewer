add_library(cloudviewer_benchmark_utilities INTERFACE)
target_include_directories(cloudviewer_benchmark_utilities INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/..")

if(WIN32)
    target_link_libraries(cloudviewer_benchmark_utilities INTERFACE psapi)
endif()
