# Compatibility transport for plugin callers of the public AICore tracking API.
cmake_minimum_required(VERSION ${CLOUDVIEWER_SUBPROJECT_CMAKE_MINIMUM_VERSION})

add_library(tracking_base STATIC EXCLUDE_FROM_ALL
    include/ObjectTracking.h
    src/ObjectTracking.cpp)
target_include_directories(tracking_base PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(tracking_base PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(tracking_base PUBLIC AICore)
