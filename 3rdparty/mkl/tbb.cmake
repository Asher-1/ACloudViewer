# TBB build scripts.

include(FetchContent)
cmake_policy(SET CMP0077 NEW)

# Where MKL and TBB headers and libs will be installed.
# This needs to be consistent with mkl.cmake.
set(MKL_INSTALL_PREFIX ${CMAKE_BINARY_DIR}/mkl_install)
set(STATIC_MKL_INCLUDE_DIR "${MKL_INSTALL_PREFIX}/${CloudViewer_INSTALL_INCLUDE_DIR}/")
set(STATIC_MKL_LIB_DIR "${MKL_INSTALL_PREFIX}/${CloudViewer_INSTALL_LIB_DIR}")

# Save and restore BUILD_SHARED_LIBS since TBB must be built as a shared library
set(_build_shared_libs ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS ON)
# NOTE: building issues obout reconstruction with FLANN when toggle enabled as follows on windows
set(_win_exp_all_syms ${CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS})
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS OFF)   # ON interferes with TBB symbols
FetchContent_Declare(
    ext_tbb
    URL https://github.com/oneapi-src/oneTBB/archive/refs/tags/v2021.12.0.tar.gz # April 2024
    URL_HASH SHA256=c7bb7aa69c254d91b8f0041a71c5bcc3936acb64408a1719aec0b2b7639dd84f
    DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/tbb"
)
set(TBBMALLOC_BUILD OFF CACHE BOOL "Enable tbbmalloc build.")
set(TBBMALLOC_PROXY_BUILD OFF CACHE BOOL "Enable tbbmalloc_proxy build.")
set(TBB_TEST OFF CACHE BOOL "Build TBB tests.")
set(TBB_INSTALL OFF CACHE BOOL "Enable installation")
set(TBB_STRICT OFF CACHE BOOL "Treat compiler warnings as errors")
# Disable tbbbind on Windows - it tries to link pthread.lib which doesn't exist on Windows
# oneTBB uses TBB_BUILD_BIND option to control tbbbind build
if(WIN32)
    set(TBB_BUILD_BIND OFF CACHE BOOL "Enable tbbbind build (disabled on Windows)." FORCE)
    # Also disable hwloc detection to prevent tbbbind from being enabled
    set(TBB_FIND_HWLOC OFF CACHE BOOL "Find hwloc library (disabled on Windows)." FORCE)
    # Additional options to prevent tbbbind from being built
    set(TBB_NO_HWLOC ON CACHE BOOL "Disable hwloc support (enabled on Windows)." FORCE)
    set(HWLOC_FOUND FALSE CACHE BOOL "Force HWLOC as not found on Windows" FORCE)
    # Disable all tbbbind-related features
    set(TBB_DISABLE_HWLOC_AUTOMATIC_SEARCH ON CACHE BOOL "Disable automatic hwloc search" FORCE)
endif()

# On Windows, patch TBB to completely remove tbbbind before configuring
if(WIN32)
    FetchContent_GetProperties(ext_tbb)
    if(NOT ext_tbb_POPULATED)
        FetchContent_Populate(ext_tbb)
        # Patch the TBB CMakeLists.txt to remove tbbbind subdirectory on Windows
        file(READ "${ext_tbb_SOURCE_DIR}/CMakeLists.txt" TBB_CMAKE_CONTENT)
        string(REPLACE "add_subdirectory(src/tbbbind)" "# add_subdirectory(src/tbbbind) # Disabled on Windows" TBB_CMAKE_CONTENT "${TBB_CMAKE_CONTENT}")
        file(WRITE "${ext_tbb_SOURCE_DIR}/CMakeLists.txt" "${TBB_CMAKE_CONTENT}")
        message(STATUS "Patched TBB CMakeLists.txt to disable tbbbind on Windows")
        add_subdirectory(${ext_tbb_SOURCE_DIR} ${ext_tbb_BINARY_DIR})
    endif()
else()
    FetchContent_MakeAvailable(ext_tbb)
endif()

set(BUILD_SHARED_LIBS ${_build_shared_libs})
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ${_win_exp_all_syms})

# Export the same shared target that CloudViewer links. On Windows, CMake
# installs the versioned DLL as RUNTIME and its import library as ARCHIVE.
install(TARGETS tbb EXPORT ${PROJECT_NAME}Targets
    ARCHIVE DESTINATION ${CloudViewer_INSTALL_LIB_DIR} COMPONENT tbb
    LIBRARY DESTINATION ${CloudViewer_INSTALL_LIB_DIR} COMPONENT tbb
    RUNTIME DESTINATION ${CloudViewer_INSTALL_BIN_DIR} COMPONENT tbb
)
install(DIRECTORY "${ext_tbb_SOURCE_DIR}/include/"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT dev
)

add_library(3rdparty_tbb ALIAS tbb)
