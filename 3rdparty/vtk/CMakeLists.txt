cmake_minimum_required(VERSION 3.19.2)

# This file is used for creating the precompiled VTK archives that will be
# downloaded when building ACloudViewer. This will make use of
# vtk_build_or_download.cmake.
# See .github/workflows/wheel-vtk-package.yml (wheel static archives) and
# .github/workflows/app-prebuild-deps.yml (app packages) for more information.

project(VTKArchiveBuild)

option(BUILD_WITH_CONDA "Build with conda env" OFF)
option(BUILD_SHARED_LIBS "Build shared library" OFF)
option(STATIC_WINDOWS_RUNTIME "Use static (MT/MTd) Windows runtime" OFF)
option(USE_QT6 "Use Qt6 instead of Qt5" OFF)
set(VTK_GROUP_ENABLE_Qt "NO" CACHE STRING "Enable Qt modules in the VTK archive (YES/NO)")

if(BUILD_WITH_CONDA)
    set(CONDA_PREFIX "$ENV{CONDA_PREFIX}" CACHE PATH "Conda environment prefix")
    if(NOT IS_DIRECTORY "${CONDA_PREFIX}")
        message(FATAL_ERROR "BUILD_WITH_CONDA requires an active conda environment or CONDA_PREFIX.")
    endif()
    file(TO_CMAKE_PATH "${CONDA_PREFIX}" CONDA_PREFIX)
    list(PREPEND CMAKE_PREFIX_PATH "${CONDA_PREFIX}")
endif()

if(VTK_GROUP_ENABLE_Qt STREQUAL "YES")
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CMakeExternalLibs.cmake")
endif()

# OS specific settings
if(WIN32)
    # Windows defaults to hidden symbol visibility, override that
    # TODO: It would be better to explictly export symbols.
    #       Then, we could use -fvisibility=hidden for Linux as well
    SET(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    if(MSVC)
        # Make sure we don't hit the 65535 object member limit with MSVC
        #
        # /bigobj allows object files with more than 65535 members
        # /Ob2 enables function inlining, because MSVC is particularly
        # verbose with inline members
        #
        # See: https://github.com/tensorflow/tensorflow/pull/10962
        add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/bigobj;/Ob2>")
    endif()
    if (STATIC_WINDOWS_RUNTIME)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    else()
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
endif()

if(UNIX AND NOT APPLE)
    execute_process(COMMAND uname -p
        OUTPUT_VARIABLE PROCESSOR_ARCH
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(PROCESSOR_ARCH STREQUAL "aarch64")
        set(LINUX_AARCH64 TRUE)
    endif()
endif()
# copy of var definitions from find_dependencies.cmake

# CMake arguments for configuring ExternalProjects. Use the second _hidden
# version by default.
set(ExternalProject_CMAKE_ARGS
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
    -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
    -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
    -DCMAKE_CUDA_COMPILER_LAUNCHER=${CMAKE_CUDA_COMPILER_LAUNCHER}
    -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}
    # Always build 3rd party code in Release mode. Ignored by multi-config
    # generators (XCode, MSVC). MSVC needs matching config anyway.
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_POLICY_DEFAULT_CMP0091:STRING=NEW
    -DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=${CMAKE_MSVC_RUNTIME_LIBRARY}
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
)
# Keep 3rd party symbols hidden from CloudViewer user code. Do not use if 3rd party
# libraries throw exceptions that escape CloudViewer.
set(ExternalProject_CMAKE_ARGS_hidden
    ${ExternalProject_CMAKE_ARGS}
    # Apply LANG_VISIBILITY_PRESET to static libraries and archives as well
    -DCMAKE_POLICY_DEFAULT_CMP0063:STRING=NEW
    -DCMAKE_CXX_VISIBILITY_PRESET=hidden
    -DCMAKE_CUDA_VISIBILITY_PRESET=hidden
    -DCMAKE_C_VISIBILITY_PRESET=hidden
    -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON
)

set(CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR "${PROJECT_SOURCE_DIR}/../../3rdparty_downloads")
set(CloudViewer_INSTALL_LIB_DIR lib)

set(BUILD_VTK_FROM_SOURCE ON)
include(vtk_build_or_download.cmake)

if(LINUX_AARCH64)
    set(ARCHIVE_SUFFIX "_linux_aarch64")
elseif(UNIX)
    set(ARCHIVE_SUFFIX "_linux_x86_64")
elseif(WIN32)
    if (STATIC_WINDOWS_RUNTIME)
        set(ARCHIVE_SUFFIX "_win_staticrt")
    else()
        set(ARCHIVE_SUFFIX "_win")
    endif()
else()
    message(FATAL_ERROR "Unsupported platform")
endif()

if (BUILD_SHARED_LIBS)
    set(ARCHIVE_SUFFIX "${ARCHIVE_SUFFIX}_shared")
else()
    set(ARCHIVE_SUFFIX "${ARCHIVE_SUFFIX}_static")
endif()

set(ARCHIVE_NAME "vtk_${VTK_VERSION}${ARCHIVE_SUFFIX}.tar.gz")

add_custom_target(vtk_archive ALL
    COMMENT "Creating tar archive"
    COMMAND ${CMAKE_COMMAND} -E tar -cvzf ${ARCHIVE_NAME} vtk/include vtk/lib vtk/share vtk/bin
    COMMAND ${CMAKE_COMMAND} -E sha256sum ${ARCHIVE_NAME}
    DEPENDS ext_vtk
)
