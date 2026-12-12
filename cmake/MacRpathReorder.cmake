# Reorder the LC_RPATH entries of a macOS binary.
#
# macdeployqt rewrites every LC_RPATH of the bundle it deploys, which discards
# the BUILD_RPATH ordering CMake produced at link time. AICore anchors its ggml
# backend-module search directory to the directory of the loaded libggml
# (dladdr in core/AICore/src/common/ggml_backend_utils.hpp) and dyld resolves
# @rpath/libggml*.dylib against the FIRST rpath that provides it, so a build
# directory that carries libggml but not the libggml-*<suffix> modules silently
# wins over the runtime output directory: the device registry stays empty and
# every AICore dialog reports "Auto (CPU)" with no Metal/CUDA/Vulkan.
#
# install_name_tool can only append, so the entries are deleted and re-added:
# FIRST_RPATH, then EXTRA_RPATH, then whatever macdeployqt left, in its
# original order.
#
# Usage:
#   cmake -DEXECUTABLE=<binary> -DFIRST_RPATH=<dir> [-DEXTRA_RPATH=<dir>]
#         -P MacRpathReorder.cmake
cmake_minimum_required(VERSION 3.24)

if(NOT EXECUTABLE)
    message(FATAL_ERROR "MacRpathReorder: EXECUTABLE is required")
endif()
if(NOT EXISTS "${EXECUTABLE}")
    message(FATAL_ERROR "MacRpathReorder: ${EXECUTABLE} does not exist")
endif()

execute_process(COMMAND otool -l "${EXECUTABLE}"
    OUTPUT_VARIABLE _otool_out RESULT_VARIABLE _otool_rc)
if(NOT _otool_rc EQUAL 0)
    message(FATAL_ERROR
        "MacRpathReorder: cannot read load commands of ${EXECUTABLE}")
endif()

string(REGEX MATCHALL "path [^ \n]+ \\(offset" _matches "${_otool_out}")
set(_existing "")
foreach(_match IN LISTS _matches)
    string(REGEX REPLACE "path ([^ ]+) \\(offset" "\\1" _rpath "${_match}")
    list(APPEND _existing "${_rpath}")
endforeach()

set(_ordered "")
foreach(_rpath IN LISTS FIRST_RPATH EXTRA_RPATH)
    if(_rpath AND NOT "${_rpath}" IN_LIST _ordered)
        list(APPEND _ordered "${_rpath}")
    endif()
endforeach()
foreach(_rpath IN LISTS _existing)
    if(NOT "${_rpath}" IN_LIST _ordered)
        list(APPEND _ordered "${_rpath}")
    endif()
endforeach()

if("${_ordered}" STREQUAL "${_existing}")
    return()
endif()

foreach(_rpath IN LISTS _existing)
    execute_process(COMMAND install_name_tool -delete_rpath "${_rpath}"
            "${EXECUTABLE}"
        RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR
            "MacRpathReorder: cannot delete rpath ${_rpath} from ${EXECUTABLE}")
    endif()
endforeach()
foreach(_rpath IN LISTS _ordered)
    execute_process(COMMAND install_name_tool -add_rpath "${_rpath}"
            "${EXECUTABLE}"
        RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR
            "MacRpathReorder: cannot add rpath ${_rpath} to ${EXECUTABLE}")
    endif()
endforeach()
