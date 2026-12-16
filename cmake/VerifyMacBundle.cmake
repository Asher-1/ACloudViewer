# Verify that a build-tree macOS app bundle is still launchable and still
# resolves libggml from a directory that ships ggml backend modules.
#
# macdeployqt rewrites the Mach-O load commands of the app and of every library
# it copies into Contents/Frameworks. install_name_tool preserves an ad-hoc
# signature only when it can rewrite in place; whenever the load command area
# has to grow (-add_rpath, or a longer -id/-change) the signature is left
# invalid and macOS refuses to map the tainted page, killing the process before
# Qt prints anything:
#
#   CODE SIGNING: process ...: rejecting invalid page ... (tainted:1)
#
# The same rewrite discards the BUILD_RPATH order, so external/lib can end up
# ahead of the runtime output directory. AICore anchors its backend module
# search to the directory of the loaded libggml (dladdr anchor in
# core/AICore/src/common/ggml_backend_utils.hpp), so it would then start with
# an empty device registry and every plugin dialog would report "Auto (CPU)".
#
# CI never launches these bundles, so nothing else catches a regression here.
#
# Usage:
#   cmake -DBUNDLE=<path/to/App.app>
#         -DEXECUTABLE=<bundle>/Contents/MacOS/<name>
#         -DMODULE_SUFFIX=<ggml backend module suffix>
#         -P VerifyMacBundle.cmake
#
# MODULE_SUFFIX is empty when AICore is off; there is then no backend module to
# anchor and only the signature is checked.
cmake_minimum_required(VERSION 3.24)

if(NOT BUNDLE)
    message(FATAL_ERROR "VerifyMacBundle: BUNDLE is required")
endif()
if(NOT IS_DIRECTORY "${BUNDLE}")
    message(FATAL_ERROR "VerifyMacBundle: ${BUNDLE} does not exist")
endif()

execute_process(COMMAND /usr/bin/codesign --verify --deep "${BUNDLE}"
    RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR
        "VerifyMacBundle: ${BUNDLE} does not carry a valid code signature, so "
        "macOS kills it on launch. Whatever rewrote its load commands after "
        "signing must re-sign the bundle.\n${_out}${_err}")
endif()

if(MODULE_SUFFIX)
    if(NOT EXECUTABLE)
        message(FATAL_ERROR
            "VerifyMacBundle: EXECUTABLE is required alongside MODULE_SUFFIX, "
            "otherwise the ggml rpath anchor is never checked")
    endif()
    include("${CMAKE_CURRENT_LIST_DIR}/GgmlRpathAnchor.cmake")
    verify_ggml_rpath_anchor("${EXECUTABLE}" "${MODULE_SUFFIX}")
endif()
