# Verify that a build-tree macOS app bundle is still launchable.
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
# CI never launches these bundles, so nothing else catches a regression here.
#
# Usage:
#   cmake -DBUNDLE=<path/to/App.app> -P VerifyMacBundle.cmake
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
