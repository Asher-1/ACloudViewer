macro(colmap_add_app PROJECT_ROOT_PATH APP_NAME TARGET_NAME)
    message(STATUS "ACloudViewer project root path: ${PROJECT_ROOT_PATH}")
    set(SOURCE_DIR "${PROJECT_SOURCE_DIR}/${TARGET_NAME}")
    set(RESOURCE_DIR_NAME "Contents/Resources")
    set(EXE_DIR_NAME "Contents/MacOS")
    file(GLOB RESOURCE_FILES "${SOURCE_DIR}/*.icns")
    set(EXECUTABLE_SCRIPTS_NAME "colmap_gui.sh")
    set(EXECUTABLE_SCRIPTS "${SOURCE_DIR}/${EXECUTABLE_SCRIPTS_NAME}")
    set(INFO_PLIST "${SOURCE_DIR}/Info.plist.in")

    set(MACOSX_BUNDLE_NAME ${APP_NAME})
    set(MACOSX_BUNDLE_EXECUTABLE_NAME ${APP_NAME})
    set(MACOSX_BUNDLE_GUI_IDENTIFIER com.asher.${APP_NAME})
    set(MACOSX_BUNDLE_ICON_FILE "AppIcon")
    set(MACOSX_BUNDLE_LONG_VERSION_STRING ${PROJECT_VERSION_THREE_NUMBER})
    set(MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION_THREE_NUMBER})
    set(MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION_THREE_NUMBER})
    set(MACOSX_BUNDLE_COPYRIGHT "Copyright (C) 2023 by ${APP_NAME}")

    set_target_properties(${TARGET_NAME} PROPERTIES
            MACOSX_BUNDLE TRUE
            INSTALL_RPATH "@executable_path/../Frameworks"
            MACOSX_BUNDLE_NAME ${APP_NAME}
            MACOSX_BUNDLE_GUI_IDENTIFIER com.asher.${APP_NAME}
            MACOSX_BUNDLE_INFO_PLIST "${INFO_PLIST}"
            XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY "" # disable
            MACOSX_BUNDLE_ICON_FILE AppIcon.icns
            MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION_THREE_NUMBER}"
            MACOSX_BUNDLE_LONG_VERSION_STRING "${PROJECT_VERSION_THREE_NUMBER}"
            MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION_THREE_NUMBER}"
            OUTPUT_NAME ${APP_NAME})

    # $<TARGET_BUNDLE_DIR> does not exist at config time, so we need to
    # duplicate the post build step on macOS and non-macOS
    set(APP_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    find_program(mac_deploy_qt macdeployqt HINTS "${qt5_bin_dir}")

    if (NOT EXISTS "${mac_deploy_qt}")
        message(FATAL_ERROR "macdeployqt not found in ${qt5_bin_dir}")
    endif ()

    add_custom_command(TARGET "${TARGET_NAME}"
            POST_BUILD
            # copy the resource files into the bundle
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/${RESOURCE_DIR_NAME}"
            COMMAND ${CMAKE_COMMAND} -E copy ${RESOURCE_FILES} "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/${RESOURCE_DIR_NAME}"
            # Remove stale Frameworks from incremental builds so that
            # macdeployqt + lib_bundle_app.py always start from a clean state.
            # Without this, lib_bundle_app.py's "skip if exists" logic would
            # keep outdated project libs (e.g. missing newly added symbols).
            COMMAND ${CMAKE_COMMAND} -E remove_directory "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/Contents/Frameworks"
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/Contents/Frameworks"
            COMMAND "${mac_deploy_qt}" "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>" -verbose=1
            # Remove PostgreSQL SQL driver plugin which links against libpq
            # (uses private macOS APIs, not Mac App Store compliant).
            # cmake -E remove never fails if the file doesn't exist.
            COMMAND ${CMAKE_COMMAND} -E remove "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/Contents/PlugIns/sqldrivers/libqsqlpsql.dylib"
            # macdeployqt rewrites every LC_RPATH, discarding the BUILD_RPATH
            # order from COLMAP_ADD_EXECUTABLE. Restore the runtime output
            # directory ahead of external/lib so AICore resolves libggml from
            # the directory that carries the backend modules (dladdr anchor in
            # core/AICore/src/common/ggml_backend_utils.hpp).
            COMMAND ${CMAKE_COMMAND}
                    "-DEXECUTABLE=$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/Contents/MacOS/${APP_NAME}"
                    "-DFIRST_RPATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
                    "-DEXTRA_RPATH=${CMAKE_BINARY_DIR}/external/lib"
                    -P "${PROJECT_ROOT_PATH}/cmake/MacRpathReorder.cmake"
            # macdeployqt rewrites the Mach-O load commands of the app and of
            # every library it copies into Frameworks, which invalidates their
            # ad-hoc linker signatures; macOS then refuses to map the tainted
            # pages and kills the process on launch. Re-sign so the build-tree
            # bundle stays runnable - signature_app.py strips and re-signs
            # everything again for the installer.
            COMMAND /usr/bin/codesign --deep --force --sign -
                    "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>"
            VERBATIM
            )

    # The bundle is an external process artifact, not a GoogleTest unit target;
    # the guard below checks it through the gate.
    set_property(TARGET ${TARGET_NAME} PROPERTY CLOUDVIEWER_TEST_KIND integration)
    cloudviewer_add_test(NAME test_colmap_bundle_signature
            COMMAND "${CMAKE_COMMAND}"
                    "-DBUNDLE=$<TARGET_BUNDLE_DIR:${TARGET_NAME}>"
                    "-DEXECUTABLE=$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/Contents/MacOS/${APP_NAME}"
                    "-DMODULE_SUFFIX=${GGML_MODULE_SUFFIX}"
                    -P "${PROJECT_ROOT_PATH}/cmake/VerifyMacBundle.cmake"
            BUILD_TARGETS ${TARGET_NAME}
            LABELS "reconstruction")

    set(APP_INSTALL_DESTINATION "${CMAKE_INSTALL_PREFIX}/bin/${APP_NAME}")
    install(DIRECTORY "${APP_DIR}/${APP_NAME}.app"
            DESTINATION ${APP_INSTALL_DESTINATION}
            USE_SOURCE_PERMISSIONS)

    set(PACK_SCRIPTS_PATH "${PROJECT_ROOT_PATH}/scripts/platforms/mac/bundle/lib_bundle_app.py")
    install(CODE "execute_process(COMMAND python ${PACK_SCRIPTS_PATH} ${APP_NAME} ${APP_INSTALL_DESTINATION})")
    set(APP_SIGN_SCRIPT_PATH "${PROJECT_ROOT_PATH}/scripts/platforms/mac/bundle/signature_app.py")
    install(CODE "execute_process(COMMAND python ${APP_SIGN_SCRIPT_PATH} ${APP_NAME} ${APP_INSTALL_DESTINATION})")
endmacro(colmap_add_app)