macro(cloudViewer_add_app SRC_DIR APP_NAME TARGET_NAME)
    set(APPS_DIR "${PROJECT_SOURCE_DIR}/libs/CVViewer/apps")
    set(SOURCE_DIR "${APPS_DIR}/${SRC_DIR}")

    file(GLOB SOURCE_FILES "${SOURCE_DIR}/*.cpp")
    file(GLOB HEADER_FILES "${SOURCE_DIR}/*.h")

    if (APPLE)
        file(GLOB OBJC_FILES "${SOURCE_DIR}/*.mm")
        set(SOURCE_FILES ${SOURCE_FILES} ${OBJC_FILES})

        file(GLOB RESOURCE_FILES "${SOURCE_DIR}/*.icns")
        list(APPEND RESOURCE_FILES "${SOURCE_DIR}/Assets.car")

        set(INFO_PLIST "${SOURCE_DIR}/Info.plist.in")

        set(MACOSX_BUNDLE_NAME ${APP_NAME})
        set(MACOSX_BUNDLE_EXECUTABLE_NAME ${APP_NAME})
        set(MACOSX_BUNDLE_GUI_IDENTIFIER com.asher.${APP_NAME})
        set(MACOSX_BUNDLE_ICON_FILE "AppIcon")
        set(MACOSX_BUNDLE_LONG_VERSION_STRING ${PROJECT_VERSION_THREE_NUMBER})
        set(MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION_THREE_NUMBER})
        set(MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION_THREE_NUMBER})
        set(MACOSX_BUNDLE_COPYRIGHT "Copyright (C) 2018-2025 by www.cloudViewer.org")
        add_executable(${TARGET_NAME} ${SOURCE_FILES} ${HEADER_FILES})

        # AICore resolves its ggml backend modules from the directory of the
        # loaded libggml (dladdr anchor in
        # core/AICore/src/common/ggml_backend_utils.hpp); the modules ship
        # beside the runtime copy in bin/ while external/lib only holds libggml
        # itself. Keep the runtime output directory ahead of external/lib, as
        # libs/Reconstruction/cmake/CMakeHelper.cmake does for its targets.
        set_target_properties(${TARGET_NAME} PROPERTIES
                MACOSX_BUNDLE TRUE
                INSTALL_RPATH "@executable_path/../Frameworks"
                BUILD_RPATH "${CMAKE_RUNTIME_OUTPUT_DIRECTORY};${CMAKE_BINARY_DIR}/external/lib"
                MACOSX_BUNDLE_NAME ${APP_NAME}
                MACOSX_BUNDLE_GUI_IDENTIFIER com.asher.${APP_NAME}
                MACOSX_BUNDLE_INFO_PLIST "${INFO_PLIST}"
                XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY "" # disable
                MACOSX_BUNDLE_ICON_FILE AppIcon.icns
                MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION_THREE_NUMBER}"
                MACOSX_BUNDLE_LONG_VERSION_STRING "${PROJECT_VERSION_THREE_NUMBER}"
                MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION_THREE_NUMBER}"
                OUTPUT_NAME ${APP_NAME})
    elseif (WIN32)
        # MSVC started giving LNK:1114, error 5, which appears to be caused by
        # the executable having the same name as the library. (Except that this
        # was working before, so not sure what changed.)
        set(rc_list ${PROJECT_SOURCE_DIR}/app/Resources/images/icon/cloudViewer_icon.rc)
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${APP_NAME}")
        add_executable(${TARGET_NAME} WIN32 ${SOURCE_FILES} ${HEADER_FILES} ${rc_list})
    else () # linux
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${APP_NAME}")
        add_executable(${TARGET_NAME} ${SOURCE_FILES} ${HEADER_FILES})
        set_target_properties(${TARGET_NAME} PROPERTIES OUTPUT_NAME ${APP_NAME})
    endif ()

    # fix that You must build your code with position independent code if Qt was built with -reduce-relocations
    cloudViewer_set_targets_independent(${TARGET_NAME})

    include_directories(${CloudViewer_SOURCE_DIR})

    set_target_properties(${TARGET_NAME} PROPERTIES
            AUTOMOC OFF
            AUTORCC OFF
            AUTOUIC OFF
            )

    target_link_libraries(${TARGET_NAME} PRIVATE ${CLOUDVIEWER_APP_NAME}::${CLOUDVIEWER_APP_NAME} 3rdparty_tbb ${ARGN})

    set_target_properties(${TARGET_NAME} PROPERTIES FOLDER "apps")
    cloudViewer_show_and_abort_on_warning(${TARGET_NAME})
    cloudViewer_set_global_properties(${TARGET_NAME})

    # Copy the resource files. This needs to be done as a post-build step
    # because on macOS, we don't know the bundle directory until build time
    # if we are using Xcode.
    set(RESOURCE_FILES ${GUI_RESOURCE_FILES} ${RESOURCE_FILES})
    if (APPLE)
        set(RESOURCE_DIR_NAME "Contents/Resources")
    else ()
        set(RESOURCE_DIR_NAME "resources")
    endif ()

    # $<TARGET_BUNDLE_DIR> does not exist at config time, so we need to
    # duplicate the post build step on macOS and non-macOS
    set(APP_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    set(APP_INSTALL_PATH ${CMAKE_INSTALL_PREFIX}/${CloudViewer_INSTALL_BIN_DIR})
    set(APP_INSTALL_DESTINATION "${APP_INSTALL_PATH}/${APP_NAME}")
    if (APPLE)
        find_program( mac_deploy_qt macdeployqt HINTS "${qt5_bin_dir}" )

        if( NOT EXISTS "${mac_deploy_qt}" )
            message( FATAL_ERROR "macdeployqt not found in ${qt5_bin_dir}" )
        endif()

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
                COMMAND "${mac_deploy_qt}" "$<TARGET_BUNDLE_DIR:${TARGET_NAME}>" -no-plugins -verbose=1
                # macdeployqt rewrites every LC_RPATH, discarding the BUILD_RPATH
                # order set above. Restore the runtime output directory ahead of
                # external/lib so AICore finds its ggml backend modules.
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

        # The bundle is an external process artifact, not a GoogleTest unit
        # target; the guard below checks it through the gate.
        set_property(TARGET ${TARGET_NAME} PROPERTY CLOUDVIEWER_TEST_KIND integration)
        cloudviewer_add_test(NAME test_cloudviewer_bundle_signature
                COMMAND "${CMAKE_COMMAND}"
                        "-DBUNDLE=$<TARGET_BUNDLE_DIR:${TARGET_NAME}>"
                        "-DEXECUTABLE=$<TARGET_BUNDLE_DIR:${TARGET_NAME}>/Contents/MacOS/${APP_NAME}"
                        "-DMODULE_SUFFIX=${GGML_MODULE_SUFFIX}"
                        -P "${PROJECT_ROOT_PATH}/cmake/VerifyMacBundle.cmake"
                BUILD_TARGETS ${TARGET_NAME}
                LABELS "cvviewer")

        install(DIRECTORY "${APP_DIR}/${APP_NAME}.app"
                DESTINATION ${APP_INSTALL_DESTINATION}
                USE_SOURCE_PERMISSIONS)

        set(PACK_SCRIPTS_PATH "${PROJECT_ROOT_PATH}/scripts/platforms/mac/bundle/lib_bundle_app.py")
        install(CODE "execute_process(COMMAND python ${PACK_SCRIPTS_PATH} ${APP_NAME} ${APP_INSTALL_DESTINATION})")
        set(APP_SIGN_SCRIPT_PATH "${PROJECT_ROOT_PATH}/scripts/platforms/mac/bundle/signature_app.py")
        install(CODE "execute_process(COMMAND python ${APP_SIGN_SCRIPT_PATH} ${APP_NAME} ${APP_INSTALL_DESTINATION})")
    elseif (WIN32)
            add_custom_command(TARGET "${TARGET_NAME}"
                    POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E make_directory "${APP_DIR}/${RESOURCE_DIR_NAME}"
                    COMMAND ${CMAKE_COMMAND} -E copy ${RESOURCE_FILES} "${APP_DIR}/${RESOURCE_DIR_NAME}"
                    COMMAND ${CMAKE_COMMAND} -E copy "${APP_DIR}/../$<CONFIG>/${TARGET_NAME}.exe" "${APP_DIR}/"
                    )
            # MSVC puts the binary in bin/CloudViewer.exe
            # so we can't just install() the build results, and need to do them piecemeal.
            install(DIRECTORY "${APP_DIR}/resources"
                    DESTINATION "${APP_INSTALL_DESTINATION}"
                    USE_SOURCE_PERMISSIONS)
            install(FILES "${APP_DIR}/${TARGET_NAME}.exe"
                    DESTINATION "${APP_INSTALL_DESTINATION}"
                    RENAME "${APP_NAME}.exe")

            # deploy on windows
            add_custom_command(TARGET ${TARGET_NAME}
                    POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy ${APP_DIR}/${TARGET_NAME}.exe
                    ${CMAKE_BINARY_DIR}/libs/CVViewer/apps/$<CONFIG>/${TARGET_NAME}.exe
                    VERBATIM
                    )
            DeployQt(
                    TARGET
                    ${TARGET_NAME}
                    DEPLOY_PATH
                    ${APP_INSTALL_DESTINATION}
            )
    else () # linux
            add_custom_command(TARGET "${TARGET_NAME}"
                    POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E make_directory "${APP_DIR}/${RESOURCE_DIR_NAME}"
                    COMMAND ${CMAKE_COMMAND} -E copy ${RESOURCE_FILES} "${APP_DIR}/${RESOURCE_DIR_NAME}"
                    )
            install(DIRECTORY "${APP_DIR}"
                    DESTINATION "${APP_INSTALL_PATH}"
                    USE_SOURCE_PERMISSIONS)
    endif ()

    # Auxiliary files
    set(auxFiles ${CMAKE_CURRENT_SOURCE_DIR}/bin_other/license.txt)

    if (WIN32)
        # Additional auxiliary file(s)
        file(GLOB batch_list ${CMAKE_CURRENT_SOURCE_DIR}/bin_other/*.bat)
        list(APPEND auxFiles ${batch_list})
    endif ()

    # Install auxiliary files
    foreach (filename ${auxFiles})
        cloudViewer_install_ext(FILES ${filename} "${APP_INSTALL_DESTINATION}" "")
    endforeach ()

endmacro(cloudViewer_add_app)

if (BUILD_GUI)
    set(TEMP_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    cloudViewer_add_app(CloudViewerApp ${CLOUDVIEWER_APP_NAME} CloudViewerApp)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${TEMP_RUNTIME_OUTPUT_DIRECTORY})
endif ()
