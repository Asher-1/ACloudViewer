cmake_minimum_required(VERSION ${CLOUDVIEWER_PLUGIN_CMAKE_MINIMUM_VERSION})

option( PLUGIN_STANDARD_QMAPANYTHING "Install qMapAnything (universal feed-forward metric 3D reconstruction GGML) plugin" OFF )

if( PLUGIN_STANDARD_QMAPANYTHING )
    project( QMAPANYTHING_PLUGIN )

    # AICore is required — skip plugin entirely if unavailable
    if(NOT TARGET AICore)
        message(WARNING "qMapAnything: AICore target not available — skipping plugin. "
                        "Enable AICore_ENABLED and re-run CMake.")
        return()
    endif()

    AddPlugin( NAME ${PROJECT_NAME} )

    add_subdirectory( include )
    add_subdirectory( src )

    target_include_directories( ${PROJECT_NAME}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    # Link to libAICore.so — ggml is PRIVATE inside AICore, not needed here
    target_link_libraries(${PROJECT_NAME} AICore)
    target_link_libraries(${PROJECT_NAME} 3rdparty_eigen3)
    target_link_libraries(${PROJECT_NAME} Qt${QT_VERSION_MAJOR}::Concurrent)

    # Shared video infrastructure (OpenCVFrameSource decode backend +
    # cvMatToQImage) for the pi4 page's video sampling; HAS_OPENCV_FACE_CAPTURE
    # is propagated PUBLIC by video_base. Without the target the worker
    # reports that video input is unavailable (image input is unaffected).
    if(TARGET video_base)
        target_link_libraries(${PROJECT_NAME} video_base)
    else()
        message(STATUS "qMapAnything: video_base not built - video input "
                        "disabled (image input unaffected).")
    endif()

    # Scene export: the pi4_scene_v1 ZIP writer uses the bundled zlib
    # (deflate + crc32); minizip ships unzip only.
    cloudviewer_plugin_link_zlib_minizip(${PROJECT_NAME} PLUGIN_NAME ${PROJECT_NAME})

    if(BUILD_UNIT_TESTS)
        add_subdirectory(tests)
    endif()
endif()
