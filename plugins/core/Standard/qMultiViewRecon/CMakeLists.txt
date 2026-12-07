cmake_minimum_required(VERSION ${CLOUDVIEWER_PLUGIN_CMAKE_MINIMUM_VERSION})

option( PLUGIN_STANDARD_QMULTIVIEWRECON "Install qMultiViewRecon (universal feed-forward metric 3D reconstruction GGML) plugin" OFF )

if( PLUGIN_STANDARD_QMULTIVIEWRECON )
    project( QMULTIVIEWRECON_PLUGIN )

    # AICore is required — skip plugin entirely if unavailable
    if(NOT TARGET AICore)
        message(WARNING "qMultiViewRecon: AICore target not available — skipping plugin. "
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

    # Optional bundle-adjustment post-processing (MultiViewReconBundleAdjust):
    # the stage reuses the repository's COLMAP adjuster, so it exists only
    # when the 3D Reconstruction library is built. Without it the toggle is
    # greyed out and the headless command reports the reason. ColmapLib is a
    # STATIC archive whose symbols the executable does NOT export, so the
    # plugin gets its own self-contained closure (no interposition with the
    # app's copy).
    set( _MULTIVIEWRECON_BA_SRC
         ${CMAKE_CURRENT_SOURCE_DIR}/src/MultiViewReconBundleAdjust.cpp )
    if( TARGET ${COLMAP_LIB_NAME} )
        # Same include / macro / ABI recipe as libs/Python/pybind: the COLMAP
        # subtree deliberately strips the fork-wide EIGEN_MAX_ALIGN_BYTES=0,
        # so this TU must see identical preprocessor state or the header-heavy
        # scene types get ODR-divergent layouts.
        target_include_directories( ${PROJECT_NAME} PRIVATE
            ${CLOUDVIEWER_EXTERNAL_INSTALL_DIR}/include
            ${COLMAP_SOURCE_DIR}/src
            ${COLMAP_SOURCE_DIR}/lib )
        if( DEFINED ACV_COLMAP_ENGINE_MACROS AND ACV_COLMAP_ENGINE_MACROS )
            set_property( SOURCE ${_MULTIVIEWRECON_BA_SRC} APPEND PROPERTY
                COMPILE_DEFINITIONS "${ACV_COLMAP_ENGINE_MACROS}" )
        endif()
        set_property( SOURCE ${_MULTIVIEWRECON_BA_SRC} APPEND PROPERTY
            COMPILE_DEFINITIONS "MULTIVIEWRECON_WITH_BA" )
        if( MSVC )
            set_property( SOURCE ${_MULTIVIEWRECON_BA_SRC} APPEND PROPERTY
                COMPILE_OPTIONS "/UEIGEN_MAX_ALIGN_BYTES" )
        else()
            set_property( SOURCE ${_MULTIVIEWRECON_BA_SRC} APPEND PROPERTY
                COMPILE_OPTIONS "-UEIGEN_MAX_ALIGN_BYTES" )
        endif()
        target_link_libraries( ${PROJECT_NAME} ${COLMAP_LIB_NAME} )
        # Caspar needs both the generated kernels and a CUDA device.
        if( RECONSTRUCTION_CASPAR_ENABLED AND CUDA_ENABLED )
            set_property( SOURCE ${_MULTIVIEWRECON_BA_SRC} APPEND PROPERTY
                COMPILE_DEFINITIONS "MULTIVIEWRECON_BA_CASPAR" )
        endif()
        message( STATUS "qMultiViewRecon: bundle-adjustment post-processing "
                        "enabled (${COLMAP_LIB_NAME})" )
    else()
        message( STATUS "qMultiViewRecon: no 3D Reconstruction library - "
                        "bundle-adjustment post-processing disabled" )
    endif()

    # Shared video infrastructure (OpenCVFrameSource decode backend +
    # cvMatToQImage) for the pi4 page's video sampling; HAS_OPENCV_FACE_CAPTURE
    # is propagated PUBLIC by video_base. Without the target the worker
    # reports that video input is unavailable (image input is unaffected).
    if(TARGET video_base)
        target_link_libraries(${PROJECT_NAME} video_base)
    else()
        message(STATUS "qMultiViewRecon: video_base not built - video input "
                        "disabled (image input unaffected).")
    endif()

    # Scene export: the pi4_scene_v1 ZIP writer uses the bundled zlib
    # (deflate + crc32); minizip ships unzip only.
    cloudviewer_plugin_link_zlib_minizip(${PROJECT_NAME} PLUGIN_NAME ${PROJECT_NAME})

    if(BUILD_UNIT_TESTS)
        add_subdirectory(tests)
    endif()
endif()
