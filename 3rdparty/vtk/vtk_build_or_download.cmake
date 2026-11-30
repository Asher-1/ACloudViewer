include(ExternalProject)

# The VTK rendering backend (VtkEngine / QVTKOpenGLNativeWidget) is an
# app-only feature: wheel builds set USE_VTK_BACKEND=OFF and must neither
# link nor package any Qt-bound VTK module (the wheel archives are packaged
# the same way, aligned with the upstream Open3D wheel mechanism). The
# packaging project (3rdparty/vtk VTKArchiveBuild) passes
# -DUSE_VTK_BACKEND=ON explicitly when producing the app shared archive.
option(USE_VTK_BACKEND "Link/package the Qt-bound VTK rendering modules" OFF)

if(WIN32)
    set(VTK_LIB_SUFFIX $<$<CONFIG:Debug>:d>)
else()
    set(VTK_LIB_SUFFIX "")
endif()

set(VTK_VERSION 9.3)

set(VTK_LIBRARIES
    vtkRenderingUI-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingSceneGraph-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkfreetype-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersHyperTree-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkdoubleconversion-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkImagingColor-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtklz4-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtklzma-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkverdict-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkParallelDIY-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtktiff-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkpng-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkjpeg-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkzlib-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkmetaio-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkexpat-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkglew-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkjsoncpp-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkInfovisCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkInfovisLayout-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersImaging-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersTexture-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersStatistics-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkDomainsChemistry-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkImagingGeneral-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkImagingHybrid-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkDICOMParser-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkfmt-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkloguru-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkkissfft-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonMath-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonMisc-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonSystem-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonDataModel-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonTransforms-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonExecutionModel-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonComputationalGeometry-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkParallelCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersVerdict-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersFlowPaths-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersHybrid-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersGeneral-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersSources-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersModeling-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersExtraction-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkFiltersGeometry-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkpugixml-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOExport-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOXML-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOXMLParser-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtksys-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkCommonColor-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkChartsCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkViewsQt-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkViewsCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkViewsInfovis-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkViewsContext2D-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkImagingCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkImagingSources-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkGUISupportQt-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkInteractionImage-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkInteractionStyle-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkInteractionWidgets-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOChemistry-${VTK_VERSION}${VTK_LIB_SUFFIX} # dependent by vtkPDBReader
    vtkIOPLY-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOImage-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOLSDyna-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOLegacy-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkIOGeometry-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingQt-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingLabel-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingLOD-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingVtkJS-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingCore-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingImage-${VTK_VERSION}${VTK_LIB_SUFFIX} # vtkImageResliceMapper (image display quality)
    vtkRenderingOpenGL2-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingGL2PSOpenGL2-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingFreeType-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingContext2D-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingAnnotation-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingHyperTreeGrid-${VTK_VERSION}${VTK_LIB_SUFFIX}
    vtkRenderingContextOpenGL2-${VTK_VERSION}${VTK_LIB_SUFFIX}
)

if(NOT USE_VTK_BACKEND)
    # Drop the Qt-bound modules from the link list: wheel consumers never
    # reference them, and the wheel archives are packaged without them.
    list(REMOVE_ITEM VTK_LIBRARIES
        vtkViewsQt-${VTK_VERSION}${VTK_LIB_SUFFIX}
        vtkGUISupportQt-${VTK_VERSION}${VTK_LIB_SUFFIX}
        vtkRenderingQt-${VTK_VERSION}${VTK_LIB_SUFFIX})
endif()


if(BUILD_VTK_FROM_SOURCE)

    # Byproduct extension must match the actually-built library kind: the
    # hardcoded shared suffix broke Ninja builds when BUILD_SHARED_LIBS=OFF
    # (the static packaging jobs and explicit source builds) because the
    # declared .so files never materialized.
    if(BUILD_SHARED_LIBS)
        set(VTK_LIB_FILE_SUFFIX ${CMAKE_SHARED_LIBRARY_SUFFIX})
    else()
        set(VTK_LIB_FILE_SUFFIX ${CMAKE_STATIC_LIBRARY_SUFFIX})
    endif()

    foreach(item IN LISTS VTK_LIBRARIES)
        list(APPEND VTK_BUILD_BYPRODUCTS <INSTALL_DIR>/${CloudViewer_INSTALL_LIB_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}${item}${VTK_LIB_FILE_SUFFIX})
    endforeach()

    if (BUILD_WITH_CONDA)
        if (WIN32)
            SET(CONDA_LIB_DIR ${CONDA_PREFIX}/Library)
        else ()
            SET(CONDA_LIB_DIR ${CONDA_PREFIX}/lib)
        endif()
    else()
        set(CONDA_LIB_DIR "")
    endif()

    # Qt-bound modules are only enabled for the app rendering backend; wheel
    # packages are built without any Qt dependency.
    if(USE_VTK_BACKEND)
        set(VTK_QT_ARGS
            -DVTK_QT_VERSION:STRING=${QT_VERSION_MAJOR}
            "-D${QT_PREFIX}_DIR:PATH=${${QT_PREFIX}_DIR}"
            "-D${QT_PREFIX}_ROOT:PATH=${QT_ROOT_PATH}"
            -DVTK_GROUP_ENABLE_Qt=YES
            -DVTK_MODULE_ENABLE_VTK_ViewsQt=YES
            -DVTK_MODULE_ENABLE_VTK_RenderingQt=YES
            -DVTK_MODULE_ENABLE_VTK_GUISupportQt=YES)
    else()
        set(VTK_QT_ARGS
            -DVTK_GROUP_ENABLE_Qt=NO
            -DVTK_MODULE_ENABLE_VTK_ViewsQt=NO
            -DVTK_MODULE_ENABLE_VTK_RenderingQt=NO
            -DVTK_MODULE_ENABLE_VTK_GUISupportQt=NO)
    endif()

    # VTK 9.3's bundled vtkzlib takes the classic-Mac branch in zutil.h on
    # Apple (#define fdopen(fd,mode) NULL, OS_CODE redefined), which corrupts
    # the macOS SDK 15.x <_stdio.h> fdopen declaration and breaks zutil.c
    # under Xcode 16 (macos-15 wheel build failure). The SDK ships libz, so
    # link it instead of building the broken bundled copy; vtkzlib then
    # becomes an INTERFACE module and produces no library file. Only the
    # source build is affected: the legacy x86_64 prebuilt archive still
    # ships a bundled libvtkzlib and keeps it in the link list.
    set(VTK_ZLIB_ARGS "")
    set(VTK_PATCH_COMMAND "")
    if(APPLE)
        set(VTK_ZLIB_ARGS -DVTK_MODULE_USE_EXTERNAL_VTK_zlib=ON)
        list(REMOVE_ITEM VTK_LIBRARIES vtkzlib-${VTK_VERSION}${VTK_LIB_SUFFIX})
        # Same macos-15/Xcode 16 source-build breakage family as vtkzlib:
        # bundled libpng 1.6.37 includes the retired classic-Mac <fp.h>
        # whenever TARGET_OS_MAC is defined (always, via
        # TargetConditionals.h). Backport the upstream 1.6.43 removal of
        # that branch. APPLE-only so other platforms keep byte-identical
        # sources and warm compiler caches.
        set(VTK_PATCH_COMMAND PATCH_COMMAND ${CMAKE_COMMAND}
            -DSOURCE_DIR=<SOURCE_DIR>
            -P ${CMAKE_CURRENT_LIST_DIR}/patch_png_fp.cmake)
    endif()

    ExternalProject_Add(ext_vtk
        PREFIX vtk
        URL https://www.vtk.org/files/release/${VTK_VERSION}/VTK-${VTK_VERSION}.1.tar.gz
        URL_HASH SHA256=8354ec084ea0d2dc3d23dbe4243823c4bfc270382d0ce8d658939fd50061cab8
        DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/vtk"
        # do not update
        UPDATE_COMMAND ""
        ${VTK_PATCH_COMMAND}
        CMAKE_ARGS
            ${ExternalProject_CMAKE_ARGS_hidden}
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
            # Forward the top-level switch instead of the hardcoded ON that
            # 902800ba69 introduced for the ubuntu-app shared package era: the
            # packaging jobs (wheel static variants, linux/macOS static) pass
            # BUILD_SHARED_LIBS=OFF at the top level, and a hardcoded ON made
            # ext_vtk build shared libraries into "*_static" archives (the
            # linux packaging job's vtkProbeOpenGLVersion link failure is one
            # symptom). The shared-package job passes ON, so the app archive
            # is unaffected.
            -DBUILD_SHARED_LIBS=${BUILD_SHARED_LIBS}
            -DCMAKE_PREFIX_PATH=${CONDA_LIB_DIR}
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            -DVTK_BUILD_TESTING=OFF
            -DVTK_BUILD_EXAMPLES=OFF
            -DVTK_SMP_ENABLE_STDTHREAD=OFF # fix error LNK2019
            ${VTK_QT_ARGS}
            ${VTK_ZLIB_ARGS}
            -DVTK_MODULE_ENABLE_VTK_IOPLY=YES
            -DVTK_GROUP_ENABLE_StandAlone=YES
            -DVTK_MODULE_ENABLE_VTK_ViewsCore=YES
            -DVTK_MODULE_ENABLE_VTK_GUISupportQtQuick=NO
            -DVTK_MODULE_ENABLE_VTK_GUISupportQtSQL=NO
        BUILD_BYPRODUCTS
            ${VTK_BUILD_BYPRODUCTS})

    ExternalProject_Get_Property(ext_vtk INSTALL_DIR)
    set(VTK_LIB_DIR ${INSTALL_DIR}/${CloudViewer_INSTALL_LIB_DIR})
    set(VTK_INCLUDE_DIRS "${INSTALL_DIR}/include/vtk-${VTK_VERSION}/")
    set(VTK_DIR "${SOURCE_DIR}/lib/cmake/vtk-${VTK_VERSION}")
    set(VTK_CMAKE_FLAGS -DVTK_DIR=${VTK_DIR})

else() #### download prebuilt vtk

    foreach(item IN LISTS VTK_LIBRARIES)
        list(APPEND VTK_BUILD_BYPRODUCTS <SOURCE_DIR>/lib/${item}${CMAKE_STATIC_LIBRARY_SUFFIX})
    endforeach()

    if(LINUX_AARCH64)
        message(FATAL "No precompiled vtk for platform. Enable BUILD_VTK_FROM_SOURCE")
    elseif(APPLE_AARCH64)
        # When the arm64 static archive (wheel-vtk-package.yml MacOS job) is
        # published and pinned here, note it is built with the SDK zlib
        # (VTK_MODULE_USE_EXTERNAL_VTK_zlib=ON, see the source branch): the
        # link list must drop vtkzlib and link system z, as the source path
        # does. The legacy x86_64 archive above still ships bundled vtkzlib.
        message(FATAL "No precompiled vtk for platform. Enable BUILD_VTK_FROM_SOURCE")
    elseif(APPLE)
        set(VTK_URL
            https://github.com/Asher-1/cloudViewer_downloads/releases/download/vtk/vtk_${VTK_VERSION}_macos_12.6.tar.gz
        )
        set(VTK_SHA256 3f549a082be9a361bf056db5840148501cae543bcf1f9ae3fb123cfd28a8e73c)
    elseif(UNIX)
        set(VTK_URL
            https://github.com/Asher-1/cloudViewer_downloads/releases/download/vtk/vtk_${VTK_VERSION}_linux_x86_64_static.tar.gz
        )
        set(VTK_SHA256 589e7a7d1a2f6978b7a7e6e11703288cdfee38fa74043d4998cad6cd3d761a8a)
    elseif(WIN32)
        # Windows has a single prebuilt VTK archive: the Qt6-linked dllrt
        # shared package (MD runtime), consumed by BOTH the app and the wheel
        # (Build-PipPackage leaves STATIC_WINDOWS_RUNTIME at its OFF default;
        # the wheel links only the non-Qt libraries via USE_VTK_BACKEND=OFF).
        # There is no staticrt/MT package — app-prebuild-deps.yml's Windows
        # job is the sole producer, so an MT request has no prebuilt to fetch.
        if (STATIC_WINDOWS_RUNTIME)
            message(FATAL "No prebuilt MT (static-runtime) VTK for Windows; "
                "use the default MD runtime or build VTK from source.")
        endif()
        set(VTK_URL
            https://github.com/Asher-1/cloudViewer_downloads/releases/download/vtk/vtk_${VTK_VERSION}_win_shared.tar.gz
        )
        # vtk_9.3_win_shared.tar.gz rebuilt against the app conda env
        # (.ci/conda_windows_cloudViewer.yml, qt6-main): the exported
        # VTK::GUISupportQt targets reference Qt6::OpenGL so ext_pcl
        # configure succeeds in qt6-only conda envs.
        set(VTK_SHA256
            453020f9202e92f240c3e86e79613ad0c1e733029500eea0d8fc465f13479760
        )
    else()
        message(FATAL "Unsupported platform")
    endif()

    ExternalProject_Add(ext_vtk
        PREFIX vtk
        URL ${VTK_URL}
        URL_HASH SHA256=${VTK_SHA256}
        DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/vtk"
        UPDATE_COMMAND ""
        CONFIGURE_COMMAND ""
        BUILD_COMMAND ""
        INSTALL_COMMAND ""
        BUILD_BYPRODUCTS
            ${VTK_BUILD_BYPRODUCTS}
    )

    ExternalProject_Get_Property(ext_vtk SOURCE_DIR)
    set(VTK_LIB_DIR "${SOURCE_DIR}/${CloudViewer_INSTALL_LIB_DIR}")
    set(VTK_INCLUDE_DIRS "${SOURCE_DIR}/include/vtk-${VTK_VERSION}/")
    set(VTK_DIR ${SOURCE_DIR}/lib/cmake/vtk-${VTK_VERSION})
    set(VTK_CMAKE_FLAGS -DVTK_DIR=${SOURCE_DIR}/lib/cmake/vtk-${VTK_VERSION})
    set(VTK_BINARY_DIR "${SOURCE_DIR}/bin")
    # if (WIN32)
    #     copy_shared_library(ext_vtk
    #                         LIB_DIR   ${VTK_BINARY_DIR}
    #                         LIBRARIES ${VTK_LIBRARIES})
    # endif()
    add_custom_command(TARGET ext_vtk
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} 
        "-DCONFIG=$<CONFIG>"
        -DVTK_BINARY_DIR=${VTK_BINARY_DIR}
        -DDESTINATION_DIR=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        -P "${CloudViewer_3RDPARTY_DIR}/vtk/copy_vtk_files.cmake"
    )

endif() # BUILD_VTK_FROM_SOURCE
