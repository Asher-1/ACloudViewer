include(ExternalProject)

set(OPENCV_MAJOR_VERSION "4")
set(OPENCV_MINOR_VERSION "7")
set(OPENCV_PATCH_VERSION "0")
set(CONTRIB_MD5 "a3969f1db6732340e492c0323178f6f1")
set(OPENCV_MD5 "481a9ee5b0761978832d02d8861b8156")

set(OPENCV_VERSION_FILE "${OPENCV_MAJOR_VERSION}.${OPENCV_MINOR_VERSION}.${OPENCV_PATCH_VERSION}.zip")

# GitHub's codeload host rate-limits concurrent archive downloads (HTTP 429,
# curl status 22). ExternalProject's retry list excludes HTTP errors, so one
# 429 aborts the whole CI build. Prefetch both archives with bounded,
# hash-verified retries at configure time (same pattern as filament): a
# corrupt or partial cached archive is removed and re-downloaded, and
# ExternalProject then finds a valid archive in DOWNLOAD_DIR and skips its
# own download.
function(_opencv_prefetch_archive URL DOWNLOAD_DIR FILE_NAME HASH_ALGO EXPECTED_HASH)
    set(_dest "${DOWNLOAD_DIR}/${FILE_NAME}")
    # The codeload 429 window outlasted the original 4x10s retry budget
    # (ubuntu focal 2026-12-22: five attempts over ~2 minutes all failed), so
    # keep backing off progressively for roughly five minutes.
    set(_attempt 1)
    set(_max_attempts 7)
    set(_delay 10)
    set(_ok FALSE)
    while(_attempt LESS_EQUAL _max_attempts AND NOT _ok)
        if(EXISTS "${_dest}")
            file(${HASH_ALGO} "${_dest}" _actual_hash)
            if("${_actual_hash}" STREQUAL "${EXPECTED_HASH}")
                set(_ok TRUE)
                break()
            endif()
            message(STATUS "OpenCV: cached ${FILE_NAME} hash mismatch, re-downloading")
            file(REMOVE "${_dest}")
        endif()
        message(STATUS "OpenCV: downloading ${URL} (attempt ${_attempt}/${_max_attempts})")
        file(DOWNLOAD "${URL}" "${_dest}" STATUS _status)
        list(GET _status 0 _rc)
        if(_rc EQUAL 0)
            file(${HASH_ALGO} "${_dest}" _actual_hash)
            if("${_actual_hash}" STREQUAL "${EXPECTED_HASH}")
                set(_ok TRUE)
            else()
                message(WARNING "OpenCV: ${FILE_NAME} hash mismatch "
                        "(got ${_actual_hash}, expected ${EXPECTED_HASH})")
                file(REMOVE "${_dest}")
            endif()
        else()
            list(GET _status 1 _msg)
            message(WARNING "OpenCV: ${FILE_NAME} download attempt "
                    "${_attempt}/${_max_attempts} failed: ${_msg}")
            file(REMOVE "${_dest}")
        endif()
        if(NOT _ok AND _attempt LESS _max_attempts)
            message(STATUS "OpenCV: retrying ${FILE_NAME} in ${_delay}s")
            execute_process(COMMAND ${CMAKE_COMMAND} -E sleep ${_delay})
            math(EXPR _delay "${_delay} + 10")
        endif()
        math(EXPR _attempt "${_attempt} + 1")
    endwhile()
    if(NOT _ok)
        message(FATAL_ERROR "OpenCV: could not download a hash-valid ${FILE_NAME} "
                "archive from ${URL} (attempts exhausted)")
    endif()
endfunction()

_opencv_prefetch_archive(
    "https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION_FILE}"
    "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/opencv_contrib"
    "${OPENCV_VERSION_FILE}"
    MD5 "${CONTRIB_MD5}")
_opencv_prefetch_archive(
    "https://github.com/opencv/opencv/archive/${OPENCV_VERSION_FILE}"
    "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/opencv"
    "${OPENCV_VERSION_FILE}"
    MD5 "${OPENCV_MD5}")

file(GLOB PATCH_FILES "${CloudViewer_3RDPARTY_DIR}/opencv/boostdesc_bgm/*.i")
ExternalProject_Add(ext_opencv_contrib
        PREFIX opencv_contrib
        URL https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION_FILE}
        URL_MD5 ${CONTRIB_MD5}
        DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/opencv_contrib"
        BUILD_ALWAYS 0
        UPDATE_COMMAND ""
        CONFIGURE_COMMAND ""
        PATCH_COMMAND ${CMAKE_COMMAND} -E copy ${PATCH_FILES} <SOURCE_DIR>/modules/xfeatures2d/src
        BUILD_COMMAND ""
        INSTALL_COMMAND ""
)

ExternalProject_Get_Property(ext_opencv_contrib SOURCE_DIR)
set(OPENCV_CONTRIB_SOURCE_DIR "${SOURCE_DIR}/modules")

set(SHARED_BUILD_OPENCV ON)

# --- OpenCV optional modules (plugin consumers → BUILD_opencv_* / WITH_*) ---
# Base (always when BUILD_OPENCV): core, imgproc, imgcodecs, highgui
#
# features2d + flann : qLightGlue (cv::SIFT)
# videoio            : qSIBR (VideoCapture files), qFreeSplatter, qFaceDetect,
#                      and every video_base consumer that reads video files:
#                      qLingbotMap (--video_path parity), qYOLO / qRFDetr /
#                      qRMBG (VideoPlaybackWidget live tabs), qSAM3
#                      (VideoTab, cvMatToQImage + VideoFrameReader)
# WITH_FFMPEG        : MP4/file demux for videoio consumers
# WITH_V4L           : live webcam (qFreeSplatter, qFaceDetect and the
#                      VideoPlaybackWidget subclasses qYOLO / qRFDetr /
#                      qRMBG — not qSIBR / qLingbotMap / qSAM3, which read
#                      files only)
# objdetect+calib3d  : qFreeSplatter Haar fallback, qManualCalib
# ml                 : q3DMASC
# Tracking association and GMC are native AICore algorithms, including wheels.

set(_opencv_features2d OFF)
if(PLUGIN_STANDARD_QLIGHTGLUE)
    set(_opencv_features2d ON)
endif()

# Every video_base consumer needs the videoio module; keeping this list in
# sync with the plugins linking video_base (see their CMakeLists) means a
# plugin-only BUILD_OPENCV=ON configure still produces an OpenCV that can
# actually decode video for it.
set(_opencv_videoio OFF)
if(PLUGIN_STANDARD_QSIBR OR PLUGIN_STANDARD_QFREESPLATTER
        OR PLUGIN_STANDARD_QFACEDETECT OR PLUGIN_STANDARD_QLINGBOTMAP
        OR PLUGIN_STANDARD_QYOLO OR PLUGIN_STANDARD_QRFDETR
        OR PLUGIN_STANDARD_QRMBG OR PLUGIN_STANDARD_QSAM3
        OR PLUGIN_STANDARD_QANYLABELING OR PLUGIN_STANDARD_QRAM
        OR PLUGIN_STANDARD_QRELATEANYTHING)
    set(_opencv_videoio ON)
endif()

set(_opencv_videoio_ffmpeg OFF)
if(_opencv_videoio)
    # All current videoio plugins read container files (MP4/AVI).
    set(_opencv_videoio_ffmpeg ON)
endif()

# OpenCV's own configure step downloads the Windows FFmpeg wrapper binaries
# from raw.githubusercontent.com with OPENCV_DOWNLOAD_TRIES_LIST=1. A
# transient HTTP failure leaves opencv_videoio_ffmpeg470_64.dll missing and
# breaks the ext_opencv install copy. Seed OpenCV's download cache with the
# same pinned blobs through the retrying, MD5-verified helper above so
# ocv_download() finds a verified copy instead of doing a single network try.
set(_opencv_download_cache_args "")
if(WIN32 AND _opencv_videoio_ffmpeg)
    set(_opencv_download_cache
            "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/opencv/download_cache")
    set(_opencv_ffmpeg_cache "${_opencv_download_cache}/ffmpeg")
    set(_opencv_ffmpeg_commit "7dd0d4f1d6fe75f05f3d3b5e38cbc96c1a2d2809")
    set(_opencv_ffmpeg_names
            opencv_videoio_ffmpeg.dll
            opencv_videoio_ffmpeg_64.dll
            ffmpeg_version.cmake)
    set(_opencv_ffmpeg_hashes
            e598ae2ece1ddf310bc49b58202fd87a
            b2a40c142c20aef9fd663fc8f85c2971
            8862c87496e2e8c375965e1277dee1c7)
    foreach(_i RANGE 0 2)
        list(GET _opencv_ffmpeg_names ${_i} _name)
        list(GET _opencv_ffmpeg_hashes ${_i} _hash)
        _opencv_prefetch_archive(
                "https://raw.githubusercontent.com/opencv/opencv_3rdparty/${_opencv_ffmpeg_commit}/ffmpeg/${_name}"
                "${_opencv_ffmpeg_cache}" "${_hash}-${_name}"
                MD5 "${_hash}")
    endforeach()
    list(APPEND _opencv_download_cache_args
            -DOPENCV_DOWNLOAD_PATH=${_opencv_download_cache})
endif()

# Live-camera backends: only the plugins exposing VideoPlaybackWidget's
# camera input (the LiveWidget subclasses + the two original camera users).
# qLingbotMap and qSAM3 read video files only, qSIBR has no camera path.
set(_opencv_videoio_v4l OFF)
if(PLUGIN_STANDARD_QFREESPLATTER OR PLUGIN_STANDARD_QFACEDETECT
        OR PLUGIN_STANDARD_QYOLO OR PLUGIN_STANDARD_QRFDETR
        OR PLUGIN_STANDARD_QRMBG)
    set(_opencv_videoio_v4l ON)
endif()

set(_opencv_objdetect OFF)
if(PLUGIN_STANDARD_QMANUAL_CALIB OR PLUGIN_STANDARD_QFREESPLATTER)
    set(_opencv_objdetect ON)
endif()
# objdetect requires calib3d in OpenCV 4.7+ (ArUco was moved from contrib)
set(_opencv_calib3d OFF)
if(PLUGIN_STANDARD_QMANUAL_CALIB OR _opencv_objdetect)
    set(_opencv_calib3d ON)
endif()

# Tracker GMC is native AICore. qSIBR's legacy VideoUtils.cpp also uses
# optical-flow/ECC, but qSIBR excludes that file from sibr_video because it
# requires the unavailable ximgproc contrib module.
set(_opencv_video OFF)

# photo: required by the SAM3D official PBR chain (cv::inpaint
# INPAINT_TELEA texture-bake hole repair, texture_inpaint.cpp — the only
# cv::inpaint consumer in the repo). The switch is owned by
# cmake/AICoreOptions.cmake (AICore_USE_SAM3D_PBR, declared before
# find_dependencies runs), so a default (PBR=OFF) OpenCV build skips the
# module instead of relying on this comment staying in sync.
set(_opencv_photo OFF)
if(AICore_USE_SAM3D_PBR)
    set(_opencv_photo ON)
endif()

if(BUILD_OPENCV)
    message(STATUS "OpenCV modules: features2d=${_opencv_features2d} "
            "videoio=${_opencv_videoio} ffmpeg=${_opencv_videoio_ffmpeg} "
            "v4l=${_opencv_videoio_v4l} objdetect=${_opencv_objdetect} "
            "calib3d=${_opencv_calib3d} video=${_opencv_video} "
            "photo=${_opencv_photo}")
endif()

# OpenCV's bundled OpenEXR/Imath (BUILD_OPENEXR=ON) still uses deprecated C++11
# dynamic exception specifications (throw(...)). Newer GCC/Clang flag this with
# -Wdeprecated, and warnings-as-errors environments escalate it into a hard
# failure (Ubuntu wheel CI). Downgrade that specific warning for the OpenCV
# 3rdparty build only; it stays fatal for CloudViewer's own code.
set(_opencv_ext_cxx_flags "")
if(NOT MSVC)
    set(_opencv_ext_cxx_flags "-Wno-error=deprecated")
endif()

ExternalProject_Add(ext_opencv
        PREFIX opencv
        URL https://github.com/opencv/opencv/archive/${OPENCV_VERSION_FILE}
        URL_MD5 ${OPENCV_MD5}
        DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/opencv"
        UPDATE_COMMAND ""
        # FFmpeg 8.x compatibility: avcodec_close and av_stream_get_side_data
        # were removed in FFmpeg 7/8.  CMake script is cross-platform (Linux,
        # macOS, Windows) and idempotent (dry-run guard).
        PATCH_COMMAND ${CMAKE_COMMAND}
            -DSRC_DIR=<SOURCE_DIR>
            -DPATCH_FILE=${CloudViewer_3RDPARTY_DIR}/opencv/patches/0001-ffmpeg8-compat.patch
            -P ${CloudViewer_3RDPARTY_DIR}/opencv/patches/apply_ffmpeg8_patch.cmake
        BUILD_IN_SOURCE OFF
        BUILD_ALWAYS 0
        INSTALL_DIR ${CLOUDVIEWER_EXTERNAL_INSTALL_DIR}
        CMAKE_ARGS
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
            -DCMAKE_CXX_FLAGS=${_opencv_ext_cxx_flags}
            ${_opencv_download_cache_args}
            ${ExternalProject_CMAKE_ARGS_hidden}
            # -DBUILD_SHARED_LIBS=$<$<PLATFORM_ID:Linux>:ON:OFF>
            -DBUILD_SHARED_LIBS=${SHARED_BUILD_OPENCV}
            -DCMAKE_BUILD_TYPE=$<IF:$<PLATFORM_ID:Windows>,${CMAKE_BUILD_TYPE},Release>
            -DOPENCV_EXTRA_MODULES_PATH=${OPENCV_CONTRIB_SOURCE_DIR}
            -DBUILD_opencv_contrib=OFF
            -DOPENCV_ENABLE_NONFREE=OFF
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            -DOPENCV_FORCE_3RDPARTY_BUILD=ON
            -DWITH_TBB=OFF
            -DWITH_FFMPEG=$<IF:$<BOOL:${_opencv_videoio_ffmpeg}>,ON,OFF>
            -DBUILD_JASPER=ON
            -DBUILD_JPEG=ON            # Build OpenCV bundled libjpeg from 3rdparty
            -DBUILD_PNG=$<IF:$<PLATFORM_ID:Darwin>,OFF,ON>            # macOS: use system libpng to avoid SDK conflicts; other platforms: bundled version
            -DBUILD_TIFF=ON            # Build OpenCV bundled libtiff from 3rdparty
            -DBUILD_ZLIB=$<IF:$<PLATFORM_ID:Darwin>,OFF,ON>           # macOS: use system zlib to avoid SDK conflicts; other platforms: bundled version
            -DBUILD_WEBP=ON            # Build OpenCV bundled libwebp from 3rdparty
            -DBUILD_OPENEXR=ON         # Build OpenCV bundled openexr from 3rdparty
            # -DBUILD_PROTOBUF=OFF      # Build OpenCV bundled libprotobuf from 3rdparty
            # -DWITH_OPENEXR=ON  # Build error on IlmBase includes without "OpenEXR/" prefix
            -DBUILD_opencv_world=ON
            -DBUILD_opencv_core=ON
            -DBUILD_opencv_highgui=ON
            -DBUILD_opencv_imgcodecs=ON
            -DBUILD_opencv_imgproc=ON
            -DBUILD_opencv_features2d=${_opencv_features2d}
            -DBUILD_opencv_flann=${_opencv_features2d}
            # -DBUILD_opencv_hdf=OFF
            -DBUILD_opencv_xfeatures2d=OFF
            # photo follows the SAM3D PBR switch (see _opencv_photo above).
            -DBUILD_opencv_photo=${_opencv_photo}
            -DBUILD_opencv_calib3d=${_opencv_calib3d}
            -DBUILD_JAVA=OFF
            -DBUILD_opencv_sfm=OFF # disabled ceres dependence compiling issues [only support 1.x.x for ceres]
            -DBUILD_opencv_apps=OFF
            -DBUILD_opencv_python2=OFF
            -DBUILD_opencv_python3=OFF
            -DBUILD_opencv_python_bindings_generator=OFF
            -DBUILD_PERF_TESTS=OFF
            -DBUILD_opencv_gapi=OFF
            -DBUILD_opencv_java_bindings_generator=OFF
            -DBUILD_opencv_face=OFF
            -DBUILD_opencv_js=OFF
            -DBUILD_opencv_dnn=OFF
            -DBUILD_opencv_ml=${PLUGIN_STANDARD_3DMASC}
            -DBUILD_opencv_objdetect=${_opencv_objdetect}
            -DBUILD_opencv_xobjdetect=OFF
            -DBUILD_opencv_dnn_objdetect=OFF
            -DBUILD_opencv_optflow=OFF
            -DBUILD_opencv_stitching=OFF
            -DBUILD_opencv_ts=OFF
            -DBUILD_opencv_video=${_opencv_video}
            -DBUILD_opencv_videoio=${_opencv_videoio}
            -DBUILD_opencv_stereo=OFF
            -DBUILD_opencv_legacy=OFF
            -DWITH_GSTREAMER=OFF
            -DWITH_GTK=OFF
            -DWITH_GTK_2_X=OFF
            -DWITH_V4L=$<IF:$<BOOL:${_opencv_videoio_v4l}>,ON,OFF>
            -DWITH_CAROTENE=OFF
            -DWITH_OPENGL=OFF
            -DWITH_OPENCL=OFF
            -DWITH_VULKAN=OFF
            -DWITH_LAPACK=OFF
            -DENABLE_PRECOMPILED_HEADERS=OFF
            -DINSTALL_C_EXAMPLES=OFF
            -DINSTALL_PYTHON_EXAMPLES=OFF
            -DBUILD_EXAMPLES=OFF
            -DWITH_QT=OFF
            -DWITH_IPP=OFF # disabled ippicv acceleration on intel chips
            -DWITH_VTK=OFF
            -DWITH_CUDA=OFF
            -DBUILD_TESTS=OFF
            # -DBUILD_LIST=core,improc,photo,objdetect,video,imgcodecs,videoio,features2d,version
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
        DEPENDS ext_opencv_contrib 3rdparty_eigen3)
ExternalProject_Get_Property(ext_opencv INSTALL_DIR)

if(WIN32)
    if(MSVC)
        if(MSVC_VERSION GREATER_EQUAL 1930)
            set(MSVC_VC_VERSION "vc17")  # VS2022 (MSVC 17.x)
        elseif(MSVC_VERSION GREATER_EQUAL 1920)
            set(MSVC_VC_VERSION "vc16")  # VS2019 (MSVC 16.x)
        elseif(MSVC_VERSION GREATER_EQUAL 1910)
            set(MSVC_VC_VERSION "vc15")  # VS2017 (MSVC 15.x)
        elseif(MSVC_VERSION EQUAL 1900)
            set(MSVC_VC_VERSION "vc14")  # VS2015 (MSVC 14.0)
        else()
            set(MSVC_VC_VERSION "vc_unknown")
        endif()
        message(STATUS "MSVC VC version: ${MSVC_VC_VERSION}")
    endif()
    set(CV_LIB_SUFFIX ${OPENCV_MAJOR_VERSION}${OPENCV_MINOR_VERSION}${OPENCV_PATCH_VERSION}$<$<CONFIG:Debug>:d>)
    set(OpenCV_INCLUDE_DIRS ${INSTALL_DIR}/include/ ${INSTALL_DIR}/include/opencv4/)

    if(MSVC_VC_VERSION STREQUAL "vc17")
        set(OPENCV_INTALL_PREFIX ${INSTALL_DIR})
    else()
        set(OPENCV_INTALL_PREFIX ${INSTALL_DIR}/x64/${MSVC_VC_VERSION})
    endif()
        
    set(OPENCV_CMAKE_FLAGS -DOpenCV_DIR=${OPENCV_INTALL_PREFIX}/lib -DOPENCV_DIR=${OPENCV_INTALL_PREFIX}/lib)
    set(OpenCV_LIB_DIR ${OPENCV_INTALL_PREFIX}/lib)

    # for debugging
    set(_opencv_deploy_libs opencv_world${CV_LIB_SUFFIX})
    set(_opencv_install_files ${OPENCV_INTALL_PREFIX}/bin/${CMAKE_SHARED_LIBRARY_PREFIX}opencv_world${CV_LIB_SUFFIX}${CMAKE_SHARED_LIBRARY_SUFFIX})
    if(_opencv_videoio_ffmpeg)
        # The videoio FFmpeg wrapper is a runtime-loaded plugin DLL (no
        # import lib): without it next to opencv_world, VideoCapture
        # silently fails to open any container file. Its name carries the
        # plain version + arch, never the Debug 'd' suffix.
        set(OPENCV_FFMPEG_PLUGIN opencv_videoio_ffmpeg${OPENCV_MAJOR_VERSION}${OPENCV_MINOR_VERSION}${OPENCV_PATCH_VERSION}_64)
        list(APPEND _opencv_deploy_libs ${OPENCV_FFMPEG_PLUGIN})
        list(APPEND _opencv_install_files ${OPENCV_INTALL_PREFIX}/bin/${OPENCV_FFMPEG_PLUGIN}.dll)
    endif()
    copy_shared_library(ext_opencv
                        LIB_DIR      ${OPENCV_INTALL_PREFIX}/bin
                        LIBRARIES    ${_opencv_deploy_libs})

    # cloudViewer_install_ext takes one file per call (ARGV2 is the destination).
    foreach(_opencv_install_file ${_opencv_install_files})
        cloudViewer_install_ext( FILES ${_opencv_install_file} ${INSTALL_DESTINATIONS} "")
    endforeach()
else()
    set(CV_LIB_SUFFIX "")
    set(OPENCV_CMAKE_FLAGS -DOpenCV_DIR=${INSTALL_DIR}/lib/cmake/opencv4 -DOPENCV_DIR=${INSTALL_DIR}/lib/cmake/opencv4)
    set(OpenCV_INCLUDE_DIRS ${INSTALL_DIR}/include/opencv4/)
    set(OpenCV_LIB_DIR ${INSTALL_DIR}/lib)
endif()

if (${SHARED_BUILD_OPENCV})
    set(OpenCV_LIBS opencv_world${CV_LIB_SUFFIX})
else ()
    # fix static link undefined symbols issues
    set(OpenCV_LIBS opencv_world${CV_LIB_SUFFIX}
                    # ade${CV_LIB_SUFFIX}
                    ittnotify${CV_LIB_SUFFIX}
                    libprotobuf${CV_LIB_SUFFIX}
                    quirc${CV_LIB_SUFFIX}
                    zlib${CV_LIB_SUFFIX}
                    libjasper${CV_LIB_SUFFIX}
                    libjpeg-turbo${CV_LIB_SUFFIX}
                    libpng${CV_LIB_SUFFIX}
                    libtiff${CV_LIB_SUFFIX}
                    libwebp${CV_LIB_SUFFIX}
                    IlmImf${CV_LIB_SUFFIX}
    )

    set(THIRPARTY_LIB_PATH ${OpenCV_LIB_DIR}/opencv4/3rdparty)
    add_custom_command(
        TARGET ext_opencv
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} 
            -DSOURCE_DIR=${THIRPARTY_LIB_PATH}
            -DDESTINATION_DIR=${OpenCV_LIB_DIR}
            "-DLIB_FILTERS=${OpenCV_LIBS}"
            "-DLIBRARY_SUFFIX=${CMAKE_STATIC_LIBRARY_SUFFIX}"
            -P ${CloudViewer_3RDPARTY_DIR}/opencv/copy_files.cmake
        VERBATIM
    )
endif()
