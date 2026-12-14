# qAnyLabeling unit tests. Registered from the plugin's main CMakeLists
# under if(BUILD_UNIT_TESTS). Every target uses the repository-wide
# cloudviewer_add_plugin_test boilerplate plus
# cloudviewer_set_plugin_test_env_offscreen, so the per-target blocks only
# carry what actually differs: sources, include dirs, libraries and the
# ctest row itself.

set(QAL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

# Match the plugin's bundled/system zlib selection. The test helper uses
# keyword linking, while cloudviewer_plugin_link_zlib_minizip uses plain.
if(TARGET 3rdparty_zlib)
    set(QAL_ARCHIVE_ZLIB 3rdparty_zlib)
elseif(TARGET 3rdparty_minizip)
    set(QAL_ARCHIVE_ZLIB 3rdparty_minizip)
else()
    find_package(ZLIB REQUIRED)
    set(QAL_ARCHIVE_ZLIB ZLIB::ZLIB)
endif()

cloudviewer_add_plugin_test(test_qanylabeling_ppocr_document
    SOURCES test_ppocr_document.cpp
        ${QAL_DIR}/src/PpocrDocument.cpp
        ${QAL_DIR}/src/PpocrDocumentExport.cpp
        ${QAL_DIR}/src/AnnotationArchive.cpp
        ${QAL_DIR}/src/PpocrServiceClient.cpp
        ${QAL_DIR}/src/PpocrDialog.cpp
        ${QAL_DIR}/src/PpocrTableEditor.cpp
        ${QAL_DIR}/src/PpocrRichTextEditor.cpp
        # PpocrDialog consumes the shared style table, the SVG icon helper and
        # the bundled icon resources (a missing icon changes QPushButton size
        # hints, which would make the geometry assertions meaningless).
        ${QAL_DIR}/src/AnnotationChatStyles.cpp
        ${QAL_DIR}/src/PointCloudIcons.cpp
        ${QAL_DIR}/qAnyLabeling.qrc
        ${QAL_DIR}/include/PpocrServiceClient.h
        ${QAL_DIR}/include/PpocrDialog.h
        ${QAL_DIR}/include/PpocrTableEditor.h
        ${QAL_DIR}/include/PpocrRichTextEditor.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS CV_DB_LIB ${QAL_ARCHIVE_ZLIB} Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Network Qt${QT_VERSION_MAJOR}::Svg)
cloudviewer_add_test(NAME test_qanylabeling_ppocr_document COMMAND test_qanylabeling_ppocr_document)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_ppocr_document)
if(TARGET ${QT_PREFIX}::Pdf)
    target_link_libraries(test_qanylabeling_ppocr_document PRIVATE ${QT_PREFIX}::Pdf)
    target_compile_definitions(test_qanylabeling_ppocr_document PRIVATE QANYLABELING_HAS_QTPDF)
endif()

# Gap #3 corpus parity: the TableRec val split (100 real-document pages)
# drives a full PPOCR det adapter round trip; skips honestly when the
# shared ppocr_testdata archive is absent.
cloudviewer_add_plugin_test(test_qanylabeling_ppocr_corpus
    SOURCES test_ppocr_corpus_geometry.cpp
        ${QAL_DIR}/src/AnnotationPpocr.cpp
        ${QAL_DIR}/src/AnnotationArchive.cpp
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
        ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    # Threads::Threads is a hard link dep of gtest on glibc < 2.34 (focal
    # gcc 9): without it the archive's pthread_getspecific stays undefined
    # and the test target fails to link on the focal lane only.
    LIBS CVPluginAPI 3rdparty_googletest Threads::Threads Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_ppocr_corpus COMMAND test_qanylabeling_ppocr_corpus)
set_property(TEST test_qanylabeling_ppocr_corpus APPEND PROPERTY LABELS "model")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_ppocr_corpus)

cloudviewer_add_plugin_test(test_qanylabeling_ppocr_table
    SOURCES test_ppocr_table.cpp
        ${QAL_DIR}/src/PpocrTableEditor.cpp
        ${QAL_DIR}/include/PpocrTableEditor.h
    INCLUDES ${QAL_DIR}/include
    LIBS CV_DB_LIB Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_ppocr_table COMMAND test_qanylabeling_ppocr_table)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_ppocr_table)

cloudviewer_add_plugin_test(test_qanylabeling_ppocr_rich
    SOURCES test_ppocr_rich.cpp
        ${QAL_DIR}/src/PpocrRichTextEditor.cpp
        ${QAL_DIR}/include/PpocrRichTextEditor.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS CV_DB_LIB Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_ppocr_rich COMMAND test_qanylabeling_ppocr_rich)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_ppocr_rich)

cloudviewer_add_plugin_test(test_qanylabeling_chat
    SOURCES test_chat.cpp ${QAL_DIR}/src/ChatServiceClient.cpp
        ${QAL_DIR}/include/ChatServiceClient.h
        ${QAL_DIR}/src/LocalChatEngine.cpp ${QAL_DIR}/include/LocalChatEngine.h
    INCLUDES ${QAL_DIR}/include
    LIBS AICore CVPluginAPI CVPluginStub Qt${QT_VERSION_MAJOR}::Widgets
         Qt${QT_VERSION_MAJOR}::Network Threads::Threads)
cloudviewer_add_test(NAME test_qanylabeling_chat
    COMMAND test_qanylabeling_chat $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_chat)

# Loads the real plugin and drives the Ultralytics training dialog through
# its UI: project-directory retention across Data > Next (upstream
# b123e692) and export stop recovery (upstream 53a902db). Worker events are
# injected through the TrainingWorker signal, so no training process runs.
cloudviewer_add_plugin_test(test_qanylabeling_training_dialog
    SOURCES test_training_dialog.cpp
    LIBS AICore CVPluginAPI CVPluginStub Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_training_dialog
    COMMAND test_qanylabeling_training_dialog $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_training_dialog)

cloudviewer_add_plugin_test(test_qanylabeling_tagging
    SOURCES probe_tagging.cpp ${QAL_DIR}/qAnyLabeling.qrc
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_tagging COMMAND test_qanylabeling_tagging)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_tagging)

cloudviewer_add_plugin_test(test_qanylabeling_config
    SOURCES probe_config.cpp
    INCLUDES ${QAL_DIR}/include
    LIBS AICore CVPluginAPI CVPluginStub Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_config
    COMMAND test_qanylabeling_config $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_config)

# Loads the real plugin .so through QPluginLoader and exercises the
# workspace object graph (review-toast open-time-hidden contract included).
cloudviewer_add_plugin_test(test_qanylabeling_plugin
    SOURCES test_plugin.cpp ../src/LocalChatEngine.cpp
    INCLUDES ${CMAKE_CURRENT_LIST_DIR}/../include
    LIBS AICore CVPluginAPI CVPluginStub Qt${QT_VERSION_MAJOR}::Widgets
         # LocalChatEngine.cpp spawns std::thread workers; glibc >= 2.34 folds
         # libpthread into libc so jammy/noble link without it, but the focal
         # lane (glibc 2.31) needs the explicit dependency on the link line
         # (undefined reference to pthread_create, DSO missing).
         Threads::Threads)
if(TARGET 3rdparty_opencv)
    target_compile_definitions(test_qanylabeling_plugin PRIVATE
        QAL_TEST_EXPECT_VISUALIZATION_VIDEO)
endif()
find_program(QANYLABELING_XVFB_RUN xvfb-run)
set(_qal_workspace_test_prefix)
if(QANYLABELING_XVFB_RUN)
    set(_qal_workspace_test_prefix ${QANYLABELING_XVFB_RUN} -a)
endif()
cloudviewer_add_test(NAME test_qanylabeling_plugin
    COMMAND ${_qal_workspace_test_prefix}
        $<TARGET_FILE:test_qanylabeling_plugin> $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_plugin)

cloudviewer_add_plugin_test(test_qanylabeling_workspace_inputs
    SOURCES test_workspace_inputs.cpp
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
        ${CMAKE_SOURCE_DIR}/tests
    LIBS AICore CVPluginAPI CVPluginStub 3rdparty_googletest Qt${QT_VERSION_MAJOR}::Widgets)
target_compile_definitions(test_qanylabeling_workspace_inputs PRIVATE
    QANY_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
cloudviewer_add_test(NAME test_qanylabeling_workspace_inputs
    COMMAND test_qanylabeling_workspace_inputs $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_workspace_inputs)
set_tests_properties(test_qanylabeling_workspace_inputs PROPERTIES TIMEOUT 180)

cloudviewer_add_test(NAME test_qanylabeling_review_status
    COMMAND ${_qal_workspace_test_prefix}
        $<TARGET_FILE:test_qanylabeling_plugin> $<TARGET_FILE:QANYLABELING_PLUGIN> --review-only)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_review_status)
set_tests_properties(test_qanylabeling_review_status PROPERTIES
    TIMEOUT 60 LABELS "ui;regression")
# The workspace embeds QOpenGLWidget on both Qt majors. Use a real GL context
# under a virtual X server, as in test_qanylabeling_pointcloud_ui.
if(QANYLABELING_XVFB_RUN)
    foreach(_qal_xcb_test test_qanylabeling_plugin test_qanylabeling_review_status)
        cloudviewer_set_plugin_test_env(${_qal_xcb_test})
        get_test_property(${_qal_xcb_test} ENVIRONMENT _qal_env)
        list(REMOVE_ITEM _qal_env "QT_QPA_PLATFORM=offscreen")
        set_property(TEST ${_qal_xcb_test} PROPERTY ENVIRONMENT "${_qal_env}")
        set_property(TEST ${_qal_xcb_test} APPEND PROPERTY
            ENVIRONMENT "QT_QPA_PLATFORM=xcb")
    endforeach()
endif()

# Reflection-based probe that bypasses QPluginLoader metadata validation and
# pins the toast placement end to end (open-time hidden, centered at 100
# client pixels, timed auto-close), optionally with a real image.
cloudviewer_add_plugin_test(test_qanylabeling_popup_probe
    SOURCES probe_popup.cpp
    LIBS CVPluginAPI CVPluginStub Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_popup_probe
    COMMAND test_qanylabeling_popup_probe $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_popup_probe)

# Remote inference client against an in-process QTcpServer mock: models +
# predict round trips, video session endpoints, SSE propagation and the
# one-shot tracker reset.
cloudviewer_add_plugin_test(test_qanylabeling_remote
    SOURCES test_remote_server.cpp
        ${QAL_DIR}/src/RemoteServerClient.cpp
        ${QAL_DIR}/include/RemoteServerClient.h
        ${QAL_DIR}/src/RemoteServerDialog.cpp
        ${QAL_DIR}/include/RemoteServerDialog.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS CVPluginAPI Qt${QT_VERSION_MAJOR}::Widgets
         Qt${QT_VERSION_MAJOR}::Network)
cloudviewer_add_test(NAME test_qanylabeling_remote COMMAND test_qanylabeling_remote)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_remote)

# Grounding DINO cloud client: detection POST, status polling, object
# mapping and the pre-request validation.
cloudviewer_add_plugin_test(test_qanylabeling_grounding_dino_api
    SOURCES test_grounding_dino_api.cpp
        ${QAL_DIR}/src/GroundingDinoApiClient.cpp
        ${QAL_DIR}/include/GroundingDinoApiClient.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Gui Qt${QT_VERSION_MAJOR}::Network)
cloudviewer_add_test(NAME test_qanylabeling_grounding_dino_api
    COMMAND test_qanylabeling_grounding_dino_api)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_grounding_dino_api)

# Gap #6 canvas visual gate: rendering-difference assertions driven through
# the loaded plugin (display modes, overlay grid, fill-only opacity).
cloudviewer_add_plugin_test(test_qanylabeling_canvas_gate
    SOURCES test_canvas_visual_gate.cpp
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/libs/CVPluginAPI/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS CVPluginAPI CVPluginStub 3rdparty_googletest Threads::Threads
         Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_canvas_gate
    COMMAND test_qanylabeling_canvas_gate $<TARGET_FILE:QANYLABELING_PLUGIN>)
set_property(TEST test_qanylabeling_canvas_gate APPEND PROPERTY LABELS "model")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_canvas_gate)

if(TARGET 3rdparty_opencv)
    # cloudviewer_plugin_link_zlib_minizip links with the plain signature,
    # so this target's libraries stay plain as well (CMake forbids mixing
    # keyword and plain forms on one target).
    cloudviewer_add_plugin_test(test_qanylabeling_video_ui
        SOURCES test_video_ui.cpp
            ${QAL_DIR}/src/VideoAnnotationDialog.cpp
            ${QAL_DIR}/src/VideoTimelineWidget.cpp
            ${QAL_DIR}/src/VideoSidecar.cpp
            ${QAL_DIR}/src/VideoSegmentExporter.cpp
            ${QAL_DIR}/src/VideoDatasetExporter.cpp
            ${QAL_DIR}/src/AnnotationArchive.cpp
            ${QAL_DIR}/src/ChatServiceClient.cpp
            ${QAL_DIR}/src/LocalChatEngine.cpp
            ${QAL_DIR}/include/ChatServiceClient.h
            ${QAL_DIR}/include/LocalChatEngine.h
            ${QAL_DIR}/include/VideoAnnotationDialog.h
            ${QAL_DIR}/include/VideoTimelineWidget.h
            ${QAL_DIR}/qAnyLabeling.qrc
        INCLUDES ${QAL_DIR}/include)
    target_link_libraries(test_qanylabeling_video_ui PRIVATE
        video_base CV_DB_LIB ${QAL_ARCHIVE_ZLIB} Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Svg Qt${QT_VERSION_MAJOR}::Network
        Threads::Threads AICore CVPluginAPI CVPluginStub)
    # NO_LINK: the shared helper links with the PLAIN signature (it also
    # serves all-plain targets), while cloudviewer_add_plugin_test already
    # linked this target with the KEYWORD signature — CMake forbids mixing,
    # so keep the helper's existence guard and link zlib explicitly above.
    cloudviewer_plugin_link_zlib_minizip(test_qanylabeling_video_ui
        PLUGIN_NAME test_qanylabeling_video_ui NO_LINK)
    cloudviewer_add_test(NAME test_qanylabeling_video_ui
        COMMAND test_qanylabeling_video_ui)
    # A failed assertion leaves the dialog dirty, and its teardown close()
    # then waits forever in the "Save changes?" message box. Bound that to
    # minutes instead of the default 1200 s.
    set_tests_properties(test_qanylabeling_video_ui PROPERTIES TIMEOUT 300)
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_video_ui)
endif()

if(TARGET 3rdparty_opencv AND TARGET video_base)
    cloudviewer_add_plugin_test(test_qanylabeling_sam3_frames
        SOURCES test_video_frame_extraction.cpp
            ${QAL_DIR}/src/VideoFrameExtraction.cpp
            ${QAL_DIR}/src/VideoMaskImport.cpp
            ${QAL_DIR}/src/MaskPolygon.cpp
            ${QAL_DIR}/../qSAM3/src/VideoMaskArchive.cpp
        INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qSAM3/include
            ${CMAKE_SOURCE_DIR}/core/AICore/include
        LIBS video_base Qt${QT_VERSION_MAJOR}::Widgets)
    cloudviewer_add_test(NAME test_qanylabeling_sam3_frames
        COMMAND test_qanylabeling_sam3_frames)
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_sam3_frames)

    cloudviewer_add_plugin_test(test_qanylabeling_video_dataset
        SOURCES test_video_dataset_exporter.cpp
            ${QAL_DIR}/src/VideoDatasetExporter.cpp
            ${QAL_DIR}/src/AnnotationArchive.cpp
            ${QAL_DIR}/src/VideoSegmentExporter.cpp
            ${QAL_DIR}/src/VideoSidecar.cpp
        INCLUDES ${QAL_DIR}/include
        LIBS gtest)
    target_link_libraries(test_qanylabeling_video_dataset PRIVATE
        video_base ${QAL_ARCHIVE_ZLIB} Qt${QT_VERSION_MAJOR}::Core)
    cloudviewer_plugin_link_zlib_minizip(test_qanylabeling_video_dataset
        PLUGIN_NAME test_qanylabeling_video_dataset NO_LINK)
    cloudviewer_add_test(NAME test_qanylabeling_video_dataset
        COMMAND test_qanylabeling_video_dataset)
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_video_dataset)
endif()

cloudviewer_add_plugin_test(test_qanylabeling_video_sidecar
    SOURCES test_video_sidecar.cpp ${QAL_DIR}/src/VideoSidecar.cpp
    INCLUDES ${QAL_DIR}/include
    LIBS Qt${QT_VERSION_MAJOR}::Core gtest_main)
cloudviewer_add_test(NAME test_qanylabeling_video_sidecar
    COMMAND test_qanylabeling_video_sidecar)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_video_sidecar)

# Compile the visualization encoder without the shared video's optional
# OpenCV feature definition so the FFmpeg path remains usable on its own.
cloudviewer_add_plugin_test(test_qanylabeling_visualization_ffmpeg
    SOURCES test_visualization_ffmpeg.cpp
        ${QAL_DIR}/src/VideoSegmentExporter.cpp
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets gtest)
cloudviewer_add_test(NAME test_qanylabeling_visualization_ffmpeg
    COMMAND test_qanylabeling_visualization_ffmpeg)
cloudviewer_set_plugin_test_env_offscreen(
    test_qanylabeling_visualization_ffmpeg)

# LoMa uses the shared pinned image pair and catalog models. Missing or
# corrupt fixtures fail; they must not silently remove regression coverage.
cloudviewer_add_plugin_test(test_qanylabeling_loma_bridge
    SOURCES test_loma_bridge.cpp
        ${QAL_DIR}/src/LomaBridgeDialog.cpp
        ${QAL_DIR}/include/LomaBridgeDialog.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS AICore CVPluginAPI Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_loma_bridge
    COMMAND test_qanylabeling_loma_bridge)
set_property(TEST test_qanylabeling_loma_bridge APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_loma_bridge)
set_tests_properties(test_qanylabeling_loma_bridge PROPERTIES
    TIMEOUT 600)

cloudviewer_add_plugin_test(test_qanylabeling_exporter
    SOURCES test_exporter.cpp
        ${QAL_DIR}/src/AnnotationExporter.cpp
        ${QAL_DIR}/src/AnnotationPose.cpp
        ${QAL_DIR}/src/AnnotationYaml.cpp
        ${QAL_DIR}/src/AnnotationImporter.cpp
        ${QAL_DIR}/src/AnnotationMask.cpp
        ${QAL_DIR}/src/MaskPolygon.cpp
        ${QAL_DIR}/src/AnnotationMot.cpp
        ${QAL_DIR}/src/AnnotationOdvg.cpp
        ${QAL_DIR}/src/AnnotationVlm.cpp
        ${QAL_DIR}/src/AnnotationPpocr.cpp
    # core/include: QtCompat.h (Qt 5.12 split behaviors); it pulls in
    # QtWidgets headers, hence Widgets rather than Gui.
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
if(TARGET 3rdparty_opencv)
    target_link_libraries(test_qanylabeling_exporter PRIVATE 3rdparty_opencv)
    target_compile_definitions(test_qanylabeling_exporter PRIVATE
        QANYLABELING_HAS_OPENCV_MASK)
endif()
cloudviewer_add_test(NAME test_qanylabeling_exporter
    COMMAND test_qanylabeling_exporter)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_exporter)

# Train gap #6: dataset preparation ported from upstream general/utils/
# validators plus the data.yaml round-trip writer.
cloudviewer_add_plugin_test(test_qanylabeling_training_dataset
    SOURCES test_training_dataset.cpp
        ${QAL_DIR}/src/TrainingDataset.cpp
        ${QAL_DIR}/src/TrainingWorker.cpp
        ${QAL_DIR}/include/TrainingWorker.h
        ${QAL_DIR}/src/AnnotationExporter.cpp
        ${QAL_DIR}/src/AnnotationPose.cpp
        ${QAL_DIR}/src/AnnotationYaml.cpp
        ${QAL_DIR}/qAnyLabeling.qrc
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets gtest_main)
cloudviewer_add_test(NAME test_qanylabeling_training_dataset
    COMMAND test_qanylabeling_training_dataset)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_training_dataset)

# The export worker must reject Paddle versions outside the range required by
# the upstream Ultralytics exporter without importing or installing packages.
if(Python3_EXECUTABLE)
    cloudviewer_add_test(NAME test_qanylabeling_training_worker_dependencies
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_training_worker_dependencies.py
            ${QAL_DIR}/resources/training/worker.py)
endif()

cloudviewer_add_plugin_test(test_qanylabeling_pointcloud
    SOURCES test_pointcloud.cpp ${QAL_DIR}/src/PointCloudDocument.cpp
        ${QAL_DIR}/src/PointCloudCuboid.cpp
        ${QAL_DIR}/include/PointCloudCuboid.h
    INCLUDES ${QAL_DIR}/include
    LIBS Qt${QT_VERSION_MAJOR}::Gui gtest)
cloudviewer_add_test(NAME test_qanylabeling_pointcloud
    COMMAND test_qanylabeling_pointcloud)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_pointcloud)

# Camera-calibration sidecar math kernel (schema validation, pinhole
# projection, opencv5 distortion, near-plane and image-rect clipping).
cloudviewer_add_plugin_test(test_qanylabeling_pointcloud_camera
    SOURCES test_pointcloud_camera.cpp
        ${QAL_DIR}/src/PointCloudCamera.cpp
        ${QAL_DIR}/include/PointCloudCamera.h
        # PointCloudCuboid.cpp resolves source aliases through
        # pointCloudSameFile (PointCloudDocument.cpp).
        ${QAL_DIR}/src/PointCloudDocument.cpp
        ${QAL_DIR}/src/PointCloudCuboid.cpp
        ${QAL_DIR}/include/PointCloudCuboid.h
    # core/include: QtCompat.h (QList->QSet conversion); it pulls in
    # QtWidgets headers, hence Widgets rather than Gui.
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets gtest)
cloudviewer_add_test(NAME test_qanylabeling_pointcloud_camera
    COMMAND test_qanylabeling_pointcloud_camera)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_pointcloud_camera)

# GL widget workflow needs a real (virtual) X server: run under xvfb-run
# when available; without it the test simply cannot execute.
find_program(QANYLABELING_XVFB_RUN xvfb-run)
# The UI tests drive QTest gestures. The shared QT_COMPONENTS list does not
# include the Test component, so the target is resolved here.
find_package(Qt${QT_VERSION_MAJOR} COMPONENTS Test QUIET)
if(QANYLABELING_XVFB_RUN)
    cloudviewer_add_plugin_test(test_qanylabeling_pointcloud_ui
        SOURCES test_pointcloud_ui.cpp
            ${QAL_DIR}/src/PointCloudDocument.cpp
            ${QAL_DIR}/src/PointCloudWindow.cpp
            ${QAL_DIR}/src/PointCloudCuboid.cpp
            ${QAL_DIR}/src/PointCloudCamera.cpp
            ${QAL_DIR}/include/PointCloudCuboid.h
            ${QAL_DIR}/include/PointCloudCamera.h
            ${QAL_DIR}/qAnyLabeling.qrc
        INCLUDES ${QAL_DIR}/include
        LIBS Qt${QT_VERSION_MAJOR}::Widgets Qt${QT_VERSION_MAJOR}::Svg
            Qt::OpenGL Qt${QT_VERSION_MAJOR}::Test
            Qt${QT_VERSION_MAJOR}::Concurrent)
    if(QT_VERSION_MAJOR GREATER_EQUAL 6)
        target_link_libraries(test_qanylabeling_pointcloud_ui PRIVATE
            Qt::OpenGLWidgets)
    endif()
    cloudviewer_add_test(NAME test_qanylabeling_pointcloud_ui
        COMMAND ${QANYLABELING_XVFB_RUN} -a
            $<TARGET_FILE:test_qanylabeling_pointcloud_ui>
            ${CMAKE_BINARY_DIR}/Testing/qanylabeling_pointcloud_ui.png)
    set_property(TEST test_qanylabeling_pointcloud_ui APPEND PROPERTY LABELS "graphics")
    cloudviewer_set_plugin_test_env(test_qanylabeling_pointcloud_ui)
    # Xvfb supplies the X11/GLX context required by the renderer assertions.
    set_property(TEST test_qanylabeling_pointcloud_ui APPEND PROPERTY
        ENVIRONMENT "QT_QPA_PLATFORM=xcb")
endif()

# Loads the real plugin and pins the workspace close-chain integration
# contract (upstream tests/test_pointcloud/test_integration.py): the ordered
# image -> point cloud -> training/video veto chain, closeAfterApproval, and
# the lazy/reused/minimize-restore open path. The point cloud GL widget needs
# a real (virtual) X server, so run under xvfb-run like the pointcloud UI suite.
if(QANYLABELING_XVFB_RUN)
    cloudviewer_add_plugin_test(test_qanylabeling_pointcloud_integration
        SOURCES test_pointcloud_integration.cpp
        LIBS AICore CVPluginAPI CVPluginStub Qt${QT_VERSION_MAJOR}::Widgets)
    cloudviewer_add_test(NAME test_qanylabeling_pointcloud_integration
        COMMAND ${QANYLABELING_XVFB_RUN} -a
            $<TARGET_FILE:test_qanylabeling_pointcloud_integration>
            $<TARGET_FILE:QANYLABELING_PLUGIN>)
    set_property(TEST test_qanylabeling_pointcloud_integration APPEND PROPERTY
        LABELS "graphics")
    cloudviewer_set_plugin_test_env(test_qanylabeling_pointcloud_integration)
    set_property(TEST test_qanylabeling_pointcloud_integration APPEND PROPERTY
        ENVIRONMENT "QT_QPA_PLATFORM=xcb")
endif()

cloudviewer_add_plugin_test(test_qanylabeling_canvas
    SOURCES test_canvas.cpp
        ${QAL_DIR}/src/AnnotationNavigator.cpp
        ${QAL_DIR}/include/AnnotationNavigator.h
        ${QAL_DIR}/src/AnnotationCanvas.cpp
        ${QAL_DIR}/src/MaskPolygon.cpp
        ${QAL_DIR}/include/AnnotationCanvas.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/libs/CV_db/include
    LIBS CV_DB_LIB Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_canvas COMMAND test_qanylabeling_canvas)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_canvas)

cloudviewer_add_plugin_test(test_qanylabeling_sliced_detection
    SOURCES test_sliced_detection.cpp ${QAL_DIR}/src/SlicedDetection.cpp
    INCLUDES ${QAL_DIR}/include
    LIBS Qt${QT_VERSION_MAJOR}::Core gtest_main)
cloudviewer_add_test(NAME test_qanylabeling_sliced_detection
    COMMAND test_qanylabeling_sliced_detection)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_sliced_detection)

# WeVisOne-VL panel contract: upstream task/prompt table, catalog partners
# and the typed-result mapping. Loads no weights.
cloudviewer_add_plugin_test(test_qanylabeling_wevisone
    SOURCES test_wevisone_labeling.cpp ${QAL_DIR}/src/WeVisOneLabeling.cpp
        ${QAL_DIR}/include/WeVisOneLabeling.h
    # core/include: QtCompat.h (Qt 5.12 regex split behavior).
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/libs/CV_db/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets AICore gtest_main)
cloudviewer_add_test(NAME test_qanylabeling_wevisone
    COMMAND test_qanylabeling_wevisone)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_wevisone)

# Real-checkpoint smoke probe: requires explicit MODEL and IMAGE arguments,
# so it is intentionally not a ctest row.
cloudviewer_add_plugin_test(test_qanylabeling_inference
    SOURCES test_inference.cpp
        ${QAL_DIR}/qAnyLabeling.qrc
        ${QAL_DIR}/src/AnnotationWorker.cpp
        ${QAL_DIR}/src/WeVisOneLabeling.cpp
        ${QAL_DIR}/include/WeVisOneLabeling.h
        ${QAL_DIR}/src/AnnotationSemantic.cpp
        ${QAL_DIR}/src/SlicedDetection.cpp
        ${QAL_DIR}/src/MaskPolygon.cpp
        ${QAL_DIR}/src/AnnotationCanvas.cpp
        ${QAL_DIR}/include/AnnotationWorker.h
        ${QAL_DIR}/include/AnnotationCanvas.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/core/include
        ${CMAKE_SOURCE_DIR}/libs/CV_db/include
    LIBS AICore CV_DB_LIB tracking_base Qt${QT_VERSION_MAJOR}::Widgets)

cloudviewer_add_plugin_test(test_qanylabeling_semantic
    SOURCES test_semantic.cpp
        ${QAL_DIR}/src/AnnotationSemantic.cpp
        ${QAL_DIR}/src/MaskPolygon.cpp
    INCLUDES ${QAL_DIR}/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets gtest_main)
cloudviewer_add_test(NAME test_qanylabeling_semantic
    COMMAND test_qanylabeling_semantic)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_semantic)

cloudviewer_add_plugin_test(test_qanylabeling_mask_polygon
    SOURCES test_mask_polygon.cpp ${QAL_DIR}/src/MaskPolygon.cpp
    INCLUDES ${QAL_DIR}/include
    LIBS Qt${QT_VERSION_MAJOR}::Core gtest)
cloudviewer_add_test(NAME test_qanylabeling_mask_polygon
    COMMAND test_qanylabeling_mask_polygon)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_mask_polygon)

cloudviewer_add_plugin_test(test_qanylabeling_sam3_archive
    SOURCES test_video_mask_import.cpp
        ${QAL_DIR}/src/VideoMaskImport.cpp
        ${QAL_DIR}/src/MaskPolygon.cpp
    INCLUDES ${QAL_DIR}/include
    LIBS Qt${QT_VERSION_MAJOR}::Gui gtest_main)
cloudviewer_add_test(NAME test_qanylabeling_sam3_archive
    COMMAND test_qanylabeling_sam3_archive)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_sam3_archive)

target_sources(test_qanylabeling_canvas PRIVATE ${QAL_DIR}/src/AnnotationCuboid.cpp)

cloudviewer_add_plugin_test(probe_qanylabeling_render
    SOURCES probe_render.cpp ${QAL_DIR}/src/AnnotationCanvas.cpp
        ${QAL_DIR}/src/AnnotationCuboid.cpp ${QAL_DIR}/src/MaskPolygon.cpp
        ${QAL_DIR}/include/AnnotationCanvas.h
    INCLUDES ${QAL_DIR}/include ${CMAKE_SOURCE_DIR}/libs/CV_db/include
    LIBS CV_DB_LIB Qt${QT_VERSION_MAJOR}::Widgets)

target_sources(test_qanylabeling_inference PRIVATE ${QAL_DIR}/src/AnnotationCuboid.cpp)

target_include_directories(test_qanylabeling_inference PRIVATE ${QAL_DIR}/../qRelateAnything/include)

if(TARGET test_qanylabeling_pointcloud_ui)
    target_sources(test_qanylabeling_pointcloud_ui PRIVATE
        ${QAL_DIR}/include/PointCloudWindow.h
        ${QAL_DIR}/src/PointCloudCuboidView.cpp
        ${QAL_DIR}/src/PointCloudCameraPanel.cpp
        ${QAL_DIR}/include/PointCloudCameraPanel.h
        ${QAL_DIR}/src/PointCloudIcons.cpp
        ${QAL_DIR}/include/PointCloudIcons.h
        ${QAL_DIR}/src/PointCloudDatasetExporter.cpp
        ${QAL_DIR}/src/PointCloudDatasetImporter.cpp
        # Shared style table (chatStyle) and the shared point cloud widgets.
        ${QAL_DIR}/src/AnnotationChatStyles.cpp
        ${QAL_DIR}/src/PointCloudControls.cpp
        ${QAL_DIR}/include/PointCloudControls.h
        ${QAL_DIR}/src/PointCloudTaskDialog.cpp
        ${QAL_DIR}/include/PointCloudTaskDialog.h)
    cloudviewer_plugin_link_zlib_minizip(test_qanylabeling_pointcloud_ui
        PLUGIN_NAME test_qanylabeling_pointcloud_ui NO_LINK)
    target_link_libraries(test_qanylabeling_pointcloud_ui PRIVATE 3rdparty_zlib)
endif()

cloudviewer_add_plugin_test(test_qanylabeling_shape_batch
    SOURCES test_shape_batch.cpp
        ${QAL_DIR}/src/AnnotationShapeBatch.cpp
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_shape_batch COMMAND test_qanylabeling_shape_batch)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_shape_batch)

cloudviewer_add_plugin_test(test_qanylabeling_document
    SOURCES test_document.cpp
        ${QAL_DIR}/src/AnnotationDocument.cpp
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_document COMMAND test_qanylabeling_document)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_document)

cloudviewer_add_plugin_test(test_qanylabeling_pointcloud_cuboid
    SOURCES test_pointcloud_cuboid.cpp
        ${QAL_DIR}/src/PointCloudDocument.cpp
        ${QAL_DIR}/src/PointCloudCuboid.cpp
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_pointcloud_cuboid COMMAND test_qanylabeling_pointcloud_cuboid)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_pointcloud_cuboid)

cloudviewer_add_plugin_test(test_qanylabeling_pointcloud_dataset
    SOURCES test_pointcloud_dataset.cpp
        ${QAL_DIR}/src/PointCloudDatasetExporter.cpp
        ${QAL_DIR}/src/PointCloudDocument.cpp
        ${QAL_DIR}/src/PointCloudCuboid.cpp
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_pointcloud_dataset COMMAND test_qanylabeling_pointcloud_dataset)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_pointcloud_dataset)
cloudviewer_plugin_link_zlib_minizip(test_qanylabeling_pointcloud_dataset PLUGIN_NAME test_qanylabeling_pointcloud_dataset NO_LINK)
target_link_libraries(test_qanylabeling_pointcloud_dataset PRIVATE 3rdparty_zlib)

cloudviewer_add_plugin_test(test_qanylabeling_pointcloud_dataset_importer
    SOURCES test_pointcloud_dataset_importer.cpp
        ${QAL_DIR}/src/PointCloudDatasetImporter.cpp
        ${QAL_DIR}/src/PointCloudDatasetExporter.cpp
        ${QAL_DIR}/src/PointCloudDocument.cpp
        ${QAL_DIR}/src/PointCloudCuboid.cpp
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_pointcloud_dataset_importer COMMAND test_qanylabeling_pointcloud_dataset_importer)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_pointcloud_dataset_importer)
cloudviewer_plugin_link_zlib_minizip(test_qanylabeling_pointcloud_dataset_importer PLUGIN_NAME test_qanylabeling_pointcloud_dataset_importer NO_LINK)
target_link_libraries(test_qanylabeling_pointcloud_dataset_importer PRIVATE 3rdparty_zlib)

cloudviewer_add_plugin_test(test_qanylabeling_relation_filter
    SOURCES test_relation_filter.cpp
        ${QAL_DIR}/src/RelationFilterWidget.cpp
        ${QAL_DIR}/include/RelationFilterWidget.h
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
        # QtCompat.h owns the Qt5.12/Qt6 split-behavior constants.
        ${CMAKE_SOURCE_DIR}/core/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_relation_filter COMMAND test_qanylabeling_relation_filter)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_relation_filter)

cloudviewer_add_plugin_test(test_qanylabeling_relate_options
    SOURCES test_relate_options.cpp
        ${QAL_DIR}/src/RelateOptionsDialog.cpp
        ${QAL_DIR}/src/RelateDetectors.cpp
        ${QAL_DIR}/include/RelateOptionsDialog.h
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets AICore CVPluginAPI)
cloudviewer_add_test(NAME test_qanylabeling_relate_options COMMAND test_qanylabeling_relate_options)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_relate_options)

cloudviewer_add_plugin_test(test_qanylabeling_cuboid
    SOURCES test_cuboid.cpp
        ${QAL_DIR}/src/AnnotationCanvas.cpp
        ${QAL_DIR}/src/AnnotationCuboid.cpp
        ${QAL_DIR}/src/MaskPolygon.cpp
        ${QAL_DIR}/include/AnnotationCanvas.h
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include ${CMAKE_SOURCE_DIR}/libs/CV_db/include
    LIBS CV_DB_LIB Qt${QT_VERSION_MAJOR}::Widgets)
cloudviewer_add_test(NAME test_qanylabeling_cuboid COMMAND test_qanylabeling_cuboid)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_cuboid)

cloudviewer_add_plugin_test(test_qanylabeling_run_path
    SOURCES test_run_path.cpp
    INCLUDES ${QAL_DIR}/include ${QAL_DIR}/../qRelateAnything/include
        ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets Qt${QT_VERSION_MAJOR}::Network CVPluginAPI CVPluginStub AICore)
cloudviewer_add_test(NAME test_qanylabeling_remote_controls
    COMMAND ${_qal_workspace_test_prefix}
        $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN> --remote-controls)
cloudviewer_set_plugin_test_env(test_qanylabeling_remote_controls)
set_property(TEST test_qanylabeling_remote_controls APPEND PROPERTY LABELS "graphics;e2e")
set_tests_properties(test_qanylabeling_remote_controls PROPERTIES TIMEOUT 60)
cloudviewer_add_test(NAME test_qanylabeling_remote_marks
    COMMAND ${_qal_workspace_test_prefix}
        $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN> --remote-marks)
cloudviewer_set_plugin_test_env(test_qanylabeling_remote_marks)
set_property(TEST test_qanylabeling_remote_marks APPEND PROPERTY LABELS "graphics;e2e")
set_tests_properties(test_qanylabeling_remote_marks PROPERTIES TIMEOUT 60)
cloudviewer_add_test(NAME test_qanylabeling_run_path COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>)
set_property(TEST test_qanylabeling_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_run_path)
set_tests_properties(test_qanylabeling_run_path PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1200)
foreach(_qal_sam_mode IN ITEMS negative amg mobile)
    cloudviewer_add_test(NAME test_qanylabeling_sam_${_qal_sam_mode}_run_path
        COMMAND ${_qal_workspace_test_prefix}
            $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN> --sam-${_qal_sam_mode})
    set_property(TEST test_qanylabeling_sam_${_qal_sam_mode}_run_path APPEND PROPERTY LABELS "model;e2e;graphics")
    cloudviewer_set_plugin_test_env(test_qanylabeling_sam_${_qal_sam_mode}_run_path)
    if(QANYLABELING_XVFB_RUN)
        set_property(TEST test_qanylabeling_sam_${_qal_sam_mode}_run_path APPEND PROPERTY
            ENVIRONMENT "QT_QPA_PLATFORM=xcb")
    endif()
    set_tests_properties(test_qanylabeling_sam_${_qal_sam_mode}_run_path PROPERTIES TIMEOUT 1200)
endforeach()
foreach(_qal_original_sam IN ITEMS vit-b vit-b-q8 vit-l vit-l-q8 vit-h-q8
        hq-vit-b hq-vit-l hq-vit-l-q8 hq-vit-h-q8)
    string(REPLACE "-q8" "" _qal_original_sam_variant "${_qal_original_sam}")
    set(_qal_original_sam_family "sam-${_qal_original_sam_variant}-source")
    if(_qal_original_sam MATCHES "-q8$")
        string(APPEND _qal_original_sam_family "-q8")
    endif()
    cloudviewer_add_test(NAME test_qanylabeling_sam_${_qal_original_sam}_run_path
        COMMAND ${_qal_workspace_test_prefix}
            $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN>
            --sam-original ${_qal_original_sam_family})
    cloudviewer_set_plugin_test_env(test_qanylabeling_sam_${_qal_original_sam}_run_path)
    if(QANYLABELING_XVFB_RUN)
        set_property(TEST test_qanylabeling_sam_${_qal_original_sam}_run_path APPEND PROPERTY
            ENVIRONMENT "QT_QPA_PLATFORM=xcb")
    endif()
    set_tests_properties(test_qanylabeling_sam_${_qal_original_sam}_run_path
        PROPERTIES TIMEOUT 2400 LABELS "model;e2e;graphics")
endforeach()
foreach(_qal_source_mode IN ITEMS sam-med2d edge-sam efficientvit-sam-l0
        efficientvit-sam-l1 dwpose rtmdet-pose clrnet internimage edge-sam-clip geco upn)
    set(_qal_source_args --${_qal_source_mode})
    if(_qal_source_mode MATCHES "^efficientvit-sam-(l[01])$")
        set(_qal_source_args --efficientvit-sam ${CMAKE_MATCH_1})
    endif()
    cloudviewer_add_test(NAME test_qanylabeling_${_qal_source_mode}_run_path
        COMMAND ${_qal_workspace_test_prefix}
            $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN>
            ${_qal_source_args}
            ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${_qal_source_mode}.json)
    cloudviewer_set_plugin_test_env(test_qanylabeling_${_qal_source_mode}_run_path)
    if(QANYLABELING_XVFB_RUN)
        set_property(TEST test_qanylabeling_${_qal_source_mode}_run_path APPEND PROPERTY
            ENVIRONMENT "QT_QPA_PLATFORM=xcb")
    endif()
    set_tests_properties(test_qanylabeling_${_qal_source_mode}_run_path
        PROPERTIES TIMEOUT 2400 LABELS "model;e2e;graphics")
endforeach()
foreach(_qal_yolo_sam2_quant IN ITEMS f16 q8)
    cloudviewer_add_test(NAME test_qanylabeling_yolo_sam2_${_qal_yolo_sam2_quant}_run_path
        COMMAND ${_qal_workspace_test_prefix}
            $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-sam2 ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolo_sam2_${_qal_yolo_sam2_quant}.json
            yolov8-sam2-${_qal_yolo_sam2_quant})
    cloudviewer_set_plugin_test_env(test_qanylabeling_yolo_sam2_${_qal_yolo_sam2_quant}_run_path)
    set_tests_properties(test_qanylabeling_yolo_sam2_${_qal_yolo_sam2_quant}_run_path
        PROPERTIES TIMEOUT 600 LABELS "model;e2e;graphics")
endforeach()
cloudviewer_add_test(NAME test_qanylabeling_yolov5_mobile_sam_run_path
    COMMAND ${_qal_workspace_test_prefix}
        $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN>
        --yolo-mobile-sam ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolov5_mobile_sam.json)
cloudviewer_set_plugin_test_env(test_qanylabeling_yolov5_mobile_sam_run_path)
set_tests_properties(test_qanylabeling_yolov5_mobile_sam_run_path
    PROPERTIES TIMEOUT 1200 LABELS "model;e2e;graphics")
cloudviewer_add_test(NAME test_qanylabeling_tagged_run_path COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --tagged)
set_property(TEST test_qanylabeling_tagged_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_tagged_run_path)
set_tests_properties(test_qanylabeling_tagged_run_path PROPERTIES TIMEOUT 600)
cloudviewer_add_test(NAME test_qanylabeling_tagged_v5_run_path
    COMMAND ${_qal_workspace_test_prefix}
        $<TARGET_FILE:test_qanylabeling_run_path>
        $<TARGET_FILE:QANYLABELING_PLUGIN> --tagged-v5)
set_property(TEST test_qanylabeling_tagged_v5_run_path APPEND PROPERTY LABELS
    "model;e2e;graphics")
cloudviewer_set_plugin_test_env(test_qanylabeling_tagged_v5_run_path)
if(QANYLABELING_XVFB_RUN)
    set_property(TEST test_qanylabeling_tagged_v5_run_path APPEND PROPERTY
        ENVIRONMENT "QT_QPA_PLATFORM=xcb")
endif()
set_tests_properties(test_qanylabeling_tagged_v5_run_path PROPERTIES TIMEOUT 1800)
cloudviewer_add_test(NAME test_qanylabeling_classifier_run_path COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --classifier)
set_property(TEST test_qanylabeling_classifier_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_classifier_run_path)
set_tests_properties(test_qanylabeling_classifier_run_path PROPERTIES TIMEOUT 600)
cloudviewer_add_test(NAME test_qanylabeling_yolo11s_cls_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
        --classifier ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolo11s-cls-source.json
        yolo11s-cls-source)
set_property(TEST test_qanylabeling_yolo11s_cls_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_yolo11s_cls_run_path)
set_tests_properties(test_qanylabeling_yolo11s_cls_run_path PROPERTIES TIMEOUT 600)
cloudviewer_add_test(NAME test_qanylabeling_yolov5s_cls_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
        --classifier ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolov5s-cls-source.json
        yolov5s-cls-source)
set_property(TEST test_qanylabeling_yolov5s_cls_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_yolov5s_cls_run_path)
set_tests_properties(test_qanylabeling_yolov5s_cls_run_path PROPERTIES TIMEOUT 600)
cloudviewer_add_test(NAME test_qanylabeling_yolov8s_cls_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
        --classifier ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolov8s-cls-source.json
        yolov8s-cls-source)
set_property(TEST test_qanylabeling_yolov8s_cls_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_yolov8s_cls_run_path)
set_tests_properties(test_qanylabeling_yolov8s_cls_run_path PROPERTIES TIMEOUT 600)
cloudviewer_add_test(NAME test_qanylabeling_ocr_run_path COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --ocr)
set_property(TEST test_qanylabeling_ocr_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_ocr_run_path)
set_tests_properties(test_qanylabeling_ocr_run_path PROPERTIES TIMEOUT 600)
# Inputs resolve explicitly through the AICore catalog cache and the
# shared ObjectsDetection dataset; missing weights skip honestly (77).
cloudviewer_add_test(NAME test_qanylabeling_attribute_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --attribute)
set_property(TEST test_qanylabeling_attribute_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_attribute_run_path)
set_tests_properties(test_qanylabeling_attribute_run_path PROPERTIES TIMEOUT 600)
cloudviewer_add_test(NAME test_qanylabeling_florence_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --florence)
set_property(TEST test_qanylabeling_florence_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_florence_run_path)
set_tests_properties(test_qanylabeling_florence_run_path PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 1200)
cloudviewer_add_test(NAME test_qanylabeling_yolo_seg_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
        --yolo-seg ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolo_seg.json)
set_property(TEST test_qanylabeling_yolo_seg_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_yolo_seg_run_path)
set_tests_properties(test_qanylabeling_yolo_seg_run_path PROPERTIES TIMEOUT 600)

cloudviewer_add_test(NAME test_qanylabeling_yolov8_seg_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
        --yolov8-seg ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolov8_seg.json)
set_property(TEST test_qanylabeling_yolov8_seg_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_yolov8_seg_run_path)
set_tests_properties(test_qanylabeling_yolov8_seg_run_path PROPERTIES TIMEOUT 600)
foreach(size n m l x)
    cloudviewer_add_test(NAME test_qanylabeling_yolov8${size}_seg_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolov8-seg ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolov8${size}_seg.json
            yolov8${size}-seg)
    set_property(TEST test_qanylabeling_yolov8${size}_seg_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_yolov8${size}_seg_run_path)
    set_tests_properties(test_qanylabeling_yolov8${size}_seg_run_path PROPERTIES TIMEOUT 600)
endforeach()
cloudviewer_add_test(NAME test_qanylabeling_yolo11s_seg_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-seg ${CMAKE_BINARY_DIR}/Testing/qanylabeling_yolo11s_seg.json
            yolo11s-seg-source)
set_property(TEST test_qanylabeling_yolo11s_seg_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_yolo11s_seg_run_path)
set_tests_properties(test_qanylabeling_yolo11s_seg_run_path PROPERTIES TIMEOUT 600)
foreach(family yolo11s-pose-source yolo26s-pose yolov8n-pose-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-pose ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json
            ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(scale s m l)
    set(family yolov6lite-${scale}-face-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND ${_qal_workspace_test_prefix}
            $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-face-catalog ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json
            ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env(test_qanylabeling_${family}_run_path)
    if(QANYLABELING_XVFB_RUN)
        set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY
            ENVIRONMENT "QT_QPA_PLATFORM=xcb")
    endif()
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolo11s-obb-source yolo26s-obb-1024 yolov8s-obb-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-obb ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json
            ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolov8n-obb-botsort yolo11s-obb-botsort
               yolov5m-obb-csl-dotav15-source yolov5m-obb-csl-dotav20-source
               yolov5n-obb-drone-vehicle-source yolov5s-obb-csl-dotav10-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND ${_qal_workspace_test_prefix}
            $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-obb ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json
            ${family})
    cloudviewer_set_plugin_test_env(test_qanylabeling_${family}_run_path)
    if(QANYLABELING_XVFB_RUN)
        set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY
            ENVIRONMENT "QT_QPA_PLATFORM=xcb")
    endif()
    set_tests_properties(test_qanylabeling_${family}_run_path
        PROPERTIES TIMEOUT 600 LABELS "model;e2e;graphics")
endforeach()
foreach(family hyper-yolos-source hyper-yolos-seg-source yolov8l-worldv2-cc3m-source)
    set(mode --yolo-detect)
    if(family STREQUAL "hyper-yolos-seg-source")
        set(mode --yolo-seg)
    endif()
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND ${_qal_workspace_test_prefix}
            $<TARGET_FILE:test_qanylabeling_run_path> $<TARGET_FILE:QANYLABELING_PLUGIN>
            ${mode} ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    cloudviewer_set_plugin_test_env(test_qanylabeling_${family}_run_path)
    if(QANYLABELING_XVFB_RUN)
        set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY
            ENVIRONMENT "QT_QPA_PLATFORM=xcb")
    endif()
    set_tests_properties(test_qanylabeling_${family}_run_path
        PROPERTIES TIMEOUT 600 LABELS "model;e2e;graphics")
endforeach()
foreach(scale s m l x)
    set(family yolov8${scale}-worldv2-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-world ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json
            ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolov8n-oiv7-source yolov8s-oiv7-source yolov8m-oiv7-source
               yolov8l-oiv7-source yolov8x-oiv7-source yolov8x6-oiv7-source
               yolov8x-pose-p6-source)
    set(mode --yolo-detect)
    if(family STREQUAL "yolov8x-pose-p6-source")
        set(mode --yolo-pose)
    endif()
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            ${mode} ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolov10n-source yolov10s-source yolov10m-source
               yolov10b-source yolov10l-source yolov10x-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-detect ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolov9c-source yolov9e-source gelan-c-source gelan-e-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-detect ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolo12n-source yolo12s-source yolo12m-source yolo12l-source yolo12x-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-detect ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolov5n-source yolov5s-source yolov5m-source yolov5l-source yolov5x-source yolov7-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-detect ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family yolov6s-source yolov6s6-source yolov6s_mbla-source yolov6m_mbla-source yolov6l_mbla-source yolov6x_mbla-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-detect ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family rtdetrv2s rtdetrv2m rtdetrv2m7x rtdetrv2l rtdetrv2x
               deimv2_hgnetv2_n_coco deimv2_dinov3_s_coco deimv2_dinov3_m_coco
               damo_yolo_t damo_yolo_s damo_yolo_m damo_yolo_l rtdetr_l rtdetr_x rtdetr_r50 yolox_s yolo_nas_s yolo_nas_m yolo_nas_l
               rio_detr_n_dota_1_ss rio_detr_l_diorr)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --rtdetrv2 ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
foreach(family doclayout_yolo-source gold_yolo_n-source gold_yolo_s-source gold_yolo_m-source gold_yolo_l-source)
    cloudviewer_add_test(NAME test_qanylabeling_${family}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --yolo-detect ${CMAKE_BINARY_DIR}/Testing/qanylabeling_${family}.json ${family})
    set_property(TEST test_qanylabeling_${family}_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${family}_run_path)
    set_tests_properties(test_qanylabeling_${family}_run_path PROPERTIES TIMEOUT 600)
endforeach()
cloudviewer_add_test(NAME test_qanylabeling_dfine_seg_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --dfine-seg)
set_property(TEST test_qanylabeling_dfine_seg_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_dfine_seg_run_path)
set_tests_properties(test_qanylabeling_dfine_seg_run_path PROPERTIES TIMEOUT 600)
foreach(model dfine_s_obj2coco dfine_seg_n_coco
              rfdetr-nano-xanylabeling-f32 rfdetr-seg-preview-xanylabeling-f32)
    cloudviewer_add_test(NAME test_qanylabeling_${model}_classes_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --class-filter ${CMAKE_BINARY_DIR}/Testing/qanylabeling_classes_${model}
            ${model}.gguf)
    set_property(TEST test_qanylabeling_${model}_classes_run_path APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_${model}_classes_run_path)
    set_tests_properties(test_qanylabeling_${model}_classes_run_path PROPERTIES TIMEOUT 600)
endforeach()
cloudviewer_add_test(NAME test_qanylabeling_scrfd_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --scrfd)
set_property(TEST test_qanylabeling_scrfd_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_scrfd_run_path)
set_tests_properties(test_qanylabeling_scrfd_run_path PROPERTIES TIMEOUT 180)
cloudviewer_add_test(NAME test_qanylabeling_grounding_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --grounding)
set_property(TEST test_qanylabeling_grounding_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_grounding_run_path)
set_tests_properties(test_qanylabeling_grounding_run_path PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 1200)
cloudviewer_add_test(NAME test_qanylabeling_grounding_hq_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --grounding-hq)
set_property(TEST test_qanylabeling_grounding_hq_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_grounding_hq_run_path)
set_tests_properties(test_qanylabeling_grounding_hq_run_path PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 1200)
# WeVisOne-VL through the real workspace with the published catalog set and
# the pinned wevisone_vl_test_data images; missing weights fail rather than
# download. Runtime auto selection supports CPU-only builds (argv[3] overrides).
cloudviewer_add_test(NAME test_qanylabeling_wevisone_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --wevisone)
set_property(TEST test_qanylabeling_wevisone_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_wevisone_run_path)
set_tests_properties(test_qanylabeling_wevisone_run_path PROPERTIES TIMEOUT 900)

# Headless TASK classify-vlm against an in-process chat-service mock: saved
# GUI selection as default, explicit override, strict result validation,
# sidecar flags persistence and credential redaction. Loads no model.
cloudviewer_add_plugin_test(test_qanylabeling_classify_batch
    SOURCES test_classify_batch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/BatchCommandHost.h
    INCLUDES ${QAL_DIR}/include
    LIBS gtest Qt${QT_VERSION_MAJOR}::Widgets Qt${QT_VERSION_MAJOR}::Network
         CVPluginAPI CVPluginStub AICore)
cloudviewer_add_test(NAME test_qanylabeling_classify_batch
    COMMAND test_qanylabeling_classify_batch $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_classify_batch)
set_tests_properties(test_qanylabeling_classify_batch PROPERTIES
    TIMEOUT 120 LABELS "contract;cvpluginapi;network")

# Exercise the plugin's native command; missing local models or inputs fail.
cloudviewer_add_plugin_test(test_qanylabeling_attribute_batch
    SOURCES test_attribute_batch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/BatchCommandHost.h
    INCLUDES ${CMAKE_SOURCE_DIR}/core/AICore/include
    LIBS Qt${QT_VERSION_MAJOR}::Widgets CVPluginAPI CVPluginStub AICore)
cloudviewer_add_test(NAME test_qanylabeling_attribute_batch
    COMMAND test_qanylabeling_attribute_batch $<TARGET_FILE:QANYLABELING_PLUGIN>)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_attribute_batch)
set_tests_properties(test_qanylabeling_attribute_batch PROPERTIES
    TIMEOUT 600 LABELS "model;e2e;cvpluginapi")

# Reuse the real plugin host; schema validation loads no model and never skips missing entry points.
cloudviewer_add_test(NAME test_qanylabeling_llm_batch_schema
    COMMAND test_qanylabeling_attribute_batch $<TARGET_FILE:QANYLABELING_PLUGIN> --llm-schema)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_llm_batch_schema)
set_tests_properties(test_qanylabeling_llm_batch_schema PROPERTIES
    TIMEOUT 60 LABELS "contract;cvpluginapi")

# Real pinned text/vision/projector assets resolve from the AICore catalog
# cache root (the same AICORE_TEST_ASSET_ROOT the AICore model tests use);
# filenames mirror core/AICore/src/tasks/llm/model_catalog.cpp. Missing
# assets fail rather than skip or substitute synthetic generation.
cloudviewer_add_test(NAME test_qanylabeling_llm_batch_models
    COMMAND test_qanylabeling_attribute_batch $<TARGET_FILE:QANYLABELING_PLUGIN> --llm-model)
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_llm_batch_models)
set_tests_properties(test_qanylabeling_llm_batch_models PROPERTIES
    TIMEOUT 600 LABELS "model;e2e;cvpluginapi")
if(AICORE_TEST_ASSET_ROOT)
    set_property(TEST test_qanylabeling_llm_batch_models APPEND PROPERTY
        ENVIRONMENT
            "AICORE_TEST_LLM_TEXT_MODEL=${AICORE_TEST_ASSET_ROOT}/llm_models/qwen2.5-0.5b-instruct-q8_0.gguf"
            "AICORE_TEST_LLM_VISION_MODEL=${AICORE_TEST_ASSET_ROOT}/llm_models/SmolVLM-500M-Instruct-Q8_0.gguf"
            "AICORE_TEST_LLM_MMPROJ=${AICORE_TEST_ASSET_ROOT}/llm_models/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf")
endif()

cloudviewer_add_test(NAME test_qanylabeling_lightglue_bridge COMMAND test_qanylabeling_loma_bridge)
set_property(TEST test_qanylabeling_lightglue_bridge APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_lightglue_bridge)
set_property(TEST test_qanylabeling_lightglue_bridge APPEND PROPERTY
    ENVIRONMENT "QANY_LIGHTGLUE_TEST=1")
set_tests_properties(test_qanylabeling_lightglue_bridge PROPERTIES TIMEOUT 600)

# Cold-start evidence for the "Use Test Data" shared test-data chain
# (download -> digest verification -> extraction -> pinned demo members).
# Needs the site proxy for the first download; skips honestly without one.
# The warm branch runs whenever the archive is already cached.
if(TARGET 3rdparty_googletest)
    set(CMAKE_AUTOMOC ON)
    add_executable(test_qanylabeling_testdata
        test_anylabeling_testdata.cpp)
    target_include_directories(test_qanylabeling_testdata PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_SOURCE_DIR}/core/AICore/include)
    find_package(Threads REQUIRED)
    target_link_libraries(test_qanylabeling_testdata PRIVATE
        AICore
        CVPluginAPI
        3rdparty_googletest
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Gui
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Network
        Threads::Threads)
    if(NOT MSVC)
        target_compile_options(test_qanylabeling_testdata PRIVATE
            -Wall -Wextra -fPIC)
        set_target_properties(test_qanylabeling_testdata PROPERTIES
            POSITION_INDEPENDENT_CODE ON AUTOMOC ON)
        target_link_options(test_qanylabeling_testdata PRIVATE "-no-pie")
    endif()
    cloudviewer_set_bin_runtime_output_directory(test_qanylabeling_testdata)
    cloudviewer_add_test(NAME test_qanylabeling_testdata COMMAND test_qanylabeling_testdata)
    set_property(TEST test_qanylabeling_testdata APPEND PROPERTY LABELS "network")
    cloudviewer_set_plugin_test_env(test_qanylabeling_testdata)
endif()

# Sources that consume QtCompat must own its include path, not rely on the
# GUI plugin's transitive include directories.
foreach(_qt_compat_test IN ITEMS test_qanylabeling_ppocr_table
        test_qanylabeling_semantic
        test_qanylabeling_canvas test_qanylabeling_cuboid
        test_qanylabeling_pointcloud_ui test_qanylabeling_video_ui
        test_qanylabeling_video_dataset test_qanylabeling_pointcloud_dataset
        test_qanylabeling_pointcloud_dataset_importer
        test_qanylabeling_relate_options test_qanylabeling_document
        probe_qanylabeling_render)
    if(TARGET ${_qt_compat_test})
        target_include_directories(${_qt_compat_test} PRIVATE
            ${CMAKE_SOURCE_DIR}/core/include)
    endif()
endforeach()

# Migrated unit suites with custom Qt/CLI entry points own their main.
foreach(_qal_contract_target IN ITEMS
    test_qanylabeling_cuboid test_qanylabeling_chat
    test_qanylabeling_training_dialog
    test_qanylabeling_ppocr_rich test_qanylabeling_ppocr_table
    test_qanylabeling_ppocr_document test_qanylabeling_config
    test_qanylabeling_tagging test_qanylabeling_canvas
    test_qanylabeling_video_ui test_qanylabeling_remote
    test_qanylabeling_pointcloud_ui test_qanylabeling_grounding_dino_api
    test_qanylabeling_pointcloud_integration)
    if(TARGET ${_qal_contract_target})
        target_link_libraries(${_qal_contract_target} PRIVATE gtest)
    endif()
endforeach()
foreach(_qal_contract_target IN ITEMS
    test_qanylabeling_relate_options test_qanylabeling_relation_filter
    test_qanylabeling_exporter test_qanylabeling_sam3_frames)
    if(TARGET ${_qal_contract_target})
        target_link_libraries(${_qal_contract_target} PRIVATE gtest_main)
    endif()
endforeach()

# Native GoogleTest assertions for the data-model and geometry unit tests.
foreach(_qal_unit_target IN ITEMS
    test_qanylabeling_video_sidecar test_qanylabeling_video_dataset
    test_qanylabeling_pointcloud test_qanylabeling_pointcloud_camera
    test_qanylabeling_sliced_detection test_qanylabeling_semantic
    test_qanylabeling_mask_polygon test_qanylabeling_sam3_archive
    test_qanylabeling_wevisone
    test_qanylabeling_shape_batch test_qanylabeling_document
    test_qanylabeling_pointcloud_cuboid test_qanylabeling_pointcloud_dataset
    test_qanylabeling_pointcloud_dataset_importer)
    if(TARGET ${_qal_unit_target})
        target_link_libraries(${_qal_unit_target} PRIVATE gtest)
    endif()
endforeach()

# Real-plugin loading, popup observation and model/UI workflows exercise
# external process contracts rather than isolated unit-test entry points.
foreach(probe test_qanylabeling_plugin test_qanylabeling_popup_probe
        test_qanylabeling_loma_bridge test_qanylabeling_run_path
        test_qanylabeling_attribute_batch)
    set_property(TARGET ${probe} PROPERTY CLOUDVIEWER_TEST_KIND integration)
endforeach()

# Original-source matting exports an image and preserves manual annotations.
cloudviewer_add_test(NAME test_qanylabeling_rmbg_v14_run_path
    COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN> --rmbg)
set_property(TEST test_qanylabeling_rmbg_v14_run_path APPEND PROPERTY LABELS "model;e2e")
cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_rmbg_v14_run_path)
set_tests_properties(test_qanylabeling_rmbg_v14_run_path PROPERTIES TIMEOUT 600)

foreach(_rmbg_source_quant IN ITEMS f32 dynamic-u8)
    cloudviewer_add_test(NAME test_qanylabeling_rmbg_v20_${_rmbg_source_quant}_run_path
        COMMAND test_qanylabeling_run_path $<TARGET_FILE:QANYLABELING_PLUGIN>
            --rmbg "bria-rmbg-2.0-source-${_rmbg_source_quant}.gguf")
    set_property(TEST test_qanylabeling_rmbg_v20_${_rmbg_source_quant}_run_path
        APPEND PROPERTY LABELS "model;e2e")
    cloudviewer_set_plugin_test_env_offscreen(test_qanylabeling_rmbg_v20_${_rmbg_source_quant}_run_path)
    set_tests_properties(test_qanylabeling_rmbg_v20_${_rmbg_source_quant}_run_path
        PROPERTIES TIMEOUT 600)
endforeach()
