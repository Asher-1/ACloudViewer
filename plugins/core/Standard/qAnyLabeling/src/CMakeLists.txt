target_sources(${PROJECT_NAME}
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/qAnyLabeling.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationWindow.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationClassifier.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationChat.cpp
                ${CMAKE_CURRENT_LIST_DIR}/AnnotationChatStyles.cpp
        ${CMAKE_CURRENT_LIST_DIR}/ChatServiceClient.cpp
        ${CMAKE_CURRENT_LIST_DIR}/LocalChatEngine.cpp
        ${CMAKE_CURRENT_LIST_DIR}/LLMBatchCommand.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationDocument.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationImageTags.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationShapeBatch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationShapeManager.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationCanvas.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationPopup.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationLabelDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationNavigator.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationWorker.cpp
        ${CMAKE_CURRENT_LIST_DIR}/RelationFilterWidget.cpp
        ${CMAKE_CURRENT_LIST_DIR}/RelateDetectors.cpp
        ${CMAKE_CURRENT_LIST_DIR}/RelateOptionsDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/SlicedDetection.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationSemantic.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MaskPolygon.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationExporter.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationPose.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationYaml.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationImporter.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationMot.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationOdvg.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationVlm.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationPpocr.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PpocrDocument.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PpocrDocumentExport.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PpocrServiceClient.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PpocrDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PpocrTableEditor.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PpocrRichTextEditor.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationMask.cpp
        ${CMAKE_CURRENT_LIST_DIR}/VideoSidecar.cpp
        ${CMAKE_CURRENT_LIST_DIR}/VideoSegmentExporter.cpp
        ${CMAKE_CURRENT_LIST_DIR}/VideoDatasetExporter.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationArchive.cpp
        ${CMAKE_CURRENT_LIST_DIR}/VideoFrameExtraction.cpp
        ${CMAKE_CURRENT_LIST_DIR}/VideoMaskImport.cpp
        ${CMAKE_CURRENT_LIST_DIR}/VideoAnnotationDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/VideoTimelineWidget.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudCuboid.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudCuboidView.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudCamera.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudIcons.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudCameraPanel.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudControls.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudDocument.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudTaskDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudWindow.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudDatasetExporter.cpp
        ${CMAKE_CURRENT_LIST_DIR}/PointCloudDatasetImporter.cpp
        ${CMAKE_CURRENT_LIST_DIR}/LomaBridgeDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/AnnotationCuboid.cpp
        ${CMAKE_CURRENT_LIST_DIR}/RemoteServerClient.cpp
        ${CMAKE_CURRENT_LIST_DIR}/RemoteServerDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/GroundingDinoApiClient.cpp
        ${CMAKE_CURRENT_LIST_DIR}/TrainingWorker.cpp
        ${CMAKE_CURRENT_LIST_DIR}/TrainingDataset.cpp
        ${CMAKE_CURRENT_LIST_DIR}/UltralyticsTrainDialog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/WeVisOneLabeling.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../../qSAM3/src/VideoCanvas.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../../qSAM3/src/VideoTimeline.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../../qSAM3/src/VideoWorker.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../../qSAM3/src/VideoTab.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../../qSAM3/src/VideoMaskArchive.cpp
)

# GCC 9 miscompiles the UBSan vptr instrumentation at -O2 in this plugin's
# lambda + member-function-pointer patterns (AnnotationWindow::createActions
# reads a corrupted captured `this`, e.g. 0x1 or a QAction*). The same sources
# are correct at -O2 without sanitizers and with -fno-sanitize=vptr. Keep the
# remaining UBSan checks; drop only vptr, and only for sanitized GCC < 10
# builds, so regular and Clang builds are untouched.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
        AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10
        AND CMAKE_CXX_FLAGS MATCHES "-fsanitize=[^ ]*undefined")
    target_compile_options(${PROJECT_NAME} PRIVATE -fno-sanitize=vptr)
endif()
