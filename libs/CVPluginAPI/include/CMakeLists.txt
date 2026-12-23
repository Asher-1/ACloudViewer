
target_sources( ${PROJECT_NAME}
	PRIVATE
		${CMAKE_CURRENT_LIST_DIR}/CVPluginAPI.h
		${CMAKE_CURRENT_LIST_DIR}/cvFileDialog.h
		${CMAKE_CURRENT_LIST_DIR}/ecvAssetIntegrity.h
		${CMAKE_CURRENT_LIST_DIR}/ecvColorScaleSelector.h
		${CMAKE_CURRENT_LIST_DIR}/ecvColorScaleEditorDlg.h
		${CMAKE_CURRENT_LIST_DIR}/ecvColorScaleEditorWidget.h
		${CMAKE_CURRENT_LIST_DIR}/ecvCommandLineInterface.h
		${CMAKE_CURRENT_LIST_DIR}/ecvMainAppInterface.h
		${CMAKE_CURRENT_LIST_DIR}/ecvClickableImageLabel.h
		${CMAKE_CURRENT_LIST_DIR}/ecvDownloadProgressFormat.h
		${CMAKE_CURRENT_LIST_DIR}/ecvModelDownloader.h
		${CMAKE_CURRENT_LIST_DIR}/ecvOverlayDialog.h
		${CMAKE_CURRENT_LIST_DIR}/ecvPersistentSettings.h
		${CMAKE_CURRENT_LIST_DIR}/ecvPickingHub.h
		${CMAKE_CURRENT_LIST_DIR}/ecvPickingListener.h
		${CMAKE_CURRENT_LIST_DIR}/ecvPluginDbNaming.h
		${CMAKE_CURRENT_LIST_DIR}/ecvAICoreUiHelper.h
		${CMAKE_CURRENT_LIST_DIR}/ecvAICoreRuntimeHelpers.h
		${CMAKE_CURRENT_LIST_DIR}/ecvAICoreBatchCommand.h
		${CMAKE_CURRENT_LIST_DIR}/ecvAICoreMeshViewer.h
		${CMAKE_CURRENT_LIST_DIR}/ecvQtHelpers.h
		${CMAKE_CURRENT_LIST_DIR}/ecvRenderToFileDlg.h
		${CMAKE_CURRENT_LIST_DIR}/ecvTestDataRepository.h
)

target_include_directories( ${PROJECT_NAME}
	PUBLIC
		${CMAKE_CURRENT_LIST_DIR}
)
