target_sources( ${PROJECT_NAME}
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/qMultiViewRecon.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconModelCatalog.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconPi4Sampling.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconGeometry.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconReconstruction.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconBundleAdjust.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneMeta.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconScene.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneExport.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneStudio.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneOverlay.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconWorker.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconDialog.h
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconReconstructCommand.h
)
