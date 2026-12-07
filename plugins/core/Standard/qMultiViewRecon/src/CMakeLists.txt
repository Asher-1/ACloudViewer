target_sources( ${PROJECT_NAME}
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/qMultiViewRecon.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconModelCatalog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconPi4Sampling.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconGeometry.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconReconstruction.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconBundleAdjust.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneMeta.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconScene.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneExport.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneStudio.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconSceneOverlay.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconWorker.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MultiViewReconDialog.cpp
)
