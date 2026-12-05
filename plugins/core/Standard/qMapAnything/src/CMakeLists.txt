target_sources( ${PROJECT_NAME}
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/qMapAnything.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingModelCatalog.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingPi4Sampling.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingGeometry.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingReconstruction.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingSceneMeta.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingScene.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingSceneExport.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingSceneStudio.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingSceneOverlay.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingWorker.cpp
        ${CMAKE_CURRENT_LIST_DIR}/MapAnythingDialog.cpp
)
