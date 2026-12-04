cmake_minimum_required(VERSION ${CLOUDVIEWER_SUBPROJECT_CMAKE_MINIMUM_VERSION})

# CC custom CMake script for shapelib
# https://github.com/OSGeo/shapelib

project( shapelib )

add_library( ${PROJECT_NAME} STATIC )

set_target_properties( ${PROJECT_NAME} PROPERTIES
    AUTOMOC OFF
    AUTORCC OFF
    AUTOUIC OFF
)

target_sources( ${PROJECT_NAME}
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/shptree.c
        ${CMAKE_CURRENT_LIST_DIR}/shpopen.c
        ${CMAKE_CURRENT_LIST_DIR}/shapefil.h
        ${CMAKE_CURRENT_LIST_DIR}/safileio.c
        ${CMAKE_CURRENT_LIST_DIR}/dbfopen.c
)

target_include_directories( ${PROJECT_NAME}
	PUBLIC
	    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
	    $<INSTALL_INTERFACE:${CloudViewer_INSTALL_INCLUDE_DIR}/CV_io>
)

install(TARGETS ${PROJECT_NAME} EXPORT ACloudViewerTargets
        ARCHIVE DESTINATION ${CloudViewer_INSTALL_LIB_DIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/shapefil.h
        DESTINATION ${CloudViewer_INSTALL_INCLUDE_DIR}/CV_io)

set_target_properties(${PROJECT_NAME} PROPERTIES
        OUTPUT_NAME ${PROJECT_NAME}
        FOLDER "3rdparty"
)

target_compile_definitions( ${PROJECT_NAME} PUBLIC CV_SHP_SUPPORT )
