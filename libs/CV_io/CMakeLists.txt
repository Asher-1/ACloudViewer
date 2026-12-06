cmake_minimum_required(VERSION ${CLOUDVIEWER_SUBPROJECT_CMAKE_MINIMUM_VERSION})

project(CV_IO_LIB)

add_library(${PROJECT_NAME} SHARED)
install(TARGETS ${PROJECT_NAME} EXPORT ACloudViewerTargets
        RUNTIME DESTINATION ${CloudViewer_INSTALL_BIN_DIR}
        LIBRARY DESTINATION ${CloudViewer_INSTALL_LIB_DIR}
        ARCHIVE DESTINATION ${CloudViewer_INSTALL_LIB_DIR})
if(UNIX AND NOT APPLE)
    # An installed CV_io must resolve CV_db beside itself; the consumer's
    # RUNPATH does not apply to this library's transitive dependencies.
    set_property(TARGET ${PROJECT_NAME} APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
endif()

include(cmake/GDALSupport.cmake)

add_subdirectory(include)
add_subdirectory(src)
add_subdirectory(ui)

if (WIN32)
    set_target_properties(${PROJECT_NAME} PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

option(OPTION_USE_DXF_LIB "Build with Ribbonsoft's DXF Lib (AutoCAD DXF files support)" ON)
if (${OPTION_USE_DXF_LIB})
    set(DXF_LIB_DIR "extern/dxflib" CACHE PATH "DXF lib path")
    add_subdirectory("${DXF_LIB_DIR}")
    target_link_libraries(${PROJECT_NAME} PRIVATE dxflib)
    target_compile_definitions(${PROJECT_NAME} PUBLIC CV_DXF_SUPPORT)
endif ()

option(OPTION_USE_SHAPE_LIB "Build with ShapeLib (SHP files support)" ON)
if (${OPTION_USE_SHAPE_LIB})
    set(SHAPELIB_LIB_DIR "extern/shapelib" CACHE PATH "shapelib lib path")
    add_subdirectory("${SHAPELIB_LIB_DIR}")
    # ShpDBFFields.h exposes DBFHandle/DBFFieldType from shapefil.h.
    target_link_libraries(${PROJECT_NAME} PUBLIC shapelib)
endif ()

# Enforce 3rd party dependencies
if (USE_SIMD)
    target_compile_definitions(${PROJECT_NAME} PRIVATE ${CLOUDVIEWERCONFIG_SSE_DEFINITIONS})
    target_compile_options(${PROJECT_NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CLOUDVIEWERCONFIG_SSE_COMPILE_OPTIONS}>")
endif ()

cloudViewer_link_3rdparty_libraries(${PROJECT_NAME})

# INTERNAL LIB
target_link_libraries(${PROJECT_NAME} PUBLIC CV_DB_LIB)

if (OPTION_USE_GDAL)
    target_link_GDAL(${PROJECT_NAME})
endif ()

# ImageIO.cpp calls libjpeg (jpeg_*) functions but does not link JPEG itself.
# Link the 3rdparty_jpeg (libjpeg-turbo) target when available, else system JPEG.
if (TARGET 3rdparty_jpeg)
    target_link_libraries(${PROJECT_NAME} PRIVATE 3rdparty_jpeg)
elseif (TARGET JPEG::JPEG)
    target_link_libraries(${PROJECT_NAME} PRIVATE JPEG::JPEG)
endif ()

# contrib. libraries support
target_link_contrib(${PROJECT_NAME})

# Add custom preprocessor definitions
target_compile_definitions(${PROJECT_NAME} PRIVATE CV_IO_LIBRARY_BUILD)

set_target_properties(${PROJECT_NAME} PROPERTIES
        AUTOUIC ON # FIXME Remove after everything has moved to targets and we can set it globally
        CXX_VISIBILITY_PRESET hidden
        )

if (BUILD_UNIT_TESTS)
    add_subdirectory(test)
endif ()

if (NOT APPLE) # no need to copy targets on macos due to rpath
    cloudViewer_install_targets(${PROJECT_NAME})
    InstallSharedLibrary(TARGET ${PROJECT_NAME})
endif ()
