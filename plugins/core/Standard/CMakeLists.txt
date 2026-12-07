# Shared plugin-support libraries (base/) must be registered before any
# consumer plugin so target_link_libraries can resolve their targets.
add_subdirectory( base )

add_subdirectory( qAnimation )
add_subdirectory( q3DMASC )
add_subdirectory( qCanupo )
add_subdirectory( qCloudLayers )
add_subdirectory( qCompass )
add_subdirectory( qCork )
add_subdirectory( qCSF )
add_subdirectory( qFacets )
add_subdirectory( qBroom )
add_subdirectory( qHoughNormals )
add_subdirectory( qM3C2 )
add_subdirectory( qPCL )
add_subdirectory( qPCV )
add_subdirectory( qPoissonRecon )
add_subdirectory( qRANSAC_SD )
add_subdirectory( qSRA )
add_subdirectory( qTreeIso )
add_subdirectory( qVoxFall )
add_subdirectory( qPythonRuntime )
add_subdirectory( qSIBR )
add_subdirectory( qDA3 )
add_subdirectory( qFaceDetect )
add_subdirectory( qFreeSplatter )
add_subdirectory( qLightGlue )
add_subdirectory( qDeepLSD )
add_subdirectory( qRFDetr )
add_subdirectory( qRMBG )
add_subdirectory( qYOLO )
add_subdirectory( qSAM3 )
add_subdirectory( qSAM3D )
add_subdirectory( qTrellis )
add_subdirectory( qGKD )
add_subdirectory( qOCR )
add_subdirectory( qRAM )
add_subdirectory( qRelateAnything )
add_subdirectory( qLingbotMap )
add_subdirectory( qAnyLabeling )
add_subdirectory( qSpirula )
add_subdirectory( qMultiViewRecon )
add_subdirectory( qOpenPCDet )
add_subdirectory( qInstantMesh )
add_subdirectory( qQuerySplat )
add_subdirectory( qVLXSeek )
add_subdirectory( qWeVisOne )

#plugins integrated as submodules
set( submod_plugins
		${CMAKE_CURRENT_SOURCE_DIR}/qColorimetricSegmenter
		${CMAKE_CURRENT_SOURCE_DIR}/qMasonry
		${CMAKE_CURRENT_SOURCE_DIR}/qMPlane
		${CMAKE_CURRENT_SOURCE_DIR}/qJSonRPCPlugin
		${CMAKE_CURRENT_SOURCE_DIR}/qG3Point
)

foreach( dir ${submod_plugins} )
    if( IS_DIRECTORY ${dir} AND EXISTS ${dir}/CMakeLists.txt )
		message( STATUS "Found submodule plugin: " ${dir} )
		add_subdirectory( ${dir} )
	endif()
endforeach()
