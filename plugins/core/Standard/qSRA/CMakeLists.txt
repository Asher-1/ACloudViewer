cmake_minimum_required(VERSION ${CLOUDVIEWER_PLUGIN_CMAKE_MINIMUM_VERSION})

option( PLUGIN_STANDARD_QSRA "Install qSRA (Surface of Revolution Analysis) plugin" OFF )

# ACloudViewer 'Surface of Revolution Analysis' plugin
if( PLUGIN_STANDARD_QSRA )
	project( QSRA_PLUGIN )

    AddPlugin( NAME ${PROJECT_NAME} )

	if( TARGET dxflib )
		target_link_libraries( ${PROJECT_NAME} dxflib )
	else()
		message( WARNING "qSRA plugin works best with dxflib support! (enable OPTION_USE_DXF_LIB)" )
	endif()

	add_subdirectory( include )
	add_subdirectory( src )
	add_subdirectory( ui )
endif()
