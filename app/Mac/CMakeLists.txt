# Put together our App bundle on macOS
if( APPLE )
	# AICore resolves its ggml backend modules from the directory of the
	# loaded libggml (dladdr anchor in
	# core/AICore/src/common/ggml_backend_utils.hpp). The modules
	# (libggml-metal.so, libggml-cpu-*.so) ship next to the runtime copy in
	# bin/, while external/lib only holds libggml itself - and CMake's
	# implicit link-directory rpath lists external/lib first. List the runtime
	# output directory first so libggml resolves from the directory that
	# actually carries the modules; otherwise the device registry stays empty
	# and every AICore plugin dialog reports "Auto (CPU)" with no Metal.
	# Same ordering as libs/Reconstruction/cmake/CMakeHelper.cmake.
	set_target_properties( ${PROJECT_NAME} PROPERTIES
		MACOSX_BUNDLE TRUE
		INSTALL_RPATH "@executable_path/../Frameworks"
		BUILD_RPATH "${CMAKE_RUNTIME_OUTPUT_DIRECTORY};${CMAKE_BINARY_DIR}/external/lib"
		MACOSX_BUNDLE_NAME ${PROJECT_NAME}
		MACOSX_BUNDLE_GUI_IDENTIFIER com.asher.${PROJECT_NAME}
		MACOSX_BUNDLE_INFO_PLIST ${CMAKE_CURRENT_SOURCE_DIR}/ACloudViewer.plist
		MACOSX_BUNDLE_ICON_FILE cc_icon.icns
		MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
		MACOSX_BUNDLE_LONG_VERSION_STRING "${PROJECT_VERSION}"
		MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}" )

	set( ACloudViewer_MAC_BASE_DIR ${CMAKE_INSTALL_PREFIX}/${CloudViewer_INSTALL_BIN_DIR}/${PROJECT_NAME}/${PROJECT_NAME}.app  CACHE INTERNAL "ACloudViewer bundle dir")
	set( ACloudViewer_MAC_FRAMEWORK_DIR ${ACloudViewer_MAC_BASE_DIR}/Contents/Frameworks CACHE INTERNAL "CloudViewer framework dir" )
	set( ACloudViewer_MAC_PLUGIN_DIR ${ACloudViewer_MAC_BASE_DIR}/Contents/cvPlugins CACHE INTERNAL "CloudViewer plugin dir" )
	
	# install icons
	install( FILES cc_icon.icns DESTINATION ${ACloudViewer_MAC_BASE_DIR}/Contents/Resources COMPONENT Runtime )
endif( APPLE )
