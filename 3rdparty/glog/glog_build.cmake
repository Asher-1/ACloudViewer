include(ExternalProject)

ExternalProject_Add(ext_glog
        PREFIX glog
        URL https://github.com/google/glog/archive/v0.3.5.zip
        URL_HASH MD5=454766d0124951091c95bad33dafeacd
        # URL https://github.com/google/glog/archive/v0.7.1.zip
        # URL_HASH MD5=fa30180d4284c454bdd324ad3baf7f5f
        DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/glog"
        BUILD_IN_SOURCE 0
        BUILD_ALWAYS 0
        INSTALL_DIR ${CLOUDVIEWER_EXTERNAL_INSTALL_DIR}
        UPDATE_COMMAND ""
        CMAKE_ARGS
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
            ${GFLAGS_CMAKE_FLAGS}
            -DBUILD_TESTING=OFF
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
            -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            # Share one flag-registration instance across app and plugin DSOs.
            -DBUILD_SHARED_LIBS=$<IF:$<OR:$<PLATFORM_ID:Linux>,$<PLATFORM_ID:Darwin>>,ON,OFF>
            # Installed shared glog must resolve its own NEEDED libgflags:
            # consumer RUNPATHs are non-transitive on Linux.
            -DCMAKE_INSTALL_RPATH=$<IF:$<PLATFORM_ID:Darwin>,@loader_path,$ORIGIN>
            -DCMAKE_BUILD_TYPE=$<IF:$<PLATFORM_ID:Windows>,${CMAKE_BUILD_TYPE},Release>
            -DCMAKE_INSTALL_PREFIX:PATH=<INSTALL_DIR>
            DEPENDS ext_gflags)

ExternalProject_Get_Property(ext_glog INSTALL_DIR)
set(GLOG_INCLUDE_DIRS ${INSTALL_DIR}/include/) # "/" is critical.
set(GLOG_LIB_DIR ${INSTALL_DIR}/lib)
set(EXT_GLOG_LIBRARIES glog)
set(GLOG_CMAKE_FLAGS ${GFLAGS_CMAKE_FLAGS} -DGFLAGS_NAMESPACE=google -Dglog_DIR=${GLOG_LIB_DIR}/cmake/glog
        -DGLOG_INCLUDE_DIR_HINTS=${GLOG_INCLUDE_DIRS} -DGLOG_LIBRARY_DIR_HINTS=${GLOG_LIB_DIR})
if (MSVC)
    set(GLOG_CMAKE_FLAGS ${GLOG_CMAKE_FLAGS} -DGOOGLE_GLOG_DLL_DECL=)
endif ()
