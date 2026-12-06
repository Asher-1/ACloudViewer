include(ExternalProject)

ExternalProject_Add(ext_msgpack-c
        PREFIX msgpack-c
        # Tag archives avoid expiring GitHub release-asset redirects.
        URL https://codeload.github.com/msgpack/msgpack-c/tar.gz/refs/tags/cpp-3.3.0
        URL_HASH SHA256=754c3ace499a63e45b77ef4bcab4ee602c2c414f58403bce826b76ffc2f77d0b
        DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/msgpack"
        # do not configure
        CONFIGURE_COMMAND ""
        # do not build
        BUILD_COMMAND ""
        # do not install
        INSTALL_COMMAND ""
)
ExternalProject_Get_Property( ext_msgpack-c SOURCE_DIR )
set( MSGPACK_INCLUDE_DIRS "${SOURCE_DIR}/include/" )
