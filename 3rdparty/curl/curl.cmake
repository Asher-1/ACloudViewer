include(ExternalProject)

if(NOT DEFINED BORINGSSL_ROOT_DIR)
    message(FATAL_ERROR "BORINGSSL_ROOT_DIR not set. "
                        "Please include openssl.cmake before including this file.")
endif()

if(MSVC)
    set(curl_lib_name libcurl)
else()
    set(curl_lib_name curl)
endif()


if (APPLE)  # homebrew does not package libidn2
    set(curl_cmake_extra_args -DUSE_APPLE_IDN=ON -DUSE_LIBIDN2=OFF -DUSE_NGHTTP2=OFF)
endif()

ExternalProject_Add(
    ext_curl
    PREFIX curl
    # The GitHub asset CDN returned HTTP 618 in the Linux wheel job.
    # Both upstream URLs provide the same checksum-pinned release archive.
    URL https://curl.se/download/curl-8.14.1.tar.xz
        https://github.com/curl/curl/releases/download/curl-8_14_1/curl-8.14.1.tar.xz
    URL_HASH SHA256=f4619a1e2474c4bbfedc88a7c2191209c8334b48fa1f4e53fd584cc12e9120dd
    DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/curl"
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
        -DBUILD_SHARED_LIBS=OFF
        -DBUILD_CURL_EXE=OFF
        -DBUILD_EXAMPLES=OFF
        -DBUILD_TESTING=OFF
        -DBUILD_LIBCURL_DOCS=OFF
        -DBUILD_MISC_DOCS=OFF
        -DCURL_BROTLI=OFF
        -DCURL_DISABLE_LDAP=ON
        -DCURL_DISABLE_LDAPS=ON
        -DCURL_DISABLE_IMAP=ON
        -DCURL_DISABLE_MQTT=ON
        -DCURL_DISABLE_POP3=ON
        -DCURL_DISABLE_SMTP=ON
        -DCURL_DISABLE_TELNET=ON
        -DCURL_USE_LIBSSH2=OFF
        -DCURL_USE_OPENSSL=ON
        -DCURL_USE_LIBPSL=OFF
        # Pin every OpenSSL artifact explicitly: with OPENSSL_ROOT_DIR alone,
        # FindOpenSSL can resolve to the environment's OpenSSL 3 (e.g. the
        # conda env), whose headers emit OSSL_PROVIDER/OSSL_STORE references
        # that the prebuilt boringssl cannot satisfy at link time.
        -DOPENSSL_ROOT_DIR=${BORINGSSL_ROOT_DIR}
        -DOPENSSL_INCLUDE_DIR=${BORINGSSL_ROOT_DIR}/include
        -DOPENSSL_SSL_LIBRARY=${BORINGSSL_ROOT_DIR}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}ssl${CMAKE_STATIC_LIBRARY_SUFFIX}
        -DOPENSSL_CRYPTO_LIBRARY=${BORINGSSL_ROOT_DIR}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}crypto${CMAKE_STATIC_LIBRARY_SUFFIX}
        # CURL_ZSTD defaults to AUTO: whenever a zstd is visible (conda env),
        # libcurl silently gains ZSTD_* references that no Windows consumer
        # links, failing the pybind wheel with LNK2001.
        -DCURL_ZSTD=OFF
        # USE_NGHTTP2 defaults to ON with auto-detection: whenever
        # libnghttp2-dev is visible (e.g. Ubuntu 26.04), the static libcurl
        # gains nghttp2_* references that consumers do not link, failing
        # every executable with undefined references. HTTP/2 is not needed.
        -DUSE_NGHTTP2=OFF
        -DZLIB_ROOT=${CMAKE_BINARY_DIR}/zlib
        ${curl_cmake_extra_args}
        ${ExternalProject_CMAKE_ARGS_hidden}
    BUILD_BYPRODUCTS
        <INSTALL_DIR>/${CloudViewer_INSTALL_LIB_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}${curl_lib_name}${CMAKE_STATIC_LIBRARY_SUFFIX}
        <INSTALL_DIR>/${CloudViewer_INSTALL_LIB_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}${curl_lib_name}-d${CMAKE_STATIC_LIBRARY_SUFFIX}
)

ExternalProject_Get_Property(ext_curl INSTALL_DIR)
set(CURL_INCLUDE_DIRS ${INSTALL_DIR}/include/) # "/" is critical.
set(CURL_LIB_DIR ${INSTALL_DIR}/${CloudViewer_INSTALL_LIB_DIR})
if(MSVC)
    set(CURL_LIBRARIES ${curl_lib_name}$<$<CONFIG:Debug>:-d>)
else()
    set(CURL_LIBRARIES ${curl_lib_name})
endif()

add_dependencies(ext_curl ext_boringssl)
