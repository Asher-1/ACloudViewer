include(FetchContent)

FetchContent_Declare(
    ext_benchmark
    PREFIX benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    URL_HASH SHA256=32131c08ee31eeff2c8968d7e874f3cb648034377dfc32a4c377fa8796d84981
    DOWNLOAD_DIR "${CLOUDVIEWER_THIRD_PARTY_DOWNLOAD_DIR}/benchmark"
)

# Use an additional directory scope to set GLIBCXX_USE_CXX11_ABI
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/MakeAvailable
    ${CMAKE_CURRENT_BINARY_DIR}/3rdparty/benchmark/MakeAvailable)
