# PCL 1.14.1's io grabbers (hdl / robot_eye / tim) use boost::asio APIs
# removed in Boost 1.87: the io_service typedef, io_service::reset(), and
# ip::address::from_string. conda-forge now resolves Boost 1.88, so the
# Windows app build fails in those grabbers as soon as sccache misses the
# TUs. Rewrite them to the equivalents available since Boost 1.66
# (io_context, io_context::restart(), ip::make_address), keeping older
# Boost working. Directory-wide and idempotent: patched trees are left
# untouched, and any future grabber using the same old APIs is covered.
file(GLOB _pcl_io_headers "${SOURCE_DIR}/io/include/pcl/io/*.h")
file(GLOB _pcl_io_sources "${SOURCE_DIR}/io/src/*.cpp")
foreach(_pcl_file IN LISTS _pcl_io_headers _pcl_io_sources)
    file(READ "${_pcl_file}" _pcl_text)
    set(_pcl_original "${_pcl_text}")
    string(REPLACE "boost::asio::io_service" "boost::asio::io_context" _pcl_text "${_pcl_text}")
    # io_context has no reset(); restart() is the Boost-1.66+ equivalent.
    # Only the grabber member names are touched, never unrelated identifiers.
    string(REPLACE "io_service_.reset()" "io_service_.restart()" _pcl_text "${_pcl_text}")
    string(REPLACE "boost::asio::ip::address::from_string" "boost::asio::ip::make_address" _pcl_text "${_pcl_text}")
    if(NOT _pcl_text STREQUAL _pcl_original)
        file(WRITE "${_pcl_file}" "${_pcl_text}")
        message(STATUS "patch_boost_asio: ${_pcl_file}")
    endif()
endforeach()