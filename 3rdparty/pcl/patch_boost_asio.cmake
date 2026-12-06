# PCL 1.14.1's io grabbers (hdl / robot_eye / tim) use boost::asio APIs
# removed in Boost 1.87: the io_service typedef, io_service::reset(),
# ip::address::from_string, and dereferencing resolver results straight
# into an endpoint (results privately inherits the iterator in 1.87+).
# conda-forge now resolves Boost 1.88, so the Windows app build fails in
# those grabbers as soon as sccache misses the TUs. Rewrite them to the
# equivalents available since Boost 1.66 (io_context, io_context::restart(),
# ip::make_address, results.begin()->endpoint()), keeping older Boost
# working. Directory-wide and idempotent: patched trees are left
# untouched, and any future grabber using the same old APIs is covered.
# Also covers the Boost 1.86 uuid sha1 digest_type change (unsigned int[5]
# -> unsigned char[20]) hit by visualization/src/pcl_visualizer.cpp.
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
    # Boost 1.87's basic_resolver_results privately inherits the iterator,
    # so *resolver.resolve(...) is inaccessible (C2247/C2248); the entry's
    # endpoint() via the public begin() iterator works on old and new Boost
    # alike (tim_grabber.cpp:187). The full statement is matched so the
    # patched form never re-matches (idempotent).
    string(REPLACE "tcp_endpoint_ = *resolver.resolve (tcp_endpoint_);" "tcp_endpoint_ = resolver.resolve (tcp_endpoint_).begin ()->endpoint ();" _pcl_text "${_pcl_text}")
    if(NOT _pcl_text STREQUAL _pcl_original)
        file(WRITE "${_pcl_file}" "${_pcl_text}")
        message(STATUS "patch_boost_asio: ${_pcl_file}")
    endif()
endforeach()

# Boost 1.86 changed boost::uuids::detail::sha1::digest_type from
# unsigned int[5] to unsigned char[20]; PCL 1.14.1's camera-file name
# builder declares the old array and fails C2664 at get_digest. Declare
# the boost typedef and read the five 32-bit words through a
# reinterpret_cast: byte-identical output on old Boost, still valid on
# new Boost (same 20-byte digest). Idempotent: neither line re-matches.
set(_pcl_visualizer "${SOURCE_DIR}/visualization/src/pcl_visualizer.cpp")
if(EXISTS "${_pcl_visualizer}")
    file(READ "${_pcl_visualizer}" _pcl_text)
    set(_pcl_original "${_pcl_text}")
    string(REPLACE "unsigned int digest[5];" "boost::uuids::detail::sha1::digest_type digest;" _pcl_text "${_pcl_text}")
    string(REPLACE "sstream << std::hex << digest[0] << digest[1] << digest[2] << digest[3] << digest[4];" "const unsigned int* digest_words = reinterpret_cast<const unsigned int*>(&digest[0]);\n      sstream << std::hex << digest_words[0] << digest_words[1] << digest_words[2] << digest_words[3] << digest_words[4];" _pcl_text "${_pcl_text}")
    if(NOT _pcl_text STREQUAL _pcl_original)
        file(WRITE "${_pcl_visualizer}" "${_pcl_text}")
        message(STATUS "patch_boost_asio: ${_pcl_visualizer}")
    endif()
endif()