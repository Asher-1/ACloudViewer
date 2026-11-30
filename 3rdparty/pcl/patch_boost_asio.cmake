# PCL 1.14.1's HDL grabber uses boost::asio APIs removed in Boost 1.87
# (io_service typedef, ip::address::from_string). conda-forge now resolves
# Boost 1.88, so the Windows app build fails in hdl_grabber.cpp as soon as
# sccache misses the TU. Replace them with the equivalents available since
# Boost 1.66 (io_context, ip::make_address), keeping older Boost working.
# Idempotent: a patched tree is left untouched.
set(_pcl_hdl_header "${SOURCE_DIR}/io/include/pcl/io/hdl_grabber.h")
set(_pcl_hdl_source "${SOURCE_DIR}/io/src/hdl_grabber.cpp")

file(READ "${_pcl_hdl_header}" _pcl_hdl_header_text)
string(FIND "${_pcl_hdl_header_text}" "boost::asio::io_service hdl_read_socket_service_;" _pcl_old_pos)
if(NOT _pcl_old_pos EQUAL -1)
    string(REPLACE "boost::asio::io_service hdl_read_socket_service_;"
                   "boost::asio::io_context hdl_read_socket_service_;"
                   _pcl_hdl_header_text "${_pcl_hdl_header_text}")
    file(WRITE "${_pcl_hdl_header}" "${_pcl_hdl_header_text}")
elseif(NOT _pcl_hdl_header_text MATCHES "boost::asio::io_context hdl_read_socket_service_;")
    message(FATAL_ERROR "hdl_grabber.h: neither io_service nor io_context member found")
endif()

file(READ "${_pcl_hdl_source}" _pcl_hdl_source_text)
string(FIND "${_pcl_hdl_source_text}" "boost::asio::ip::address::from_string (\"192.168.3.255\")" _pcl_old_pos)
if(NOT _pcl_old_pos EQUAL -1)
    string(REPLACE "boost::asio::ip::address::from_string (\"192.168.3.255\")"
                   "boost::asio::ip::make_address (\"192.168.3.255\")"
                   _pcl_hdl_source_text "${_pcl_hdl_source_text}")
    file(WRITE "${_pcl_hdl_source}" "${_pcl_hdl_source_text}")
elseif(NOT _pcl_hdl_source_text MATCHES "boost::asio::ip::make_address \\(\"192\\.168\\.3\\.255\"\\)")
    message(FATAL_ERROR "hdl_grabber.cpp: neither from_string nor make_address call found")
endif()