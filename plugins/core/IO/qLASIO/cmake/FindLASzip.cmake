include(FindPackageHandleStandardArgs)
# TODO laszip_api && laszip version from header

find_library(LASZIP_LIBRARY
        NAMES laszip3 laszip
        HINTS /usr/lib
        /usr/local/lib
        $ENV{CONDA_PREFIX}/lib
        $ENV{CONDA_PREFIX}/Library/lib # windows
        )

find_path(LASZIP_INCLUDE_DIR
        NAMES laszip/laszip_api.h
        HINTS /usr/include
        /usr/local/include
        $ENV{CONDA_PREFIX}/include
        $ENV{CONDA_PREFIX}/Library/include # windows
        )

if (WIN32)
    find_file(LASZIP_DLL
            NAMES laszip3.dll
            HINTS "${LASZIP_INCLUDE_DIR}/../bin"
            )
else ()
    set(LASZIP_DLL "Dummy Value so that handle args does not fail")
endif ()

message(DEBUG "LASZIP_INCLUDE_DIR: ${LASZIP_INCLUDE_DIR}")
message(DEBUG "LASZIP_LIBRARY: ${LASZIP_LIBRARY}")
message(DEBUG "LASZIP_DLL: ${LASZIP_DLL}")

find_package_handle_standard_args(LASzip
        REQUIRED_VARS LASZIP_LIBRARY LASZIP_INCLUDE_DIR LASZIP_DLL
        HANDLE_COMPONENTS
        )

if (LASzip_FOUND)
    mark_as_advanced(LASZIP_LIBRARY LASZIP_INCLUDE_DIR)
endif ()

if (LASzip_FOUND AND NOT TARGET LASzip::LASzip)
    add_library(LASzip::LASzip SHARED IMPORTED)
    if (WIN32)
        set_target_properties(LASzip::LASzip PROPERTIES
                IMPORTED_LOCATION ${LASZIP_DLL}
                IMPORTED_IMPLIB ${LASZIP_LIBRARY}
                )
    else ()
        set_target_properties(LASzip::LASzip PROPERTIES
                IMPORTED_LOCATION ${LASZIP_LIBRARY})
    endif ()
    target_include_directories(LASzip::LASzip SYSTEM INTERFACE "${LASZIP_INCLUDE_DIR}")

    if (WIN32)
        # The older Conda LASzip header imports every std namespace name. That
        # makes the Windows SDK's global byte ambiguous in C++17. Keep the
        # package immutable and expose a build-local compatibility copy.
        set(_laszip_api "${LASZIP_INCLUDE_DIR}/laszip/laszip_api.h")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_laszip_api}")
        file(READ "${_laszip_api}" _laszip_header)
        if (_laszip_header MATCHES "using namespace std;")
            string(REPLACE "using namespace std;" "" _laszip_header "${_laszip_header}")
            string(REPLACE ", istream&" ", std::istream&" _laszip_header "${_laszip_header}")
            string(REPLACE ", ostream&" ", std::ostream&" _laszip_header "${_laszip_header}")
            set(_laszip_compat_include "${CMAKE_CURRENT_BINARY_DIR}/laszip-include")
            file(MAKE_DIRECTORY "${_laszip_compat_include}/laszip")
            file(GENERATE OUTPUT "${_laszip_compat_include}/laszip/laszip_api.h"
                CONTENT "${_laszip_header}")
            # Search the compatibility copy before the shared Conda prefix.
            set_property(TARGET LASzip::LASzip PROPERTY IMPORTED_NO_SYSTEM TRUE)
            target_include_directories(LASzip::LASzip BEFORE INTERFACE "${_laszip_compat_include}")
        endif ()
    endif ()
endif ()
