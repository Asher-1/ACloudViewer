# AICore anchors its backend-module search directory to the directory of the
# loaded libggml, and dyld resolves @rpath/libggml*.dylib against the first
# rpath that provides it. A build-tree directory left in the shipped
# executable therefore wins over Contents/Frameworks on the build machine and
# silently disables every accelerator. Require that first provider to also
# ship a backend module; later entries are shadowed and cannot change where
# AICore looks.
#
# Shared by cmake/PostInstall.cmake (installer payload) and
# cmake/VerifyMacBundle.cmake (build-tree CI guard) so both check the same
# dyld semantics.
function(verify_ggml_rpath_anchor app_executable module_suffix)
    if(NOT EXISTS "${app_executable}")
        return()
    endif()
    execute_process(COMMAND otool -l "${app_executable}"
        OUTPUT_VARIABLE _otool_out RESULT_VARIABLE _otool_rc)
    if(NOT _otool_rc EQUAL 0)
        message(FATAL_ERROR "ggml rpath anchor: cannot read load commands of ${app_executable}")
    endif()
    get_filename_component(_exe_dir "${app_executable}" DIRECTORY)
    string(REGEX MATCHALL "path [^ \n]+ \\(offset" _rpath_matches "${_otool_out}")
    foreach(_match IN LISTS _rpath_matches)
        string(REGEX REPLACE "path ([^ ]+) \\(offset" "\\1" _rpath "${_match}")
        if(_rpath MATCHES "^@executable_path/")
            string(REGEX REPLACE "^@executable_path/" "" _rel "${_rpath}")
            set(_dir "${_exe_dir}/${_rel}")
        elseif(_rpath MATCHES "^@loader_path/")
            string(REGEX REPLACE "^@loader_path/" "" _rel "${_rpath}")
            set(_dir "${_exe_dir}/${_rel}")
        elseif(IS_ABSOLUTE "${_rpath}")
            set(_dir "${_rpath}")
        else()
            continue()
        endif()
        if(NOT IS_DIRECTORY "${_dir}")
            continue()
        endif()
        file(GLOB _rpath_core "${_dir}/libggml*.dylib")
        if(NOT _rpath_core)
            continue()
        endif()
        file(GLOB _rpath_modules "${_dir}/libggml-*${module_suffix}")
        if(NOT _rpath_modules)
            message(FATAL_ERROR
                "ggml rpath anchor: ${app_executable} resolves libggml from ${_dir} "
                "(${_rpath_core}), which ships no libggml-*${module_suffix} "
                "backend module. AICore would start without any accelerator "
                "device on a machine where that rpath exists.")
        endif()
        return()
    endforeach()
endfunction()
