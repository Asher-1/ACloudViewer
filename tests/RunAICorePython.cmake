# Installed-wheel entry; pytest owns selection, assertions and acceptance policy.
cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED PYTHON_EXECUTABLE OR NOT EXISTS "${PYTHON_EXECUTABLE}")
    message(FATAL_ERROR "PYTHON_EXECUTABLE must name the Python interpreter with the installed AICore-enabled wheel")
endif()
if(NOT DEFINED OUTPUT_DIR OR OUTPUT_DIR STREQUAL "")
    message(FATAL_ERROR "OUTPUT_DIR must name the directory for pytest JSON and JUnit reports")
endif()
get_filename_component(OUTPUT_DIR "${OUTPUT_DIR}" ABSOLUTE)
file(MAKE_DIRECTORY "${OUTPUT_DIR}")
get_filename_component(source_dir "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# Isolated Python ignores PYTHONPATH and the working directory. An absent or
# AICore-disabled wheel is an error, rather than successful optional skips.
execute_process(COMMAND "${PYTHON_EXECUTABLE}" -I -c
    "import cloudViewer as cv; assert cv._build_config.get('AICore_ENABLED') and hasattr(cv, 'aicore'), 'Install an AICore-enabled wheel'; print('Installed package:', cv.__file__)"
    WORKING_DIRECTORY "${OUTPUT_DIR}"
    RESULT_VARIABLE import_status COMMAND_ECHO STDOUT)
if(NOT import_status EQUAL 0)
    message(FATAL_ERROR "Installed AICore wheel import failed (${import_status})")
endif()

# PYTEST_ARGS is a CMake list, forwarded without another model/backend matrix.
# --aicore-acceptance retains the existing strict no-skip/full-scope policy.
execute_process(COMMAND "${PYTHON_EXECUTABLE}" -I -m pytest
    "${source_dir}/python/test/aicore" -q
    "--aicore-report=${OUTPUT_DIR}/report.json"
    "--junitxml=${OUTPUT_DIR}/junit.xml" ${PYTEST_ARGS}
    WORKING_DIRECTORY "${source_dir}"
    RESULT_VARIABLE status COMMAND_ECHO STDOUT)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "AICore wheel pytest failed (${status}); see ${OUTPUT_DIR}")
endif()
