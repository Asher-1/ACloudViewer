# AICore tests mirror src/ layout: common/, depth/, gaussian/, and task suites.
# Root tests/ derives capability labels and build closures from registration.
# Model probes keep their asset prerequisites and exit-77 skip contracts.

set(AICORE_TEST_RUNTIME_DIR ${CMAKE_BINARY_DIR}/bin/aicore_tests)
set(AICORE_TEST_INC ${CMAKE_CURRENT_SOURCE_DIR})
file(MAKE_DIRECTORY ${AICORE_TEST_RUNTIME_DIR})

# The application and tests use the same platform-native data root. Explicit
# CMake input and CLOUDVIEWER_AICORE_TEST_ASSETS remain higher-priority escape
# hatches for self-hosted runners and readonly installations.
if(DEFINED ENV{CLOUDVIEWER_AICORE_TEST_ASSETS})
    set(_aicore_default_asset_root "$ENV{CLOUDVIEWER_AICORE_TEST_ASSETS}")
elseif(DEFINED ENV{CLOUDVIEWER_DATA_ROOT})
    set(_aicore_default_asset_root "$ENV{CLOUDVIEWER_DATA_ROOT}/extract")
elseif(WIN32 AND DEFINED ENV{USERPROFILE})
    set(_aicore_default_asset_root "$ENV{USERPROFILE}/cloudViewer_data/extract")
elseif(DEFINED ENV{HOME})
    set(_aicore_default_asset_root "$ENV{HOME}/cloudViewer_data/extract")
else()
    set(_aicore_default_asset_root "${CMAKE_BINARY_DIR}/aicore_test_assets")
endif()
set(AICORE_TEST_ASSET_ROOT "${_aicore_default_asset_root}" CACHE PATH
    "Root of the extracted AICore test-model bundle")
# Default the model-test device to the fastest backend this build actually
# produced (same CUDA -> Vulkan -> Metal order as Auto device resolution), so
# a GPU host never spends minutes of CPU diffusion on a test that has a GPU
# available. Hosted CI builds no GPU backend and stays on cpu. An explicit
# -DAICORE_TEST_DEVICE always wins.
if(AICore_CUDA_ENABLED)
    set(_aicore_default_test_device cuda)
elseif(AICore_VULKAN_ENABLED)
    set(_aicore_default_test_device vulkan)
elseif(AICore_METAL_ENABLED)
    set(_aicore_default_test_device metal)
else()
    set(_aicore_default_test_device cpu)
endif()
set(AICORE_TEST_DEVICE "${_aicore_default_test_device}" CACHE STRING
    "Concrete device used by model CTests (cpu, cuda, vulkan, metal)")
set(AICORE_ALIKED_PARITY_DEVICE "all" CACHE STRING
    "GPU selector for ALIKED parity CTests (all, cuda, vulkan, metal)")
# Hosted CI has neither a durable model cache nor generally a GPU. Keep its
# normal contract job small and deterministic; self-hosted GPU jobs opt in.
if(DEFINED ENV{CI})
    set(_aicore_model_tests_default OFF)
else()
    set(_aicore_model_tests_default ON)
endif()
# Model assets are large. Only an explicit test invocation may opt into a
# network fetch; configuring or building ACloudViewer never does it.
set(_aicore_auto_download_default OFF)
option(AICORE_TEST_ENABLE_MODEL_TESTS
       "Include model/GPU/E2E tests in the AICore test target"
       ${_aicore_model_tests_default})
option(AICORE_TEST_AUTO_DOWNLOAD
       "Download missing assets when an asset-dependent CTest is executed"
       ${_aicore_auto_download_default})

function(_aicore_capi_link name)
    if(TARGET AICore_capi_link)
        target_link_libraries(${name} PRIVATE AICore_capi_link)
    endif()
endfunction()

function(_aicore_test_common name)
    # Optional extra args:
    #   NO_CTEST — set up the target (defines/includes/runtime layout) but do
    #   NOT register a CTest entry. For manual diagnostic tools that need
    #   side inputs (e.g. reid_diag's CHW binary); registering them would
    #   make the fast tier fail with a Not Run / usage-exit test.
    set(_aicore_no_ctest FALSE)
    foreach(_aicore_arg IN LISTS ARGN)
        if(_aicore_arg STREQUAL "NO_CTEST")
            set(_aicore_no_ctest TRUE)
        endif()
    endforeach()
    if(NOT MSVC)
        # Linux Qt with -reduce-relocations requires PIC without PIE.
        # Darwin uses a different linker; do not pass the GNU-only flag.
        target_compile_options(${name} PRIVATE -Wall -Wextra -fPIC)
        if(NOT APPLE)
            target_link_options(${name} PRIVATE "-no-pie")
        endif()
    endif()
    target_include_directories(${name} PRIVATE ${AICORE_TEST_INC})
    target_include_directories(${name} PRIVATE ${AICORE_TEST_INC}/..)
    # The converted full-path include style ("tasks/...") needs the AICore
    # src/ root on every test target, the same PRIVATE root the main AICore
    # target carries.
    target_include_directories(${name} PRIVATE ${AICORE_TEST_INC}/../src)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/AICoreCompileDefinitions.cmake)
    aicore_apply_compile_definitions(${name})
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    cloudviewer_set_aicore_test_runtime_layout(${name})
    if(_aicore_no_ctest)
        return()
    endif()
    aicore_add_registered_test(NAME ${name} COMMAND ${name})
    if(AICORE_TEST_ENV_EXTRA)
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77
            ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
    else()
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    # Register the row before applying its runtime environment.  In
    # particular, this is required for CTest's ENVIRONMENT_MODIFICATION;
    # applying it while only the executable target exists silently leaves the
    # Windows multi-config test without its bin/<Config> DLL directory.
    cloudviewer_set_test_runtime_environment(${name})
endfunction()

# Tier predicates are consumed by root tests/ when it derives labels and build
# dependencies from the common registration records.
set(AICORE_TIER_FAST_EXCLUDE "model|gpu|e2e|cvpluginapi|network|graphics|benchmark|slow" CACHE INTERNAL
    "Labels that exclude a test from the fast tier" FORCE)
set(AICORE_TIER_CONTRACT_LABEL "capi" CACHE INTERNAL
    "Label that selects a test into the contract tier")
set(AICORE_TIER_CONTRACT_MODEL_EXCLUDE "model|gpu|e2e" CACHE INTERNAL
    "Contract-tier exclusion applied when model tests are disabled")
set(AICORE_TIER_MODEL_LABEL "model" CACHE INTERNAL
    "Label that selects a test into the model tier")

# Runtime setup stays with AICore; registration and build closures belong to
# root tests/. Script wrappers retain their native CTest result semantics.
function(aicore_add_registered_test)
    cmake_parse_arguments(_aicore_at "" "NAME" "COMMAND" ${ARGN})
    cloudviewer_add_test(${ARGN})
    if(_aicore_at_NAME)
        cloudviewer_set_test_runtime_environment(${_aicore_at_NAME})
    endif()
endfunction()

# Plugin consumers declare tier membership; root tests/ derives every build
# dependency from the same records used by CTest selection.
#   aicore_register_test(NAME <test> TARGET <binary> [LABELS <l1;...>])
function(aicore_register_test)
    cmake_parse_arguments(AIRT "" "NAME;TARGET" "LABELS" ${ARGN})
    if(NOT AIRT_NAME OR NOT AIRT_TARGET)
        message(FATAL_ERROR "aicore_register_test requires NAME and TARGET")
    endif()
    if(NOT TARGET ${AIRT_TARGET})
        message(FATAL_ERROR "aicore_register_test: unknown target ${AIRT_TARGET}")
    endif()
    cloudviewer_add_test(NAME ${AIRT_NAME} COMMAND ${AIRT_TARGET}
        LABELS suite-aicore ${AIRT_LABELS})
    cloudviewer_set_test_runtime_environment(${AIRT_NAME})
endfunction()

# Propagate the configure-time Qt runtime into every test environment so the
# dynamic loader cannot mix a compatible-but-older system Qt with the
# selected one (versioned operator-delete interposition fails on a mixed
# stack). Same rationale as the AICORE_QT_LIBRARY_DIR plumbing on the
# aicore-validate-all target. Empty on Windows (no LD_LIBRARY_PATH).
set(AICORE_TEST_ENV_EXTRA "")
# CUDA runtime directory: a dlopen'ed libggml-cuda.so needs the toolkit-
# matching libcudart FIRST on the loader path — ldconfig may expose older
# CUDA 11.x runtimes that lack versioned symbols the backend needs (e.g.
# cudaLaunchKernelExC), and ggml_backend_load_all_from_path is silent under
# NDEBUG, so the CUDA backend would disappear without any error.
# Version-agnostic by design: locate the toolkit lib DIRECTORY, never a
# specific soname, so CUDA 12/13/14+ toolkits all work without edits here.
if(NOT WIN32)
    # Prefer the toolkit the build itself linked against: find_package(
    # CUDAToolkit) in the parent project sets CUDAToolkit_LIBRARY_DIR.
    if(CUDAToolkit_LIBRARY_DIR AND EXISTS "${CUDAToolkit_LIBRARY_DIR}")
        set(_aicore_cuda_lib_dir "${CUDAToolkit_LIBRARY_DIR}")
    else()
        set(_aicore_cuda_hint "$ENV{CUDA_HOME}")
        if(NOT _aicore_cuda_hint)
            set(_aicore_cuda_hint "$ENV{CUDA_PATH}")
        endif()
        if(NOT _aicore_cuda_hint)
            set(_aicore_cuda_hint "/usr/local/cuda")
        endif()
        foreach(_aicore_cuda_dir
                "${_aicore_cuda_hint}/lib64" "${_aicore_cuda_hint}/lib"
                "${_aicore_cuda_hint}")
            # Any libcudart soname proves this is the toolkit runtime dir.
            file(GLOB _aicore_cudart_libs
                "${_aicore_cuda_dir}/libcudart.so*")
            if(_aicore_cudart_libs)
                set(_aicore_cuda_lib_dir "${_aicore_cuda_dir}")
                break()
            endif()
        endforeach()
        unset(_aicore_cuda_hint)
    endif()
endif()
if(NOT MSVC)
    set(_aicore_ld_library_path "")
    if(DEFINED _aicore_cuda_lib_dir)
        set(_aicore_ld_library_path "${_aicore_cuda_lib_dir}:")
    endif()
    foreach(_aicore_qt_core_target Qt6::Core Qt5::Core)
        if(TARGET ${_aicore_qt_core_target})
            string(APPEND _aicore_ld_library_path
                "$<TARGET_FILE_DIR:${_aicore_qt_core_target}>")
            set(AICORE_TEST_ENV_EXTRA
                "LD_LIBRARY_PATH=${_aicore_ld_library_path}")
            break()
        endif()
    endforeach()
    unset(_aicore_ld_library_path)
endif()

# Unit tests against the whitebox library: aicore_add_whitebox_test with the
# task directory. (The former aicore_add_common_test / aicore_add_depth_test /
# aicore_add_gaussian_test helpers were the same shape.)

# Generic C API test binary: <dir>/<name>.cpp linked against libAICore and
# registered as a ctest. One call per test — the label set lives here, not in
# a follow-up set_tests_properties. Keywords:
#   LIBS <l...>   — extra link libraries (e.g. Threads::Threads)
#   LABELS <l...> — replaces the default "capi" label set
function(aicore_add_capi_test name dir)
    cmake_parse_arguments(ACT "" "" "LIBS;LABELS" ${ARGN})
    add_executable(${name} ${dir}/${name}.cpp)
    target_link_libraries(${name} PRIVATE AICore gtest_main)
    foreach(_aicore_lib IN LISTS ACT_LIBS)
        target_link_libraries(${name} PRIVATE ${_aicore_lib})
    endforeach()
    _aicore_capi_link(${name})
    _aicore_test_common(${name})
    if(NOT ACT_LABELS)
        set(ACT_LABELS capi)
    endif()
    set_tests_properties(${name} PROPERTIES LABELS "${ACT_LABELS}")
endfunction()

# C API diagnostic/bench binary (NOT a ctest — manual tools with side-input
# requirements; registering them would put Not Run / usage-exit entries into
# the tiers): same compile setup as aicore_add_capi_test, no registration.
function(aicore_add_capi_tool name source)
    cmake_parse_arguments(AICT "" "" "LIBS;INCLUDE_DIRS" ${ARGN})
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE AICore)
    foreach(_aicore_lib IN LISTS AICT_LIBS)
        target_link_libraries(${name} PRIVATE ${_aicore_lib})
    endforeach()
    _aicore_capi_link(${name})
    if(NOT MSVC)
        target_compile_options(${name} PRIVATE -Wall -Wextra -fPIC)
        target_link_options(${name} PRIVATE "-no-pie")
    endif()
    if(AICT_INCLUDE_DIRS)
        foreach(_aicore_inc IN LISTS AICT_INCLUDE_DIRS)
            target_include_directories(${name} PRIVATE ${_aicore_inc})
        endforeach()
    else()
        target_include_directories(${name} PRIVATE ${AICORE_TEST_INC})
        target_include_directories(${name} PRIVATE ${AICORE_TEST_INC}/..)
        target_include_directories(${name} PRIVATE ${AICORE_TEST_INC}/../src)
    endif()
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/AICoreCompileDefinitions.cmake)
    aicore_apply_compile_definitions(${name})
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    cloudviewer_set_aicore_test_runtime_layout(${name})
endfunction()

# White-box unit tests compile private AICore implementation sources and link
# the static AICore_test library; they are only built with
# AICORE_BUILD_WHITEBOX_TESTS=ON and default to LABELS "whitebox". Keywords:
#   SOURCE <path>       — overrides the default <dir>/<name>.cpp
#   INCLUDE_DIRS <d...> — prepended before AICore_test-propagated dirs
#   LABELS <l...>       — replaces the default "whitebox" label set
function(aicore_add_whitebox_test name dir)
    cmake_parse_arguments(AWT "" "SOURCE" "INCLUDE_DIRS;LABELS" ${ARGN})
    if(NOT TARGET AICore_test)
        return()
    endif()
    if(AWT_SOURCE)
        set(_aicore_src "${AWT_SOURCE}")
    else()
        set(_aicore_src "${dir}/${name}.cpp")
    endif()
    add_executable(${name} ${_aicore_src})
    target_link_libraries(${name} PRIVATE AICore_test gtest_main)
    foreach(_aicore_inc IN LISTS AWT_INCLUDE_DIRS)
        target_include_directories(${name} PRIVATE ${_aicore_inc})
    endforeach()
    _aicore_test_common(${name})
    if(NOT DEFINED AWT_LABELS)
        set(AWT_LABELS whitebox)
    endif()
    if(AWT_LABELS)
        set_tests_properties(${name} PROPERTIES LABELS "${AWT_LABELS}")
    endif()
endfunction()

function(aicore_add_depth_whitebox_test name)
    cmake_parse_arguments(DWT "" "" "LABELS" ${ARGN})
    set(_aicore_dwt_args
        SOURCE depth/whitebox/${name}.cpp
        INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/depth/whitebox)
    if(DWT_LABELS)
        list(APPEND _aicore_dwt_args LABELS ${DWT_LABELS})
    endif()
    aicore_add_whitebox_test(${name} depth ${_aicore_dwt_args})
endfunction()

function(aicore_add_gaussian_test name)
    add_executable(${name} gaussian/${name}.cpp)
    target_link_libraries(${name} PRIVATE AICore_test gtest_main)
    _aicore_test_common(${name})
endfunction()

function(aicore_add_loma_whitebox_test name)
    aicore_add_whitebox_test(${name} loma
        LABELS "whitebox;model;reference;accuracy")
endfunction()

function(aicore_add_facedetect_whitebox_test name)
    aicore_add_whitebox_test(${name} facedetect
        INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../src/facedetect
        LABELS "")
endfunction()

function(aicore_add_rfdetr_whitebox_test name)
    aicore_add_whitebox_test(${name} rfdetr
        # NOTE: must be the real src/tasks/rfdetr directory and must come
        # before the include dirs propagated by AICore_test (which list
        # depth/, facedetect/, gaussian/ first): image_io.hpp, model_loader.hpp
        # and backend.hpp exist in several task directories and would
        # otherwise resolve to the wrong task.
        INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/rfdetr
        LABELS whitebox)
endfunction()

# Manual perf probe (NOT a ctest — needs a local GGUF, run by hand):
#   bench_rfdetr_perf <model.gguf> [device] [threads] [srcW] [srcH] [iters]
# Same whitebox linking rules as the tests above, minus aicore_add_registered_test().
function(aicore_add_rfdetr_perf_bench)
    if(NOT TARGET AICore_test)
        return()
    endif()
    add_executable(bench_rfdetr_perf rfdetr/bench_rfdetr_perf.cpp)
    target_link_libraries(bench_rfdetr_perf PRIVATE AICore_test)
    target_include_directories(bench_rfdetr_perf PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/rfdetr)
    _aicore_test_common(bench_rfdetr_perf NO_CTEST)
endfunction()

if(TARGET AICore_test)
    # White-box tests compile private AICore implementation sources.
    aicore_add_whitebox_test(test_data_root common)
    set_tests_properties(test_data_root PROPERTIES LABELS "capi")
    aicore_add_whitebox_test(test_backend_registry common)
    aicore_add_whitebox_test(test_image_view_contract common)
    aicore_add_whitebox_test(test_gguf_keys depth)
    aicore_add_whitebox_test(test_path_util depth)
    aicore_add_whitebox_test(test_compute_mode depth)

    # depth whitebox (migrated from qDA3/tests)
    set(_aicore_depth_whitebox_fast
        test_backend
        test_linalg
        test_ggml_extend
        test_winograd
        test_reconstruct
    )
    foreach(_t IN LISTS _aicore_depth_whitebox_fast)
        aicore_add_depth_whitebox_test(${_t})
    endforeach()

    set(_aicore_depth_whitebox_model
        test_dpt_blocks
        test_rope2d
        test_uv_posembed
        test_quantize
        test_quantize_accuracy
        test_model_loader
        test_cam_pose
        test_preprocess
        test_backbone
        test_backbone_prepare
        test_backbone_mv
        test_backbone_mv4
        test_backbone_metric
        test_backbone_giant
        test_backbone_da2
        test_dpt_head
        test_engine_depth
        test_engine_depth_native
        test_engine_pose
        test_engine_mono
        test_engine_mv
        test_engine_metric
        test_engine_da2
        test_fused_depth
        test_gs_head
        test_gs_adapter
        test_giant_depth_pose
        test_head_rays
        test_metric_head
        test_nested_align
        test_preprocess_real
        test_ray_pose
    )
    foreach(_t IN LISTS _aicore_depth_whitebox_model)
        aicore_add_depth_whitebox_test(${_t} LABELS whitebox;model)
    endforeach()

    aicore_add_whitebox_test(test_loader gaussian)
    aicore_add_whitebox_test(test_graph_blocks gaussian)
    aicore_add_whitebox_test(test_image gaussian)
    aicore_add_whitebox_test(test_pose gaussian)
    aicore_add_whitebox_test(test_gaussian_path_util gaussian)
    aicore_add_whitebox_test(test_parity gaussian LABELS model)
    aicore_add_whitebox_test(test_wevisone_result_parser wevisone LABELS capi)
endif()

# --- depth (C API / libAICore) ---
aicore_add_capi_test(test_runtime_capi_contract common LIBS Threads::Threads gtest_main)
aicore_add_capi_test(test_pipeline_timing_contract common LIBS Threads::Threads gtest_main)
aicore_add_capi_test(test_assets_capi common LIBS Qt::Network)
# Shared GGUF open helper (F-06): synthetic-file unit coverage for both
# no_alloc modes, ownership round-trip, and the failure-message shape.
# Links AICore_test (not the AICore shared lib) because the helper header
# includes ggml's gguf.h, which only the static-test target propagates.
if(TARGET AICore_test)
    add_executable(test_gguf_file_io common/test_gguf_file_io.cpp)
    target_link_libraries(test_gguf_file_io PRIVATE AICore_test gtest_main)
    _aicore_test_common(test_gguf_file_io)
    if(NOT MSVC)
        target_compile_options(test_gguf_file_io PRIVATE -fPIC)
        target_link_options(test_gguf_file_io PRIVATE "-no-pie")
    endif()
    set_tests_properties(test_gguf_file_io PROPERTIES LABELS "capi")
endif()
aicore_add_capi_test(test_depth_capi_contract depth)
aicore_add_capi_test(test_depth_capi_model_contract depth LABELS capi;model)
aicore_add_capi_test(test_image_depth depth LIBS gtest_main)
aicore_add_capi_test(test_depth_capi_load depth LABELS capi;model)
aicore_add_capi_test(test_depth_capi_backend_parity depth LABELS capi;model;gpu;parity)

# --- gaussian (C API / libAICore) ---
aicore_add_capi_test(test_gaussian_capi_contract gaussian)
aicore_add_capi_test(test_gaussian_capi_load gaussian LABELS capi;model)

aicore_add_capi_test(test_lightglue_capi_contract lightglue)
aicore_add_capi_test(test_lightglue_aliked_e2e lightglue LABELS capi;model;gpu;e2e)
aicore_add_capi_test(test_lightglue_model_validation lightglue LABELS capi;model;gpu;validation)

aicore_add_capi_test(test_loma_capi_contract loma)
aicore_add_capi_test(test_loma_default_triplet loma LABELS capi;model;e2e)
aicore_add_capi_test(test_loma_matcher_e2e loma LABELS capi;model;e2e)
aicore_add_capi_test(test_loma_published_model_gate loma LABELS capi;model;validation)
aicore_add_capi_test(test_loma_detector_reference_gate loma LABELS capi;model;reference;accuracy)
aicore_add_capi_test(test_loma_descriptor_reference_gate loma LABELS capi;model;reference;accuracy)
aicore_add_loma_whitebox_test(test_loma_g_token_reference_gate)
aicore_add_loma_whitebox_test(test_loma_g_backend_parity)
aicore_add_capi_test(test_loma_b128_e2e_reference_gate loma LABELS capi;model;reference;accuracy;e2e)
aicore_add_capi_test(test_loma_matcher_reference_gate loma LABELS capi;model;validation)

aicore_add_capi_test(test_aliked_capi_contract aliked)
# Whitebox DKD decoder test (no GGUF): the score-map NMS/selection owner is
# compiled into the test directly, the same convention as test_host_parallel.
add_executable(test_aliked_dkd_postprocess aliked/test_aliked_dkd_postprocess.cpp
    ../src/tasks/aliked/postprocess.cpp
    ../src/tasks/aliked/tensor_ops.cpp)
target_link_libraries(test_aliked_dkd_postprocess PRIVATE CVCoreLib gtest_main)
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(test_aliked_dkd_postprocess PRIVATE OpenMP::OpenMP_CXX)
endif()
_aicore_test_common(test_aliked_dkd_postprocess)
set_tests_properties(test_aliked_dkd_postprocess PROPERTIES LABELS "fast;common")
add_executable(test_host_parallel common/test_host_parallel.cpp
    ../src/tasks/aliked/tensor_ops.cpp
    ../src/tasks/aliked/deform_conv.cpp
    ../src/tasks/openpcdet/extensions/deterministic_sparse_conv.cpp
    ../src/tasks/openpcdet/extensions/sparse_ops.cpp)
target_link_libraries(test_host_parallel PRIVATE CVCoreLib ${GGML_DEPENDENCY_TARGET} gtest_main)
target_include_directories(test_host_parallel PRIVATE ${GGML_INCLUDE_DIRS}
    ${AICORE_TEST_INC}/../include)
add_dependencies(test_host_parallel ${GGML_DEPENDENCY_TARGET})
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(test_host_parallel PRIVATE OpenMP::OpenMP_CXX)
endif()
_aicore_test_common(test_host_parallel)
set_tests_properties(test_host_parallel PROPERTIES LABELS "fast;common;parallel")
aicore_add_capi_test(test_aliked_capi_parity aliked LABELS capi;model;gpu)
aicore_add_capi_test(test_aliked_e2e_smoke aliked LABELS capi;model;gpu;smoke)

aicore_add_capi_test(test_deeplsd_capi_contract deeplsd)
aicore_add_capi_test(test_deeplsd_capi_load deeplsd LABELS capi;model)

aicore_add_capi_test(test_gkd_capi_contract gkd)
aicore_add_capi_test(test_gkd_capi_load gkd LABELS capi;model)
aicore_add_capi_test(test_anycalib_capi_contract anycalib)
aicore_add_capi_test(test_multi_view_recon_capi_contract multi_view_recon)
aicore_add_capi_test(test_multi_view_recon_capi_load multi_view_recon LABELS capi;model)
aicore_add_capi_test(test_querysplat_capi querysplat
    LIBS Qt::Core LABELS capi;model)
aicore_add_capi_test(test_querysplat_tto_matmul querysplat
    LIBS ${GGML_DEPENDENCY_TARGET} LABELS "fast;querysplat;accuracy")
target_include_directories(test_querysplat_tto_matmul PRIVATE ${GGML_INCLUDE_DIRS})
aicore_add_capi_test(test_querysplat_attention querysplat
    LIBS ${GGML_DEPENDENCY_TARGET} LABELS "fast;querysplat;accuracy")
target_include_directories(test_querysplat_attention PRIVATE ${GGML_INCLUDE_DIRS})
if(TARGET AICore_test)
    aicore_add_whitebox_test(test_querysplat_lpips querysplat LABELS "whitebox;fast")
    # These task sources are not part of the shared white-box library.
    target_sources(test_querysplat_lpips PRIVATE
        ../src/tasks/querysplat/querysplat_lpips_graph.cpp
        ../src/tasks/multi_view_recon/multi_view_recon_backend.cpp
        ../src/tasks/multi_view_recon/multi_view_recon_common.cpp
        ../src/tasks/multi_view_recon/multi_view_recon_gguf_loader.cpp)
endif()
aicore_add_capi_test(test_querysplat_preprocess querysplat LIBS gtest_main)
target_sources(test_querysplat_preprocess PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/querysplat/querysplat_preprocess.cpp)
target_include_directories(test_querysplat_preprocess PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
# npz export writer contract (store-ZIP + .npy layout; no model needed).
# The writer is a task-internal header: the include dir points at the real
# src/tasks/querysplat directory (same whitebox convention as rfdetr).
aicore_add_capi_test(test_querysplat_npz querysplat LIBS CVCoreLib gtest_main)
target_include_directories(test_querysplat_npz PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/querysplat
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
# Candidate half of the upstream cpp_ggml frames parity gate (NOT a ctest: it
# needs the external vggt-cli reference; driven by the manifest row
# multi_view_recon-upstream-frames via run_multi_view_recon_upstream_parity.py).
aicore_add_capi_tool(test_multi_view_recon_upstream_frames
    multi_view_recon/test_multi_view_recon_upstream_frames.cpp)
# Candidate half of the images parity gate: both programs decode and resample
# the same lossless files (run_images / cpp_ggml --images), so this one needs no
# frames.bin hand-off. Same external-reference contract as above; driven by
# run_multi_view_recon_upstream_parity.py --input-mode images.
aicore_add_capi_tool(test_multi_view_recon_upstream_images
    multi_view_recon/test_multi_view_recon_upstream_images.cpp)

aicore_add_capi_test(test_lingbot_capi_contract lingbot)
aicore_add_capi_test(test_lingbot_capi_load lingbot LABELS capi;model)
# Upstream numeric-parity probe (pinned courthouse fixtures + captured
# upstream goldens; see tests/lingbot/gen_stream_parity_golden.py). Needs
# AICORE_TEST_LINGBOT_GGUF/AICORE_TEST_LINGBOT_INPUT_DIR — bare ctest runs
# skip it (exit 77); the validation runner wires the assets.
aicore_add_capi_test(test_lingbot_stream_parity lingbot LABELS capi;model)
# The probe decodes the pinned PNG fixtures through QImage.
if(TARGET Qt::Core AND TARGET Qt::Gui)
    target_link_libraries(test_lingbot_stream_parity PRIVATE Qt::Core Qt::Gui)
elseif(Qt5_FOUND)
    target_link_libraries(test_lingbot_stream_parity PRIVATE Qt5::Core Qt5::Gui)
endif()

aicore_add_capi_test(test_reid_capi_contract reid)
aicore_add_capi_test(test_reid_capi_load reid LABELS capi;model)

# --- OCR (C API / libAICore) ---
aicore_add_capi_test(test_ocr_capi_contract ocr LABELS capi;ocr)
aicore_add_capi_tool(test_ocr_orientation ocr/test_ocr_orientation.cpp
    LIBS 3rdparty_jsoncpp)
# Real-model recognize-only ABI against the det path (feedback, order,
# degenerate quads, BGR); env wired in aicore_configure_model_test_assets,
# exits 77 without the assets.
aicore_add_capi_test(test_ocr_capi_e2e ocr LABELS capi;ocr;model;e2e)
# Model-free DB box-score rasterization parity: ocr_box_score.cpp is pure C++
# and compiled directly; the golden mask/score rows come from PaddleX
# box_score_fast + cv2.fillPoly (scripts/gen_db_box_score_golden.py).
add_executable(test_ocr_box_score ocr/test_ocr_box_score.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/ocr/ocr_box_score.cpp)
target_include_directories(test_ocr_box_score PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/ocr
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(test_ocr_box_score PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_definitions(test_ocr_box_score PRIVATE
    AICORE_OCR_BOX_SCORE_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/ocr/db_box_score_golden.txt")
target_link_libraries(test_ocr_box_score PRIVATE gtest)
_aicore_test_common(test_ocr_box_score)
set_tests_properties(test_ocr_box_score PROPERTIES LABELS "capi;ocr")
# Model-free rec crop parity (minAreaRect re-fit + cubic warpPerspective)
# against PaddleX CropByPolys + cv2 (scripts/gen_ocr_rec_crop_golden.py),
# and DB post-process parity (findContours + get_mini_boxes + pyclipper
# unclip + SortQuadBoxes) against PaddleX DBPostProcess
# (scripts/gen_db_postprocess_golden.py). Same contraction rule as the
# libAICore TUs (core/AICore/CMakeLists.txt).
set(_ocr_geom_dir ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/ocr)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
        ${_ocr_geom_dir}/ocr_rec_crop.cpp ${_ocr_geom_dir}/ocr_db_postprocess.cpp
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
add_executable(test_ocr_rec_crop ocr/test_ocr_rec_crop.cpp
    ${_ocr_geom_dir}/ocr_rec_crop.cpp)
add_executable(test_ocr_db_postprocess ocr/test_ocr_db_postprocess.cpp
    ${_ocr_geom_dir}/ocr_db_postprocess.cpp ${_ocr_geom_dir}/ocr_rec_crop.cpp
    ${_ocr_geom_dir}/ocr_box_score.cpp)
foreach(_t test_ocr_rec_crop test_ocr_db_postprocess)
    target_link_libraries(${_t} PRIVATE CVCoreLib gtest)
    target_include_directories(${_t} PRIVATE ${_ocr_geom_dir}
        ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/..)
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    _aicore_test_common(${_t})
    set_tests_properties(${_t} PROPERTIES LABELS "capi;ocr")
endforeach()
target_compile_definitions(test_ocr_rec_crop PRIVATE
    AICORE_OCR_REC_CROP_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/ocr/rec_crop_golden.txt")
target_compile_definitions(test_ocr_db_postprocess PRIVATE
    AICORE_OCR_DB_POSTPROCESS_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/ocr/db_postprocess_golden.txt"
    AICORE_OCR_SOURCE_DET_FILTER_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/ocr/source_det_filter_golden.txt")

# --- table (C API / libAICore) ---
aicore_add_capi_test(test_table_capi_contract table)
# Real-model OCR + SLANet_plus (+ layout page) end-to-end; env wired in
# aicore_configure_model_test_assets, exits 77 without the assets.
aicore_add_capi_test(test_table_capi_e2e table LABELS capi;model;e2e)
# Model-free post-process unit test: structure decode, span grid, OCR cell
# assignment, HTML/CSV. table_postprocess.cpp is pure C++ over the task
# headers (ggml headers only, no ggml call), so it is compiled directly.
add_executable(test_table_postprocess table/test_table_postprocess.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/table/table_postprocess.cpp)
target_include_directories(test_table_postprocess PRIVATE
    ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/ocr
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/table
    ${JSONCPP_INCLUDE_DIRS})
target_link_libraries(test_table_postprocess PRIVATE ${GGML_DEPENDENCY_TARGET} 3rdparty_jsoncpp gtest_main)
set_target_properties(test_table_postprocess PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
_aicore_test_common(test_table_postprocess)
set_tests_properties(test_table_postprocess PROPERTIES LABELS "capi;table")

# RAM / RAM++ / Tag2Text public ABI and real-asset matrix probe.
aicore_add_capi_test(test_relation_capi_contract relation)
add_executable(test_relation_probe relation/test_relation_probe.cpp)
target_link_libraries(test_relation_probe PRIVATE AICore Qt${QT_VERSION_MAJOR}::Core Qt${QT_VERSION_MAJOR}::Gui)
_aicore_capi_link(test_relation_probe)
_aicore_test_common(test_relation_probe NO_CTEST)
if(UNIX AND NOT APPLE)
    target_compile_options(test_relation_probe PRIVATE -fPIC)
    target_link_options(test_relation_probe PRIVATE -no-pie)
endif()

aicore_add_capi_test(test_tagging_capi_contract tagging)
add_executable(test_tagging_probe tagging/test_tagging_probe.cpp)
target_link_libraries(test_tagging_probe PRIVATE AICore)
_aicore_capi_link(test_tagging_probe)
if(TARGET Qt::Core AND TARGET Qt::Gui)
    target_link_libraries(test_tagging_probe PRIVATE Qt::Core Qt::Gui)
elseif(Qt5_FOUND)
    target_link_libraries(test_tagging_probe PRIVATE Qt5::Core Qt5::Gui)
endif()
if(UNIX AND NOT APPLE)
    target_compile_options(test_tagging_probe PRIVATE -fPIC)
    target_link_options(test_tagging_probe PRIVATE -no-pie)
endif()
_aicore_test_common(test_tagging_probe NO_CTEST)

aicore_add_capi_test(test_llm_capi_contract llm)
aicore_add_capi_test(test_vision_language_capi_contract florence2)
aicore_add_capi_tool(test_vision_language_probe
    florence2/test_vision_language_probe.cpp LIBS Qt::Core Qt::Gui)
aicore_add_capi_test(test_grounding_capi_contract grounding)
add_executable(test_grounding_source_math
    grounding/test_grounding_source_math.cpp
    ../src/common/source_math.cpp)
target_link_libraries(test_grounding_source_math PRIVATE gtest_main)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_grounding_source_math PRIVATE -ffp-contract=off)
endif()
_aicore_test_common(test_grounding_source_math)
set_tests_properties(test_grounding_source_math PROPERTIES LABELS "fast;accuracy")
aicore_add_capi_tool(test_grounding_probe
    grounding/test_grounding_probe.cpp LIBS Qt::Core Qt::Gui)
aicore_add_capi_test(test_attribute_capi_contract attribute)
aicore_add_capi_test(test_attribute_capi_e2e attribute LIBS 3rdparty_jsoncpp LABELS capi;model;e2e)
target_include_directories(test_attribute_capi_e2e PRIVATE ${JSONCPP_INCLUDE_DIRS})
add_executable(test_llm_probe llm/test_llm_probe.cpp)
target_link_libraries(test_llm_probe PRIVATE AICore)
_aicore_capi_link(test_llm_probe)
if(TARGET Qt::Core AND TARGET Qt::Gui)
    target_link_libraries(test_llm_probe PRIVATE Qt::Core Qt::Gui)
elseif(Qt5_FOUND)
    target_link_libraries(test_llm_probe PRIVATE Qt5::Core Qt5::Gui)
endif()
if(UNIX AND NOT APPLE)
    target_compile_options(test_llm_probe PRIVATE -fPIC)
    target_link_options(test_llm_probe PRIVATE -no-pie)
endif()
_aicore_test_common(test_llm_probe NO_CTEST)

add_executable(test_vlx_probe vlx/test_vlx_probe.cpp)
target_link_libraries(test_vlx_probe PRIVATE AICore)
_aicore_capi_link(test_vlx_probe)
if(TARGET Qt::Core AND TARGET Qt::Gui)
    target_link_libraries(test_vlx_probe PRIVATE Qt::Core Qt::Gui)
elseif(Qt5_FOUND)
    target_link_libraries(test_vlx_probe PRIVATE Qt5::Core Qt5::Gui)
endif()
if(UNIX AND NOT APPLE)
    target_compile_options(test_vlx_probe PRIVATE -fPIC)
    target_link_options(test_vlx_probe PRIVATE -no-pie)
endif()
_aicore_test_common(test_vlx_probe NO_CTEST)

add_executable(test_wevisone_probe wevisone/test_wevisone_probe.cpp)
target_link_libraries(test_wevisone_probe PRIVATE AICore)
_aicore_capi_link(test_wevisone_probe)
if(TARGET Qt::Core AND TARGET Qt::Gui)
    target_link_libraries(test_wevisone_probe PRIVATE Qt::Core Qt::Gui)
elseif(Qt5_FOUND)
    target_link_libraries(test_wevisone_probe PRIVATE Qt5::Core Qt5::Gui)
endif()
if(UNIX AND NOT APPLE)
    target_compile_options(test_wevisone_probe PRIVATE -fPIC)
    target_link_options(test_wevisone_probe PRIVATE -no-pie)
endif()
_aicore_test_common(test_wevisone_probe NO_CTEST)


# Manual parity dump tool (NOT a ctest): writes upstream-compatible LBF3
# per-frame binaries for the compare_lingbot_parity.py A/B against
# lingbot-map-cli --stream-dir. Same compile setup as the capi tests, minus
# aicore_add_registered_test() so the ctest tiers never select a missing binary.
aicore_add_capi_tool(dump_lingbot_frames lingbot/dump_lingbot_frames.cpp)

aicore_add_capi_tool(test_lingbot_reset_freshness
    lingbot/test_lingbot_reset_freshness.cpp)

if(TARGET AICore_test)
    aicore_add_facedetect_whitebox_test(test_facedetect_align)
endif()
aicore_add_capi_test(test_facedetect_embed_capi facedetect LABELS capi;model)
aicore_add_capi_test(test_facedetect_dense_validation facedetect LABELS capi;model;validation)
aicore_add_capi_test(test_facedetect_match_capi facedetect)
aicore_add_capi_test(test_facedetect_contexts_capi facedetect LABELS capi;model)

# Detector-only validation for the pure-detector SCRFD packs (no recognizer
# head, e.g. scrfd_10g_bnkps): real-image detection + run-to-run stability.
# (Upstream registered this through the removed facedetect wrapper; the
# generic aicore_add_capi_test(name dir) call is its post-refactor equivalent —
# explicit set_tests_properties below still carries the LABELS/SKIP/TIMEOUT.)
aicore_add_capi_test(test_facedetect_detect_only facedetect)
set_tests_properties(test_facedetect_detect_only
    PROPERTIES LABELS "capi;model;validation"
               SKIP_RETURN_CODE 77
               TIMEOUT 1800)

# FaceDetect C API contract test (no GGUF assets: ABI, catalog, lifecycle,
# null guards — see tests/facedetect/test_facedetect_capi_contract.cpp).
aicore_add_capi_test(test_facedetect_capi_contract facedetect LABELS capi)

aicore_add_rfdetr_whitebox_test(test_rfdetr_preprocess)
aicore_add_rfdetr_whitebox_test(test_rfdetr_two_stage_mask)
aicore_add_rfdetr_perf_bench()
aicore_add_capi_test(test_rfdetr_capi_contract rfdetr)
aicore_add_capi_test(test_dfine_capi_contract dfine)
aicore_add_capi_test(test_rmbg_capi_contract rmbg)
aicore_add_whitebox_test(test_rmbg_preprocess rmbg)
aicore_add_capi_test(test_rmbg_capi_performance rmbg LABELS capi;model;gpu;performance)
aicore_add_capi_test(test_sam3_capi_contract sam3)

# Cross-catalog default-row contract (see tests/catalog/ header): locks the
# aicore_<task>_model_default_index() declarations and each published
# family's first downloadable row to the visible "(recommended)" marker.
# Fast, no GGUF assets.
aicore_add_capi_test(test_model_catalog_defaults catalog)
aicore_add_capi_test(test_shared_model_catalog catalog)

# Manual real-model acceptance probe for a ggml-version worktree. It is not a
# CTest because it requires a local SAM3 GGUF, a Vulkan-capable GPU, and takes
# several minutes on CPU. See the source header for its exact parity gates.
aicore_add_capi_tool(bench_sam3_backend_acceptance
    sam3/bench_sam3_backend_acceptance.cpp
    INCLUDE_DIRS ${AICORE_TEST_INC})
if(TARGET Qt::Core AND TARGET Qt::Gui)
    target_link_libraries(bench_sam3_backend_acceptance PRIVATE Qt::Core Qt::Gui)
elseif(Qt5_FOUND)
    target_link_libraries(bench_sam3_backend_acceptance PRIVATE Qt5::Core Qt5::Gui)
endif()

# Per-stage CPU/Vulkan divergence locator for the SAM3 ViT encoder. Manual
# diagnostic (needs a local SAM3 GGUF + Vulkan GPU), not a CTest. The internal
# implementation is deliberately compiled into this test-only static library;
# no SAM3 C++ symbol is part of libAICore's production ABI.
# Define SAM3_BUILD but never SAM3_SHARED here: SAM3_API must expand to
# nothing. libAICore intentionally does not export the SAM3 C++ symbols, and
# on MSVC a dllimport-consuming target cannot resolve __imp_?sam3_* against a
# static library (archive members are selected by exact symbol name, so the
# linker never pulls in the member defining the undecorated ?sam3_* symbol).
add_library(AICore_sam3_diagnostics STATIC
    ${AICORE_SAM3_SRC_DIR}/sam3.cpp
    # sam3.cpp calls into common implementations hidden by libAICore's C++
    # visibility. Compile those implementations into the diagnostic archive
    # so its executables do not depend on private shared-library symbols.
    ${AICORE_COMMON_SRC_DIR}/source_math.cpp
    ${AICORE_COMMON_SRC_DIR}/image_resample.cpp
    ${AICORE_COMMON_SRC_DIR}/image_utils.cpp
    ${AICORE_COMMON_SRC_DIR}/capi_utils.cpp
    # sam3.cpp discovers backends via ggml_common::load_backends_once() (same
    # mechanism as every other task), whose implementation calls into the
    # env-bridge TU — it must be part of this archive's closure.
    ${AICORE_BRIDGE_CLOSURE_SOURCES}
    # sam3.cpp holds its backend through aicore::runtime::BackendLease
    # (acquire_backend_lease). libAICore hides all C++ symbols, so the
    # registry TU defining those symbols must be part of this archive's
    # closure too; its ggml_common helpers are header-only and the ggml C
    # API resolves through libAICore's DT_NEEDED ggml library.
    ${AICORE_COMMON_SRC_DIR}/ggml_backend_registry.cpp)
target_include_directories(AICore_sam3_diagnostics PRIVATE
    ${AICORE_TEST_INC} ${AICORE_TEST_INC}/.. ${AICORE_INC_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${AICORE_COMMON_SRC_DIR}
    ${AICORE_TASKS_SRC_DIR} ${AICORE_SAM3_SRC_DIR} ${GGML_INCLUDE_DIRS})
target_compile_definitions(AICore_sam3_diagnostics PRIVATE SAM3_BUILD)
if(NOT MSVC)
    target_compile_options(AICore_sam3_diagnostics PRIVATE -fPIC)
endif()
aicore_apply_compile_definitions(AICore_sam3_diagnostics)
target_link_libraries(AICore_sam3_diagnostics PRIVATE AICore CVCoreLib)
# sam3.cpp calls dladdr() through ggml_backend_utils.hpp.  Because this
# implementation is archived into a static library, the final executable
# must carry the platform's dynamic-loader library explicitly.
target_link_libraries(AICore_sam3_diagnostics PRIVATE ${CMAKE_DL_LIBS})

add_executable(cmp_sam3_vit_stages sam3/cmp_sam3_vit_stages.cpp)
target_link_libraries(cmp_sam3_vit_stages PRIVATE AICore_sam3_diagnostics AICore)
# No SAM3_SHARED: the test TU must see SAM3_API as empty so its sam3.h calls
# resolve directly against the AICore_sam3_diagnostics static library instead
# of dllimport (__imp_) references that no import library provides.
add_executable(cmp_sam3_mask_triage sam3/cmp_sam3_mask_triage.cpp)
target_link_libraries(cmp_sam3_mask_triage PRIVATE AICore_sam3_diagnostics AICore)
set_target_properties(cmp_sam3_mask_triage PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Same grouped runtime dir as cmp_sam3_vit_stages — without this the triage
# probe would land in bin/ root and miss the aicore_tests ggml backend copies.
cloudviewer_set_aicore_test_runtime_layout(cmp_sam3_mask_triage)
if(NOT MSVC)
    target_compile_options(cmp_sam3_vit_stages PRIVATE -Wall -Wextra -fPIC)
    target_link_options(cmp_sam3_vit_stages PRIVATE "-no-pie")
    target_compile_options(cmp_sam3_mask_triage PRIVATE -Wall -Wextra -fPIC)
    target_link_options(cmp_sam3_mask_triage PRIVATE "-no-pie")
endif()
target_include_directories(cmp_sam3_vit_stages PRIVATE ${AICORE_TEST_INC})
target_include_directories(cmp_sam3_vit_stages PRIVATE ${AICORE_TEST_INC}/../src)
aicore_apply_compile_definitions(cmp_sam3_vit_stages)
cloudviewer_set_aicore_test_runtime_layout(cmp_sam3_vit_stages)
aicore_add_capi_test(test_trellis_capi_contract trellis LIBS CVCoreLib)
aicore_add_capi_test(test_instantmesh_capi_contract instantmesh)
target_link_libraries(test_instantmesh_capi_contract PRIVATE Qt::Core Qt::Gui)

add_executable(test_image_png test_image_png.cpp
    ${AICORE_COMMON_SRC_DIR}/image_utils.cpp ${AICORE_COMMON_SRC_DIR}/capi_utils.cpp)
target_include_directories(test_image_png PRIVATE
    ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src ${GGML_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(test_image_png PRIVATE
    ${GGML_DEPENDENCY_TARGET} Qt::Core Qt::Gui Threads::Threads gtest_main)
_aicore_test_common(test_image_png)
set_tests_properties(test_image_png PROPERTIES LABELS "capi;image;export")

# Scheduler needs no backend/weights; this white-box target compiles real Qt-free production sources without ggml.
add_executable(test_instantmesh_scheduler instantmesh/test_instantmesh_scheduler.cpp
    ../src/tasks/instantmesh/scheduler.cpp)
# The converted full-path include style ("tasks/...") needs the src/ root.
target_include_directories(test_instantmesh_scheduler PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
_aicore_test_common(test_instantmesh_scheduler NO_CTEST)
target_link_libraries(test_instantmesh_scheduler PRIVATE Qt::Core gtest)
set(AICORE_INSTANTMESH_SCHEDULER_REFERENCE "${CMAKE_BINARY_DIR}/instantmesh_reference/scheduler"
    CACHE PATH "Transient pinned diffusers scheduler reference directory")
aicore_add_registered_test(NAME test_instantmesh_scheduler COMMAND test_instantmesh_scheduler
    "${AICORE_INSTANTMESH_SCHEDULER_REFERENCE}")
set_tests_properties(test_instantmesh_scheduler PROPERTIES LABELS "instantmesh;numeric;reference;e2e"
    SKIP_RETURN_CODE 77)
if(AICORE_TEST_ENV_EXTRA)
    set_tests_properties(test_instantmesh_scheduler PROPERTIES ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
endif()

# Tests compile real component sources; the single ExternalProject still owns ggml.
add_executable(test_instantmesh_components instantmesh/test_instantmesh_components.cpp
    ../src/tasks/instantmesh/clip_vision.cpp ../src/tasks/instantmesh/vae.cpp
    ../src/tasks/instantmesh/unet.cpp ../src/tasks/instantmesh/gguf_io.cpp
    ../src/tasks/instantmesh/dino.cpp ../src/tasks/instantmesh/lrm_transformer.cpp
    ../src/tasks/instantmesh/synthesizer.cpp
    ${AICORE_COMMON_SRC_DIR}/ggml_backend_registry.cpp
    ${AICORE_BRIDGE_CLOSURE_SOURCES}
    ${AICORE_COMMON_SRC_DIR}/runtime_capi.cpp
    ${AICORE_COMMON_SRC_DIR}/backend_capi.cpp)
target_include_directories(test_instantmesh_components PRIVATE
    ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src ${GGML_INCLUDE_DIRS})
target_link_libraries(test_instantmesh_components PRIVATE
    ${GGML_DEPENDENCY_TARGET} CVCoreLib Qt::Core ${CMAKE_DL_LIBS})
# CLI component/reference probe; Python validates exported tensors.
set_property(TARGET test_instantmesh_components PROPERTY CLOUDVIEWER_TEST_KIND integration)
_aicore_test_common(test_instantmesh_components NO_CTEST)
# ELF section collection isolates real private preprocessing without exporting test-only APIs or linking a second task runtime.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_executable(test_instantmesh_preprocessing instantmesh/test_instantmesh_preprocessing.cpp
        ${AICORE_COMMON_SRC_DIR}/image_utils.cpp ${AICORE_COMMON_SRC_DIR}/capi_utils.cpp)
    target_include_directories(test_instantmesh_preprocessing PRIVATE
        ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src ${GGML_INCLUDE_DIRS})
    target_compile_options(test_instantmesh_preprocessing PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(test_instantmesh_preprocessing PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_instantmesh_preprocessing PRIVATE ${GGML_DEPENDENCY_TARGET} CVCoreLib Qt::Core Qt::Gui ${CMAKE_DL_LIBS} gtest)
    _aicore_test_common(test_instantmesh_preprocessing)
    set_tests_properties(test_instantmesh_preprocessing PROPERTIES LABELS "instantmesh;numeric;preprocess")
    set(AICORE_INSTANTMESH_E2E_REFERENCE "${CMAKE_BINARY_DIR}/reference/full-official-f32-v1/e2e/T"
        CACHE PATH "Transient authenticated independent 75-step diffusion reference directory")
    aicore_add_registered_test(NAME test_instantmesh_noise_reference COMMAND test_instantmesh_preprocessing
        noise-reference "${AICORE_INSTANTMESH_E2E_REFERENCE}")
    set_tests_properties(test_instantmesh_noise_reference PROPERTIES
        LABELS "instantmesh;numeric;reference;e2e" SKIP_RETURN_CODE 77)
    add_dependencies(test_instantmesh_components test_instantmesh_preprocessing)
endif()
# CPU is a distinct matrix row only when the requested device differs.
set(_im_test_backends cpu)
if(NOT AICORE_TEST_DEVICE STREQUAL "cpu")
    list(APPEND _im_test_backends backend)
endif()
foreach(_im_backend IN LISTS _im_test_backends)
    if(_im_backend STREQUAL "cpu")
        set(_im_device cpu)
        set(_im_gpu_label "")
    else()
        set(_im_device "${AICORE_TEST_DEVICE}")
        # The backend row needs a real device lease; like the dino/vae/unet
        # backend rows it belongs to the GPU tier, not the CPU-only CI gate
        # (a GPU-less runner cannot acquire the lease and would hard-fail).
        set(_im_gpu_label ";gpu")
    endif()
    aicore_add_registered_test(NAME test_instantmesh_synthesizer_load_${_im_backend}
        COMMAND test_instantmesh_components synth-load-contract "${_im_device}")
    aicore_add_registered_test(NAME test_instantmesh_synthesizer_layout_${_im_backend}
        COMMAND test_instantmesh_components synth-layout-contract "${_im_device}")
    set_tests_properties(test_instantmesh_synthesizer_load_${_im_backend}
        PROPERTIES LABELS "instantmesh;contract;model-load${_im_gpu_label}" RESOURCE_LOCK gpu)
    set_tests_properties(test_instantmesh_synthesizer_layout_${_im_backend}
        PROPERTIES LABELS "instantmesh;numeric;layout${_im_gpu_label}" RESOURCE_LOCK gpu)
    if(AICORE_TEST_ENV_EXTRA)
        set_tests_properties(test_instantmesh_synthesizer_load_${_im_backend}
            test_instantmesh_synthesizer_layout_${_im_backend}
            PROPERTIES ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
    endif()
endforeach()

# Constant oracles exercise real dino_encode to isolate patch-embedding accuracy independently of model outputs.
add_executable(test_instantmesh_dino_convolution instantmesh/test_instantmesh_dino_convolution.cpp
    ../src/tasks/instantmesh/gguf_io.cpp
    ${AICORE_COMMON_SRC_DIR}/ggml_backend_registry.cpp
    ${AICORE_BRIDGE_CLOSURE_SOURCES})
target_include_directories(test_instantmesh_dino_convolution PRIVATE
    ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src ${GGML_INCLUDE_DIRS})
target_link_libraries(test_instantmesh_dino_convolution PRIVATE
    ${GGML_DEPENDENCY_TARGET} CVCoreLib ${CMAKE_DL_LIBS})
_aicore_test_common(test_instantmesh_dino_convolution NO_CTEST)
foreach(_im_backend IN LISTS _im_test_backends)
    if(_im_backend STREQUAL "cpu")
        set(_im_device cpu)
        set(_im_labels "instantmesh;numeric")
    else()
        set(_im_device "${AICORE_TEST_DEVICE}")
        set(_im_labels "instantmesh;numeric;gpu")
    endif()
    aicore_add_registered_test(NAME test_instantmesh_dino_convolution_${_im_backend}
        COMMAND test_instantmesh_dino_convolution "${_im_device}")
    set_tests_properties(test_instantmesh_dino_convolution_${_im_backend} PROPERTIES
        LABELS "${_im_labels}" RESOURCE_LOCK gpu)
    if(AICORE_TEST_ENV_EXTRA)
        set_tests_properties(test_instantmesh_dino_convolution_${_im_backend} PROPERTIES
            ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
    endif()
endforeach()

# Model-free independent double convolution oracles cover real VAE F32/mixed-im2col paths.
add_executable(test_instantmesh_vae_convolution instantmesh/test_instantmesh_vae_convolution.cpp
    ../src/tasks/instantmesh/gguf_io.cpp
    ${AICORE_COMMON_SRC_DIR}/ggml_backend_registry.cpp
    ${AICORE_BRIDGE_CLOSURE_SOURCES})
target_include_directories(test_instantmesh_vae_convolution PRIVATE
    ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src ${GGML_INCLUDE_DIRS})
target_link_libraries(test_instantmesh_vae_convolution PRIVATE
    ${GGML_DEPENDENCY_TARGET} CVCoreLib ${CMAKE_DL_LIBS})
_aicore_test_common(test_instantmesh_vae_convolution NO_CTEST)
foreach(_im_backend IN LISTS _im_test_backends)
    if(_im_backend STREQUAL "cpu")
        set(_im_device cpu)
        set(_im_labels "instantmesh;numeric")
    else()
        set(_im_device "${AICORE_TEST_DEVICE}")
        set(_im_labels "instantmesh;numeric;gpu")
    endif()
    aicore_add_registered_test(NAME test_instantmesh_vae_convolution_${_im_backend}
        COMMAND test_instantmesh_vae_convolution "${_im_device}")
    set_tests_properties(test_instantmesh_vae_convolution_${_im_backend} PROPERTIES
        LABELS "${_im_labels}" RESOURCE_LOCK gpu)
    if(AICORE_TEST_ENV_EXTRA)
        set_tests_properties(test_instantmesh_vae_convolution_${_im_backend} PROPERTIES
            ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
    endif()
endforeach()
# The same independent convolution oracle compiles real UNet helpers, without copied expectations or a new ggml owner.
add_executable(test_instantmesh_unet_convolution instantmesh/test_instantmesh_vae_convolution.cpp
    ../src/tasks/instantmesh/gguf_io.cpp
    ${AICORE_COMMON_SRC_DIR}/ggml_backend_registry.cpp
    ${AICORE_BRIDGE_CLOSURE_SOURCES})
target_compile_definitions(test_instantmesh_unet_convolution PRIVATE AICORE_TEST_UNET_CONV=1)
target_include_directories(test_instantmesh_unet_convolution PRIVATE
    ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src ${GGML_INCLUDE_DIRS})
target_link_libraries(test_instantmesh_unet_convolution PRIVATE
    ${GGML_DEPENDENCY_TARGET} CVCoreLib ${CMAKE_DL_LIBS})
_aicore_test_common(test_instantmesh_unet_convolution NO_CTEST)
foreach(_im_backend IN LISTS _im_test_backends)
    if(_im_backend STREQUAL "cpu")
        set(_im_device cpu)
        set(_im_labels "instantmesh;numeric")
    else()
        set(_im_device "${AICORE_TEST_DEVICE}")
        set(_im_labels "instantmesh;numeric;gpu")
    endif()
    aicore_add_registered_test(NAME test_instantmesh_unet_convolution_${_im_backend}
        COMMAND test_instantmesh_unet_convolution "${_im_device}")
    set_tests_properties(test_instantmesh_unet_convolution_${_im_backend} PROPERTIES
        LABELS "${_im_labels}" RESOURCE_LOCK gpu)
    if(AICORE_TEST_ENV_EXTRA)
        set_tests_properties(test_instantmesh_unet_convolution_${_im_backend} PROPERTIES
            ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
    endif()
endforeach()
# Manual node-level diagnostics; no asset-dependent default CTest or second validation runner.
add_executable(test_instantmesh_vae_stages instantmesh/test_instantmesh_vae_stages.cpp
    ../src/tasks/instantmesh/gguf_io.cpp
    ${AICORE_COMMON_SRC_DIR}/ggml_backend_registry.cpp
    ${AICORE_BRIDGE_CLOSURE_SOURCES})
target_include_directories(test_instantmesh_vae_stages PRIVATE
    ${AICORE_INC_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../src ${GGML_INCLUDE_DIRS})
target_link_libraries(test_instantmesh_vae_stages PRIVATE
    ${GGML_DEPENDENCY_TARGET} CVCoreLib ${CMAKE_DL_LIBS})
_aicore_test_common(test_instantmesh_vae_stages NO_CTEST)
foreach(_im_vae_stage encode decode)
    aicore_add_registered_test(NAME test_instantmesh_vae_allocation_failure_${_im_vae_stage}
        COMMAND test_instantmesh_vae_stages allocation-failure
        "${AICORE_TEST_ASSET_ROOT}/instantmesh_models/zero123pp_vae_f16.gguf" "${_im_vae_stage}")
    set_tests_properties(test_instantmesh_vae_allocation_failure_${_im_vae_stage} PROPERTIES
        LABELS "instantmesh;contract;model" SKIP_RETURN_CODE 77 ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
endforeach()
foreach(_im_parking_model zero123pp_cond_f32 zero123pp_vae_f16 dino_q8)
    aicore_add_registered_test(NAME test_instantmesh_weights_parking_${_im_parking_model}
        COMMAND test_instantmesh_vae_stages weights-parking "${AICORE_TEST_DEVICE}"
        "${AICORE_TEST_ASSET_ROOT}/instantmesh_models/${_im_parking_model}.gguf")
    set_tests_properties(test_instantmesh_weights_parking_${_im_parking_model} PROPERTIES
        LABELS "instantmesh;contract;model;gpu" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu
        ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
endforeach()
set(AICORE_INSTANTMESH_COMPONENT_REFERENCE "${CMAKE_BINARY_DIR}/instantmesh_reference"
    CACHE PATH "Transient pinned CLIP/VAE/UNet component reference root")
foreach(_im_component clip vae unet)
    if(_im_component STREQUAL "clip")
        set(_im_model zero123pp_cond_f32.gguf)
        set(_im_ref clip_vision)
    elseif(_im_component STREQUAL "vae")
        set(_im_model zero123pp_vae_f32.gguf)
        set(_im_ref vae)
    else()
        set(_im_model zero123pp_unet_f16.gguf)
        set(_im_ref unet)
    endif()
    aicore_add_registered_test(NAME test_instantmesh_${_im_component}_reference COMMAND test_instantmesh_components
        "${_im_component}" "${AICORE_TEST_ASSET_ROOT}/instantmesh_models/${_im_model}"
        "${AICORE_INSTANTMESH_COMPONENT_REFERENCE}/${_im_ref}" "${AICORE_TEST_DEVICE}" 4)
    set_tests_properties(test_instantmesh_${_im_component}_reference PROPERTIES
        LABELS "instantmesh;numeric;reference;model" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
    if(AICORE_TEST_ENV_EXTRA)
        set_tests_properties(test_instantmesh_${_im_component}_reference PROPERTIES
            ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
    endif()
endforeach()
set(AICORE_INSTANTMESH_GEOMETRY_REFERENCE "${CMAKE_BINARY_DIR}/instantmesh_reference/geometry-components-v3"
    CACHE PATH "Transient pinned four-image DINO/LRM reference root")
set(AICORE_INSTANTMESH_GEOMETRY_BASELINE "${CMAKE_BINARY_DIR}/instantmesh_reference/geometry-baseline-authenticated"
    CACHE PATH "Authenticated frozen upstream DINO/LRM output root")
foreach(_im_component dino lrm)
    if(_im_component STREQUAL "dino")
        set(_im_stem dino)
    else()
        set(_im_stem lrm_transformer)
    endif()
    foreach(_im_quant f32 f16 q8)
        aicore_add_registered_test(NAME test_instantmesh_${_im_component}_${_im_quant}_reference COMMAND test_instantmesh_components
            "${_im_component}" "${AICORE_TEST_ASSET_ROOT}/instantmesh_models/${_im_stem}_${_im_quant}.gguf"
            "${AICORE_INSTANTMESH_GEOMETRY_REFERENCE}" "${AICORE_TEST_DEVICE}" 4
            "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/validation_manifest.json" "${AICORE_INSTANTMESH_GEOMETRY_BASELINE}")
        set_tests_properties(test_instantmesh_${_im_component}_${_im_quant}_reference PROPERTIES
            LABELS "instantmesh;numeric;reference;model" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
        if(AICORE_TEST_ENV_EXTRA)
            set_tests_properties(test_instantmesh_${_im_component}_${_im_quant}_reference PROPERTIES ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
        endif()
    endforeach()
endforeach()
set(AICORE_INSTANTMESH_SYNTH_REFERENCE "${CMAKE_BINARY_DIR}/reference/synth-grid8-v1"
    CACHE PATH "Transient pinned four-image Synthesizer reference root")
set(AICORE_INSTANTMESH_SYNTH_BASELINE "${CMAKE_BINARY_DIR}/reference/synth-baseline-grid8-v1"
    CACHE PATH "Authenticated original Synthesizer baseline root")
set(AICORE_INSTANTMESH_WEIGHT_REFERENCE "${CMAKE_BINARY_DIR}/reference/weight-quantization-reference-v1"
    CACHE PATH "Independent correct corner-major same-weight reference root")
foreach(_im_quant f32 f16 q8)
    foreach(_im_backend IN LISTS _im_test_backends)
        if(_im_backend STREQUAL "cpu")
            set(_im_device cpu)
        else()
            set(_im_device "${AICORE_TEST_DEVICE}")
        endif()
        aicore_add_registered_test(NAME test_instantmesh_synth_${_im_quant}_reference_${_im_backend}
            COMMAND test_instantmesh_components synth
                "${AICORE_TEST_ASSET_ROOT}/instantmesh_models/synthesizer_${_im_quant}.gguf"
                "${AICORE_INSTANTMESH_SYNTH_REFERENCE}" "${_im_device}" 4
                "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/validation_manifest.json" "${AICORE_INSTANTMESH_SYNTH_BASELINE}"
                "${AICORE_INSTANTMESH_GEOMETRY_REFERENCE}" "${AICORE_INSTANTMESH_WEIGHT_REFERENCE}")
        set_tests_properties(test_instantmesh_synth_${_im_quant}_reference_${_im_backend}
            PROPERTIES LABELS "instantmesh;numeric;reference;model" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
        if(AICORE_TEST_ENV_EXTRA)
            set_tests_properties(test_instantmesh_synth_${_im_quant}_reference_${_im_backend}
                PROPERTIES ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
        endif()
    endforeach()
endforeach()

add_executable(test_instantmesh_c_header instantmesh/test_instantmesh_c_header.c)
set_target_properties(test_instantmesh_c_header PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED ON LINKER_LANGUAGE CXX)
target_link_libraries(test_instantmesh_c_header PRIVATE AICore)
_aicore_capi_link(test_instantmesh_c_header)
# C compiler/ABI probe intentionally has no C++ testing dependency.
set_property(TARGET test_instantmesh_c_header PROPERTY CLOUDVIEWER_TEST_KIND integration)
_aicore_test_common(test_instantmesh_c_header)
set_tests_properties(test_instantmesh_c_header PROPERTIES LABELS "capi;instantmesh")

add_executable(test_instantmesh_lifecycle instantmesh/test_instantmesh_lifecycle.cpp)
target_link_libraries(test_instantmesh_lifecycle PRIVATE AICore)
_aicore_capi_link(test_instantmesh_lifecycle)
# Model lifecycle executable consumed by end-to-end/reference gates.
set_property(TARGET test_instantmesh_lifecycle PROPERTY CLOUDVIEWER_TEST_KIND integration)
_aicore_test_common(test_instantmesh_lifecycle NO_CTEST)
aicore_add_registered_test(NAME test_instantmesh_lifecycle COMMAND test_instantmesh_lifecycle
    "${AICORE_TEST_ASSET_ROOT}" "${AICORE_TEST_DEVICE}")
set_tests_properties(test_instantmesh_lifecycle PROPERTIES
    LABELS "capi;instantmesh;model;e2e" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
aicore_add_registered_test(NAME test_instantmesh_full_lifecycle COMMAND test_instantmesh_lifecycle
    "${AICORE_TEST_ASSET_ROOT}" "${AICORE_TEST_DEVICE}" full)
aicore_add_registered_test(NAME test_instantmesh_no_cfg_lifecycle COMMAND test_instantmesh_lifecycle
    "${AICORE_TEST_ASSET_ROOT}" "${AICORE_TEST_DEVICE}" full guidance1)
aicore_add_registered_test(NAME test_instantmesh_timing_boundary COMMAND test_instantmesh_lifecycle
    "${AICORE_TEST_ASSET_ROOT}" "${AICORE_TEST_DEVICE}" timing)
foreach(_im_rmbg_quant f32 f16)
    aicore_add_registered_test(NAME test_instantmesh_rmbg_${_im_rmbg_quant} COMMAND test_instantmesh_lifecycle
        "${AICORE_TEST_ASSET_ROOT}" "${AICORE_TEST_DEVICE}" rmbg "rmbg_${_im_rmbg_quant}.gguf")
    set_tests_properties(test_instantmesh_rmbg_${_im_rmbg_quant} PROPERTIES
        LABELS "capi;instantmesh;model;e2e" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
    if(AICORE_TEST_ENV_EXTRA)
        set_tests_properties(test_instantmesh_rmbg_${_im_rmbg_quant} PROPERTIES
            ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
    endif()
endforeach()
set_tests_properties(test_instantmesh_full_lifecycle test_instantmesh_no_cfg_lifecycle
    test_instantmesh_timing_boundary PROPERTIES
    LABELS "capi;instantmesh;model;e2e" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu
    # The CPU full diffusion pipeline runs ~300 s on a desktop core; the
    # contract stage's --timeout 300 hang guard otherwise flakes this test
    # under -j4 contention. Same heavy-test override as facedetect_detect_only.
    TIMEOUT 1800)
if(AICORE_TEST_ENV_EXTRA)
    set_tests_properties(test_instantmesh_lifecycle test_instantmesh_full_lifecycle
        test_instantmesh_no_cfg_lifecycle test_instantmesh_timing_boundary
        PROPERTIES ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
endif()

# SAM 3D C API contract test (model-free) plus the real-asset acceptance
# probe consumed by the aicore-validate-all runner.
aicore_add_capi_test(test_sam3d_capi_contract sam3d)
aicore_add_capi_test(test_sam3d_scene_assemble sam3d LIBS gtest_main)

aicore_add_capi_tool(bench_sam3d_backend_acceptance
    sam3d/bench_sam3d_backend_acceptance.cpp
    INCLUDE_DIRS ${AICORE_TEST_INC})

# White-box stage-bisect probe: runs cmd_e2e from a fixed condition/noise
# directory (upstream sam3d-cli --conditions-out layout) so output
# divergence versus the upstream reference is attributable to kernel
# execution. Static white-box link keeps cmd_e2e private.
if(TARGET AICore_test)
    add_executable(sam3d_stage_bisect sam3d/sam3d_stage_bisect.cpp)
    target_link_libraries(sam3d_stage_bisect PRIVATE AICore_test)
    target_include_directories(sam3d_stage_bisect PRIVATE
        ${AICORE_TEST_INC}
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/sam3d)
    aicore_apply_compile_definitions(sam3d_stage_bisect)
    cloudviewer_set_aicore_test_runtime_layout(sam3d_stage_bisect)

    # White-box mesh-decoder graph-build probe: measures GraphContext pool
    # sizing for the sparse mesh decoder without running the SS/SLat flow.
    add_executable(sam3d_mesh_graph_probe sam3d/sam3d_mesh_graph_probe.cpp)
    target_link_libraries(sam3d_mesh_graph_probe PRIVATE AICore_test)
    target_include_directories(sam3d_mesh_graph_probe PRIVATE
        ${AICORE_TEST_INC}
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/sam3d)
    aicore_apply_compile_definitions(sam3d_mesh_graph_probe)
    cloudviewer_set_aicore_test_runtime_layout(sam3d_mesh_graph_probe)
endif()


# YOLO C API performance benchmark (upstream ultralytics-ggml bench matrix
# counterpart; see tests/yolo/test_yolo_capi_performance.cpp header for the
# timing contract). Skips (77) without AICORE_TEST_YOLO_* assets.
function(aicore_add_yolo_capi_test name)
    cmake_parse_arguments(YCT "" "" "LIBS;LABELS" ${ARGN})
    set(_aicore_yolo_args)
    if(WIN32)
        # dirent.h is POSIX-only; 3rdparty/dirent provides the MSVC shim
        # (test_yolo_capi_performance.cpp includes <dirent/dirent.h> there).
        list(APPEND _aicore_yolo_args LIBS 3rdparty_dirent)
    endif()
    if(YCT_LIBS)
        list(APPEND _aicore_yolo_args LIBS ${YCT_LIBS})
    endif()
    if(YCT_LABELS)
        list(APPEND _aicore_yolo_args LABELS ${YCT_LABELS})
    endif()
    aicore_add_capi_test(${name} yolo ${_aicore_yolo_args})
endfunction()

aicore_add_yolo_capi_test(test_yolo_capi_performance LABELS capi;model;gpu;performance)
aicore_add_yolo_capi_test(test_yolo_text_model_validation LABELS capi;model;validation;performance)

# TEMPORARY probe for reproducing the yoloe/seg visualization issues
# (delete after diagnosis).
aicore_add_capi_tool(yolo_prompt_probe yolo/yolo_prompt_probe.cpp
    INCLUDE_DIRS ${AICORE_TEST_INC})
if(TARGET Qt::Core AND TARGET Qt::Gui)
    target_link_libraries(yolo_prompt_probe PRIVATE Qt::Core Qt::Gui)
elseif(Qt5_FOUND)
    target_link_libraries(yolo_prompt_probe PRIVATE Qt5::Core Qt5::Gui)
endif()

# YOLO device-parity test (CPU vs GPU numeric gates on real GGUF assets;
# see tests/yolo/test_yolo_capi_parity.cpp for the gate table). Skips (77)
# without AICORE_TEST_YOLO_* assets or a GPU backend.
aicore_add_yolo_capi_test(test_yolo_capi_parity LABELS capi;model;gpu)

# Per-call vocabulary switching on a resident world detector (the reload-
# avoidance contract). Skips (77) without AICORE_TEST_YOLO_* assets.
aicore_add_yolo_capi_test(test_yolo_with_classes LABELS capi;model)

# Full same-model/same-input matrix: CPU/CUDA/Vulkan latency plus CPU-vs-GPU
# numeric parity for every YOLO task and f32/f16/q8_0. Missing assets skip;
# partial assets or a missing requested backend fail with an explicit report.
if(Python3_EXECUTABLE)
    aicore_add_registered_test(NAME test_yolo_model_matrix
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/yolo/run_yolo_model_matrix.py
            --benchmark $<TARGET_FILE:test_yolo_capi_performance>
            --parity $<TARGET_FILE:test_yolo_capi_parity>
            --report ${CMAKE_BINARY_DIR}/Testing/yolo_model_matrix.json)
    set_tests_properties(test_yolo_model_matrix PROPERTIES
        SKIP_RETURN_CODE 77
        LABELS "matrix;performance;parity;aicore-yolo-matrix")
    add_custom_target(aicore-yolo-model-matrix
        COMMAND "${CMAKE_COMMAND}" -DBUILD_DIR=${CMAKE_BINARY_DIR}
            -DCONFIG=$<CONFIG> -DGROUP=aicore-yolo-matrix
            -P "${CMAKE_SOURCE_DIR}/tests/Run.cmake"
        USES_TERMINAL VERBATIM)
endif()

# Stateful tracking is a model-free public task shared by plugins and wheels.
aicore_add_yolo_capi_test(test_tracking_capi_contract LABELS "capi;tracking")

# YOLO C API contract test (no GGUF assets: ABI, options, catalog, null
# guards, model-free error paths — see tests/yolo/test_yolo_capi_contract.cpp).
aicore_add_yolo_capi_test(test_yolo_capi_contract LABELS capi)

# ---------------------------------------------------------------------------
# OpenPCDet (LiDAR 3D detection) — see tests/openpcdet/bench_openpcdet_perf.cpp
# for the manual real-asset perf/accuracy probe.
# ---------------------------------------------------------------------------
aicore_add_capi_test(test_openpcdet_capi_contract openpcdet)

# Option C deterministic focal sparse-conv gates
# (see src/tasks/openpcdet/DETERMINISTIC_FOCAL_DESIGN.md section 4, gate 1): the CUDA
# kernel and the CPU std::fma core must be BYTE-identical, the ggml mul_mat
# control within 2e-6, and det_expf within 2e-6 of a double exp. Labels "gpu"
# only when CUDA is enabled (the GPU leg is the point); the CPU-only build
# keeps the ggml-control + det_expf gates in the fast tier.
if(AICore_CUDA_ENABLED)
    aicore_add_whitebox_test(test_openpcdet_det_sparse_conv openpcdet
        LABELS "whitebox;gpu")
else()
    aicore_add_whitebox_test(test_openpcdet_det_sparse_conv openpcdet
        LABELS "whitebox")
endif()

# Manual perf/accuracy probe (needs a local GGUF + a KITTI-format .bin sweep;
# invoked by the validation runner with pinned assets).
add_executable(bench_openpcdet_perf openpcdet/bench_openpcdet_perf.cpp)
target_link_libraries(bench_openpcdet_perf PRIVATE AICore)
_aicore_capi_link(bench_openpcdet_perf)
_aicore_test_common(bench_openpcdet_perf NO_CTEST)

# YOLOE visual-prompt (SAVPE) model-tier test (needs a savpe-converted
# yoloe GGUF + prompt image; skips with 77 without
# AICORE_TEST_YOLO_SAVPE_* assets — see test_yolo_capi_savpe.cpp).
aicore_add_yolo_capi_test(test_yolo_capi_savpe LABELS capi;model)

# YOLO geometry whitebox test (no GGUF assets: mask unscale / letterbox
# inverse mapping — see tests/yolo/test_yolo_unscale_masks.cpp).
function(aicore_add_yolo_whitebox_test name)
    set(_labels whitebox)
    if(ARGC GREATER 1)
        set(_labels "whitebox;${ARGV1}")
    endif()
    aicore_add_whitebox_test(${name} yolo LABELS ${_labels})
endfunction()

aicore_add_yolo_whitebox_test(test_yolo_unscale_masks)
aicore_add_yolo_whitebox_test(test_yolo_f32_convolution)
aicore_add_yolo_whitebox_test(test_yolo_mask_upsample)
aicore_add_yolo_capi_test(test_yolo_mask_upsample_capi)

# Whitebox op-level bisection tool for world-family device-parity failures
# (model/env-gated; see tests/yolo/test_yolo_world_optrace.cpp).
function(aicore_add_yolo_optrace_test name)
    aicore_add_yolo_whitebox_test(${name} gpu)
endfunction()
aicore_add_yolo_optrace_test(test_yolo_world_optrace)

# ReID algebraic diagnostic (white-box bisection): feed an exact CHW tensor
# (saved from the PyTorch baseline) and dump the SAME graph run's logits and
# embedding, so the numpy side can check logits == W @ embed + b and pin the
# first divergent node. Manual tool, NOT a ctest: it needs a CHW binary on
# the side, and it links the whitebox library, which only exists with
# AICore_BUILD_WHITEBOX_TESTS=ON (without the guard the unconditional target
# would compile without Qt include dirs / link a nonexistent -lAICore_test
# on GUI builds like macOS CI).
#   reid_diag --gguf <file> --chw <f32.bin> [--device cuda] [--dump <prefix>]
if(TARGET AICore_test)
    add_executable(reid_diag ${CMAKE_CURRENT_SOURCE_DIR}/../tools/reid_diag.cpp)
    # The diag tool includes the converted "tasks/..." headers directly.
    target_include_directories(reid_diag PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(reid_diag PRIVATE AICore_test)
    if(NOT MSVC)
        target_compile_options(reid_diag PRIVATE -fPIC)
        target_link_options(reid_diag PRIVATE "-no-pie")
    endif()
    _aicore_test_common(reid_diag NO_CTEST)
endif()

aicore_add_registered_test(
    NAME test_aicore_public_headers
    COMMAND ${CMAKE_COMMAND}
            -DAICORE_PUBLIC_INCLUDE_DIR=${AICORE_INC_DIR}/aicore
            -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CheckPublicHeaders.cmake
)
set_tests_properties(test_aicore_public_headers PROPERTIES LABELS "capi")

function(aicore_configure_model_test_assets)
    if(NOT AICORE_TEST_ASSET_ROOT)
        return()
    endif()
    set(_root "${AICORE_TEST_ASSET_ROOT}")
    set(_env
        "${AICORE_TEST_ENV_EXTRA}"
        "AICORE_TEST_DEVICE=${AICORE_TEST_DEVICE}"
        "AICORE_TEST_DEPTH_GGUF=${_root}/da3_models/depth-anything-base-q4_k.gguf"
        "AICORE_TEST_DEPTH_IMAGE=${_root}/lightglue_test_images/sacre_coeur1.jpg"
        "AICORE_TEST_GAUSSIAN_GGUF=${_root}/freesplatter_models/freesplatter-scene-q8_0.gguf"
        "AICORE_TEST_GAUSSIAN_IMAGE_0=${_root}/lightglue_test_images/sacre_coeur1.jpg"
        "AICORE_TEST_GAUSSIAN_IMAGE_1=${_root}/lightglue_test_images/sacre_coeur2.jpg"
        # qLightGlue runs the ALIKED extractor and LightGlue matcher at the
        # SAME quantization the user selected, so the q8_0 matcher pairs with
        # the q8_0 extractor (the current GUI end-to-end baseline).
        "AICORE_TEST_ALIKED_GGUF=${_root}/lightglue_models/aliked-n16rot-q8_0.gguf"
        "AICORE_TEST_ALIKED_IMAGE=${_root}/lightglue_test_images/sacre_coeur1.jpg"
        "AICORE_TEST_LIGHTGLUE_GGUF=${_root}/lightglue_models/aliked-lightglue-q8_0.gguf"
        "AICORE_TEST_LIGHTGLUE_IMAGE0=${_root}/lightglue_test_images/sacre_coeur1.jpg"
        "AICORE_TEST_LIGHTGLUE_IMAGE1=${_root}/lightglue_test_images/sacre_coeur2.jpg"
        "AICORE_TEST_DEEPLSD_GGUF=${_root}/deeplsd_models/deeplsd_md-q8_0.gguf"
        "AICORE_TEST_DEEPLSD_IMAGE=${_root}/lightglue_test_images/sacre_coeur1.jpg"
        "AICORE_TEST_FACEDETECT_GGUF=${_root}/facedetect_models/buffalo_l.gguf"
        # friends1 is the fixture with stable 5-point landmarks. A cropped
        # single-face image is not suitable for this alignment contract.
        "AICORE_TEST_FACEDETECT_IMAGE=${_root}/friends_faces/query/friends1.jpg"
        "AICORE_TEST_FACEDETECT_DEVICE=${AICORE_TEST_DEVICE}"
        "AICORE_TEST_RFDETR_GGUF=${_root}/rfdetr_models/rfdetr-base-f16.gguf"
        "AICORE_TEST_RMBG_GGUF=${_root}/rmbg_models/rmbg_q8_corrected.gguf"
        "AICORE_TEST_GKD_IMAGE=${_root}/objects_detection_data/images/bus.jpg"
        "AICORE_TEST_TABLE_GGUF=${_root}/ocr_models/slanet-plus-table-f32.gguf"
        "AICORE_TEST_OCR_DET_GGUF=${_root}/ocr_models/ppocr-det-ch-f32.gguf"
        "AICORE_TEST_OCR_REC_GGUF=${_root}/ocr_models/ppocr-rec-ch-f32.gguf"
        "AICORE_TEST_OCR_LAYOUT_GGUF=${_root}/ocr_models/pplcnet-layout-f32.gguf"
        "AICORE_TEST_TABLE_IMAGE=${_root}/ppocr_testdata/test_files/table.jpg"
        "AICORE_TEST_TABLE_PAGE=${_root}/ppocr_testdata/layout/table_page_1.png")
    # The GKD model is a ~483 MB download that is not part of the base fixture
    # set. Without auto-download, only advertise it once it is actually cached:
    # an env var pointing at a missing file defeats the test's own `return 77`
    # missing-asset guard and turns a cache miss into a red gate.
    if(AICORE_TEST_AUTO_DOWNLOAD OR
       EXISTS "${_root}/gkd_models/gkd_fullset-q4_K.gguf")
        list(APPEND _env "AICORE_TEST_GKD_GGUF=${_root}/gkd_models/gkd_fullset-q4_K.gguf")
    endif()
    # Attribute GGUFs are unpublished local recipes (see README) and the
    # independent reference JSON is kept by run_attribute_pulc_probe.py
    # --keep-reference. Advertise a family only once both files are cached so
    # the e2e row skips (77) on a cache miss instead of failing.
    if(EXISTS "${_root}/objects_detection_data/images/bus.jpg")
        list(APPEND _env
            "AICORE_TEST_ATTRIBUTE_IMAGE=${_root}/objects_detection_data/images/bus.jpg")
    endif()
    foreach(_family person vehicle)
        if(EXISTS "${_root}/attribute_models/pulc-${_family}-f32.gguf" AND
           EXISTS "${_root}/attribute_models/pulc-${_family}-reference.json")
            string(TOUPPER "${_family}" _FAMILY)
            list(APPEND _env
                "AICORE_TEST_ATTRIBUTE_${_FAMILY}_GGUF=${_root}/attribute_models/pulc-${_family}-f32.gguf"
                "AICORE_TEST_ATTRIBUTE_${_FAMILY}_REFERENCE=${_root}/attribute_models/pulc-${_family}-reference.json")
        endif()
    endforeach()
    if(AICORE_TEST_AUTO_DOWNLOAD)
        # This fixture is only selected by asset-dependent CTests. It is not a
        # build dependency, so compiling ACloudViewer cannot trigger I/O.
        if(NOT Python3_EXECUTABLE)
            message(FATAL_ERROR
                "AICORE_TEST_AUTO_DOWNLOAD requires a Python3 interpreter")
        endif()
        aicore_add_registered_test(
            NAME aicore_fetch_test_assets
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/fetch_test_assets.py
                    --build ${CMAKE_BINARY_DIR}
                    --assets ${AICORE_TEST_ASSET_ROOT}
                    --catalog-binary $<TARGET_FILE:test_catalog_dump_urls>)
        set_tests_properties(aicore_fetch_test_assets PROPERTIES
            FIXTURES_SETUP aicore_model_assets
            LABELS "asset")
    endif()
    foreach(_test
            test_depth_capi_load
            test_depth_capi_backend_parity
            test_gaussian_capi_load
            test_aliked_capi_parity
            test_aliked_e2e_smoke
            test_lightglue_aliked_e2e
            test_deeplsd_capi_load
            test_facedetect_embed_capi
            test_facedetect_contexts_capi
            test_rmbg_capi_performance
            test_gkd_capi_load
            test_multi_view_recon_capi_load
            test_table_capi_e2e
            test_ocr_capi_e2e
            test_attribute_capi_e2e)
        if(TEST ${_test})
            set_tests_properties(${_test} PROPERTIES ENVIRONMENT "${_env}")
            if(AICORE_TEST_AUTO_DOWNLOAD)
                set_tests_properties(${_test} PROPERTIES
                    FIXTURES_REQUIRED aicore_model_assets)
            endif()
        endif()
    endforeach()

    # Other model C APIs accept one concrete device. ALIKED's parity runner
    # alone understands "all", which means one CPU reference against each
    # available GPU, so keep that selector isolated from the shared test env.
    foreach(_test test_aliked_capi_parity)
        if(TEST ${_test})
            set_tests_properties(${_test} PROPERTIES
                ENVIRONMENT "${_env};AICORE_TEST_DEVICE=${AICORE_ALIKED_PARITY_DEVICE}")
        endif()
    endforeach()

    # OCR interpreter parity probes: full rec/det graphs against the numpy
    # PaddlePaddle-semantics fixtures (regenerated by
    # scripts/gen_ocr_fixtures.py; see the manifest accuracy_gate prose for
    # the measured tolerance rationale). The probe exits 77 when the
    # fixtures or the f32 models have not been fetched into the asset root.
    aicore_add_registered_test(
        NAME probe_ocr_rec
        COMMAND $<TARGET_FILE:test_ocr_runtime>
                ${_root}/ocr_fixtures
                ${_root}/ocr_models/ppocr-rec-ch-f32.gguf
                rec
                ${AICORE_TEST_DEVICE}
                -1 -
                0.01)
    set_tests_properties(probe_ocr_rec PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 1800
        LABELS "capi;model;ocr"
        ENVIRONMENT "${_env}")
    aicore_add_registered_test(
        NAME probe_ocr_det
        COMMAND $<TARGET_FILE:test_ocr_runtime>
                ${_root}/ocr_fixtures
                ${_root}/ocr_models/ppocr-det-ch-f32.gguf
                det
                ${AICORE_TEST_DEVICE}
                -1 -
                0.01)
    set_tests_properties(probe_ocr_det PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 1800
        LABELS "capi;model;ocr"
        ENVIRONMENT "${_env}")
    aicore_add_registered_test(
        NAME probe_ocr_rec_en
        COMMAND $<TARGET_FILE:test_ocr_runtime>
                ${_root}/ocr_fixtures
                ${_root}/ocr_models/ppocr-rec-en-f32.gguf
                rec
                ${AICORE_TEST_DEVICE}
                -1 -
                0.01)
    set_tests_properties(probe_ocr_rec_en PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 1800
        LABELS "capi;model;ocr"
        ENVIRONMENT "${_env}")
    # Layout heads (PicoDet CDLA) against the official Paddle inference
    # fixtures; fetches are contiguous and the fixtures may be Fortran order.
    aicore_add_registered_test(
        NAME probe_ocr_layout
        COMMAND $<TARGET_FILE:test_ocr_runtime>
                ${_root}/ocr_fixtures
                ${_root}/ocr_models/pplcnet-layout-f32.gguf
                layout
                ${AICORE_TEST_DEVICE}
                -1 -
                0.02)
    # SLANet_plus structure probs/loc on three official table crops
    # (table_fixtures.json); token argmax must match the fixture exactly.
    aicore_add_registered_test(
        NAME probe_table
        COMMAND $<TARGET_FILE:test_table_runtime>
                ${_root}/ocr_fixtures
                ${_root}/ocr_models/slanet-plus-table-f32.gguf
                ${AICORE_TEST_DEVICE}
                0.01 0.005)
    set_tests_properties(probe_ocr_layout probe_table PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 1800
        LABELS "capi;model;ocr"
        ENVIRONMENT "${_env}")
    if(AICORE_TEST_AUTO_DOWNLOAD)
        set_tests_properties(probe_ocr_rec probe_ocr_det probe_ocr_rec_en
            probe_ocr_layout probe_table
            PROPERTIES FIXTURES_REQUIRED aicore_model_assets)
    endif()

    # Do not let the small q8 extractor hide behind the GUI f16 baseline.
    # It is a separately supported C API model and must meet the same strict
    # CPU/GPU parity gate whenever model tests are explicitly enabled.
    if(TEST test_aliked_capi_parity)
        aicore_add_registered_test(
            NAME test_aliked_capi_cpu_stability
            COMMAND $<TARGET_FILE:test_aliked_capi_parity>
                    ${_root}/lightglue_models/aliked-n16rot-f16.gguf
                    ${_root}/lightglue_test_images/sacre_coeur1.jpg
                    1024 1024)
        set_tests_properties(test_aliked_capi_cpu_stability PROPERTIES
            SKIP_RETURN_CODE 77
            LABELS "capi;model;cpu;stability;f16"
            ENVIRONMENT "${_env};AICORE_TEST_DEVICE=cpu")
        if(AICORE_TEST_AUTO_DOWNLOAD)
            set_tests_properties(test_aliked_capi_cpu_stability PROPERTIES
                FIXTURES_REQUIRED aicore_model_assets)
        endif()

        aicore_add_registered_test(
            NAME test_aliked_capi_parity_512
            COMMAND $<TARGET_FILE:test_aliked_capi_parity>
                    ${_root}/lightglue_models/aliked-n16rot-f16.gguf
                    ${_root}/lightglue_test_images/sacre_coeur1.jpg
                    1024 512)
        set_tests_properties(test_aliked_capi_parity_512 PROPERTIES
            SKIP_RETURN_CODE 77
            LABELS "capi;model;gpu;parity;f16"
            ENVIRONMENT "${_env};AICORE_TEST_DEVICE=${AICORE_ALIKED_PARITY_DEVICE}")
        if(AICORE_TEST_AUTO_DOWNLOAD)
            set_tests_properties(test_aliked_capi_parity_512 PROPERTIES
                FIXTURES_REQUIRED aicore_model_assets)
        endif()

        aicore_add_registered_test(
            NAME test_aliked_capi_parity_q8
            COMMAND $<TARGET_FILE:test_aliked_capi_parity>
                    ${_root}/lightglue_models/aliked-n16rot-q8_0.gguf
                    ${_root}/lightglue_test_images/sacre_coeur1.jpg
                    1024 1024)
        set_tests_properties(test_aliked_capi_parity_q8 PROPERTIES
            SKIP_RETURN_CODE 77
            LABELS "capi;model;gpu;parity;q8"
            ENVIRONMENT "${_env};AICORE_TEST_DEVICE=${AICORE_ALIKED_PARITY_DEVICE}")
        if(AICORE_TEST_AUTO_DOWNLOAD)
            set_tests_properties(test_aliked_capi_parity_q8 PROPERTIES
                FIXTURES_REQUIRED aicore_model_assets)
        endif()
    endif()
endfunction()

aicore_configure_model_test_assets()

# --- ABI hygiene: no da_capi_* / fs_capi_* in exported symbols ---
if(UNIX AND NOT APPLE)
    aicore_add_registered_test(
        NAME test_no_legacy_symbols
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_no_legacy_symbols.sh
                $<TARGET_FILE:AICore> ${AICORE_INC_DIR}/aicore
    )
    set_tests_properties(test_no_legacy_symbols PROPERTIES LABELS "capi")
endif()

# --- Env hygiene: getenv/setenv only in the sanctioned bridge ---
# POSIX-only guard: this is a bash static scan (grep/find/sort). macOS and
# Linux run it fine, but Windows has no .sh launcher (CTest BAD_COMMAND),
# so register it only on non-Windows platforms.
if(NOT WIN32)
    aicore_add_registered_test(
        NAME test_no_env_getenv
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_no_env_getenv.sh
                ${CMAKE_CURRENT_SOURCE_DIR}/../src
    )
    set_tests_properties(test_no_env_getenv PROPERTIES LABELS "capi")
endif()

# Compatibility target: execution policy belongs to root tests/Run.cmake.
add_custom_target(aicore-contract-tests
    COMMAND "${CMAKE_COMMAND}" -DBUILD_DIR=${CMAKE_BINARY_DIR}
        -DCONFIG=$<CONFIG> -DGROUP=aicore-contract
        -P "${CMAKE_SOURCE_DIR}/tests/Run.cmake"
    USES_TERMINAL VERBATIM)


# --- Catalog vs release asset consistency (network; CI only) ---------------
# The catalog can be self-consistent while individual entries 404 on the
# release (historical rmbg_q4_K.gguf regression). Dump every catalog URL and
# HEAD-check it against GitHub/Hugging Face so drift fails the build instead
# of the user's first download. Host throttling (HTTP 429/5xx, e.g. Hugging
# Face anonymous rate limits on shared CI runners) is retried by the checker
# and reported as SKIPPED when persistent — it is transient, not drift. Kept
# out of the "capi" label so offline/contract runs stay network-free.
add_executable(test_catalog_dump_urls catalog_dump_urls.cpp)
target_link_libraries(test_catalog_dump_urls PRIVATE AICore)
# CLI catalog exporter consumed by Python reference/asset gates.
set_property(TARGET test_catalog_dump_urls PROPERTY CLOUDVIEWER_TEST_KIND integration)
_aicore_capi_link(test_catalog_dump_urls)
_aicore_test_common(test_catalog_dump_urls)
add_dependencies(test_instantmesh_capi_contract test_catalog_dump_urls)
aicore_add_registered_test(NAME test_instantmesh_catalog_consistency COMMAND test_instantmesh_capi_contract
    --gtest_filter=InstantMeshCapi.CatalogDigestScope
    "$<TARGET_FILE:test_catalog_dump_urls>")
set_tests_properties(test_instantmesh_catalog_consistency PROPERTIES LABELS "capi;instantmesh;catalog"
    ENVIRONMENT "${AICORE_TEST_ENV_EXTRA}")
if(NOT MSVC)
    target_compile_options(test_catalog_dump_urls PRIVATE -fPIC)
    target_link_options(test_catalog_dump_urls PRIVATE "-no-pie")
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_EXECUTABLE AND NOT CMAKE_CROSSCOMPILING)
    # Runtime ABI/device discovery is registered here, including its library
    # prerequisite, instead of being dispatched separately by Docker.
    aicore_add_registered_test(NAME test_packaged_aicore_runtime
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/util/check_aicore_runtime.py $<TARGET_FILE:AICore>)
    set_tests_properties(test_packaged_aicore_runtime PROPERTIES LABELS "capi;runtime")
    # The checker spawns test_catalog_dump_urls directly, so propagate the
    # configure-time Qt runtime (same rationale as AICORE_TEST_ENV_EXTRA and
    # the validation runner below): on a mixed Qt stack the spawned binary
    # would otherwise resolve a system Qt and fail on versioned operator
    # delete (exit 127).
    aicore_add_registered_test(
        NAME test_catalog_remote_assets
        COMMAND ${CMAKE_COMMAND} -E env ${AICORE_TEST_ENV_EXTRA}
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/check_catalog_assets.py
                $<TARGET_FILE:test_catalog_dump_urls>)
    set_tests_properties(test_catalog_remote_assets PROPERTIES
        LABELS "catalog-remote;network" TIMEOUT 600)
endif()

# Preserve existing command names as thin forwarders into the common runner.
foreach(tier fast model)
    add_custom_target(aicore-${tier}-tests
        COMMAND "${CMAKE_COMMAND}" -DBUILD_DIR=${CMAKE_BINARY_DIR}
            -DCONFIG=$<CONFIG> -DGROUP=aicore-${tier}
            -P "${CMAKE_SOURCE_DIR}/tests/Run.cmake"
        USES_TERMINAL VERBATIM)
endforeach()

# Complete real-model/task regression gate. The runner discovers every model,
# executes task-specific probes serially, and rejects missing coverage.
if(Python3_EXECUTABLE AND NOT CMAKE_CROSSCOMPILING)
    set(_aicore_validation_targets
        test_tagging_probe
        test_llm_probe
        test_relation_probe
        test_depth_capi_load
        test_gaussian_capi_load
        test_aliked_capi_parity
        test_lightglue_model_validation
        test_deeplsd_capi_load
        test_facedetect_embed_capi
        test_facedetect_dense_validation
        bench_rfdetr_perf
        test_rmbg_capi_performance
        bench_sam3_backend_acceptance
        test_gkd_capi_load
        test_multi_view_recon_capi_load
        test_multi_view_recon_upstream_frames
test_multi_view_recon_upstream_images
        test_lingbot_capi_load
        test_reid_capi_load
        test_yolo_capi_performance
        test_yolo_text_model_validation
        test_yolo_capi_parity)
    list(APPEND _aicore_validation_targets bench_sam3d_backend_acceptance
        test_instantmesh_components test_instantmesh_scheduler)
    # bench_rfdetr_perf is only generated when the whitebox library exists
    # (AICore_BUILD_WHITEBOX_TESTS); drop it from the dependency list
    # otherwise so the gate is still runnable from a plain build.
    if(NOT TARGET AICore_test)
        list(REMOVE_ITEM _aicore_validation_targets bench_rfdetr_perf)
    endif()
    # The validation runner launches C API executables directly.  Propagate the
    # Qt runtime selected at configure time so it cannot accidentally resolve a
    # compatible-but-older system Qt at test time.
    set(_aicore_validation_runtime_env)
    foreach(_aicore_qt_core_target Qt6::Core Qt5::Core)
        if(TARGET ${_aicore_qt_core_target})
            list(APPEND _aicore_validation_runtime_env
                 "AICORE_QT_LIBRARY_DIR=$<TARGET_FILE_DIR:${_aicore_qt_core_target}>")
            # Keep a scalar hint: CTest owns loader-path ordering, and the
            # runner prepares the native subprocess environments. Replacing
            # that path here can load a distro libpython into a pyenv Python.
            break()
        endif()
    endforeach()
    # Same rationale as AICORE_TEST_ENV_EXTRA: the runner spawns probe
    # processes directly, and a dlopen'ed libggml-cuda.so needs the toolkit
    # runtime directory or CUDA silently disappears in those probes too.
    if(DEFINED _aicore_cuda_lib_dir)
        list(APPEND _aicore_validation_runtime_env
             "AICORE_CUDA_LIBRARY_DIR=${_aicore_cuda_lib_dir}")
    endif()
    # External truth programs for {reference:NAME} manifest rows, e.g.
    # "multi_view_recon_ggml=/path/to/<reference checkout>". Rows whose
    # reference is not configured are reported skipped, which fails the gate.
    set(AICORE_VALIDATION_REFERENCES "" CACHE STRING
        "Semicolon list of NAME=PATH upstream references for aicore-validate-all")
    set(_aicore_validation_reference_args)
    foreach(_aicore_reference IN LISTS AICORE_VALIDATION_REFERENCES)
        list(APPEND _aicore_validation_reference_args --reference "${_aicore_reference}")
    endforeach()
    add_custom_target(aicore-validate-all
        COMMAND ${CMAKE_COMMAND} -E env
                "AICORE_BUILD_CONFIG=$<CONFIG>"
                ${_aicore_validation_runtime_env}
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/validate_all.py
                --build ${CMAKE_BINARY_DIR}
                --assets ${AICORE_TEST_ASSET_ROOT}
                --backend ${AICORE_TEST_DEVICE}
                --tasks ${_aicore_enabled_tasks_csv}
                --timeout 14400
                ${_aicore_validation_reference_args}
                --output ${CMAKE_BINARY_DIR}/Testing/aicore_validation.json
        DEPENDS test_catalog_dump_urls ${_aicore_validation_targets}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Running AICore model/task regression matrix (manifest-declared "
                "light tier; use validate_all.py --full for the complete matrix)"
        USES_TERMINAL
        VERBATIM)

    aicore_add_registered_test(NAME test_capi_coverage_audit
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/common/test_capi_coverage_audit.py)
    set_tests_properties(test_capi_coverage_audit PROPERTIES LABELS "fast;validation")

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        aicore_add_registered_test(NAME test_aicore_linux_cuda_bundle
            COMMAND ${Python3_EXECUTABLE} -m pytest -q
                ${CMAKE_SOURCE_DIR}/agent-integration/tests/test_bundle_cuda_runtime.py)
        set_tests_properties(test_aicore_linux_cuda_bundle PROPERTIES
            LABELS "fast;validation;packaging" TIMEOUT 120)
        aicore_add_registered_test(NAME test_aicore_linux_wheel_bundle
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/scripts/platforms/linux/test_pack_ubuntu.py)
        set_tests_properties(test_aicore_linux_wheel_bundle PROPERTIES
            LABELS "fast;validation;packaging" TIMEOUT 120)
    endif()

    aicore_add_registered_test(NAME test_aicore_validation_runner
        COMMAND ${CMAKE_COMMAND} -E env
                "AICORE_BUILD_CONFIG=$<CONFIG>"
                "AICORE_LIBRARY=$<TARGET_FILE:AICore>"
                ${_aicore_validation_runtime_env}
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_validate_all.py)
    set_tests_properties(test_aicore_validation_runner PROPERTIES
        LABELS "fast;validation")

    aicore_add_registered_test(NAME test_aicore_runtime_environment
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_runtime_environment.py)
    set_tests_properties(test_aicore_runtime_environment PROPERTIES
        LABELS "fast;validation")

    aicore_add_registered_test(NAME test_yolo_parity_launcher
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/yolo/test_run_upstream_parity.py)
    set_tests_properties(test_yolo_parity_launcher PROPERTIES
        LABELS "fast;validation;yolo")

    aicore_add_registered_test(NAME test_upstream_inventory
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test_upstream_inventory.py)
    set_tests_properties(test_upstream_inventory PROPERTIES
        LABELS "fast;validation;upstream" TIMEOUT 120)

    aicore_add_registered_test(NAME test_instantmesh_reference_contract BUILD_TARGETS test_instantmesh_scheduler COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/instantmesh/test_instantmesh_references.py)
    set_tests_properties(test_instantmesh_reference_contract PROPERTIES
        LABELS "instantmesh;reference;validation" SKIP_RETURN_CODE 77
        ENVIRONMENT "${AICORE_TEST_ENV_EXTRA};AICORE_TEST_SCHEDULER_BINARY=$<TARGET_FILE:test_instantmesh_scheduler>;AICORE_TEST_SCHEDULER_REFERENCE=${AICORE_INSTANTMESH_SCHEDULER_REFERENCE}")
    # Real binaries consumed by Python subprocesses also enter the automatically derived tier build closure.
    if(TARGET test_instantmesh_preprocessing)
        aicore_add_registered_test(NAME test_instantmesh_preprocess_reference_contract BUILD_TARGETS test_instantmesh_preprocessing COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/instantmesh/test_instantmesh_references.py --preprocess)
        set_tests_properties(test_instantmesh_preprocess_reference_contract PROPERTIES
            LABELS "instantmesh;reference;validation"
            ENVIRONMENT "${AICORE_TEST_ENV_EXTRA};AICORE_TEST_PREPROCESS_BINARY=$<TARGET_FILE:test_instantmesh_preprocessing>")
    endif()
    aicore_add_registered_test(NAME test_instantmesh_component_reference_contract BUILD_TARGETS test_instantmesh_components COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/instantmesh/test_instantmesh_references.py --components)
    set_tests_properties(test_instantmesh_component_reference_contract PROPERTIES
        LABELS "instantmesh;reference;validation" SKIP_RETURN_CODE 77
        ENVIRONMENT "${AICORE_TEST_ENV_EXTRA};AICORE_TEST_COMPONENTS_BINARY=$<TARGET_FILE:test_instantmesh_components>;AICORE_TEST_COMPONENT_REFERENCE=${AICORE_INSTANTMESH_COMPONENT_REFERENCE}")

    aicore_add_registered_test(NAME test_instantmesh_geometry_reference_contract BUILD_TARGETS test_instantmesh_components COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/instantmesh/test_instantmesh_references.py --geometry)
    set_tests_properties(test_instantmesh_geometry_reference_contract PROPERTIES
        LABELS "instantmesh;reference;validation" SKIP_RETURN_CODE 77
        ENVIRONMENT "${AICORE_TEST_ENV_EXTRA};AICORE_TEST_COMPONENTS_BINARY=$<TARGET_FILE:test_instantmesh_components>;AICORE_TEST_GEOMETRY_REFERENCE=${AICORE_INSTANTMESH_GEOMETRY_REFERENCE};AICORE_TEST_GEOMETRY_BASELINE=${AICORE_INSTANTMESH_GEOMETRY_BASELINE}")
aicore_add_registered_test(NAME test_instantmesh_synth_reference_contract BUILD_TARGETS test_instantmesh_components COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/instantmesh/test_instantmesh_references.py --synth)
set_tests_properties(test_instantmesh_synth_reference_contract PROPERTIES
        LABELS "instantmesh;reference;validation" SKIP_RETURN_CODE 77
        ENVIRONMENT "${AICORE_TEST_ENV_EXTRA};AICORE_TEST_COMPONENTS_BINARY=$<TARGET_FILE:test_instantmesh_components>;AICORE_TEST_SYNTH_REFERENCE=${AICORE_INSTANTMESH_SYNTH_REFERENCE};AICORE_TEST_SYNTH_BASELINE=${AICORE_INSTANTMESH_SYNTH_BASELINE};AICORE_TEST_WEIGHT_REFERENCE=${AICORE_INSTANTMESH_WEIGHT_REFERENCE};AICORE_TEST_GEOMETRY_REFERENCE=${AICORE_INSTANTMESH_GEOMETRY_REFERENCE}")

    aicore_add_registered_test(NAME test_attribute_probe_contract
        COMMAND ${CMAKE_COMMAND} -E env ${_aicore_validation_runtime_env}
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/attribute/test_attribute_probe_contract.py
                --library $<TARGET_FILE:AICore>)
    set_tests_properties(test_attribute_probe_contract PROPERTIES LABELS "model;attribute;validation" TIMEOUT 120)

    aicore_add_registered_test(NAME test_tagging_timing_audit
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tagging/test_upstream_metrics_probe.py)
    set_tests_properties(test_tagging_timing_audit PROPERTIES
        LABELS "fast;validation")

    aicore_add_registered_test(NAME test_relation_upstream_audit
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/relation/test_upstream_probe.py)
    set_tests_properties(test_relation_upstream_audit PROPERTIES
        LABELS "fast;validation")

    aicore_add_registered_test(NAME test_relation_accuracy_gate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/relation/test_accuracy.py)
    set_tests_properties(test_relation_accuracy_gate PROPERTIES
        LABELS "fast;validation")

    aicore_add_registered_test(NAME test_relation_dependency_closure
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/relation/test_dependency_closure.py
                --root ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_relation_dependency_closure PROPERTIES
        LABELS "fast;validation")
    aicore_add_registered_test(NAME test_multi_view_recon_upstream_parity_runner
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_run_multi_view_recon_upstream_parity.py)
    set_tests_properties(test_multi_view_recon_upstream_parity_runner PROPERTIES
        LABELS "fast;validation" SKIP_RETURN_CODE 77)

    aicore_add_registered_test(NAME test_querysplat_comparator_contract
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/querysplat/test_compare_upstream_bins.py)
    set_tests_properties(test_querysplat_comparator_contract PROPERTIES
        LABELS "fast;querysplat;validation")

    aicore_add_registered_test(NAME test_deeplsd_reference_contract
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_deeplsd_reference.py)
    set_tests_properties(test_deeplsd_reference_contract PROPERTIES
        LABELS "fast;deeplsd;validation")

    aicore_add_registered_test(NAME test_aliked_reference_contract
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_aliked_reference.py)
    set_tests_properties(test_aliked_reference_contract PROPERTIES
        LABELS "fast;aliked;validation")

    aicore_add_registered_test(NAME test_lightglue_reference_contract
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_lightglue_reference.py)
    set_tests_properties(test_lightglue_reference_contract PROPERTIES
        LABELS "fast;lightglue;validation")

    aicore_add_registered_test(NAME test_ocr_gt_eval
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_ocr_gt_eval.py)
    set_tests_properties(test_ocr_gt_eval PROPERTIES
        LABELS "fast;validation;ocr")

    aicore_add_registered_test(NAME test_ocr_layout_gt_eval
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_layout_gt_eval.py)
    set_tests_properties(test_ocr_layout_gt_eval PROPERTIES
        LABELS "fast;validation;ocr" SKIP_RETURN_CODE 77)

    aicore_add_registered_test(NAME test_ocr_paddle_stored_weights
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../tools/test_export_paddle_ocr_stored_weights.py)
    set_tests_properties(test_ocr_paddle_stored_weights PROPERTIES
        LABELS "fast;validation;ocr")

    aicore_add_registered_test(NAME test_ocr_probability_gate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_ocr_onnx_probe.py)
    aicore_add_registered_test(NAME test_ocr_gpu_measurement_audit
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_gpu_audit.py)
    aicore_add_registered_test(NAME test_ocr_paddle_page_reference
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_ocr_paddle_pipeline.py)
    aicore_add_registered_test(NAME test_ocr_paddle_graph_reference
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_ocr_paddle_probe.py)
    aicore_add_registered_test(NAME test_ocr_paddle_layout_reference
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_ocr_paddle_layout_probe.py)
    aicore_add_registered_test(NAME test_ocr_paddle_reference_device
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_paddle_reference_device.py)
    aicore_add_registered_test(NAME test_table_paddle_graph_reference
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_table_paddle_probe.py)
    aicore_add_registered_test(NAME test_table_capi_measurement
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_table_capi_probe.py)
    # Hermetic sibling tests discovered by the script-level consumer audit:
    # same stdlib-only shape as the rows above, so they run in every env.
    aicore_add_registered_test(NAME test_ocr_text_compare
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_compare_ocr_text.py)
    aicore_add_registered_test(NAME test_ocr_thread_protocol
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_ocr_thread_counts.py)
    aicore_add_registered_test(NAME test_paddle_source_models
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_paddle_source_models.py)
    set_tests_properties(test_ocr_probability_gate test_ocr_gpu_measurement_audit
        test_ocr_paddle_page_reference test_ocr_paddle_graph_reference
        test_ocr_paddle_layout_reference test_table_paddle_graph_reference
        test_ocr_paddle_reference_device test_table_capi_measurement
        test_ocr_text_compare test_ocr_thread_protocol test_paddle_source_models
        PROPERTIES LABELS "fast;validation;ocr")
    # The paddle-reference rows import the opencv-dependent runner chain;
    # hosts without cv2 skip honestly instead of failing.
    set_tests_properties(test_ocr_paddle_graph_reference
        test_ocr_paddle_layout_reference test_table_paddle_graph_reference
        test_table_capi_measurement test_ocr_thread_protocol
        test_ocr_paddle_page_reference
        PROPERTIES SKIP_RETURN_CODE 77)

    aicore_add_registered_test(NAME test_aicore_plugin_boundaries
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/check_plugin_aicore_boundaries.py
                --root ${CMAKE_SOURCE_DIR}
                --strict)
    set_tests_properties(test_aicore_plugin_boundaries PROPERTIES
        LABELS "fast;validation")

    aicore_add_registered_test(NAME test_aicore_plugin_boundary_scanner
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/test_check_plugin_aicore_boundaries.py)
    set_tests_properties(test_aicore_plugin_boundary_scanner PROPERTIES
        LABELS "fast;validation")
endif()

# Tier labels and build closures are finalized by root tests/.

foreach(unit test_instantmesh_dino_convolution test_instantmesh_vae_convolution
        test_instantmesh_unet_convolution test_instantmesh_vae_stages)
    if(TARGET ${unit})
        target_link_libraries(${unit} PRIVATE gtest)
    endif()
endforeach()
# Manual Metal op parity probe (im2col_3d f32/f16 + sam3d_sparse_scatter_mean,
# CPU reference vs Metal bit-exact). Needs the real models? No - synthetic
# tensors; run from the repo root so libggml-metal.so resolves from
# build_app/bin.
aicore_add_capi_tool(test_metal_op_parity metal/test_metal_op_parity.cpp
    INCLUDE_DIRS ${GGML_INCLUDE_DIRS})

# Diagnostic exporters belong beside the private implementation they exercise.
# Their Python consumers use the stable target names, not plugin-private headers.
if(TARGET AICore_test)
    foreach(tool glb_parity_dump colmap_parity_dump)
        add_executable(${tool} depth/whitebox/${tool}.cpp)
        target_link_libraries(${tool} PRIVATE AICore_test)
        target_include_directories(${tool} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../src/tasks/depth")
        cloudviewer_set_bin_runtime_output_directory(${tool})
    endforeach()
endif()
