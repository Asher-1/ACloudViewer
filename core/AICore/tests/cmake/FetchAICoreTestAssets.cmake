# Download the small, fixed AICore functional fixture set on developer and
# self-hosted GPU machines. GitHub-hosted CI disables this option by default.

function(_aicore_fetch_asset root relative url minimum_bytes)
    set(destination "${root}/${relative}")
    if(EXISTS "${destination}")
        file(SIZE "${destination}" existing_size)
        if(existing_size GREATER_EQUAL minimum_bytes)
            return()
        endif()
        file(REMOVE "${destination}")
    endif()
    get_filename_component(destination_dir "${destination}" DIRECTORY)
    file(MAKE_DIRECTORY "${destination_dir}")
    set(partial "${destination}.part")
    message(STATUS "AICore tests: downloading ${relative}")
    file(DOWNLOAD "${url}" "${partial}" STATUS status SHOW_PROGRESS
         TLS_VERIFY ON)
    list(GET status 0 result)
    list(GET status 1 detail)
    if(NOT result EQUAL 0)
        file(REMOVE "${partial}")
        message(WARNING "AICore tests: could not download ${relative}: ${detail}")
        return()
    endif()
    file(SIZE "${partial}" downloaded_size)
    if(downloaded_size LESS minimum_bytes)
        file(REMOVE "${partial}")
        message(WARNING "AICore tests: ${relative} is unexpectedly small")
        return()
    endif()
    file(RENAME "${partial}" "${destination}")
endfunction()

function(aicore_fetch_test_assets root)
    if(NOT root)
        message(WARNING "AICore tests: no asset root; model tests will skip")
        return()
    endif()
    set(base "https://github.com/Asher-1/cloudViewer_downloads/releases/download")
    _aicore_fetch_asset("${root}" "da3_models/depth-anything-base-q4_k.gguf"
        "${base}/DA3/depth-anything-base-q4_k.gguf" 90000000)
    _aicore_fetch_asset("${root}" "freesplatter_models/freesplatter-scene-q8_0.gguf"
        "${base}/3dgs/freesplatter-scene-q8_0.gguf" 300000000)
    _aicore_fetch_asset("${root}" "lightglue_models/aliked-n16rot-f32.gguf"
        "${base}/LightGlue/aliked-n16rot-f32.gguf" 2000000)
    _aicore_fetch_asset("${root}" "lightglue_models/aliked-lightglue-q8_0.gguf"
        "${base}/LightGlue/aliked-lightglue-q8_0.gguf" 10000000)
    _aicore_fetch_asset("${root}" "deeplsd_models/deeplsd_md-q8_0.gguf"
        "${base}/DeepLSD/deeplsd_md-q8_0.gguf" 8000000)
    # GKD models are published on Hugging Face, not the GitHub release feed
    # (see gkd_model_catalog.cpp). q4_K is the smallest fullset variant the
    # load contract test consumes.
    _aicore_fetch_asset("${root}" "gkd_models/gkd_fullset-q4_K.gguf"
        "https://huggingface.co/Asher-1/GKD_GGUF/resolve/main/gkd_fullset-q4_K.gguf" 500000000)
    _aicore_fetch_asset("${root}" "facedetect_models/buffalo_l.gguf"
        "${base}/qFaceDetect/buffalo_l.gguf" 150000000)

    # OCR parity fixtures + f32 models (qOCR / qAnyLabeling). The fixture
    # npy pairs are the pinned PaddlePaddle reference inputs/outputs the
    # interpreter probe compares against; they live in the asset cache,
    # not in the source tree.
    _aicore_fetch_asset("${root}" "ocr_models/ppocr-rec-ch-f32.gguf"
        "${base}/PP-OCR/ppocr-rec-ch-f32.gguf" 10000000)
    _aicore_fetch_asset("${root}" "ocr_models/ppocr-det-ch-f32.gguf"
        "${base}/PP-OCR/ppocr-det-ch-f32.gguf" 4000000)
    _aicore_fetch_asset("${root}" "ocr_models/pplcnet-layout-f32.gguf"
        "${base}/PP-OCR/pplcnet-layout-f32.gguf" 4000000)
    _aicore_fetch_asset("${root}" "ocr_models/slanet-plus-table-f32.gguf"
        "${base}/PP-OCR/slanet-plus-table-f32.gguf" 7000000)
    # Probe anchors live in their own release so the model releases
    # carry GGUF weights (and the test-data zip) only. The minimum size is
    # per file class: the table decoder outputs and the JSON references are
    # only kilobytes.
    # The det/rec pairs are the real-image fixtures (export_ocr_fixture.py),
    # published as <stem>_page_*.npy and stored under the probe's stable
    # <stem>_*.npy names; their index is the sentinel that retires a cached
    # synthetic pair of the same name.
    if(NOT EXISTS "${root}/ocr_fixtures/ocr_page_fixtures.json")
        foreach(stem IN ITEMS det_ch rec_ch rec_en)
            file(REMOVE "${root}/ocr_fixtures/${stem}_input.npy"
                        "${root}/ocr_fixtures/${stem}_reference.npy")
        endforeach()
    endif()
    foreach(stem IN ITEMS det_ch rec_ch rec_en)
        foreach(kind IN ITEMS input reference)
            _aicore_fetch_asset("${root}" "ocr_fixtures/${stem}_${kind}.npy"
                "${base}/ocr-fixtures/${stem}_page_${kind}.npy" 10000)
        endforeach()
    endforeach()
    _aicore_fetch_asset("${root}" "ocr_fixtures/ocr_page_fixtures.json"
        "${base}/ocr-fixtures/ocr_page_fixtures.json" 512)
    foreach(asset IN ITEMS layout_input.npy table_0_input.npy table_1_input.npy
            table_2_input.npy)
        _aicore_fetch_asset("${root}" "ocr_fixtures/${asset}"
            "${base}/ocr-fixtures/${asset}" 100000)
    endforeach()
    foreach(asset IN ITEMS layout_head0.npy layout_head1.npy
            layout_head2.npy layout_head3.npy layout_head4.npy
            layout_head5.npy layout_head6.npy layout_head7.npy
            table_0_probs.npy table_0_loc.npy table_1_probs.npy
            table_1_loc.npy table_2_probs.npy table_2_loc.npy
            table_fixtures.json layout_regions.json)
        _aicore_fetch_asset("${root}" "ocr_fixtures/${asset}"
            "${base}/ocr-fixtures/${asset}" 512)
    endforeach()

    # PaddleOCR test images + table GT (test_files/table.jpg, layout/ pages,
    # tables/ real crops, table_rec/ val split) used by the table e2e test and
    # the validation manifest; MANIFEST.txt pins every member. The sentinel is
    # the newest member so an older extraction is refreshed.
    set(ppocr_zip "${root}/ppocr_testdata.zip")
    if(NOT EXISTS "${root}/ppocr_testdata/tables/table_recognition_v2.jpg")
        file(REMOVE "${ppocr_zip}")
        _aicore_fetch_asset("${root}" "ppocr_testdata.zip"
            "${base}/PP-OCR/ppocr_testdata.zip" 1000000)
        if(EXISTS "${ppocr_zip}")
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E tar xf "${ppocr_zip}"
                WORKING_DIRECTORY "${root}"
                RESULT_VARIABLE extract_result
                ERROR_VARIABLE extract_error)
            if(NOT extract_result EQUAL 0)
                message(WARNING "AICore tests: could not extract ppocr_testdata.zip: ${extract_error}")
            endif()
        endif()
    endif()

    set(lightglue_assets
        "sacre_coeur1.jpg"
        "sacre_coeur2.jpg")
    foreach(asset IN LISTS lightglue_assets)
        _aicore_fetch_asset("${root}" "lightglue_test_images/${asset}"
            "https://raw.githubusercontent.com/cvg/LightGlue/main/assets/${asset}"
            100000)
    endforeach()

    set(faces_zip "${root}/friends_faces.zip")
    if(NOT EXISTS "${root}/friends_faces/query/friends1.jpg")
        _aicore_fetch_asset("${root}" "friends_faces.zip"
            "${base}/qFaceDetect/friends_faces.zip" 100000)
        if(EXISTS "${faces_zip}")
            execute_process(
                # Do not request gzip decompression: this fixture is a ZIP
                # archive and CMake's archive reader handles it on all hosts.
                COMMAND "${CMAKE_COMMAND}" -E tar xvf "${faces_zip}"
                WORKING_DIRECTORY "${root}"
                RESULT_VARIABLE extract_result
                ERROR_VARIABLE extract_error)
            if(NOT extract_result EQUAL 0)
                message(WARNING "AICore tests: could not extract friends_faces.zip: ${extract_error}")
            endif()
        endif()
    endif()
endfunction()

if(DEFINED AICORE_TEST_ASSET_ROOT AND NOT AICORE_TEST_ASSET_ROOT STREQUAL "")
    aicore_fetch_test_assets("${AICORE_TEST_ASSET_ROOT}")
endif()
