#pragma once

#include "common/data_root_util.hpp"

namespace aicore {

inline std::string depth_model_cache_dir() {
    return extract_model_dir("da3_models");
}

inline std::string gaussian_model_cache_dir() {
    return extract_model_dir("freesplatter_models");
}

inline std::string lightglue_model_cache_dir() {
    return extract_model_dir("lightglue_models");
}

inline std::string deeplsd_model_cache_dir() {
    return extract_model_dir("deeplsd_models");
}

inline std::string aliked_model_cache_dir() {
    // ALIKED extractor models share the same cache as LightGlue matcher models.
    return extract_model_dir("lightglue_models");
}

inline std::string facedetect_model_cache_dir() {
    return extract_model_dir("facedetect_models");
}

inline std::string rfdetr_model_cache_dir() {
    return extract_model_dir("rfdetr_models");
}

inline std::string dfine_model_cache_dir() {
    return extract_model_dir("dfine_models");
}

inline std::string rmbg_model_cache_dir() {
    return extract_model_dir("rmbg_models");
}

inline std::string ocr_model_cache_dir() {
    return extract_model_dir("ocr_models");
}

inline std::string yolo_model_cache_dir() {
    return extract_model_dir("yolo_models");
}

inline std::string openpcdet_model_cache_dir() {
    return extract_model_dir("openpcdet_models");
}

inline std::string trellis_model_cache_dir() {
    return extract_model_dir("trellis_models");
}

inline std::string instantmesh_model_cache_dir() {
    return extract_model_dir("instantmesh_models");
}

inline std::string vlx_seek_model_cache_dir() {
    return extract_model_dir("vlx_seek_models");
}

inline std::string wevisone_model_cache_dir() {
    return extract_model_dir("wevisone_models");
}

inline std::string sam3_model_cache_dir() {
    return extract_model_dir("sam3_models");
}
inline std::string loma_model_cache_dir() {
    return extract_model_dir("loma_models");
}
inline std::string lingbot_model_cache_dir() {
    return extract_model_dir("lingbot_models");
}

inline std::string gkd_model_cache_dir() {
    return extract_model_dir("gkd_models");
}

inline std::string multi_view_recon_model_cache_dir() {
    // Renamed from map_anything_models. An existing legacy cache keeps
    // resolving so the rename never forces a multi-GB re-download (QuerySplat
    // resolves its shared VGGT-Omega encoder through this same owner).
    return extract_model_dir_with_legacy("multi_view_recon_models",
                                         "map_anything_models");
}

inline std::string querysplat_model_cache_dir() {
    return extract_model_dir("querysplat_models");
}

inline std::string anycalib_model_cache_dir() {
    return extract_model_dir("anycalib_models");
}

}  // namespace aicore
