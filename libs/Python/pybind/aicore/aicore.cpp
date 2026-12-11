// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "pybind/aicore/aicore.h"

#include "pybind/aicore/aliked/aliked.h"
#include "pybind/aicore/anycalib/any_calib.h"
#include "pybind/aicore/assets/assets.h"
#include "pybind/aicore/attribute/attribute.h"
#include "pybind/aicore/common/detection_result.h"
#include "pybind/aicore/common/embedding_result.h"
#include "pybind/aicore/common/feature_result.h"
#include "pybind/aicore/common/image_result.h"
#include "pybind/aicore/common/mesh_result.h"
#include "pybind/aicore/common/multi_view_result.h"
#include "pybind/aicore/common/referring_result.h"
#include "pybind/aicore/common/runtime.h"
#include "pybind/aicore/common/timing.h"
#include "pybind/aicore/deeplsd/deep_lsd.h"
#include "pybind/aicore/depth/depth.h"
#include "pybind/aicore/dfine/dfine.h"
#include "pybind/aicore/facedetect/face.h"
#include "pybind/aicore/florence2/vision_language.h"
#include "pybind/aicore/gaussian/gaussian.h"
#include "pybind/aicore/gkd/gkd.h"
#include "pybind/aicore/grounding/grounding.h"
#include "pybind/aicore/instantmesh/instant_mesh.h"
#include "pybind/aicore/lightglue/light_glue.h"
#include "pybind/aicore/lingbot/lingbot.h"
#include "pybind/aicore/llm/llm.h"
#include "pybind/aicore/loma/loma.h"
#include "pybind/aicore/multi_view_recon/multi_view_recon.h"
#include "pybind/aicore/ocr/ocr.h"
#include "pybind/aicore/openpcdet/open_pc_det.h"
#include "pybind/aicore/querysplat/query_splat.h"
#include "pybind/aicore/reid/reid.h"
#include "pybind/aicore/relation/relation.h"
#include "pybind/aicore/rfdetr/rfdetr.h"
#include "pybind/aicore/rmbg/rmbg.h"
#include "pybind/aicore/sam3/sam.h"
#include "pybind/aicore/sam3d/sam3_d.h"
#include "pybind/aicore/table/table.h"
#include "pybind/aicore/tagging/tagging.h"
#include "pybind/aicore/tracking/tracking.h"
#include "pybind/aicore/trellis/trellis.h"
#include "pybind/aicore/vlx_seek/vlx_seek.h"
#include "pybind/aicore/wevisone/we_vis_one.h"
#include "pybind/aicore/yolo/yolo.h"

namespace cloudViewer {

void pybind_aicore(pybind11::module& m) {
    auto ai = m.def_submodule("aicore", "AICore model and inference APIs.");
    pybind_aicore_common_Runtime(ai);
    pybind_aicore_assets_Assets(ai, m);
    pybind_aicore_common_Timing(ai);
    pybind_aicore_common_ImageResult(ai);
    pybind_aicore_common_DetectionResult(ai);
    pybind_aicore_common_FeatureResult(ai);
    pybind_aicore_common_EmbeddingResult(ai);
    pybind_aicore_common_MultiViewResult(ai);
    pybind_aicore_common_ReferringResult(ai);
    pybind_aicore_common_MeshResult(ai);
    pybind_aicore_deeplsd_DeepLsd(ai);
    pybind_aicore_dfine_Dfine(ai);
    pybind_aicore_rfdetr_Rfdetr(ai);
    pybind_aicore_aliked_Aliked(ai);
    pybind_aicore_lightglue_LightGlue(ai);
    pybind_aicore_reid_Reid(ai);
    pybind_aicore_tracking_Tracking(ai);
    pybind_aicore_tagging_Tagging(ai);
    pybind_aicore_llm_Llm(ai);
    pybind_aicore_depth_Depth(ai);
    pybind_aicore_rmbg_Rmbg(ai);
    pybind_aicore_yolo_Yolo(ai);
    pybind_aicore_anycalib_AnyCalib(ai);
    pybind_aicore_gaussian_Gaussian(ai);
    pybind_aicore_openpcdet_OpenPCDet(ai);
    pybind_aicore_attribute_Attribute(ai);
    pybind_aicore_facedetect_Face(ai);
    pybind_aicore_ocr_Ocr(ai);
    pybind_aicore_table_Table(ai);
    pybind_aicore_gkd_Gkd(ai);
    pybind_aicore_florence2_VisionLanguage(ai);
    pybind_aicore_grounding_Grounding(ai);
    pybind_aicore_multi_view_recon_MultiViewRecon(ai);
    pybind_aicore_querysplat_QuerySplat(ai);
    pybind_aicore_loma_Loma(ai);
    pybind_aicore_relation_Relation(ai);
    pybind_aicore_vlx_seek_VlxSeek(ai);
    pybind_aicore_wevisone_WeVisOne(ai);
    pybind_aicore_lingbot_Lingbot(ai);
    pybind_aicore_instantmesh_InstantMesh(ai);
    pybind_aicore_trellis_Trellis(ai);
    pybind_aicore_sam3d_Sam3D(ai);
    pybind_aicore_sam3_Sam(ai);
}

}  // namespace cloudViewer
