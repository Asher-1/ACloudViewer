// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE GGUF catalog. S is published in the D-FINE-GGUF release of
// Asher-1/cloudViewer_downloads; M/L/X use local deterministic conversions
// of the pinned upstream exports until publication acceptance. The strings
// are static-storage literals, so the entry pointers stay valid forever and
// need no lifetime management.

#include <cstring>

#include "aicore/dfine_capi.h"

namespace {

const char kDownloadBase[] =
        "https://github.com/Asher-1/cloudViewer_downloads/releases/download/"
        "D-FINE-GGUF/";

const aicore_dfine_model_entry kModels[] = {
        {
                "dfine_s_obj2coco.gguf",
                "https://github.com/Asher-1/cloudViewer_downloads/releases/"
                "download/D-FINE-GGUF/dfine_s_obj2coco.gguf",
                "D-FINE-S (COCO-80)",
                "(recommended) F32 — full precision reference",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_m_obj2coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_m_obj2coco.gguf",
                "D-FINE-M (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_l_obj2coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_l_obj2coco.gguf",
                "D-FINE-L (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_x_obj2coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_x_obj2coco.gguf",
                "D-FINE-X (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE)",
                0.40f,
                0,
        },
        {
                "dfine_seg_n_coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_seg_n_coco.gguf",
                "D-FINE-Seg-N (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE-seg)",
                0.50f,
                1,
        },
        {
                "dfine_seg_s_coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_seg_s_coco.gguf",
                "D-FINE-Seg-S (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE-seg)",
                0.50f,
                1,
        },

        {
                "dfine_seg_m_coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_seg_m_coco.gguf",
                "D-FINE-Seg-M (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE-seg)",
                0.50f,
                1,
        },

        {
                "dfine_seg_l_coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_seg_l_coco.gguf",
                "D-FINE-Seg-L (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE-seg)",
                0.50f,
                1,
        },

        {
                "dfine_seg_x_coco.gguf",
                "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                "dfine_models/dfine_seg_x_coco.gguf",
                "D-FINE-Seg-X (COCO-80)",
                "F32 — local conversion",
                "Apache-2.0 (D-FINE-seg)",
                0.50f,
                1,
        },

        {"rtdetrv2s-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/rtdetrv2s-source-f32.gguf",
         "RT-DETRv2-S (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (RT-DETR)", 0.45f, 0},
        {"rtdetrv2m-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/rtdetrv2m-source-f32.gguf",
         "RT-DETRv2-M (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (RT-DETR)", 0.45f, 0},
        {"rtdetrv2m7x-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/rtdetrv2m7x-source-f32.gguf",
         "RT-DETRv2-M7X (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (RT-DETR)", 0.45f, 0},
        {"rtdetrv2l-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/rtdetrv2l-source-f32.gguf",
         "RT-DETRv2-L (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (RT-DETR)", 0.45f, 0},
        {"rtdetrv2x-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/rtdetrv2x-source-f32.gguf",
         "RT-DETRv2-X (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (RT-DETR)", 0.45f, 0},

        {"deimv2_hgnetv2_n_coco-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/deimv2_hgnetv2_n_coco-source-f32.gguf",
         "DEIMv2-N (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "DEIMv2 License (non-commercial)", 0.40f, 0},
        {"deimv2_dinov3_s_coco-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/deimv2_dinov3_s_coco-source-f32.gguf",
         "DEIMv2-S (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "DEIMv2 License (non-commercial); DINOv3 License", 0.40f, 0},
        {"deimv2_dinov3_m_coco-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/deimv2_dinov3_m_coco-source-f32.gguf",
         "DEIMv2-M (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "DEIMv2 License (non-commercial); DINOv3 License", 0.40f, 0},

        {"damo_yolo_t-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/damo_yolo_t-source-f32.gguf",
         "DAMO-YOLO-T (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (DAMO-YOLO)", 0.25f, 0},
        {"damo_yolo_s-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/damo_yolo_s-source-f32.gguf",
         "DAMO-YOLO-S (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (DAMO-YOLO)", 0.25f, 0},
        {"damo_yolo_m-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/damo_yolo_m-source-f32.gguf",
         "DAMO-YOLO-M (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (DAMO-YOLO)", 0.25f, 0},
        {"damo_yolo_l-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/damo_yolo_l-source-f32.gguf",
         "DAMO-YOLO-L (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "Apache-2.0 (DAMO-YOLO)", 0.25f, 0},
        {"rtdetr_l-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/rtdetr_l-source-f32.gguf",
         "RT-DETR-L (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "AGPL-3.0 (Ultralytics)", 0.45f, 0},
        {"rtdetr_x-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
         "dfine_models/rtdetr_x-source-f32.gguf",
         "RT-DETR-X (COCO-80)",
         "F32 - local source conversion; acceptance pending",
         "AGPL-3.0 (Ultralytics)", 0.45f, 0},
        {"rtdetr_r50-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "832d14445627a223324666ff8431b97428ff2e8f/"
         "dfine_models/rtdetr_r50-source-f32.gguf",
         "RT-DETR ResNet50 (COCO-80)", "F32 - original Paddle checkpoint",
         "Apache-2.0 (PaddleDetection)", 0.25f, 0},
        {"yolox_s-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "832d14445627a223324666ff8431b97428ff2e8f/"
         "dfine_models/yolox_s-source-f32.gguf",
         "YOLOX-S (COCO-80)",
         "F32 - original YOLOX checkpoint; backend acceptance pending",
         "Apache-2.0 (YOLOX)", 0.25f, 0},
        {"yolo_nas_s-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "cdbd61af50552f67923c11dd4924c73a92915b25/"
         "dfine_models/yolo_nas_s-source-f32.gguf",
         "YOLO-NAS-S (COCO-80)", "F32 - local conversion",
         "Deci YOLO-NAS License (non-commercial)", 0.25f, 0},
        {"yolo_nas_m-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "cdbd61af50552f67923c11dd4924c73a92915b25/"
         "dfine_models/yolo_nas_m-source-f32.gguf",
         "YOLO-NAS-M (COCO-80)", "F32 - local conversion",
         "Deci YOLO-NAS License (non-commercial)", 0.25f, 0},
        {"yolo_nas_l-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "cdbd61af50552f67923c11dd4924c73a92915b25/"
         "dfine_models/yolo_nas_l-source-f32.gguf",
         "YOLO-NAS-L (COCO-80)", "F32 - local conversion",
         "Deci YOLO-NAS License (non-commercial)", 0.25f, 0},
        {"rio_detr_l_diorr-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_l_diorr-source-f32.gguf",
         "RT-DETRv2-OBB-L (DIOR-R)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_l_dota_1_ss-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_l_dota_1_ss-source-f32.gguf",
         "RT-DETRv2-OBB-L (DOTA-v1.0)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_m_diorr-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_m_diorr-source-f32.gguf",
         "RT-DETRv2-OBB-M (DIOR-R)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_m_dota_1_ss-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_m_dota_1_ss-source-f32.gguf",
         "RT-DETRv2-OBB-M (DOTA-v1.0)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_n_diorr-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_n_diorr-source-f32.gguf",
         "RT-DETRv2-OBB-N (DIOR-R)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_n_dota_1_ss-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_n_dota_1_ss-source-f32.gguf",
         "RT-DETRv2-OBB-N (DOTA-v1.0)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_s_diorr-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_s_diorr-source-f32.gguf",
         "RT-DETRv2-OBB-S (DIOR-R)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_s_dota_1_ss-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_s_dota_1_ss-source-f32.gguf",
         "RT-DETRv2-OBB-S (DOTA-v1.0)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_x_diorr-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_x_diorr-source-f32.gguf",
         "RT-DETRv2-OBB-X (DIOR-R)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"rio_detr_x_dota_1_ss-source-f32.gguf",
         "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
         "2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
         "dfine_models/rio_detr_x_dota_1_ss-source-f32.gguf",
         "RT-DETRv2-OBB-X (DOTA-v1.0)",
         "F32 - local source conversion; acceptance pending",
         "RT-DETR-OBB source; see model card", 0.40f, 0},
        {"yolox_l-source-f32.gguf", nullptr,
         "YOLOX-L + DWPose (134-point whole body)", "F32 - local conversion",
         "Apache-2.0 (YOLOX)", 0.30f, 0},
        {"dwpose_ll_ucoco_384-source-f32.gguf", nullptr,
         "DWPose-LL UCOCO 384 (pose stage)", "F32 - local conversion",
         "Apache-2.0 (DWPose)", 0.30f, 0},
        {"rtmdet_m_coco_person-source-f32.gguf", nullptr,
         "RTMDet-M + RTMO-M (COCO-17)", "F32 - local conversion",
         "Apache-2.0 (RTMDet)", 0.45f, 0},
        {"rtmo_m-source-f32.gguf", nullptr, "RTMO-M (COCO-17 pose stage)",
         "F32 - local conversion", "Apache-2.0 (RTMO)", 0.30f, 0},
        {"clrnet_tusimple_r18-source-f32.gguf", nullptr,
         "CLRNet TuSimple ResNet-18 (lanes)", "F32 - local conversion",
         "Apache-2.0 (CLRNet)", 0.40f, 0},
        {"internimage_l_22kto1k_384-source-f32.gguf", nullptr,
         "InternImage-L ImageNet-1K (classification)", "F32 - local conversion",
         "MIT (InternImage)", 0.f, 0},
        {"chinese_clip_vit_b16_image-source-f32.gguf", nullptr,
         "Chinese-CLIP ViT-B/16 (image tower)", "F32 - lossless F16 promotion",
         "MIT (Chinese-CLIP)", 0.f, 0},
        {"chinese_clip_vit_b16_text-source-f32.gguf", nullptr,
         "Chinese-CLIP ViT-B/16 (text tower)", "F32 - lossless F16 promotion",
         "MIT (Chinese-CLIP)", 0.f, 0},
};

}  // namespace

AICORE_CAPI int aicore_dfine_model_clip_role(const char* filename) {
    if (!filename) return 0;
    if (std::strcmp(filename, "chinese_clip_vit_b16_image-source-f32.gguf") ==
        0)
        return 1;
    if (std::strcmp(filename, "chinese_clip_vit_b16_text-source-f32.gguf") == 0)
        return 2;
    return 0;
}

AICORE_CAPI int aicore_dfine_model_count(void) {
    return static_cast<int>(sizeof(kModels) / sizeof(kModels[0]));
}

AICORE_CAPI const aicore_dfine_model_entry* aicore_dfine_model_at(int index) {
    if (index < 0 ||
        static_cast<size_t>(index) >= sizeof(kModels) / sizeof(kModels[0])) {
        return nullptr;
    }
    return &kModels[index];
}

AICORE_CAPI int aicore_dfine_model_default_index(void) {
    return 0;  // Published D-FINE-S remains the default.
}

AICORE_CAPI const aicore_dfine_model_entry* aicore_dfine_model_by_filename(
        const char* filename) {
    if (filename == nullptr || filename[0] == '\0') return nullptr;
    for (size_t i = 0; i < sizeof(kModels) / sizeof(kModels[0]); ++i) {
        if (std::strcmp(kModels[i].filename, filename) == 0) {
            return aicore_dfine_model_at(static_cast<int>(i));
        }
    }
    return nullptr;
}

AICORE_CAPI const char* aicore_dfine_model_download_base(void) {
    return kDownloadBase;
}

AICORE_CAPI int aicore_dfine_model_has_oriented_boxes(const char* filename) {
    return aicore_dfine_model_by_filename(filename) &&
           std::strncmp(filename, "rio_detr_", 9) == 0;
}

AICORE_CAPI const aicore_dfine_pose_pipeline_entry*
aicore_dfine_pose_pipeline_by_detector(const char* filename) {
    static const aicore_dfine_pose_pipeline_entry entry = {
            "yolox_l_dwpose_ucoco-r20230820", "yolox_l-source-f32.gguf",
            "dwpose_ll_ucoco_384-source-f32.gguf"};
    static const aicore_dfine_pose_pipeline_entry rtmo = {
            "rtmdet_m_coco_person_rtmo_m-r20240112",
            "rtmdet_m_coco_person-source-f32.gguf", "rtmo_m-source-f32.gguf"};
    if (!filename) return nullptr;
    if (std::strcmp(filename, entry.detector_filename) == 0) return &entry;
    return std::strcmp(filename, rtmo.detector_filename) == 0 ? &rtmo : nullptr;
}

AICORE_CAPI int aicore_dfine_model_is_pose(const char* filename) {
    return filename &&
           (std::strcmp(filename, "dwpose_ll_ucoco_384-source-f32.gguf") == 0 ||
            std::strcmp(filename, "rtmo_m-source-f32.gguf") == 0);
}

AICORE_CAPI int aicore_dfine_model_is_lane(const char* filename) {
    return filename &&
           std::strcmp(filename, "clrnet_tusimple_r18-source-f32.gguf") == 0;
}

AICORE_CAPI int aicore_dfine_model_is_classification(const char* filename) {
    return filename &&
           std::strcmp(filename, "internimage_l_22kto1k_384-source-f32.gguf") ==
                   0;
}
