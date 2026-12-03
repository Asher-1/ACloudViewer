// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "aicore/backend_capi.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "common/ggml_backend_utils.hpp"

#if defined(AICORE_CUDA_STATIC_LINKED)
#include <cuda_runtime.h>
#endif

namespace {

struct OwnedDevice {
    std::string id;
    std::string label;
    aicore_device_info view{};
};

thread_local std::string g_last_error;

std::string canonical_backend_name(const char* raw) {
    const std::string name = ggml_common::to_lower(raw ? raw : "");
    if (name == "mtl" || name == "metal") return "metal";
    if (name.find("cuda") != std::string::npos) return "cuda";
    if (name.find("opencl") != std::string::npos) return "opencl";
    if (name.find("vulkan") != std::string::npos) return "vulkan";
    if (name.find("cpu") != std::string::npos) return "cpu";
    return name;
}

const char* device_type_label(enum ggml_backend_dev_type type) {
    if (type == GGML_BACKEND_DEVICE_TYPE_CPU) return "CPU";
    if (type == GGML_BACKEND_DEVICE_TYPE_ACCEL) return "CPU Accelerator";
    if (type == GGML_BACKEND_DEVICE_TYPE_IGPU) return "Integrated GPU";
    return "GPU";
}

std::string backend_display_name(const std::string& backend) {
    if (backend.empty()) return backend;
    std::string out = backend;
    out[0] = (char)std::toupper((unsigned char)out[0]);
    return out;
}

std::string format_device_label(const std::string& backend,
                                enum ggml_backend_dev_type type,
                                const char* description) {
    std::string label =
            backend_display_name(backend) + " — " + device_type_label(type);
    if (description && description[0] != '\0') {
        label += " (";
        label += description;
        label += ")";
    }
    return label;
}

std::vector<OwnedDevice> build_devices() {
    ggml_common::load_backends_once();

    std::vector<OwnedDevice> result;
    result.reserve(ggml_backend_dev_count() + 1);
    result.push_back({"auto", "Auto", {}});

    std::map<std::string, int> backend_indices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU &&
            type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }

        const char* reg_name =
                ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        std::string backend = canonical_backend_name(reg_name);
        if (backend.empty()) continue;

        int& index = backend_indices[backend];
        std::string id = backend;
        if (index > 0) id += ":" + std::to_string(index);
        ++index;

        std::string label = format_device_label(
                backend, type, ggml_backend_dev_description(dev));
        result.push_back({std::move(id), std::move(label), {}});
    }

    std::string order;
    for (const char* const* p = ggml_common::auto_backend_ids(); *p; ++p) {
        std::string resolved;
        if (!ggml_common::find_gpu_backend(*p, 0, resolved)) continue;
        if (!order.empty()) order += " -> ";
        order += backend_display_name(*p);
    }
    if (!order.empty()) order += " -> ";
    order += "CPU";
    result.front().label = "Auto (" + order + ")";

    for (size_t i = 0; i < result.size(); ++i) {
        result[i].view.id = result[i].id.c_str();
        result[i].view.label = result[i].label.c_str();
        result[i].view.is_default = (i == 0) ? 1 : 0;
    }
    return result;
}

const std::vector<OwnedDevice>& devices() {
    static const std::vector<OwnedDevice> value = build_devices();
    return value;
}

const std::string& auto_order() {
    static const std::string value = [] {
        const std::string& label = devices().front().label;
        return label.size() > 7 ? label.substr(6, label.size() - 7)
                                : std::string("unavailable");
    }();
    return value;
}

bool has_device(const char* device) {
    ggml_common::load_backends_once();
    const std::string requested =
            ggml_common::to_lower(device && device[0] ? device : "auto");
    if (requested == "cpu") return true;

    // Device-existence probe WITHOUT instantiating a backend instance.
    // The previous implementation did init→free probe cycles of GPU
    // backends; repeating them (warmup is called on every plugin-dialog
    // open, and agents probe cuda→vulkan in sequence) corrupts the heap in
    // ggml v0.18.1 (backend free after a later different-backend init —
    // munmap_chunk aborts / silent downstream corruption). Enumerating the
    // registered devices answers an existence check identically.
    auto gpu_matches = [&](const std::string& backend, int want_index) {
        std::map<std::string, int> indices;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            const std::string canon = canonical_backend_name(
                    ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)));
            const int idx = indices[canon]++;
            if (canon == backend && idx == want_index) return true;
        }
        return false;
    };

    if (requested == "auto") {
        return true;  // CPU always exists; auto resolves to it at worst
    }
    if (requested == "gpu") {
        for (const char* const* p = ggml_common::auto_backend_ids(); *p; ++p) {
            if (gpu_matches(*p, 0)) return true;
        }
        return false;
    }

    std::string parsed_name;
    int want_idx = 0;
    ggml_common::parse_device(requested, parsed_name, want_idx);
    if (parsed_name.empty() || parsed_name == "auto" || parsed_name == "gpu") {
        return true;  // resolvable to CPU at worst
    }
    if (parsed_name == "cpu") return true;
    return gpu_matches(parsed_name, want_idx);
}

std::string resolved_backend_id(const char* device) {
    const std::string requested =
            ggml_common::to_lower(device && device[0] ? device : "auto");
    std::string name;
    int index = 0;
    ggml_common::parse_device(requested, name, index);
    if (name.empty() || name == "auto" || name == "gpu") {
        for (const char* const* p = ggml_common::auto_backend_ids(); *p; ++p) {
            std::string resolved;
            ggml_backend_t be = ggml_common::find_gpu_backend(*p, 0, resolved);
            if (be) {
                ggml_backend_free(be);
                return *p;
            }
        }
        return "cpu";
    }
    return name;
}

}  // namespace

namespace {

bool FillModelDeviceInfo(enum aicore_model_kind model,
                         aicore_model_device_info* info) {
    if (info == nullptr || info->struct_size < sizeof(*info)) return false;
    uint64_t minimum = 0;
    uint64_t recommended = 0;
    switch (model) {
        case AICORE_MODEL_DEPTH:
            minimum = 512ull * 1024 * 1024;
            recommended = 2ull * 1024 * 1024 * 1024;
            break;
        case AICORE_MODEL_GAUSSIAN:
            minimum = 512ull * 1024 * 1024;
            recommended = 1536ull * 1024 * 1024;
            break;
        case AICORE_MODEL_ALIKED:
        case AICORE_MODEL_LIGHTGLUE:
            minimum = 256ull * 1024 * 1024;
            recommended = 768ull * 1024 * 1024;
            break;
        case AICORE_MODEL_DEEPLSD:
        case AICORE_MODEL_FACEDETECT:
            minimum = 128ull * 1024 * 1024;
            recommended = 512ull * 1024 * 1024;
            break;
        case AICORE_MODEL_RFDETR:
            // RF-DETR F16 (e.g. base) is ~64 MB; working set dominated by the
            // ~2 GB of intermediate tensors at 640x640 (compact gallocr reuse
            // shrinks the live footprint, but the scratch still needs
            // headroom).
            minimum = 512ull * 1024 * 1024;
            recommended = 2ull * 1024 * 1024 * 1024;
            break;
        case AICORE_MODEL_DFINE:
            // D-FINE-S F32 is ~42 MB; same 640x640 attention-dominated
            // scratch envelope as RF-DETR.
            minimum = 512ull * 1024 * 1024;
            recommended = 2ull * 1024 * 1024 * 1024;
            break;
        case AICORE_MODEL_RMBG:
            // BiRefNet-Swin-L at 1024x1024: encoder activations dominate.
            minimum = 512ull * 1024 * 1024;
            recommended = 1536ull * 1024 * 1024;
            break;
        case AICORE_MODEL_SAM3:
            // SAM3 port: ViT + neck/DETR/fusion/text encoders; published q8
            // weights alone are large and the multi-encoder graph adds scratch.
            minimum = 1024ull * 1024 * 1024;
            recommended = 4ull * 1024 * 1024 * 1024;
            break;
        case AICORE_MODEL_TRELLIS:
            // Multi-stage image-to-3D (structure + slat + decoders).
            minimum = 2048ull * 1024 * 1024;
            recommended = 6ull * 1024 * 1024 * 1024;
            break;
        case AICORE_MODEL_YOLO:
            // Ultralytics port: small weights; letterbox + NMS scratch.
            minimum = 256ull * 1024 * 1024;
            recommended = 1024ull * 1024 * 1024;
            break;
        case AICORE_MODEL_GKD:
            minimum = 256ull * 1024 * 1024;
            recommended = 768ull * 1024 * 1024;
            break;
        case AICORE_MODEL_LINGBOT:
            // Streaming RGB-D reconstruction runs several models in one
            // pipeline (map + sky segmentation).
            minimum = 512ull * 1024 * 1024;
            recommended = 2048ull * 1024 * 1024;
            break;
        case AICORE_MODEL_LOMA:
            // Small detector/descriptor/matcher feature nets.
            minimum = 128ull * 1024 * 1024;
            recommended = 512ull * 1024 * 1024;
            break;
        case AICORE_MODEL_REID:
            // Classification-backbone embedding encoder (224 input, tiny
            // weights); per-detection crops run as single-image forwards.
            minimum = 128ull * 1024 * 1024;
            recommended = 512ull * 1024 * 1024;
            break;
        case AICORE_MODEL_TAGGING:
            // Swin-L tags, cached label projections and optional text beams.
            minimum = 1024ull * 1024 * 1024;
            recommended = 4ull * 1024 * 1024 * 1024;
            break;
        case AICORE_MODEL_RELATION:
            // ViT backbone, candidate-pair graph and optional text student.
            minimum = 512ull * 1024 * 1024;
            recommended = 2ull * 1024 * 1024 * 1024;
            break;
        case AICORE_MODEL_VISION_LANGUAGE:
        case AICORE_MODEL_GROUNDING:
            // Large vision/language weights and multi-scale attention scratch.
            minimum = 2ull * 1024 * 1024 * 1024;
            recommended = 6ull * 1024 * 1024 * 1024;
            break;
        default:
            return false;
    }
    info->abi_version = 1;
    info->capabilities =
            AICORE_MODEL_CAP_FULL_GRAPH | AICORE_MODEL_CAP_TASK_CANCEL |
            AICORE_MODEL_CAP_CPU_FALLBACK | AICORE_MODEL_CAP_DYNAMIC_INPUT;
    info->precision = AICORE_MODEL_PRECISION_FP32 |
                      AICORE_MODEL_PRECISION_QUANTIZED_WEIGHTS;
    info->min_working_set_bytes = minimum;
    info->recommended_working_set_bytes = recommended;
    info->max_input_width = 0;
    info->max_input_height = 0;
    return true;
}

}  // namespace

AICORE_CAPI int aicore_backend_abi_version(void) {
    return AICORE_BACKEND_ABI_VERSION;
}

AICORE_CAPI int aicore_device_count(void) {
    try {
        g_last_error.clear();
        return static_cast<int>(devices().size());
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return 0;
    } catch (...) {
        g_last_error = "backend discovery failed";
        return 0;
    }
}

AICORE_CAPI const aicore_device_info* aicore_device_at(int index) {
    try {
        g_last_error.clear();
        const auto& available = devices();
        if (index < 0 || static_cast<size_t>(index) >= available.size()) {
            g_last_error = "device index out of range";
            return nullptr;
        }
        return &available[static_cast<size_t>(index)].view;
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return nullptr;
    } catch (...) {
        g_last_error = "backend discovery failed";
        return nullptr;
    }
}

AICORE_CAPI const char* aicore_auto_device_order(void) {
    try {
        g_last_error.clear();
        return auto_order().c_str();
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return "unavailable";
    } catch (...) {
        g_last_error = "backend discovery failed";
        return "unavailable";
    }
}

AICORE_CAPI int aicore_device_available(const char* device) {
    try {
        g_last_error.clear();
        return has_device(device) ? 1 : 0;
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return 0;
    } catch (...) {
        g_last_error = "backend discovery failed";
        return 0;
    }
}

AICORE_CAPI unsigned int aicore_device_capabilities(const char* device) {
    const std::string requested =
            ggml_common::to_lower(device && device[0] ? device : "auto");
    std::string name;
    int index = 0;
    ggml_common::parse_device(requested, name, index);
    // "gpu" / "auto" (and nullptr) fall back to cpu when no accelerator
    // exists — same resolution as resolved_backend_id() — so the capability
    // mask is never zero for a resolvable device name. Concrete backend names
    // ("cuda", "vulkan", ...) keep their original semantics: 0 when absent.
    if (name != "gpu" && name != "auto" && !name.empty() &&
        !has_device(requested.c_str())) {
        return 0;
    }
    const std::string backend = resolved_backend_id(requested.c_str());
    unsigned int caps =
            AICORE_BACKEND_CAP_COMPUTE | AICORE_BACKEND_CAP_TASK_CANCEL;
    if (backend != "cpu") {
        caps |= AICORE_BACKEND_CAP_GPU;
        caps |= AICORE_BACKEND_CAP_MULTI_DEVICE;
    }
    return caps;
}

AICORE_CAPI int aicore_model_device_info_query(
        enum aicore_model_kind model,
        const char* device,
        aicore_model_device_info* out_info) {
    if (!out_info || out_info->struct_size < sizeof(*out_info)) {
        g_last_error = "invalid aicore_model_device_info output struct";
        return -1;
    }
    if (!has_device(device)) {
        g_last_error = "requested AICore device is unavailable";
        return -1;
    }
    if (model == AICORE_MODEL_RELATION && device &&
        ggml_common::to_lower(device) != "auto") {
        const auto backend = resolved_backend_id(device);
        if (backend != "cpu" && backend != "cuda" && backend != "vulkan") {
            g_last_error = "RelateAnything supports CPU, CUDA and Vulkan";
            return -1;
        }
    }
    if (!FillModelDeviceInfo(model, out_info)) {
        g_last_error = "unknown AICore model kind";
        return -1;
    }
    g_last_error.clear();
    return 0;
}

AICORE_CAPI int aicore_warmup_backend(const char* device) {
    if (aicore_device_available(device)) {
#if defined(AICORE_CUDA_STATIC_LINKED)
        cudaGetLastError();
#endif
        return 0;
    }
    const std::string requested = device && device[0] ? device : "auto";
    g_last_error = "requested AICore device is unavailable: " + requested;
    return -1;
}

AICORE_CAPI const char* aicore_backend_last_error(void) {
    return g_last_error.c_str();
}

AICORE_CAPI int aicore_is_gpu_device(const char* device) {
    if (!device || device[0] == '\0') return 0;
    const std::string requested = ggml_common::to_lower(device);
    if (requested == "cpu") return 0;
    if (requested == "auto") return aicore_device_available("gpu");
    return requested == "gpu" || requested.rfind("cuda", 0) == 0 ||
           requested.rfind("sycl", 0) == 0 ||
           requested.rfind("metal", 0) == 0 ||
           requested.rfind("opencl", 0) == 0 ||
           requested.rfind("vulkan", 0) == 0;
}
