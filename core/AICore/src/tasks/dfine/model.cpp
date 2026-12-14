// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE GGUF loader: reads the converter's audited container (topology JSON
// in `dfine.graph.nodes`, hyperparameters, class names, verbatim weights),
// seeds static shapes, then runs the single-pass shape/residency/fold
// analysis and the three-segment plan. The runtime never opens ONNX.

#include <cstring>
#include <memory>
#include <sstream>

#include "common/aicore_log.hpp"
#include "common/gguf_file_io.hpp"
#include "tasks/dfine/dfine.hpp"

namespace dfine {

const char* status_str(Status s) {
    switch (s) {
        case OK:
            return "ok";
        case ERR_INVALID_ARG:
            return "invalid argument";
        case ERR_FILE_NOT_FOUND:
            return "file not found";
        case ERR_IO:
            return "I/O error";
        case ERR_OUT_OF_MEMORY:
            return "out of memory";
        case ERR_MODEL_FORMAT:
            return "model format error";
        case ERR_MODEL_LOAD:
            return "model load error";
        case ERR_INFERENCE:
            return "inference error";
    }
    return "unknown error";
}

int64_t attr_int(const Node& n, const char* key, int64_t def) {
    const Json::Value& v = n.attrs[key];
    if (v.isIntegral()) return v.asInt64();
    if (v.isNumeric()) return static_cast<int64_t>(v.asDouble());
    return def;
}

float attr_float(const Node& n, const char* key, float def) {
    const Json::Value& v = n.attrs[key];
    if (v.isNumeric()) return static_cast<float>(v.asDouble());
    return def;
}

std::string attr_str(const Node& n, const char* key, const std::string& def) {
    const Json::Value& v = n.attrs[key];
    if (v.isString()) return v.asString();
    return def;
}

std::vector<int64_t> attr_ints(const Node& n, const char* key) {
    std::vector<int64_t> out;
    const Json::Value& v = n.attrs[key];
    if (v.isArray()) {
        for (const auto& e : v)
            if (e.isNumeric())
                out.push_back(static_cast<int64_t>(e.asDouble()));
    } else if (v.isIntegral()) {
        out.push_back(v.asInt64());
    }
    return out;
}

std::string gguf_name(const std::string& onnx_name) {
    // Converter rule: "dfine." prefix + replace every character outside
    // [A-Za-z0-9_.-] with '_'.
    std::string out = "dfine." + onnx_name;
    for (char& c : out) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' ||
                        c == '-';
        if (!ok) c = '_';
    }
    return out;
}

Model::~Model() {
    if (gguf) gguf_free(gguf);
    if (meta) ggml_free(meta);
}

const TensorInfo* Model::find(const std::string& name) const {
    auto it = info.find(name);
    return it == info.end() ? nullptr : &it->second;
}

int64_t Model::numel(const std::string& name) const {
    const TensorInfo* ti = find(name);
    if (!ti) return 0;
    int64_t n = 1;
    for (int64_t d : ti->shape) n *= d;
    return n;
}

namespace {

bool kv_u32(const gguf_context* g, const char* key, int* out) {
    const int64_t kid = gguf_find_key(g, key);
    if (kid < 0) return false;
    *out = static_cast<int>(gguf_get_val_u32(g, kid));
    return true;
}

bool kv_f32(const gguf_context* g, const char* key, float* out) {
    const int64_t kid = gguf_find_key(g, key);
    if (kid < 0) return false;
    *out = gguf_get_val_f32(g, kid);
    return true;
}

bool kv_str(const gguf_context* g, const char* key, std::string* out) {
    const int64_t kid = gguf_find_key(g, key);
    if (kid < 0) return false;
    *out = gguf_get_val_str(g, kid);
    return true;
}

bool kv_str_array(const gguf_context* g,
                  const char* key,
                  std::vector<std::string>* out) {
    const int64_t kid = gguf_find_key(g, key);
    if (kid < 0) return false;
    const size_t n = gguf_get_arr_n(g, kid);
    out->clear();
    out->reserve(n);
    for (size_t i = 0; i < n; ++i)
        out->emplace_back(gguf_get_arr_str(g, kid, i));
    return true;
}

bool parse_json(const std::string& text, Json::Value* out, std::string* error) {
    Json::CharReaderBuilder builder;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    std::string errs;
    if (!reader->parse(text.data(), text.data() + text.size(), out, &errs)) {
        if (error) *error = "JSON parse error: " + errs;
        return false;
    }
    return true;
}

int onnx_dtype(ggml_type t) {
    switch (t) {
        case GGML_TYPE_I32:
            return 6;
        case GGML_TYPE_I64:
            return 7;
        default:
            return 1;  // F32 and quantised weights lower to F32 compute
    }
}

}  // namespace

bool Model::load(const std::string& path, std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = "dfine: " + msg;
        return false;
    };
    gguf = ggml_common::open_gguf_file(path, /*no_alloc=*/false, &meta, "dfine",
                                       error);
    if (!gguf) return false;

    // Hyperparameters (converter contract).
    if (!kv_str(gguf, "dfine.variant", &variant))
        return fail("missing dfine.variant");
    if (!kv_u32(gguf, "dfine.eval_spatial_size", &image_size) ||
        !kv_u32(gguf, "dfine.num_classes", &num_classes))
        return fail("missing D-FINE hyperparameter keys");
    if (!kv_f32(gguf, "dfine.postprocess.conf_threshold", &conf_threshold))
        return fail("missing dfine.postprocess.conf_threshold");
    std::string task = "detect";
    if (gguf_find_key(gguf, "dfine.task") >= 0 &&
        !kv_str(gguf, "dfine.task", &task))
        return fail("invalid dfine.task");
    if (task != "detect" && task != "segment" && task != "obb" &&
        task != "pose" && task != "lane" && task != "classify" &&
        task != "clip_text" && task != "clip_image")
        return fail("unknown dfine.task");
    pose = task == "pose";
    lane = task == "lane";
    classification = task == "classify";
    clip_text = task == "clip_text";
    clip_image = task == "clip_image";
    embedded_nms = variant == "rtmdet_m_coco_person" || variant == "rtmo_m";
    if (embedded_nms || lane) image_input = "input";
    input_height = input_width = image_size;
    if (clip_text || clip_image) {
        int size, length;
        image_input = clip_text ? "text" : "image";
        if (variant != (clip_text ? "chinese_clip_vit_b16_text"
                                  : "chinese_clip_vit_b16_image") ||
            image_size != 224 || num_classes != 1 ||
            !kv_u32(gguf, "dfine.clip.embedding_size", &size) || size != 512 ||
            !kv_u32(gguf, "dfine.clip.context_length", &length) || length != 52)
            return fail("invalid Chinese-CLIP model contract");
        if (clip_text) {
            std::vector<std::string> vocabulary;
            if (!kv_str_array(gguf, "tokenizer.ggml.tokens", &vocabulary) ||
                vocabulary.size() != 21128)
                return fail("invalid Chinese-CLIP vocabulary");
            for (size_t i = 0; i < vocabulary.size(); ++i)
                clip_vocabulary[vocabulary[i]] = static_cast<int32_t>(i);
            if (clip_vocabulary["[PAD]"] != 0 ||
                clip_vocabulary["[UNK]"] != 100 ||
                clip_vocabulary["[CLS]"] != 101 ||
                clip_vocabulary["[SEP]"] != 102)
                return fail("invalid Chinese-CLIP special tokens");
        }
    }
    if (lane) {
        int cut, offsets, strips, maximum, width, height;
        float nms;
        if (variant != "clrnet_tusimple_r18" || num_classes != 1 ||
            !kv_u32(gguf, "dfine.input_height", &input_height) ||
            !kv_u32(gguf, "dfine.input_width", &input_width) ||
            input_height != 320 || input_width != 800 ||
            !kv_u32(gguf, "dfine.lane.cut_height", &cut) || cut != 160 ||
            !kv_u32(gguf, "dfine.lane.n_offsets", &offsets) || offsets != 72 ||
            !kv_u32(gguf, "dfine.lane.n_strips", &strips) || strips != 71 ||
            !kv_u32(gguf, "dfine.lane.max_lanes", &maximum) || maximum != 5 ||
            !kv_u32(gguf, "dfine.lane.image_width", &width) || width != 1280 ||
            !kv_u32(gguf, "dfine.lane.image_height", &height) ||
            height != 720 || !kv_f32(gguf, "dfine.lane.nms_threshold", &nms) ||
            nms != 50.f || conf_threshold != .4f)
            return fail("invalid CLRNet lane contract");
        const auto samples = gguf_find_key(gguf, "dfine.lane.sample_y");
        if (samples < 0 || gguf_get_arr_n(gguf, samples) != 56 ||
            gguf_get_arr_type(gguf, samples) != GGUF_TYPE_INT32)
            return fail("invalid CLRNet sample_y");
        const auto* y =
                static_cast<const int32_t*>(gguf_get_arr_data(gguf, samples));
        for (int i = 0; i < 56; ++i)
            if (y[i] != 710 - 10 * i) return fail("invalid CLRNet sample_y");
    }
    auto channels = [&](const char* key, std::array<double, 3>& out) {
        const int64_t k = gguf_find_key(gguf, key);
        if (k < 0 || gguf_get_arr_n(gguf, k) != 3 ||
            gguf_get_arr_type(gguf, k) != GGUF_TYPE_FLOAT32)
            return false;
        const auto* data =
                static_cast<const float*>(gguf_get_arr_data(gguf, k));
        for (int i = 0; i < 3; ++i) out[i] = data[i];
        return true;
    };
    if (classification) {
        image_input = "input";
        if (variant != "internimage_l_22kto1k_384" || image_size != 384 ||
            num_classes != 1000 ||
            !kv_u32(gguf, "dfine.input_height", &input_height) ||
            !kv_u32(gguf, "dfine.input_width", &input_width) ||
            input_height != 384 || input_width != 384 ||
            !channels("dfine.preprocess.mean", pose_mean) ||
            !channels("dfine.preprocess.std", pose_std))
            return fail("invalid InternImage classification contract");
        const double means[] = {.485, .456, .406};
        const double stds[] = {.229, .224, .225};
        for (int i = 0; i < 3; ++i) {
            if (pose_mean[i] != double(float(means[i])) ||
                pose_std[i] != double(float(stds[i])))
                return fail("unsupported InternImage normalization");
            pose_mean[i] = means[i];
            pose_std[i] = stds[i];
        }
    }
    if (pose && !embedded_nms) {
        image_input = "input";
        if (!kv_u32(gguf, "dfine.input_height", &input_height) ||
            !kv_u32(gguf, "dfine.input_width", &input_width) ||
            input_height != 384 || input_width != 288 || num_classes != 133 ||
            !channels("dfine.preprocess.mean", pose_mean) ||
            !channels("dfine.preprocess.std", pose_std) ||
            !kv_f32(gguf, "dfine.pose.simcc_split_ratio", &simcc_split_ratio) ||
            !kv_f32(gguf, "dfine.pose.padding", &pose_padding) ||
            simcc_split_ratio != 2.f || pose_padding != 1.25f)
            return fail("invalid DWPose preprocessing contract");
        // The source normalizes in numpy float64 before converting to F32.
        const double means[] = {123.675, 116.28, 103.53};
        const double stds[] = {58.395, 57.12, 57.375};
        for (int i = 0; i < 3; ++i) {
            if (pose_mean[i] != double(float(means[i])) ||
                pose_std[i] != double(float(stds[i])))
                return fail("unsupported DWPose channel normalization");
            pose_mean[i] = means[i];
            pose_std[i] = stds[i];
        }
    }
    if (embedded_nms) {
        if (pose != (variant == "rtmo_m") || image_size != 640 ||
            num_classes != (pose ? 17 : 1) ||
            !kv_u32(gguf, "dfine.input_height", &input_height) ||
            !kv_u32(gguf, "dfine.input_width", &input_width) ||
            input_height != 640 || input_width != 640 ||
            !channels("dfine.preprocess.mean", pose_mean) ||
            !channels("dfine.preprocess.std", pose_std))
            return fail("invalid RTMDet/RTMO input contract");
        const double means[] = {103.53, 116.28, 123.675};
        const double stds[] = {57.375, 57.12, 58.395};
        for (int i = 0; i < 3; ++i) {
            const double mean = pose ? 0.0 : means[i];
            const double std = pose ? 1.0 : stds[i];
            if (pose_mean[i] != double(float(mean)) ||
                pose_std[i] != double(float(std)))
                return fail("unsupported RTMDet/RTMO channel normalization");
            pose_mean[i] = mean;
            pose_std[i] = std;
        }
    }
    segmentation = task == "segment";
    oriented_boxes = task == "obb";
    if (oriented_boxes &&
        (gguf_find_key(gguf, "dfine.preprocess.resize") < 0 ||
         gguf_find_key(gguf, "dfine.postprocess.box_format") < 0))
        return fail("oriented-box coordinate contract is missing");
    if (segmentation) {
        image_input = "input";
        if (!kv_f32(gguf, "dfine.postprocess.iou_threshold", &iou_threshold) ||
            !kv_f32(gguf, "dfine.postprocess.mask_threshold",
                    &mask_threshold) ||
            !(iou_threshold > 0.f && iou_threshold <= 1.f) ||
            !(mask_threshold > 0.f && mask_threshold < 1.f))
            return fail("invalid segmentation thresholds");
    }
    if (!kv_str_array(gguf, "dfine.class_names", &class_names) ||
        static_cast<int>(class_names.size()) != num_classes)
        return fail("dfine.class_names missing or inconsistent");

    if (gguf_find_key(gguf, "dfine.preprocess.resize") >= 0) {
        std::string resize;
        if (!kv_str(gguf, "dfine.preprocess.resize", &resize))
            return fail("invalid dfine.preprocess.resize");
        yolox = !segmentation && resize == "opencv_linear_top_left_pad_114";
        yolo_nas = !segmentation &&
                   resize == "opencv_linear_nas_center_pad_114_bgr";
        top_left_raw_pixels =
                embedded_nms || yolox ||
                (!segmentation && resize == "opencv_linear_top_left_pad_one");
        cubic_resize =
                !segmentation && resize == "opencv_cubic_stretch_original_size";
        stretch_original_size =
                cubic_resize ||
                (!segmentation &&
                 resize == "opencv_linear_stretch_original_size");
        if (oriented_boxes &&
            resize != "pil_bilinear_aspect_preserving_top_left_pad")
            return fail("unsupported oriented-box preprocessing");
        if (pose && !embedded_nms && resize != "opencv_affine_bgr_1.25")
            return fail("unsupported pose preprocessing");
        if (embedded_nms && resize != "opencv_linear_rgb_top_left_pad_114")
            return fail("unsupported RTMDet/RTMO preprocessing");
        if (lane && resize != "opencv_linear_clrnet_crop_bgr")
            return fail("unsupported lane preprocessing");
        if (classification && resize != "opencv_linear_rgb_imagenet")
            return fail("unsupported classification preprocessing");
        if (!classification && !lane && !pose && !oriented_boxes &&
            !stretch_original_size && !top_left_raw_pixels && !yolo_nas &&
            resize != (segmentation ? "bilinear_stretch"
                                    : "bilinear_aspect_preserving_centred_pad"))
            return fail("unsupported dfine.preprocess.resize");
    }
    if (gguf_find_key(gguf, "dfine.postprocess.score_comparison") >= 0) {
        std::string comparison;
        if (!kv_str(gguf, "dfine.postprocess.score_comparison", &comparison) ||
            (comparison != "greater" && comparison != "greater_equal"))
            return fail("unsupported score comparison");
        inclusive_threshold = comparison == "greater_equal";
    }
    if (gguf_find_key(gguf, "dfine.postprocess.box_format") >= 0) {
        std::string format;
        if (!kv_str(gguf, "dfine.postprocess.box_format", &format) ||
            (format != "xyxy" && format != "normalized_cxcywh" &&
             format != "yolox_grid_cxcywh" &&
             format != "cxcywhr_original_size"))
            return fail("unsupported detection box format");
        if ((format == "cxcywhr_original_size") != oriented_boxes)
            return fail("oriented-box task and coordinate encoding differ");
        if ((format == "yolox_grid_cxcywh") != yolox)
            return fail("YOLOX pixel and box encodings differ");
        normalized_cxcywh = format == "normalized_cxcywh";
        if (normalized_cxcywh) {
            std::string suppression;
            if (!stretch_original_size || segmentation ||
                !kv_str(gguf, "dfine.postprocess.nms", &suppression) ||
                suppression != "none")
                return fail("invalid normalized-box detection contract");
        }
    }
    if (!embedded_nms && (top_left_raw_pixels || yolo_nas)) {
        std::string suppression;
        if (!kv_str(gguf, "dfine.postprocess.nms", &suppression) ||
            suppression != (yolox      ? "numpy_class_agnostic_inclusive_pixel"
                            : yolo_nas ? "opencv_class_agnostic_float_xywh"
                                       : "opencv_class_agnostic_integer") ||
            !kv_f32(gguf, "dfine.postprocess.iou_threshold", &iou_threshold) ||
            !(iou_threshold > 0.f && iou_threshold <= 1.f))
            return fail("invalid raw-pixel NMS contract");
    }
    // Weight descriptors: ggml ne is the reverse of the ONNX dims.
    const int64_t nt = gguf_get_n_tensors(gguf);
    for (int64_t i = 0; i < nt; ++i) {
        const char* name = gguf_get_tensor_name(gguf, i);
        ggml_tensor* t = ggml_get_tensor(meta, name);
        if (!t) return fail(std::string("tensor missing in meta ctx: ") + name);
        weights[name] = t;
    }

    // Graph inputs seed the only non-weight shapes (symbolic dims -> 1).
    std::vector<std::string> inputs_json;
    if (!kv_str_array(gguf, "dfine.graph.inputs", &inputs_json))
        return fail("missing dfine.graph.inputs");
    for (const auto& text : inputs_json) {
        Json::Value v;
        if (!parse_json(text, &v, error)) return false;
        const std::string name = v["name"].asString();
        TensorInfo ti;
        for (const auto& d : v["shape"])
            ti.shape.push_back(d.isIntegral() ? d.asInt64() : 1);
        ti.dtype = v.isMember("dtype") ? v["dtype"].asInt()
                                       : (name == "orig_target_sizes" ? 7 : 1);
        ti.host = name == "orig_target_sizes";
        info[name] = ti;
    }
    if (!info.count(image_input) ||
        (!clip_text && !clip_image && !classification && !lane && !pose &&
         !segmentation && !top_left_raw_pixels && !normalized_cxcywh &&
         !yolo_nas && !info.count("orig_target_sizes")))
        return fail("graph inputs do not match the D-FINE task");
    if (gguf_find_key(gguf, "dfine.postprocess.score_transform") >= 0) {
        std::string transform;
        if (!normalized_cxcywh ||
            !kv_str(gguf, "dfine.postprocess.score_transform", &transform) ||
            transform != "sigmoid_if_any_outside_open_unit_interval")
            return fail("unsupported detection score transform");
        sigmoid_if_unbounded = true;
    }
    if (gguf_find_key(gguf, "dfine.postprocess.clip_min") >= 0 &&
        (!normalized_cxcywh ||
         !kv_f32(gguf, "dfine.postprocess.clip_min", &clip_min) ||
         clip_min != 1.f))
        return fail("unsupported detection lower coordinate bound");
    // Weight shapes/dtypes (ONNX logical order). ggml pads every tensor to 4
    // dims and drops the original rank (scalars vs [1]), so the converter
    // pins the exact ONNX shapes in dfine.graph.initializer_shapes.
    std::vector<std::string> init_shapes_json;
    if (!kv_str_array(gguf, "dfine.graph.initializer_shapes",
                      &init_shapes_json))
        return fail("missing dfine.graph.initializer_shapes");
    for (const auto& text : init_shapes_json) {
        Json::Value v;
        if (!parse_json(text, &v, error)) return false;
        const std::string name = v["name"].asString();
        auto w = weights.find(name);
        if (w == weights.end())
            return fail("initializer shape for unknown tensor: " + name);
        TensorInfo ti;
        for (const auto& d : v["shape"]) ti.shape.push_back(d.asInt64());
        ti.dtype = onnx_dtype(w->second->type);
        ti.host = true;
        info[name] = ti;
    }
    if (info.size() < weights.size() + inputs_json.size())
        return fail("initializer shapes do not cover every weight");

    std::vector<std::string> outputs_json;
    if (!kv_str_array(gguf, "dfine.graph.outputs", &outputs_json) ||
        outputs_json.empty())
        return fail("missing dfine.graph.outputs");
    for (const auto& text : outputs_json) {
        Json::Value value;
        if (!parse_json(text, &value, error) || !value["name"].isString() ||
            value["name"].asString().empty())
            return fail("invalid graph output");
        graph_outputs.push_back(value["name"].asString());
    }

    // Topology.
    std::vector<std::string> nodes_json;
    if (!kv_str_array(gguf, "dfine.graph.nodes", &nodes_json) ||
        nodes_json.empty())
        return fail("missing dfine.graph.nodes");
    nodes.reserve(nodes_json.size());
    for (size_t i = 0; i < nodes_json.size(); ++i) {
        Json::Value v;
        if (!parse_json(nodes_json[i], &v, error)) return false;
        Node n;
        n.op = v["op"].asString();
        n.name = v["name"].asString();
        for (const auto& s : v["inputs"]) n.inputs.push_back(s.asString());
        for (const auto& s : v["outputs"]) n.outputs.push_back(s.asString());
        n.attrs = v["attributes"];
        nodes.push_back(std::move(n));
    }

    // The weight seed above stores GGUF names; shape inference addresses
    // weights by ONNX name, so mirror the entries under their ONNX names.
    // Sanitisation is injective for this audited graph (converter refuses
    // collisions), so recover the ONNX name from the graph references.
    for (const Node& n : nodes) {
        for (const auto& in : n.inputs) {
            if (in.empty() || info.count(in)) continue;
            auto w = weights.find(gguf_name(in));
            if (w != weights.end()) info[in] = info[w->first];
        }
    }

    if (!embedded_nms && !lane) {
        if (!infer_shapes(*this, error)) return false;
        if (!plan_segments(*this, error)) return false;
    }

    // Contract checks against the audited topology.
    const TensorInfo* img = find(image_input);
    if (!img ||
        (clip_text ? img->shape != std::vector<int64_t>{1, 52}
                   : img->shape != std::vector<int64_t>{1, 3, input_height,
                                                        input_width}))
        return fail("images input dimensions differ from metadata");
    if (!embedded_nms && !lane && (segments.empty() || segments.size() > 3))
        return fail("expected one to three device segments");
    AICORE_LOG_INFO("[dfine] ",
                    "loaded %s (%zu nodes, %zu weights, %d classes)",
                    variant.c_str(), nodes.size(), weights.size(), num_classes);
    return true;
}

}  // namespace dfine
