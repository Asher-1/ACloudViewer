// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/dfine/session.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <numeric>
#include <vector>

#include "common/aicore_log.hpp"
#include "common/image_utils.hpp"
#include "ggml-backend.h"

// Test-injection hook: numeric parity probes supply the exact preprocessed
// blob so ggml and the upstream oracle run on identical input bytes.
bool dfine_probe_use_blob = false;
std::vector<float> dfine_probe_blob;

namespace dfine {

namespace {

using HostStore = std::map<std::string, HostVal>;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int64_t numel_of(const std::vector<int64_t>& s) {
    int64_t n = 1;
    for (int64_t d : s) n *= d;
    return n;
}

int64_t norm_axis(int64_t ax, int64_t rank) { return ax < 0 ? ax + rank : ax; }

/* Row-major strides of a logical shape. */
std::vector<int64_t> strides_of(const std::vector<int64_t>& s) {
    std::vector<int64_t> st(s.size(), 1);
    for (int i = (int)s.size() - 2; i >= 0; --i) st[i] = st[i + 1] * s[i + 1];
    return st;
}

/* Read a weight / read-back tensor into a host value. The ggml byte stream
 * equals the ONNX row-major stream (layout contract), so this is a plain
 * copy; the logical shape comes from the audited TensorInfo. GGUF-loaded
 * weights (no_alloc=false) live in host memory with no backend buffer;
 * device read-backs always carry one. */
HostVal host_from_tensor(const ggml_tensor* t,
                         const std::vector<int64_t>& shape) {
    HostVal v;
    v.shape = shape;
    const int64_t n = ggml_nelements(t);
    auto read = [&](void* dst, size_t bytes) {
        if (t->buffer)
            ggml_backend_tensor_get(t, dst, 0, bytes);
        else
            memcpy(dst, t->data, bytes);
    };
    if (t->type == GGML_TYPE_I64) {
        v.is_int = true;
        v.i.resize(n);
        read(v.i.data(), n * sizeof(int64_t));
    } else if (t->type == GGML_TYPE_I32) {
        v.is_int = true;
        std::vector<int32_t> tmp(n);
        read(tmp.data(), n * sizeof(int32_t));
        v.i.assign(tmp.begin(), tmp.end());
    } else {
        v.f.resize(n);
        read(v.f.data(), n * sizeof(float));
    }
    return v;
}

/* Seed the host store with every folded constant and every weight (host
 * weights such as the anchor table feed the boundary selectors; device
 * weights are simply never looked up). */
void seed_host(const Model& m, HostStore& hv) {
    for (const auto& kv : m.consts) {
        HostVal v;
        v.shape = kv.second.shape;
        v.is_int = kv.second.is_int;
        v.i = kv.second.i;
        v.f = kv.second.f;
        hv[kv.first] = std::move(v);
    }
    for (const auto& kv : m.weights) {
        // Weight keys are GGUF names; recover the ONNX name from the
        // topology's value table (the converter keeps names verbatim under
        // the dfine. prefix, so match by gguf_name()).
        for (const auto& iv : m.info) {
            if (gguf_name(iv.first) == kv.first) {
                hv[iv.first] = host_from_tensor(kv.second, iv.second.shape);
                break;
            }
        }
    }
}

Status fail(Session& s, Status st, const std::string& msg) {
    s.error = msg;
    return st;
}

/* Upload one host value into a graph leaf (F32). */
bool upload(ggml_tensor* t, const HostVal& v) {
    const int64_t n = ggml_nelements(t);
    if (numel_of(v.shape) != n) return false;
    if (v.is_int) {
        std::vector<float> tmp(n);
        for (int64_t k = 0; k < n; ++k) tmp[k] = (float)v.i[k];
        ggml_backend_tensor_set(t, tmp.data(), 0, n * sizeof(float));
    } else {
        ggml_backend_tensor_set(t, v.f.data(), 0, n * sizeof(float));
    }
    return true;
}

Status run_segment(Session& s, int k, HostStore& hv) {
    SegmentGraph& g = s.graphs[k];
    const Segment& seg = s.model.segments[k];
    // The scheduler mutates the segment graph in place: split_graph rewrites
    // node->src to scheduler-owned cross-backend copy tensors, and the Vulkan
    // graph_optimize permutes the nodes array (the split graph view shares it
    // with the user graph). Left in place, the next detect sees a different
    // graph, which reallocates the compute buffers while the original tensors
    // keep their old data pointers -> stale reads or crashes. Restore the
    // pristine sources and node order after compute so every detect allocates
    // the identical graph.
    const int n_nodes = ggml_graph_n_nodes(g.gf);
    std::vector<std::array<ggml_tensor*, GGML_MAX_SRC>> saved_src(n_nodes);
    std::vector<ggml_tensor*> saved_order(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor* nd = ggml_graph_node(g.gf, i);
        saved_order[i] = nd;
        for (int j = 0; j < GGML_MAX_SRC; ++j) saved_src[i][j] = nd->src[j];
    }
    const auto restore_graph = [&]() {
        ggml_tensor** nodes = ggml_graph_nodes(g.gf);
        for (int i = 0; i < n_nodes; ++i) {
            nodes[i] = saved_order[i];
            for (int j = 0; j < GGML_MAX_SRC; ++j)
                saved_order[i]->src[j] = saved_src[i][j];
        }
    };
    if (!backend_ctx_graph_alloc(s.be, g.gf, k)) {
        restore_graph();
        return fail(s, ERR_INFERENCE, "segment alloc failed");
    }
    for (const auto& up : g.uploads) {
        ggml_backend_tensor_set(up.t, up.data.data(), 0,
                                up.data.size() * sizeof(float));
    }
    for (size_t j = 0; j < g.inputs.size(); ++j) {
        auto it = hv.find(seg.inputs[j]);
        if (it == hv.end() || !upload(g.inputs[j], it->second))
            return fail(s, ERR_INFERENCE,
                        "segment input missing: " + seg.inputs[j]);
    }
    const int st = backend_ctx_graph_compute(s.be, g.gf, k);
    restore_graph();
    if (st == (int)GGML_STATUS_ABORTED)
        return fail(s, ERR_INFERENCE, "inference cancelled");
    if (st != (int)GGML_STATUS_SUCCESS)
        return fail(s, ERR_INFERENCE, "segment compute failed");
    for (size_t j = 0; j < g.outputs.size(); ++j) {
        const TensorInfo* ti = s.model.find(seg.outputs[j]);
        if (!ti) return fail(s, ERR_INFERENCE, "no shape for segment output");
        hv[seg.outputs[j]] = host_from_tensor(g.outputs[j], ti->shape);
    }
    return OK;
}

// -- host evaluator (ONNX semantics for the audited boundary plumbing) -----

const HostVal* need(const HostStore& hv,
                    const std::string& name,
                    std::string* err) {
    auto it = hv.find(name);
    if (it == hv.end()) {
        *err = "host value missing: " + name;
        return nullptr;
    }
    return &it->second;
}

/* ONNX TopK: descending values, ties broken by ascending index, sorted
 * output. partial_sort over (value, index) pairs keeps that contract
 * exactly; O(n log k) per slice. */
bool host_topk(const Node& nd,
               const HostStore& hv,
               HostStore& out,
               std::string* err) {
    const HostVal* x = need(hv, nd.inputs[0], err);
    const HostVal* kv = need(hv, nd.inputs[1], err);
    if (!x || !kv) return false;
    const int r = (int)x->shape.size();
    const int ax = (int)norm_axis(attr_int(nd, "axis", -1), r);
    if (attr_int(nd, "largest", 1) != 1 || attr_int(nd, "sorted", 1) != 1) {
        *err = "TopK variant not in the audited export";
        return false;
    }
    const int64_t k = kv->is_int ? kv->i[0] : (int64_t)kv->f[0];
    const int64_t dim = x->shape[ax];
    if (k <= 0 || k > dim) {
        *err = "TopK k out of range";
        return false;
    }
    std::vector<int64_t> oshape = x->shape;
    oshape[ax] = k;
    const int64_t outer = numel_of(
            std::vector<int64_t>(x->shape.begin(), x->shape.begin() + ax));
    const int64_t inner = numel_of(
            std::vector<int64_t>(x->shape.begin() + ax + 1, x->shape.end()));
    HostVal vals, idx;
    vals.shape = idx.shape = oshape;
    vals.f.resize(outer * k * inner);
    idx.is_int = true;
    idx.i.resize(outer * k * inner);
    std::vector<std::pair<float, int64_t>> row(dim);
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
            for (int64_t d = 0; d < dim; ++d)
                row[d] = {x->at((o * dim + d) * inner + i), d};
            std::partial_sort(row.begin(), row.begin() + k, row.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first)
                                      return a.first > b.first;
                                  return a.second < b.second;
                              });
            for (int64_t j = 0; j < k; ++j) {
                const int64_t off = (o * k + j) * inner + i;
                vals.f[off] = row[j].first;
                idx.i[off] = row[j].second;
            }
        }
    }
    out[nd.outputs[0]] = std::move(vals);
    if (nd.outputs.size() > 1 && !nd.outputs[1].empty())
        out[nd.outputs[1]] = std::move(idx);
    return true;
}

/* ONNX GatherElements: out[i0..i_{a-1}, j, i_{a+1}..] =
 * data[i0..i_{a-1}, indices[...j...], i_{a+1}..] along axis a. */
bool host_gather_elements(const Node& nd,
                          const HostStore& hv,
                          HostStore& out,
                          std::string* err) {
    const HostVal* data = need(hv, nd.inputs[0], err);
    const HostVal* idx = need(hv, nd.inputs[1], err);
    if (!data || !idx) return false;
    const int r = (int)data->shape.size();
    const int ax = (int)norm_axis(attr_int(nd, "axis", 0), r);
    const auto dst = strides_of(data->shape);
    const auto ist = strides_of(idx->shape);
    HostVal v;
    v.shape = idx->shape;
    v.is_int = data->is_int;
    const int64_t n = numel_of(idx->shape);
    if (v.is_int)
        v.i.resize(n);
    else
        v.f.resize(n);
    std::vector<int64_t> coord(r);
    for (int64_t k = 0; k < n; ++k) {
        int64_t rem = k;
        for (int d = 0; d < r; ++d) {
            coord[d] = rem / ist[d];
            rem %= ist[d];
        }
        const int64_t src_idx = idx->is_int ? idx->i[k] : (int64_t)idx->f[k];
        if (src_idx < 0 || src_idx >= data->shape[ax]) {
            *err = "GatherElements index out of range";
            return false;
        }
        int64_t off = 0;
        for (int d = 0; d < r; ++d)
            off += (d == ax ? src_idx : coord[d]) * dst[d];
        if (v.is_int)
            v.i[k] = data->i[off];
        else
            v.f[k] = data->f[off];
    }
    out[nd.outputs[0]] = std::move(v);
    return true;
}

bool host_tile(const Node& nd,
               const HostStore& hv,
               HostStore& out,
               std::string* err) {
    const HostVal* x = need(hv, nd.inputs[0], err);
    const HostVal* rep = need(hv, nd.inputs[1], err);
    if (!x || !rep) return false;
    const int r = (int)x->shape.size();
    if ((int)rep->shape.size() != 1 || rep->shape[0] != r) {
        *err = "Tile repeats rank";
        return false;
    }
    HostVal v;
    v.is_int = x->is_int;
    v.shape.resize(r);
    for (int d = 0; d < r; ++d) {
        const int64_t rp = rep->is_int ? rep->i[d] : (int64_t)rep->f[d];
        v.shape[d] = x->shape[d] * rp;
    }
    const auto src_st = strides_of(x->shape);
    const auto dst_st = strides_of(v.shape);
    const int64_t n = numel_of(v.shape);
    if (v.is_int)
        v.i.resize(n);
    else
        v.f.resize(n);
    std::vector<int64_t> coord(r);
    for (int64_t k = 0; k < n; ++k) {
        int64_t rem = k, off = 0;
        for (int d = 0; d < r; ++d) {
            coord[d] = rem / dst_st[d];
            rem %= dst_st[d];
            off += (coord[d] % x->shape[d]) * src_st[d];
        }
        if (v.is_int)
            v.i[k] = x->i[off];
        else
            v.f[k] = x->f[off];
    }
    out[nd.outputs[0]] = std::move(v);
    return true;
}

bool host_unsqueeze(const Node& nd,
                    const HostStore& hv,
                    HostStore& out,
                    std::string* err) {
    const HostVal* x = need(hv, nd.inputs[0], err);
    const HostVal* axes = need(hv, nd.inputs[1], err);
    if (!x || !axes) return false;
    const int r = (int)x->shape.size();
    const int orank = r + (int)axes->shape[0];
    HostVal v = *x;
    v.shape.assign(orank, 0);
    std::vector<bool> is_axis(orank, false);
    for (int64_t a : axes->i) {
        const int64_t na = norm_axis(a, orank);
        if (na < 0 || na >= orank) {
            *err = "Unsqueeze axis out of range";
            return false;
        }
        is_axis[na] = true;
    }
    int src = 0;
    for (int d = 0; d < orank; ++d)
        v.shape[d] = is_axis[d] ? 1 : x->shape[src++];
    out[nd.outputs[0]] = std::move(v);
    return true;
}

bool host_cast(const Node& nd,
               const HostStore& hv,
               HostStore& out,
               std::string* err) {
    const HostVal* x = need(hv, nd.inputs[0], err);
    if (!x) return false;
    const int64_t to = attr_int(nd, "to", 1);
    HostVal v;
    v.shape = x->shape;
    const int64_t n = numel_of(x->shape);
    if (to == 1) {  // float
        v.f.resize(n);
        for (int64_t k = 0; k < n; ++k) v.f[k] = x->at(k);
    } else if (to == 6 || to == 7 || to == 9) {  // int32 / int64 / bool
        v.is_int = true;
        v.i.resize(n);
        for (int64_t k = 0; k < n; ++k)
            v.i[k] = x->is_int ? x->i[k] : (int64_t)x->f[k];
    } else {
        *err = "Cast target type not in the audited export";
        return false;
    }
    out[nd.outputs[0]] = std::move(v);
    return true;
}

/* Elementwise Div / Mul / Sub with numpy right-aligned broadcasting. Both
 * integer operands keep exact int64 semantics (ONNX integer division). */
bool host_binop(const Node& nd,
                const HostStore& hv,
                HostStore& out,
                std::string* err) {
    const HostVal* a = need(hv, nd.inputs[0], err);
    const HostVal* b = need(hv, nd.inputs[1], err);
    if (!a || !b) return false;
    const TensorInfo* ti = nullptr;  // resolved by caller via out shape
    (void)ti;
    const int r = (int)std::max(a->shape.size(), b->shape.size());
    auto pad = [r](const std::vector<int64_t>& s) {
        std::vector<int64_t> p(r, 1);
        for (size_t i = 0; i < s.size(); ++i) p[r - s.size() + i] = s[i];
        return p;
    };
    const auto as = pad(a->shape), bs = pad(b->shape);
    HostVal v;
    v.shape.resize(r);
    for (int d = 0; d < r; ++d) {
        if (as[d] != bs[d] && as[d] != 1 && bs[d] != 1) {
            *err = "binop broadcast mismatch";
            return false;
        }
        v.shape[d] = std::max(as[d], bs[d]);
    }
    v.is_int = a->is_int && b->is_int;
    const auto ast = strides_of(as), bst = strides_of(bs),
               vst = strides_of(v.shape);
    const int64_t n = numel_of(v.shape);
    if (v.is_int)
        v.i.resize(n);
    else
        v.f.resize(n);
    const bool is_div = nd.op == "Div", is_sub = nd.op == "Sub";
    std::vector<int64_t> coord(r);
    for (int64_t k = 0; k < n; ++k) {
        int64_t rem = k, oa = 0, ob = 0;
        for (int d = 0; d < r; ++d) {
            coord[d] = rem / vst[d];
            rem %= vst[d];
            oa += (as[d] == 1 ? 0 : coord[d]) * ast[d];
            ob += (bs[d] == 1 ? 0 : coord[d]) * bst[d];
        }
        if (v.is_int) {
            const int64_t x = a->i[oa], y = b->i[ob];
            v.i[k] = is_div ? (y != 0 ? x / y : 0) : (is_sub ? x - y : x * y);
        } else {
            const float x = a->at(oa), y = b->at(ob);
            v.f[k] = is_div ? (y != 0.f ? x / y : 0.f)
                            : (is_sub ? x - y : x * y);
        }
    }
    out[nd.outputs[0]] = std::move(v);
    return true;
}

bool eval_host_node(const Model& m,
                    const Node& nd,
                    HostStore& hv,
                    std::string* err) {
    if (nd.op == "TopK") return host_topk(nd, hv, hv, err);
    if (nd.op == "GatherElements") return host_gather_elements(nd, hv, hv, err);
    if (nd.op == "Tile") return host_tile(nd, hv, hv, err);
    if (nd.op == "Unsqueeze") return host_unsqueeze(nd, hv, hv, err);
    if (nd.op == "Cast") return host_cast(nd, hv, hv, err);
    if (nd.op == "Div" || nd.op == "Mul" || nd.op == "Sub")
        return host_binop(nd, hv, hv, err);
    *err = "runtime host op not supported: " + nd.op + " (" + nd.name + ")";
    return false;
}

}  // namespace

int64_t HostVal::numel() const { return numel_of(shape); }

Session::~Session() = default;
// Member destruction order is the reverse of declaration: graphs (which
// reference the weight tensors) before weights, weights (whose buffer free
// needs the backend) before the backend bundle's leases.

bool Session::load(const std::string& gguf_path,
                   const std::string& device,
                   int n_threads) {
    if (!model.load(gguf_path, &error)) return false;
    be = init_backend_ctx(n_threads, device, &error);
    if (!be.cpu) return false;
    if (!realize_weights(model, backend_ctx_weight_buft(be), &weights, &error))
        return false;
    if (model.segments.size() != 3) {
        error = "audited plan must have three device segments";
        return false;
    }
    for (int k = 0; k < 3; ++k) {
        if (!build_segment_graph(model, model.segments[k], weights, &graphs[k],
                                 &error))
            return false;
    }
    ready = true;
    return true;
}

Status Session::detect(const aicore_image_view& image,
                       float threshold,
                       uint32_t top_k) {
    detections.clear();
    timings = aicore_pipeline_timings{};
    timings.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    if (!ready) return fail(*this, ERR_MODEL_LOAD, "model not loaded");
    const auto t0 = Clock::now();

    // -- preprocess: dfine.py letterbox (ratio resize, centred pad, 1/255).
    aicore::img::Image img;
    if (!aicore::img::image_from_view(image, img) || img.empty())
        return fail(*this, ERR_INVALID_ARG, "invalid image view");
    const int S = model.image_size;
    const int w = img.width, h = img.height;
    const double ratio = std::min((double)S / w, (double)S / h);
    const int nw = std::max(1, (int)(w * ratio));
    const int nh = std::max(1, (int)(h * ratio));
    const int pad_x = (S - nw) / 2, pad_y = (S - nh) / 2;
    std::vector<uint8_t> resized((size_t)nw * nh * 3);
    aicore::img::cv_resize_linear_u8(img, resized.data(), nw, nh, 3);
    HostVal images;
    images.shape = {1, 3, S, S};
    images.f.assign((size_t)3 * S * S, 0.f);
    for (int y = 0; y < nh; ++y) {
        const uint8_t* row = resized.data() + (size_t)y * nw * 3;
        for (int x = 0; x < nw; ++x) {
            const size_t dst = (size_t)(pad_y + y) * S + (pad_x + x);
            for (int c = 0; c < 3; ++c)
                images.f[(size_t)c * S * S + dst] =
                        row[(size_t)x * 3 + c] * (1.f / 255.f);
        }
    }
    HostVal sizes;
    sizes.shape = {1, 2};
    sizes.is_int = true;
    sizes.i = {S, S};  // upstream: the padded canvas size, not the image
    if (dfine_probe_use_blob) images.f = dfine_probe_blob;
    timings.preprocess_ms = ms_since(t0);
    timings.valid_fields |= AICORE_TIMING_PREPROCESS;

    // -- inference: three device segments joined by host selectors.
    const auto t1 = Clock::now();
    HostStore hv;
    seed_host(model, hv);
    hv["images"] = std::move(images);
    hv["orig_target_sizes"] = std::move(sizes);
    int next_seg = 0;
    auto seg_ready = [&](int k) {
        for (const auto& in : model.segments[k].inputs)
            if (!hv.count(in)) return false;
        return true;
    };
    for (size_t i = 0; i < model.nodes.size(); ++i) {
        // A device segment runs as soon as every input leaf is available.
        // Host plumbing inside its index range (e.g. the box-scale Cast at
        // node 872 feeding SEG2) can produce an input after the segment's
        // first node index, so a fixed begin-index trigger would race it.
        while (next_seg < 3 && seg_ready(next_seg)) {
            const Status st = run_segment(*this, next_seg, hv);
            if (st != OK) return st;
            ++next_seg;
        }
        const Node& nd = model.nodes[i];
        bool in_segment = false, has_device_out = false;
        for (const auto& seg : model.segments)
            if ((int)i >= seg.begin && (int)i < seg.end) in_segment = true;
        for (const auto& o : nd.outputs) {
            const TensorInfo* ti = model.find(o);
            if (ti && !ti->host) has_device_out = true;
        }
        const bool boundary =
                std::find(model.boundaries.begin(), model.boundaries.end(),
                          (int)i) != model.boundaries.end();
        // Device-lowered nodes run inside their segment graph; everything
        // else (host plumbing and the data-dependent boundary selectors)
        // is evaluated here unless it was folded at load.
        if (in_segment && has_device_out && !boundary) continue;
        bool runtime = false;
        for (const auto& o : nd.outputs)
            if (!o.empty() && !model.consts.count(o)) runtime = true;
        if (!runtime) continue;
        std::string herr;
        if (!eval_host_node(model, nd, hv, &herr))
            return fail(*this, ERR_INFERENCE, herr);
    }
    timings.inference_ms = ms_since(t1);
    timings.valid_fields |= AICORE_TIMING_INFERENCE;

    // -- postprocess: threshold + (box - pad) / ratio, clipped to the image.
    const auto t2 = Clock::now();
    std::string perr;
    const HostVal* labels = need(hv, "labels", &perr);
    const HostVal* boxes = need(hv, "boxes", &perr);
    const HostVal* scores = need(hv, "scores", &perr);
    if (!labels || !boxes || !scores) return fail(*this, ERR_INFERENCE, perr);
    const float thr = threshold > 0.f ? threshold : model.conf_threshold;
    const int64_t nq = labels->numel();
    for (int64_t q = 0; q < nq; ++q) {
        const float score = scores->at(q);
        if (score < thr) continue;  // sorted descending: could break, but
        const uint32_t cls = (uint32_t)labels->at(q);  // keep filter exact
        if (!class_filter.empty() &&
            std::find(class_filter.begin(), class_filter.end(), cls) ==
                    class_filter.end())
            continue;
        Detection d;
        d.class_id = cls;
        d.score = score;
        const float bx1 = boxes->at(q * 4 + 0);
        const float by1 = boxes->at(q * 4 + 1);
        const float bx2 = boxes->at(q * 4 + 2);
        const float by2 = boxes->at(q * 4 + 3);
        d.x1 = std::max(0.f, std::min((float)w, (bx1 - pad_x) / (float)ratio));
        d.y1 = std::max(0.f, std::min((float)h, (by1 - pad_y) / (float)ratio));
        d.x2 = std::max(0.f, std::min((float)w, (bx2 - pad_x) / (float)ratio));
        d.y2 = std::max(0.f, std::min((float)h, (by2 - pad_y) / (float)ratio));
        detections.push_back(d);
        if (top_k > 0 && detections.size() >= top_k) break;
    }
    timings.postprocess_ms = ms_since(t2);
    timings.valid_fields |= AICORE_TIMING_POSTPROCESS;
    timings.e2e_ms = ms_since(t0);
    timings.valid_fields |= AICORE_TIMING_E2E;
    error.clear();
    return OK;
}

}  // namespace dfine