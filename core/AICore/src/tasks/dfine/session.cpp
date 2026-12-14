// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/dfine/session.hpp"

#include <QChar>
#include <QString>
#include <QVector>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>

#include "common/aicore_log.hpp"
#include "common/ggml_backend_utils.hpp"
#include "common/image_utils.hpp"
#include "ggml-backend.h"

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

Status run_segment(Session& s,
                   int k,
                   HostStore& hv,
                   SegmentGraph* specialized = nullptr,
                   const Segment* specialized_plan = nullptr) {
    SegmentGraph& g = specialized ? *specialized : s.graphs[k];
    const Segment& seg =
            specialized_plan ? *specialized_plan : s.model.segments[k];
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
    const bool gpu_stage =
            s.be.gpu &&
            (s.model.clip_image || s.model.clip_text ||
             s.model.classification || s.model.pose || s.model.lane ||
             s.model.embedded_nms || s.model.variant == "yolox_l");
    bool allocated = false;
    if (gpu_stage) {
        // Pin after reset, before allocation: otherwise input-only layout
        // operations inherit the host input's placement before the first Conv.
        const size_t required = size_t(n_nodes) + size_t(ggml_graph_size(g.gf));
        if (required > s.be.sched_graph_size[k]) {
            ggml_backend_sched_free(s.be.sched[k]);
            s.be.sched[k] =
                    ggml_common::new_gpu_sched({s.be.gpu}, s.be.cpu, required);
            s.be.sched_graph_size[k] = required;
        }
        if (!s.be.sched[k])
            return fail(s, ERR_INFERENCE, "GPU scheduler allocation failed");
        ggml_backend_sched_reset(s.be.sched[k]);
        for (auto* input : g.inputs)
            ggml_backend_sched_set_tensor_backend(s.be.sched[k], input,
                                                  s.be.gpu);
        // Folded selector results are upload leaves too. Pin their storage
        // before views inherit it; a device CONT must never read a host view.
        for (const auto& up : g.uploads)
            ggml_backend_sched_set_tensor_backend(s.be.sched[k], up.t,
                                                  s.be.gpu);
        for (auto* node : saved_order) {
            if (!ggml_backend_supports_op(s.be.gpu, node))
                return fail(s, ERR_INFERENCE,
                            "GPU stage does not support: " +
                                    std::string(ggml_op_name(node->op)));
            ggml_backend_sched_set_tensor_backend(s.be.sched[k], node,
                                                  s.be.gpu);
        }
        allocated = ggml_backend_sched_alloc_graph(s.be.sched[k], g.gf);
    } else {
        allocated = backend_ctx_graph_alloc(s.be, g.gf, k);
    }
    if (!allocated) {
        restore_graph();
        return fail(s, ERR_INFERENCE, "segment alloc failed");
    }
    // These source-F32 stages require device execution, never CPU fallback.
    if (gpu_stage) {
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor* node = saved_order[i];
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
                node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
                node->op == GGML_OP_TRANSPOSE)
                continue;
            if (ggml_backend_sched_get_tensor_backend(s.be.sched[k], node) !=
                s.be.gpu) {
                const std::string op = ggml_op_name(node->op);
                restore_graph();
                return fail(s, ERR_INFERENCE,
                            "GPU stage requires CPU fallback: " + op);
            }
        }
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
    if (nd.inputs.size() < 2) {
        *err = "Tile/Expand requires data and repeats inputs";
        return false;
    }
    const HostVal* x = need(hv, nd.inputs[0], err);
    const HostVal* rep = need(hv, nd.inputs[1], err);
    if (!x || !rep) return false;
    auto shape = x->shape;
    const bool expand = nd.op == "Expand";
    if (expand && rep->shape.size() == 1 &&
        rep->shape[0] > int64_t(shape.size()))
        shape.insert(shape.begin(), size_t(rep->shape[0]) - shape.size(), 1);
    const int r = int(shape.size());
    if ((int)rep->shape.size() != 1 || rep->shape[0] != r) {
        *err = "Tile repeats rank";
        return false;
    }
    if (rep->numel() != r ||
        (rep->is_int ? rep->i.size() : rep->f.size()) !=
                static_cast<size_t>(r) ||
        (x->is_int ? x->i.size() : x->f.size()) !=
                static_cast<size_t>(x->numel())) {
        *err = "Tile/Expand input storage does not match shape (" + nd.name +
               ", data=" + std::to_string(x->numel()) + "/" +
               std::to_string(x->is_int ? x->i.size() : x->f.size()) +
               ", repeats=" + std::to_string(rep->numel()) + "/" +
               std::to_string(rep->is_int ? rep->i.size() : rep->f.size()) +
               ")";
        return false;
    }
    HostVal v;
    v.is_int = x->is_int;
    v.shape.resize(r);
    for (int d = 0; d < r; ++d) {
        const int64_t rp = rep->is_int ? rep->i[d] : (int64_t)rep->f[d];
        if (expand && shape[d] != 1 && rp != 1 && shape[d] != rp) {
            *err = "Expand broadcast mismatch";
            return false;
        }
        v.shape[d] = expand ? (shape[d] == 1 ? rp : shape[d]) : shape[d] * rp;
    }
    const auto src_st = strides_of(shape);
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
            off += (coord[d] % shape[d]) * src_st[d];
        }
        if (v.is_int)
            v.i[k] = x->i[off];
        else
            v.f[k] = x->f[off];
    }
    out[nd.outputs[0]] = std::move(v);
    return true;
}

bool host_gather_nd(const Node& nd, HostStore& hv, std::string* err) {
    const HostVal* data = need(hv, nd.inputs[0], err);
    const HostVal* indices = need(hv, nd.inputs[1], err);
    if (!data || !indices || indices->shape.empty() ||
        attr_int(nd, "batch_dims", 0) != 0)
        return false;
    const int64_t depth = indices->shape.back();
    if (depth <= 0 || depth > static_cast<int64_t>(data->shape.size())) {
        *err = "GatherND index depth out of range";
        return false;
    }
    HostVal result;
    result.is_int = data->is_int;
    result.shape.assign(indices->shape.begin(), indices->shape.end() - 1);
    result.shape.insert(result.shape.end(), data->shape.begin() + depth,
                        data->shape.end());
    const auto strides = strides_of(data->shape);
    const int64_t slices = indices->numel() / depth;
    const int64_t size = numel_of(std::vector<int64_t>(
            data->shape.begin() + depth, data->shape.end()));
    if (result.is_int)
        result.i.resize(slices * size);
    else
        result.f.resize(slices * size);
    for (int64_t i = 0; i < slices; ++i) {
        int64_t offset = 0;
        for (int64_t j = 0; j < depth; ++j) {
            int64_t index = indices->is_int
                                    ? indices->i[i * depth + j]
                                    : int64_t(indices->f[i * depth + j]);
            if (index < 0) index += data->shape[j];
            if (index < 0 || index >= data->shape[j]) {
                *err = "GatherND index out of range";
                return false;
            }
            offset += index * strides[j];
        }
        if (result.is_int)
            std::copy_n(data->i.data() + offset, size,
                        result.i.data() + i * size);
        else
            std::copy_n(data->f.data() + offset, size,
                        result.f.data() + i * size);
    }
    hv[nd.outputs[0]] = std::move(result);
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
            v.i[k] = to == 9     ? x->at(k) != 0.f
                     : x->is_int ? x->i[k]
                                 : (int64_t)x->f[k];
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
        v.shape[d] = as[d] == 1 ? bs[d] : as[d];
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
            if (nd.op == "Mod") {
                if (y == 0) {
                    *err = "integer Mod by zero";
                    return false;
                }
                v.i[k] = x % y;
                if (v.i[k] && (v.i[k] < 0) != (y < 0)) v.i[k] += y;
            } else if (nd.op == "Min")
                v.i[k] = std::min(x, y);
            else if (nd.op == "Equal")
                v.i[k] = x == y;
            else if (nd.op == "Less")
                v.i[k] = x < y;
            else if (nd.op == "Greater")
                v.i[k] = x > y;
            else if (nd.op == "And")
                v.i[k] = x != 0 && y != 0;
            else if (nd.op == "Add")
                v.i[k] = x + y;
            else
                v.i[k] = is_div ? (y != 0 ? x / y : 0)
                                : (is_sub ? x - y : x * y);
        } else {
            const float x = a->at(oa), y = b->at(ob);
            v.f[k] = nd.op == "Less"      ? float(x < y)
                     : nd.op == "Greater" ? float(x > y)
                     : nd.op == "Equal"   ? float(x == y)
                     : nd.op == "Min"     ? std::min(x, y)
                     : nd.op == "Add"     ? x + y
                     : is_div             ? (y != 0.f ? x / y : 0.f)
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
    if (nd.op == "Range") {
        const auto* start =
                nd.inputs.size() > 0 ? need(hv, nd.inputs[0], err) : nullptr;
        const auto* limit =
                nd.inputs.size() > 1 ? need(hv, nd.inputs[1], err) : nullptr;
        const auto* delta =
                nd.inputs.size() > 2 ? need(hv, nd.inputs[2], err) : nullptr;
        if (!start || !limit || !delta || start->numel() != 1 ||
            limit->numel() != 1 || delta->numel() != 1 || delta->at(0) == 0.f) {
            *err = "invalid runtime Range inputs";
            return false;
        }
        HostVal result;
        result.is_int = start->is_int && limit->is_int && delta->is_int;
        const double distance = double(limit->at(0)) - start->at(0);
        const double step = delta->at(0);
        const int64_t count =
                std::max<int64_t>(0, int64_t(std::ceil(distance / step)));
        result.shape = {count};
        if (result.is_int) {
            result.i.reserve(count);
            for (int64_t i = 0; i < count; ++i)
                result.i.push_back(start->i[0] + i * delta->i[0]);
        } else {
            result.f.reserve(count);
            for (int64_t i = 0; i < count; ++i)
                result.f.push_back(start->at(0) + float(i) * delta->at(0));
        }
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "TopK") return host_topk(nd, hv, hv, err);
    if (nd.op == "GatherElements") return host_gather_elements(nd, hv, hv, err);
    if (nd.op == "GatherND") return host_gather_nd(nd, hv, err);
    if (nd.op == "Tile" || nd.op == "Expand") return host_tile(nd, hv, hv, err);
    if (nd.op == "Unsqueeze") return host_unsqueeze(nd, hv, hv, err);
    if (nd.op == "Cast") return host_cast(nd, hv, hv, err);
    if (nd.op == "Gather") {
        const auto* input = need(hv, nd.inputs[0], err);
        const auto* indices = need(hv, nd.inputs[1], err);
        // RiO's runtime size plumbing selects height/width from [1,2].
        if (!input || !indices || input->shape != std::vector<int64_t>{1, 2} ||
            !input->is_int || !indices->is_int || !indices->shape.empty() ||
            norm_axis(attr_int(nd, "axis", 0), 2) != 1 || indices->i[0] < -2 ||
            indices->i[0] >= 2) {
            *err = "unsupported runtime size Gather";
            return false;
        }
        HostVal result;
        result.shape = {1};
        result.is_int = true;
        result.i = {input->i[(indices->i[0] + 2) % 2]};
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Reciprocal") {
        const auto* input = need(hv, nd.inputs[0], err);
        if (!input || input->is_int) return false;
        HostVal result = *input;
        for (auto& value : result.f) value = 1.f / value;
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Transpose") {
        const auto* source = need(hv, nd.inputs[0], err);
        const auto* info = m.find(nd.outputs[0]);
        if (!source || !info || source->shape.size() != info->shape.size())
            return false;
        std::vector<int64_t> permutation(source->shape.size());
        if (nd.attrs.isMember("perm")) {
            const auto& values = nd.attrs["perm"];
            if (!values.isArray() || values.size() != permutation.size())
                return false;
            for (size_t i = 0; i < permutation.size(); ++i)
                permutation[i] = values[Json::ArrayIndex(i)].asInt();
        } else {
            for (size_t i = 0; i < permutation.size(); ++i)
                permutation[i] = int64_t(permutation.size() - 1 - i);
        }
        HostVal result;
        result.shape = info->shape;
        result.is_int = source->is_int;
        const int64_t count = numel_of(result.shape);
        if (result.is_int)
            result.i.resize(count);
        else
            result.f.resize(count);
        const auto input_strides = strides_of(source->shape);
        const auto output_strides = strides_of(result.shape);
        std::vector<int64_t> coord(result.shape.size());
        for (int64_t linear = 0; linear < count; ++linear) {
            int64_t remainder = linear, source_offset = 0;
            for (size_t axis = 0; axis < result.shape.size(); ++axis) {
                coord[axis] = remainder / output_strides[axis];
                remainder %= output_strides[axis];
                source_offset += coord[axis] * input_strides[permutation[axis]];
            }
            if (result.is_int)
                result.i[linear] = source->i[source_offset];
            else
                result.f[linear] = source->f[source_offset];
        }
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Concat") {
        const auto* info = m.find(nd.outputs[0]);
        if (!info) return false;
        HostVal result;
        result.shape = info->shape;
        const int axis =
                int(norm_axis(attr_int(nd, "axis", 0), result.shape.size()));
        const int64_t outer = numel_of(std::vector<int64_t>(
                result.shape.begin(), result.shape.begin() + axis));
        const int64_t inner = numel_of(std::vector<int64_t>(
                result.shape.begin() + axis + 1, result.shape.end()));
        const auto* first = need(hv, nd.inputs[0], err);
        if (!first) return false;
        result.is_int = first->is_int;
        if (result.is_int)
            result.i.resize(numel_of(result.shape));
        else
            result.f.resize(numel_of(result.shape));
        int64_t offset = 0;
        for (const auto& name : nd.inputs) {
            const auto* input = need(hv, name, err);
            if (!input || input->is_int != result.is_int) return false;
            const int64_t size = input->shape[axis] * inner;
            for (int64_t o = 0; o < outer; ++o) {
                const int64_t dst = o * result.shape[axis] * inner + offset;
                if (result.is_int)
                    std::copy_n(input->i.data() + o * size, size,
                                result.i.data() + dst);
                else
                    std::copy_n(input->f.data() + o * size, size,
                                result.f.data() + dst);
            }
            offset += size;
        }
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Div" || nd.op == "Mul" || nd.op == "Sub" || nd.op == "Add" ||
        nd.op == "Mod" || nd.op == "Equal" || nd.op == "And" || nd.op == "Min")
        return host_binop(nd, hv, hv, err);
    if (nd.op == "Sign" || nd.op == "Not") {
        const auto* input = need(hv, nd.inputs[0], err);
        if (!input) return false;
        HostVal result = *input;
        result.is_int = true;
        result.i.resize(input->numel());
        for (int64_t i = 0; i < input->numel(); ++i) {
            const float x = input->at(i);
            result.i[i] =
                    nd.op == "Not" ? x == 0.f : int(x > 0.f) - int(x < 0.f);
        }
        result.f.clear();
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Reshape" || nd.op == "Squeeze" || nd.op == "Identity") {
        const auto* input = need(hv, nd.inputs[0], err);
        const auto* info = m.find(nd.outputs[0]);
        if (!input || !info) return false;
        HostVal result = *input;
        result.shape = info->shape;
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    *err = "runtime host op not supported: " + nd.op + " (" + nd.name + ")";
    return false;
}

// Embedded ONNX NMS changes the downstream tensor extents. Specialize each
// device segment from the actual selector values, retaining the exported graph.
void remember_host(Model& m, const std::string& name, const HostVal& value) {
    HostConst c;
    c.shape = value.shape;
    c.is_int = value.is_int;
    c.i = value.i;
    c.f = value.f;
    if (c.is_int) {
        c.f.resize(c.i.size());
        for (size_t i = 0; i < c.i.size(); ++i) c.f[i] = float(c.i[i]);
    }
    m.consts[name] = std::move(c);
    m.info[name] = {value.shape, true, value.is_int ? 7 : 1};
}

bool embedded_host_node(Model& m,
                        const Node& nd,
                        HostStore& hv,
                        std::string* err) {
    auto input = [&](size_t i) -> const HostVal* {
        return i < nd.inputs.size() ? need(hv, nd.inputs[i], err) : nullptr;
    };
    if (nd.op == "NonMaxSuppression") {
        const auto* boxes = input(0);
        const auto* scores = input(1);
        const auto* limit = input(2);
        const auto* overlap = input(3);
        const auto* threshold = input(4);
        if (!boxes || !scores || !limit || !overlap || !threshold ||
            boxes->shape.size() != 3 || scores->shape.size() != 3 ||
            attr_int(nd, "center_point_box", 0) != 0)
            return false;
        HostVal result;
        result.is_int = true;
        const int64_t count = boxes->shape[1], classes = scores->shape[1];
        for (int64_t b = 0; b < boxes->shape[0]; ++b) {
            for (int64_t c = 0; c < classes; ++c) {
                std::vector<int64_t> order, keep;
                for (int64_t i = 0; i < count; ++i)
                    if (scores->at((b * classes + c) * count + i) >
                        threshold->at(0))
                        order.push_back(i);
                std::stable_sort(
                        order.begin(), order.end(), [&](int64_t a, int64_t d) {
                            return scores->at((b * classes + c) * count + a) >
                                   scores->at((b * classes + c) * count + d);
                        });
                for (int64_t i : order) {
                    if (int64_t(keep.size()) >= int64_t(limit->at(0))) break;
                    bool suppressed = false;
                    const int64_t p = (b * count + i) * 4;
                    const float ax0 = std::min(boxes->at(p), boxes->at(p + 2)),
                                ax1 = std::max(boxes->at(p), boxes->at(p + 2));
                    const float ay0 = std::min(boxes->at(p + 1),
                                               boxes->at(p + 3)),
                                ay1 = std::max(boxes->at(p + 1),
                                               boxes->at(p + 3));
                    for (int64_t j : keep) {
                        const int64_t q = (b * count + j) * 4;
                        const float bx0 = std::min(boxes->at(q),
                                                   boxes->at(q + 2)),
                                    bx1 = std::max(boxes->at(q),
                                                   boxes->at(q + 2));
                        const float by0 = std::min(boxes->at(q + 1),
                                                   boxes->at(q + 3)),
                                    by1 = std::max(boxes->at(q + 1),
                                                   boxes->at(q + 3));
                        const float intersection =
                                std::max(0.f, std::min(ax1, bx1) -
                                                      std::max(ax0, bx0)) *
                                std::max(0.f, std::min(ay1, by1) -
                                                      std::max(ay0, by0));
                        const float area = (ax1 - ax0) * (ay1 - ay0) +
                                           (bx1 - bx0) * (by1 - by0) -
                                           intersection;
                        if (area > 0.f &&
                            intersection / area > overlap->at(0)) {
                            suppressed = true;
                            break;
                        }
                    }
                    if (!suppressed) {
                        keep.push_back(i);
                        result.i.insert(result.i.end(), {b, c, i});
                    }
                }
            }
        }
        result.shape = {int64_t(result.i.size() / 3), 3};
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "ConstantOfShape" || nd.op == "Range") {
        const auto* a = input(0);
        if (!a) return false;
        HostVal result;
        if (nd.op == "ConstantOfShape") {
            for (int64_t i = 0; i < a->numel(); ++i)
                result.shape.push_back(a->is_int ? a->i[i] : int64_t(a->at(i)));
            result.is_int = nd.attrs["value"].get("dtype", 1).asInt() != 1;
            const float value =
                    nd.attrs["value"]["values"].empty()
                            ? 0.f
                            : nd.attrs["value"]["values"][0].asFloat();
            if (result.is_int)
                result.i.assign(numel_of(result.shape), int64_t(value));
            else
                result.f.assign(numel_of(result.shape), value);
        } else {
            const auto* end = input(1);
            const auto* delta = input(2);
            if (!end || !delta || delta->at(0) == 0.f) return false;
            const int64_t n =
                    std::max(int64_t(0),
                             int64_t(std::ceil((double(end->at(0)) - a->at(0)) /
                                               delta->at(0))));
            result.shape = {n};
            result.is_int = a->is_int;
            for (int64_t i = 0; i < n; ++i) {
                if (result.is_int)
                    result.i.push_back(a->i[0] + i * delta->i[0]);
                else
                    result.f.push_back(a->at(0) + float(i) * delta->at(0));
            }
        }
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Where") {
        const auto* c = input(0);
        const auto* a = input(1);
        const auto* b = input(2);
        if (!c || !a || !b) return false;
        const auto& shape = m.info.at(nd.outputs[0]).shape;
        const auto strides = strides_of(shape);
        auto offset = [&](const HostVal& x, int64_t i) {
            int64_t off = 0, stride = 1;
            for (int d = int(x.shape.size()) - 1; d >= 0; --d) {
                const int dim = int(shape.size() - x.shape.size()) + d;
                off += (x.shape[d] == 1 ? 0 : (i / strides[dim]) % shape[dim]) *
                       stride;
                stride *= x.shape[d];
            }
            return off;
        };
        HostVal result;
        result.shape = shape;
        result.is_int = a->is_int;
        for (int64_t i = 0; i < numel_of(shape); ++i) {
            const auto* x = c->at(offset(*c, i)) != 0.f ? a : b;
            const int64_t j = offset(*x, i);
            if (result.is_int)
                result.i.push_back(x->i[j]);
            else
                result.f.push_back(x->at(j));
        }
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "ScatterND") {
        const auto* data = input(0);
        const auto* indices = input(1);
        const auto* updates = input(2);
        if (!data || !indices || !updates || !indices->is_int ||
            indices->shape.empty())
            return false;
        HostVal result = *data;
        const int64_t depth = indices->shape.back();
        if (depth < 1 || depth > int64_t(data->shape.size())) {
            *err = "invalid ScatterND index depth";
            return false;
        }
        const auto strides = strides_of(data->shape);
        const int64_t block = strides[depth - 1];
        const int64_t count = indices->numel() / depth;
        if (updates->numel() != count * block) {
            *err = "invalid ScatterND updates";
            return false;
        }
        for (int64_t i = 0; i < count; ++i) {
            int64_t offset = 0;
            for (int64_t d = 0; d < depth; ++d) {
                int64_t index = indices->i[i * depth + d];
                if (index < 0) index += data->shape[d];
                if (index < 0 || index >= data->shape[d]) {
                    *err = "ScatterND index out of range";
                    return false;
                }
                offset += index * strides[d];
            }
            for (int64_t j = 0; j < block; ++j)
                if (result.is_int)
                    result.i[offset + j] = updates->i[i * block + j];
                else
                    result.f[offset + j] = updates->at(i * block + j);
        }
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Neg" || nd.op == "Less" || nd.op == "Greater" ||
        nd.op == "Equal") {
        // Comparison inputs in these exports are integer shape/index values.
        if (nd.op != "Neg") return host_binop(nd, hv, hv, err);
        const auto* a = input(0);
        if (!a) return false;
        HostVal result = *a;
        if (result.is_int)
            for (auto& v : result.i) v = -v;
        else
            for (auto& v : result.f) v = -v;
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "Flatten") {
        const auto* a = input(0);
        if (!a) return false;
        HostVal result = *a;
        result.shape = m.info.at(nd.outputs[0]).shape;
        hv[nd.outputs[0]] = std::move(result);
        return true;
    }
    if (nd.op == "TopK" || nd.op == "Expand" || nd.op == "Tile" ||
        nd.op == "Cast" || nd.op == "GatherND" || nd.op == "GatherElements")
        return eval_host_node(m, nd, hv, err);
    // Shape/layout plumbing uses the same evaluator as load-time folding.
    std::vector<std::string> temporary;
    for (const auto& name : nd.inputs) {
        auto it = hv.find(name);
        if (it != hv.end() && !m.consts.count(name)) {
            const auto old = m.info.at(name);
            remember_host(m, name, it->second);
            m.info[name] = old;
            temporary.push_back(name);
        }
    }
    HostConst c;
    const bool ok = evaluate_host_constant(m, nd, &c);
    for (const auto& name : temporary) m.consts.erase(name);
    if (!ok) {
        *err = "embedded host op: " + nd.op + " " + nd.name;
        return false;
    }
    HostVal v;
    v.shape = c.shape;
    v.is_int = c.is_int;
    if (!v.is_int) v.f = std::move(c.f);
    if (v.is_int) v.i = std::move(c.i);
    hv[nd.outputs[0]] = std::move(v);
    return true;
}

Status execute_embedded(Session& s, HostStore& hv) {
    auto& m = s.model;
    // Runtime constants belong to this image, never a previous NMS selection.
    m.consts.clear();
    int begin = -1;
    auto flush = [&](int end) -> Status {
        if (begin < 0) return OK;
        Segment seg;
        seg.begin = begin;
        seg.end = end;
        std::map<std::string, int> producers;
        for (int i = begin; i < end; ++i)
            for (const auto& o : m.nodes[i].outputs)
                if (!m.info.at(o).host) producers[o] = i;
        for (int i = begin; i < end; ++i) {
            const auto& node = m.nodes[i];
            if (node.outputs.empty() || m.info.at(node.outputs[0]).host)
                continue;
            for (const auto& in : node.inputs) {
                if (in.empty() || producers.count(in) ||
                    m.weights.count(gguf_name(in)) || m.consts.count(in))
                    continue;
                if (std::find(seg.inputs.begin(), seg.inputs.end(), in) ==
                    seg.inputs.end())
                    seg.inputs.push_back(in);
            }
        }
        for (const auto& p : producers) {
            bool used =
                    std::find(m.graph_outputs.begin(), m.graph_outputs.end(),
                              p.first) != m.graph_outputs.end();
            for (size_t i = end; !used && i < m.nodes.size(); ++i)
                used = std::find(m.nodes[i].inputs.begin(),
                                 m.nodes[i].inputs.end(),
                                 p.first) != m.nodes[i].inputs.end();
            if (used) seg.outputs.push_back(p.first);
        }
        begin = -1;
        SegmentGraph graph;
        if (!build_segment_graph(m, seg, s.weights, &graph, &s.error))
            return ERR_INFERENCE;
        const auto status = run_segment(s, 0, hv, &graph, &seg);
        // A transient graph must outlive every scheduler reference to it.
        if (s.be.sched[0]) ggml_backend_sched_reset(s.be.sched[0]);
        return status;
    };
    for (size_t i = 0; i < m.nodes.size(); ++i) {
        const auto& node = m.nodes[i];
        const auto& op = node.op;
        bool all_host = true;
        for (const auto& in : node.inputs)
            if (!in.empty() && !m.info.at(in).host) all_host = false;
        const bool selector = op == "TopK" || op == "NonMaxSuppression" ||
                              op == "Gather" || op == "GatherND" ||
                              op == "GatherElements" || op == "Where" ||
                              op == "Expand" || op == "Tile" || op == "Cast" ||
                              op == "ScatterND";
        const bool plumbing = op == "Shape" || op == "ConstantOfShape" ||
                              op == "Range" || op == "Less" ||
                              op == "Greater" || op == "Equal";
        const bool host =
                selector || plumbing ||
                (all_host &&
                 (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" ||
                  op == "Neg" || op == "Concat" || op == "Unsqueeze" ||
                  op == "Squeeze" || op == "Reshape" || op == "Slice" ||
                  op == "Transpose" || op == "Identity" || op == "Flatten"));
        if (host && op != "Shape") {
            bool missing = false;
            for (const auto& in : node.inputs)
                if (!in.empty() && !hv.count(in)) missing = true;
            if (missing) {
                const auto st = flush(int(i));
                if (st != OK) return st;
            }
        }
        std::vector<std::vector<int64_t>> shapes;
        if (op != "NonMaxSuppression" && op != "ConstantOfShape" &&
            op != "Range") {
            if (!infer_node_shapes(m, node, &shapes))
                return fail(s, ERR_INFERENCE,
                            "dynamic shape: " + op + " " + node.name);
            for (size_t j = 0; j < node.outputs.size(); ++j)
                m.info[node.outputs[j]] = {shapes[j], host, 1};
        }
        if (host) {
            if (!embedded_host_node(m, node, hv, &s.error))
                return ERR_INFERENCE;
            for (const auto& o : node.outputs) remember_host(m, o, hv.at(o));
        } else if (begin < 0)
            begin = int(i);
    }
    return flush(int(m.nodes.size()));
}

Status execute(Session& s, HostStore& hv) {
    if (s.model.embedded_nms || s.model.lane) return execute_embedded(s, hv);
    const auto& model = s.model;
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
        while (next_seg < int(model.segments.size()) && seg_ready(next_seg)) {
            const Status st = run_segment(s, next_seg, hv);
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
            return fail(s, ERR_INFERENCE, herr);
    }
    return OK;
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
    if (model.embedded_nms || model.lane) {
        ready = true;
        return true;
    }
    if (model.segments.empty() || model.segments.size() > 3) {
        error = "audited plan must have one to three device segments";
        return false;
    }
    for (size_t k = 0; k < model.segments.size(); ++k) {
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
    mask_width = mask_height = 0;
    timings = aicore_pipeline_timings{};
    timings.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    if (!ready) return fail(*this, ERR_MODEL_LOAD, "model not loaded");
    if (model.pose)
        return fail(*this, ERR_INVALID_ARG, "pose model requires a person box");
    const auto t0 = Clock::now();

    // -- preprocess: dfine.py letterbox (ratio resize, centred pad, 1/255).
    aicore::img::Image img;
    if (!aicore::img::image_from_view(image, img) || img.empty())
        return fail(*this, ERR_INVALID_ARG, "invalid image view");
    const int S = model.image_size;
    const int w = img.width, h = img.height;
    const double extent = model.yolo_nas ? S - 4 : S;
    const double ratio = std::min(extent / w, extent / h);
    const int nw =
            (model.segmentation || model.stretch_original_size)
                    ? S
                    : std::max(1, (int)((model.yolo_nas || model.oriented_boxes)
                                                ? std::nearbyint(w * ratio)
                                                : w * ratio));
    const int nh =
            (model.segmentation || model.stretch_original_size)
                    ? S
                    : std::max(1, (int)((model.yolo_nas || model.oriented_boxes)
                                                ? std::nearbyint(h * ratio)
                                                : h * ratio));
    const int pad_x = (model.top_left_raw_pixels || model.oriented_boxes)
                              ? 0
                              : (S - nw) / 2;
    const int pad_y = (model.top_left_raw_pixels || model.oriented_boxes)
                              ? 0
                              : (S - nh) / 2;
    aicore::img::Image resized;
    if (model.stretch_original_size || model.top_left_raw_pixels ||
        model.yolo_nas) {
        resized.width = nw;
        resized.height = nh;
        resized.channels = 3;
        resized.rgb.resize(size_t(nw) * nh * 3);
        if (model.cubic_resize)
            aicore::img::cv_resize_cubic_u8(
                    img, resized.rgb.data(), nw, nh,
                    aicore::img::CubicArithmetic::Fused);
        else
            aicore::img::cv_resize_linear_u8(img, resized.rgb.data(), nw, nh,
                                             3);
    } else {
        resized = aicore::img::resize_u8_antialias(
                img, nw, nh, aicore::img::ResampleFilter::Bilinear,
                aicore::img::ResampleImpl::kPil13);
    }
    HostVal images;
    images.shape = {1, 3, S, S};
    images.f.assign(
            (size_t)3 * S * S,
            model.top_left_raw_pixels
                    ? ((model.yolox || model.embedded_nms) ? 114.f : 1.f)
            : model.yolo_nas ? 114.f / 255.f
                             : 0.f);
    for (int y = 0; y < nh; ++y) {
        const uint8_t* row = resized.row(y);
        for (int x = 0; x < nw; ++x) {
            const size_t dst = (size_t)(pad_y + y) * S + (pad_x + x);
            for (int c = 0; c < 3; ++c)
                images.f[(size_t)c * S * S + dst] =
                        row[(size_t)x * 3 + (model.yolo_nas ? 2 - c : c)] /
                        (model.top_left_raw_pixels ? 1.f : 255.f);
        }
    }
    if (model.embedded_nms) {
        for (int c = 0; c < 3; ++c)
            for (int64_t i = 0; i < int64_t(S) * S; ++i) {
                auto& value = images.f[int64_t(c) * S * S + i];
                value = float((double(value) - model.pose_mean[c]) /
                              model.pose_std[c]);
            }
    }
    HostVal sizes;
    sizes.shape = {1, 2};
    sizes.is_int = true;
    sizes.i = model.oriented_boxes          ? std::vector<int64_t>{h, w}
              : model.stretch_original_size ? std::vector<int64_t>{w, h}
                                            : std::vector<int64_t>{S, S};
    timings.preprocess_ms = ms_since(t0);
    timings.valid_fields |= AICORE_TIMING_PREPROCESS;

    // -- inference: three device segments joined by host selectors.
    const auto t1 = Clock::now();
    HostStore hv;
    seed_host(model, hv);
    hv[model.image_input] = std::move(images);
    if (!model.segmentation && !model.top_left_raw_pixels &&
        !model.normalized_cxcywh && !model.yolo_nas)
        hv["orig_target_sizes"] = std::move(sizes);
    const Status execution = execute(*this, hv);
    if (execution != OK) return execution;
    timings.inference_ms = ms_since(t1);
    timings.valid_fields |= AICORE_TIMING_INFERENCE;

    // -- postprocess: threshold + (box - pad) / ratio, clipped to the image.
    const auto t2 = Clock::now();
    std::string perr;
    if (model.embedded_nms) {
        const auto* dets = need(hv, "dets", &perr);
        if (!dets || dets->shape.size() != 3 || dets->shape[0] != 1 ||
            dets->shape[2] != 5)
            return fail(*this, ERR_INFERENCE, "invalid RTMDet outputs");
        const float thr = threshold > 0.f ? threshold : model.conf_threshold;
        for (int64_t i = 0; i < dets->shape[1]; ++i) {
            if (dets->at(i * 5 + 4) <= thr ||
                (!class_filter.empty() &&
                 std::find(class_filter.begin(), class_filter.end(), 0u) ==
                         class_filter.end()))
                continue;
            Detection d;
            d.score = dets->at(i * 5 + 4);
            d.x1 = dets->at(i * 5) / float(ratio);
            d.y1 = dets->at(i * 5 + 1) / float(ratio);
            d.x2 = dets->at(i * 5 + 2) / float(ratio);
            d.y2 = dets->at(i * 5 + 3) / float(ratio);
            detections.push_back(d);
            if (top_k && detections.size() >= top_k) break;
        }
        timings.postprocess_ms = ms_since(t2);
        timings.e2e_ms = ms_since(t0);
        timings.valid_fields |= AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E;
        error.clear();
        return OK;
    }
    if (model.yolox) {
        const HostVal* raw = need(hv, "predictions", &perr);
        const int channels = 5 + model.num_classes;
        int64_t cells = 0;
        for (int stride : {8, 16, 32}) cells += (S / stride) * (S / stride);
        if (!raw || raw->shape != std::vector<int64_t>{1, cells, channels})
            return fail(*this, ERR_INFERENCE, "invalid YOLOX prediction shape");
        HostVal& decoded = hv["boxes"];
        HostVal& probabilities = hv["scores"];
        decoded.shape = {1, cells, 4};
        probabilities.shape = {1, cells, model.num_classes};
        decoded.f.resize(cells * 4);
        probabilities.f.resize(cells * model.num_classes);
        int64_t query = 0;
        for (int stride : {8, 16, 32}) {
            for (int y = 0; y < S / stride; ++y) {
                for (int x = 0; x < S / stride; ++x, ++query) {
                    const int64_t offset = query * channels;
                    const float cx = (raw->at(offset) + x) * stride;
                    const float cy = (raw->at(offset + 1) + y) * stride;
                    const float width = std::exp(raw->at(offset + 2)) * stride;
                    const float height = std::exp(raw->at(offset + 3)) * stride;
                    decoded.f[query * 4] = cx - width / 2.f;
                    decoded.f[query * 4 + 1] = cy - height / 2.f;
                    decoded.f[query * 4 + 2] = cx + width / 2.f;
                    decoded.f[query * 4 + 3] = cy + height / 2.f;
                    for (int c = 0; c < model.num_classes; ++c)
                        probabilities.f[query * model.num_classes + c] =
                                raw->at(offset + 4) * raw->at(offset + 5 + c);
                }
            }
        }
    }
    const bool raw_classes = model.top_left_raw_pixels ||
                             model.normalized_cxcywh || model.yolo_nas;
    const HostVal* labels = raw_classes ? nullptr : need(hv, "labels", &perr);
    const HostVal* boxes = need(hv, "boxes", &perr);
    const HostVal* scores = need(hv, "scores", &perr);
    if ((!labels && !raw_classes) || !boxes || !scores)
        return fail(*this, ERR_INFERENCE, perr);
    const float thr = threshold > 0.f ? threshold : model.conf_threshold;
    const int64_t nq = raw_classes ? boxes->numel() / 4 : labels->numel();
    if (model.oriented_boxes) {
        if (boxes->numel() != nq * 5 || scores->numel() != nq)
            return fail(*this, ERR_INFERENCE, "invalid oriented-box outputs");
        for (int64_t q = 0; q < nq; ++q) {
            const auto cls = static_cast<uint32_t>(labels->at(q));
            if (scores->at(q) <= thr || cls >= uint32_t(model.num_classes) ||
                (!class_filter.empty() &&
                 std::find(class_filter.begin(), class_filter.end(), cls) ==
                         class_filter.end()))
                continue;
            Detection d;
            d.class_id = cls;
            d.score = scores->at(q);
            for (int i = 0; i < 5; ++i)
                d.oriented_box[i] = boxes->at(q * 5 + i);
            const auto& b = d.oriented_box;
            const float dx = (std::abs(std::cos(b[4]) * b[2]) +
                              std::abs(std::sin(b[4]) * b[3])) /
                             2.f;
            const float dy = (std::abs(std::sin(b[4]) * b[2]) +
                              std::abs(std::cos(b[4]) * b[3])) /
                             2.f;
            d.x1 = b[0] - dx;
            d.y1 = b[1] - dy;
            d.x2 = b[0] + dx;
            d.y2 = b[1] + dy;
            detections.push_back(std::move(d));
            if (top_k && detections.size() >= top_k) break;
        }
    } else if (model.top_left_raw_pixels || model.yolo_nas) {
        const bool filter_after_nms = model.yolox || model.yolo_nas;
        if (boxes->numel() != nq * 4 ||
            scores->numel() != nq * model.num_classes)
            return fail(*this, ERR_INFERENCE,
                        "invalid integer-box detection outputs");
        std::vector<Detection> candidates;
        for (int64_t q = 0; q < nq; ++q) {
            uint32_t cls = 0;
            float score = scores->at(q * model.num_classes);
            for (int c = 1; c < model.num_classes; ++c) {
                const float value = scores->at(q * model.num_classes + c);
                if (value > score) {
                    score = value;
                    cls = c;
                }
            }
            // OpenCV NMSBoxes retains only scores strictly above its threshold.
            if (score <= thr ||
                (!filter_after_nms && !class_filter.empty() &&
                 std::find(class_filter.begin(), class_filter.end(), cls) ==
                         class_filter.end()))
                continue;
            Detection d;
            d.class_id = cls;
            d.score = score;
            // numpy's in-place float32 division precedes int32 truncation.
            d.x1 = (boxes->at(q * 4) - (model.yolo_nas ? pad_x : 0)) /
                   float(ratio);
            if (!filter_after_nms) d.x1 = int(d.x1);
            d.y1 = (boxes->at(q * 4 + 1) - (model.yolo_nas ? pad_y : 0)) /
                   float(ratio);
            if (!filter_after_nms) d.y1 = int(d.y1);
            d.x2 = (boxes->at(q * 4 + 2) - (model.yolo_nas ? pad_x : 0)) /
                   float(ratio);
            if (!filter_after_nms) d.x2 = int(d.x2);
            d.y2 = (boxes->at(q * 4 + 3) - (model.yolo_nas ? pad_y : 0)) /
                   float(ratio);
            if (!filter_after_nms) d.y2 = int(d.y2);
            candidates.push_back(std::move(d));
        }
        std::stable_sort(
                candidates.begin(), candidates.end(),
                [](const auto& a, const auto& b) { return a.score > b.score; });
        const float iou =
                iou_threshold > 0.f ? iou_threshold : model.iou_threshold;
        // O(K^2) greedy class-agnostic suppression matches cv::dnn::NMSBoxes.
        for (const auto& d : candidates) {
            bool suppressed = false;
            for (const auto& p : detections) {
                if (model.yolox) {
                    // Source NMS uses float32 inclusive pixel areas after
                    // rescaling.
                    const float iw =
                            std::max(0.f, std::min(d.x2, p.x2) -
                                                  std::max(d.x1, p.x1) + 1);
                    const float ih =
                            std::max(0.f, std::min(d.y2, p.y2) -
                                                  std::max(d.y1, p.y1) + 1);
                    const float intersection = iw * ih;
                    const float area = (d.x2 - d.x1 + 1) * (d.y2 - d.y1 + 1) +
                                       (p.x2 - p.x1 + 1) * (p.y2 - p.y1 + 1);
                    if (intersection / (area - intersection) > iou) {
                        suppressed = true;
                        break;
                    }
                    continue;
                }
                const double iw = std::max(0., double(std::min(d.x2, p.x2)) -
                                                       std::max(d.x1, p.x1));
                const double ih = std::max(0., double(std::min(d.y2, p.y2)) -
                                                       std::max(d.y1, p.y1));
                const double intersection = iw * ih;
                const double area = double(d.x2 - d.x1) * (d.y2 - d.y1) +
                                    double(p.x2 - p.x1) * (p.y2 - p.y1);
                const double overlap =
                        area <= 1e-5 ? 0.
                                     : intersection / (area - intersection);
                if (float(overlap) > iou) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) detections.push_back(d);
            if (!filter_after_nms && top_k && detections.size() >= top_k) break;
        }
        if (filter_after_nms) {
            if (!class_filter.empty())
                detections.erase(
                        std::remove_if(detections.begin(), detections.end(),
                                       [&](const Detection& d) {
                                           return std::find(
                                                          class_filter.begin(),
                                                          class_filter.end(),
                                                          d.class_id) ==
                                                  class_filter.end();
                                       }),
                        detections.end());
            if (top_k && detections.size() > top_k) detections.resize(top_k);
            if (model.yolo_nas) {
                // The source truncates xywh after float NMS, then adds x+w/y+h.
                for (auto& d : detections) {
                    const int width = int(d.x2 - d.x1),
                              height = int(d.y2 - d.y1);
                    d.x1 = int(d.x1);
                    d.y1 = int(d.y1);
                    d.x2 = d.x1 + width;
                    d.y2 = d.y1 + height;
                }
            }
        }
    } else if (model.normalized_cxcywh) {
        if (boxes->numel() != nq * 4 ||
            scores->numel() != nq * model.num_classes)
            return fail(*this, ERR_INFERENCE,
                        "invalid normalized-box detection outputs");
        HostVal transformed_scores;
        if (model.sigmoid_if_unbounded &&
            std::any_of(scores->f.begin(), scores->f.end(),
                        [](float v) { return !(v > 0.f && v < 1.f); })) {
            transformed_scores = *scores;
            for (float& value : transformed_scores.f)
                value = 1.f / (1.f + std::exp(-value));
            scores = &transformed_scores;
        }
        // The upstream adapter preserves query order without suppression.
        for (int64_t q = 0; q < nq; ++q) {
            uint32_t cls = 0;
            float score = scores->at(q * model.num_classes);
            for (int c = 1; c < model.num_classes; ++c) {
                const float value = scores->at(q * model.num_classes + c);
                if (value > score) {
                    score = value;
                    cls = c;
                }
            }
            if (score <= thr ||
                (!class_filter.empty() &&
                 std::find(class_filter.begin(), class_filter.end(), cls) ==
                         class_filter.end()))
                continue;
            Detection d;
            d.class_id = cls;
            d.score = score;
            const float cx = boxes->at(q * 4), cy = boxes->at(q * 4 + 1);
            const float bw = boxes->at(q * 4 + 2), bh = boxes->at(q * 4 + 3);
            d.x1 = std::floor(
                    std::min(std::max(model.clip_min, (cx - bw / 2.f) * w),
                             float(w - 1)));
            d.y1 = std::floor(
                    std::min(std::max(model.clip_min, (cy - bh / 2.f) * h),
                             float(h - 1)));
            d.x2 = std::ceil(
                    std::min(std::max(model.clip_min, (cx + bw / 2.f) * w),
                             float(w - 1)));
            d.y2 = std::ceil(
                    std::min(std::max(model.clip_min, (cy + bh / 2.f) * h),
                             float(h - 1)));
            detections.push_back(std::move(d));
            if (top_k && detections.size() >= top_k) break;
        }
    } else if (model.segmentation) {
        const HostVal* masks = need(hv, "masks", &perr);
        if (!masks || masks->shape.size() != 4 || masks->shape[0] != 1 ||
            masks->shape[1] != nq || boxes->numel() != nq * 4 ||
            scores->numel() != nq)
            return fail(*this, ERR_INFERENCE, "invalid segmentation outputs");
        std::vector<std::pair<int64_t, Detection>> candidates;
        for (int64_t q = 0; q < nq; ++q) {
            const int64_t cls =
                    labels->is_int ? labels->i[q] : int64_t(labels->at(q));
            if (scores->at(q) < thr || cls < 0 || cls >= model.num_classes)
                continue;
            Detection d;
            d.class_id = uint32_t(cls);
            d.score = scores->at(q);
            d.x1 = std::clamp(boxes->at(q * 4), 0.f, float(S));
            d.y1 = std::clamp(boxes->at(q * 4 + 1), 0.f, float(S));
            d.x2 = std::clamp(boxes->at(q * 4 + 2), 0.f, float(S));
            d.y2 = std::clamp(boxes->at(q * 4 + 3), 0.f, float(S));
            if (d.x2 > d.x1 && d.y2 > d.y1)
                candidates.emplace_back(q, std::move(d));
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const auto& a, const auto& b) {
                             return a.second.score > b.second.score;
                         });
        std::vector<size_t> keep;
        const float iou =
                iou_threshold > 0.f ? iou_threshold : model.iou_threshold;
        // O(Q^2) greedy class-aware NMS matches the upstream adapter; Q <= 300.
        for (size_t i = 0; i < candidates.size(); ++i) {
            const auto& d = candidates[i].second;
            bool suppressed = false;
            for (size_t j : keep) {
                const auto& p = candidates[j].second;
                if (d.class_id != p.class_id) continue;
                const double ix = std::max(0., double(std::min(d.x2, p.x2)) -
                                                       std::max(d.x1, p.x1));
                const double iy = std::max(0., double(std::min(d.y2, p.y2)) -
                                                       std::max(d.y1, p.y1));
                const double overlap = ix * iy;
                const double area =
                        (double(d.x2) - d.x1) * (double(d.y2) - d.y1) +
                        (double(p.x2) - p.x1) * (double(p.y2) - p.y1);
                if (overlap / (area - overlap) > iou) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) keep.push_back(i);
        }
        const int mw = int(masks->shape[3]), mh = int(masks->shape[2]);
        mask_width = w;
        mask_height = h;
        for (size_t i : keep) {
            auto& d = candidates[i].second;
            if (!class_filter.empty() &&
                std::find(class_filter.begin(), class_filter.end(),
                          d.class_id) == class_filter.end())
                continue;
            d.x1 *= float(w) / S;
            d.x2 *= float(w) / S;
            d.y1 *= float(h) / S;
            d.y2 *= float(h) / S;
            const float* mask = masks->f.data() + candidates[i].first * mw * mh;
            d.mask.assign(size_t(w) * h, 0);
            // OpenCV INTER_LINEAR F32: half-pixel coordinates, no antialias.
            // Resize only the final box crop; all other pixels remain zero.
            for (int y = int(d.y1); y < int(d.y2); ++y) {
                const float fy = float((y + .5) * mh / h - .5);
                const int sy = int(std::floor(fy));
                const float ay = fy - sy;
                const int y0 = std::clamp(sy, 0, mh - 1),
                          y1 = std::clamp(sy + 1, 0, mh - 1);
                for (int x = int(d.x1); x < int(d.x2); ++x) {
                    const float fx = float((x + .5) * mw / w - .5);
                    const int sx = int(std::floor(fx));
                    const float ax = fx - sx;
                    const int x0 = std::clamp(sx, 0, mw - 1),
                              x1 = std::clamp(sx + 1, 0, mw - 1);
                    const float a = mask[y0 * mw + x0] * (1.f - ax) +
                                    mask[y0 * mw + x1] * ax;
                    const float b = mask[y1 * mw + x0] * (1.f - ax) +
                                    mask[y1 * mw + x1] * ax;
                    d.mask[size_t(y) * w + x] =
                            (a * (1.f - ay) + b * ay) >= model.mask_threshold
                                    ? 255
                                    : 0;
                }
            }
            detections.push_back(std::move(d));
            if (top_k && detections.size() >= top_k) break;
        }
    } else {
        for (int64_t q = 0; q < nq; ++q) {
            const float score = scores->at(q);
            if (model.inclusive_threshold ? score < thr : score <= thr)
                continue;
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
            d.x1 = std::max(0.f,
                            std::min((float)w, (bx1 - pad_x) / (float)ratio));
            d.y1 = std::max(0.f,
                            std::min((float)h, (by1 - pad_y) / (float)ratio));
            d.x2 = std::max(0.f,
                            std::min((float)w, (bx2 - pad_x) / (float)ratio));
            d.y2 = std::max(0.f,
                            std::min((float)h, (by2 - pad_y) / (float)ratio));
            if (model.stretch_original_size) {
                d.x1 = bx1;
                d.y1 = by1;
                d.x2 = bx2;
                d.y2 = by2;
            } else {
                d.x1 = int(d.x1);
                d.y1 = int(d.y1);
                d.x2 = int(d.x2);
                d.y2 = int(d.y2);
            }
            detections.push_back(d);
            if (top_k > 0 && detections.size() >= top_k) break;
        }
    }
    timings.postprocess_ms = ms_since(t2);
    timings.valid_fields |= AICORE_TIMING_POSTPROCESS;
    timings.e2e_ms = ms_since(t0);
    timings.valid_fields |= AICORE_TIMING_E2E;
    error.clear();
    return OK;
}

Status Session::embed(HostVal input) {
    embedding.clear();
    normalized_embedding.clear();
    timings = {};
    error.clear();
    if (!ready || (!model.clip_text && !model.clip_image))
        return fail(*this, ERR_INVALID_ARG, "a Chinese-CLIP tower is required");
    const auto begin = Clock::now();
    HostStore hv;
    seed_host(model, hv);
    hv[model.image_input] = std::move(input);
    const auto inference = Clock::now();
    const auto status = execute(*this, hv);
    if (status != OK) return status;
    timings.inference_ms = ms_since(inference);
    const auto post = Clock::now();
    const auto& output = hv.at(model.graph_outputs[0]);
    if (output.shape != std::vector<int64_t>{1, 512} ||
        output.f.size() != 512 ||
        !std::all_of(output.f.begin(), output.f.end(),
                     [](float v) { return std::isfinite(v); }))
        return fail(*this, ERR_INFERENCE, "invalid Chinese-CLIP embedding");
    float norm = 0;
    for (float value : output.f) norm += value * value;
    norm = std::sqrt(norm);
    if (!(norm > 0) || !std::isfinite(norm))
        return fail(*this, ERR_INFERENCE,
                    "invalid Chinese-CLIP embedding norm");
    embedding = output.f;
    normalized_embedding = embedding;
    for (float& value : normalized_embedding) value /= norm;
    timings.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    timings.postprocess_ms = ms_since(post);
    timings.e2e_ms = ms_since(begin);
    timings.valid_fields = AICORE_TIMING_PREPROCESS | AICORE_TIMING_INFERENCE |
                           AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E;
    return OK;
}

Status Session::embed_image(const aicore_image_view& image) {
    const auto begin = Clock::now();
    embedding.clear();
    normalized_embedding.clear();
    timings = {};
    error.clear();
    aicore::img::Image img;
    if (!ready || !model.clip_image ||
        !aicore::img::image_from_view(image, img) || img.empty())
        return fail(*this, ERR_INVALID_ARG, "invalid Chinese-CLIP image input");
    const int pixels = 224 * 224;
    std::vector<uint8_t> resized(size_t(pixels) * 3);
    aicore::img::cv_resize_linear_u8(img, resized.data(), 224, 224, 3);
    const auto maximum = *std::max_element(resized.begin(), resized.end());
    if (!maximum)
        return fail(*this, ERR_INVALID_ARG,
                    "Chinese-CLIP source normalization is undefined for a zero "
                    "image");
    const double mean[] = {.48145466, .4578275, .40821073};
    const double std[] = {.26862954, .26130258, .27577711};
    HostVal input;
    input.shape = {1, 3, 224, 224};
    input.f.resize(size_t(pixels) * 3);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < pixels; ++i)
            input.f[c * pixels + i] = float(
                    (double(resized[i * 3 + c]) / maximum - mean[c]) / std[c]);
    const double preprocess = ms_since(begin);
    const auto status = embed(std::move(input));
    timings.preprocess_ms = preprocess;
    timings.e2e_ms = ms_since(begin);
    return status;
}

Status Session::embed_text(const char* text) {
    const auto begin = Clock::now();
    embedding.clear();
    normalized_embedding.clear();
    clip_tokens = {};
    timings = {};
    error.clear();
    if (!ready || !model.clip_text || !text)
        return fail(*this, ERR_INVALID_ARG, "invalid Chinese-CLIP text input");
    auto append = [](QString& out, uint cp) {
        if (cp <= 0xffff)
            out.append(QChar(ushort(cp)));
        else {
            out.append(QChar(QChar::highSurrogate(cp)));
            out.append(QChar(QChar::lowSurrogate(cp)));
        }
    };
    auto cjk = [](uint cp) {
        return (cp >= 0x4e00 && cp <= 0x9fff) ||
               (cp >= 0x3400 && cp <= 0x4dbf) ||
               (cp >= 0x20000 && cp <= 0x2a6df) ||
               (cp >= 0x2a700 && cp <= 0x2b73f) ||
               (cp >= 0x2b740 && cp <= 0x2b81f) ||
               (cp >= 0x2b820 && cp <= 0x2ceaf) ||
               (cp >= 0xf900 && cp <= 0xfaff) ||
               (cp >= 0x2f800 && cp <= 0x2fa1f);
    };
    QString clean;
    for (uint cp : QString::fromUtf8(text).toUcs4()) {
        const auto cat = QChar::category(cp);
        const bool whitespace = cp == ' ' || cp == '\t' || cp == '\n' ||
                                cp == '\r' || cat == QChar::Separator_Space;
        if (!cp || cp == 0xfffd ||
            (!whitespace &&
             (cat == QChar::Other_Control || cat == QChar::Other_Format)))
            continue;
        if (whitespace || cjk(cp)) clean.append(' ');
        if (!whitespace) append(clean, cp);
        if (cjk(cp)) clean.append(' ');
    }
    clean = clean.toLower().normalized(QString::NormalizationForm_D);
    std::vector<QString> words;
    QString word;
    auto flush = [&]() {
        if (!word.isEmpty()) words.push_back(word);
        word.clear();
    };
    for (uint cp : clean.toUcs4()) {
        const auto cat = QChar::category(cp);
        if (cat == QChar::Mark_NonSpacing) continue;
        const bool punctuation =
                (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) ||
                (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126) ||
                (cat >= QChar::Punctuation_Connector &&
                 cat <= QChar::Punctuation_Other);
        if (QChar::isSpace(cp) || punctuation) flush();
        if (!QChar::isSpace(cp)) append(word, cp);
        if (punctuation) flush();
    }
    flush();
    std::vector<int32_t> ids{101};
    const auto& vocab = model.clip_vocabulary;
    for (const auto& token : words) {
        const auto chars = token.toUcs4();
        std::vector<int32_t> pieces;
        int start = 0;
        bool unknown = chars.size() > 200;
        while (!unknown && start < chars.size()) {
            int end = chars.size();
            for (; end > start; --end) {
                QString piece = start ? QStringLiteral("##") : QString();
                for (int i = start; i < end; ++i) append(piece, chars[i]);
                auto found = vocab.find(piece.toUtf8().toStdString());
                if (found != vocab.end()) {
                    pieces.push_back(found->second);
                    break;
                }
            }
            unknown = end == start;
            start = end;
        }
        if (unknown)
            ids.push_back(100);
        else
            ids.insert(ids.end(), pieces.begin(), pieces.end());
    }
    if (ids.size() > 51) ids.resize(51);
    ids.push_back(102);
    std::copy(ids.begin(), ids.end(), clip_tokens.begin());
    HostVal input;
    input.shape = {1, 52};
    input.is_int = true;
    input.i.assign(clip_tokens.begin(), clip_tokens.end());
    const double preprocess = ms_since(begin);
    const auto status = embed(std::move(input));
    timings.preprocess_ms = preprocess;
    timings.e2e_ms = ms_since(begin);
    return status;
}

Status Session::classify(const aicore_image_view& image) {
    classification_logits.clear();
    classification_probabilities.clear();
    detections.clear();
    timings = {};
    error.clear();
    if (!ready || !model.classification)
        return fail(*this, ERR_INVALID_ARG,
                    "a classification model is required");
    const auto begin = Clock::now();
    aicore::img::Image img;
    if (!aicore::img::image_from_view(image, img) || img.empty())
        return fail(*this, ERR_INVALID_ARG, "invalid image view");
    const int pixels = model.input_width * model.input_height;
    std::vector<uint8_t> resized(size_t(pixels) * 3);
    aicore::img::cv_resize_linear_u8(img, resized.data(), model.input_width,
                                     model.input_height, 3);
    HostVal input;
    input.shape = {1, 3, model.input_height, model.input_width};
    input.f.resize(size_t(pixels) * 3);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < pixels; ++i)
            input.f[c * pixels + i] = float(
                    (double(resized[i * 3 + c]) / 255.0 - model.pose_mean[c]) /
                    model.pose_std[c]);
    timings.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    timings.preprocess_ms = ms_since(begin);
    HostStore hv;
    seed_host(model, hv);
    hv[model.image_input] = std::move(input);
    const auto inference = Clock::now();
    const auto status = execute(*this, hv);
    if (status != OK) return status;
    timings.inference_ms = ms_since(inference);
    const auto post = Clock::now();
    const auto& output = hv.at(model.graph_outputs[0]);
    if (output.shape != std::vector<int64_t>{1, 1000} ||
        output.f.size() != 1000 ||
        !std::all_of(output.f.begin(), output.f.end(),
                     [](float v) { return std::isfinite(v); }))
        return fail(*this, ERR_INFERENCE, "invalid classification logits");
    classification_logits = output.f;
    classification_probabilities.resize(output.f.size());
    const float maximum = *std::max_element(output.f.begin(), output.f.end());
    float total = 0;
    for (size_t i = 0; i < output.f.size(); ++i) {
        classification_probabilities[i] = std::exp(output.f[i] - maximum);
        total += classification_probabilities[i];
    }
    for (auto& value : classification_probabilities) value /= total;
    timings.postprocess_ms = ms_since(post);
    timings.e2e_ms = ms_since(begin);
    timings.valid_fields = AICORE_TIMING_PREPROCESS | AICORE_TIMING_INFERENCE |
                           AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E;
    return OK;
}

Status infer_lanes(Session& s,
                   const aicore_image_view& image,
                   LaneResult& result) {
    result = LaneResult{};
    s.timings = {};
    s.error.clear();
    if (!s.ready || !s.model.lane)
        return fail(s, ERR_INVALID_ARG, "a lane model is required");
    const auto begin = Clock::now();
    aicore::img::Image img;
    if (!aicore::img::image_from_view(image, img) || img.empty())
        return fail(s, ERR_INVALID_ARG, "invalid image view");
    aicore::img::Image full;
    full.width = 1280;
    full.height = 720;
    full.channels = 3;
    full.rgb.resize(1280 * 720 * 3);
    aicore::img::cv_resize_linear_u8(img, full.rgb.data(), 1280, 720, 3);
    aicore::img::Image crop;
    crop.width = 1280;
    crop.height = 560;
    crop.channels = 3;
    crop.rgb.resize(1280 * 560 * 3);
    for (int y = 0; y < 560; ++y)
        for (int x = 0; x < 1280; ++x)
            for (int c = 0; c < 3; ++c)
                crop.rgb[(size_t(y) * 1280 + x) * 3 + c] =
                        full.channel(x, y + 160, 2 - c);
    // Frozen clrnet.py passes INTER_CUBIC as the third (dst) argument.
    // OpenCV therefore uses its default INTER_LINEAR interpolation.
    std::vector<uint8_t> resized(800 * 320 * 3);
    aicore::img::cv_resize_linear_u8(crop, resized.data(), 800, 320, 3);
    HostVal input;
    input.shape = {1, 3, 320, 800};
    input.f.resize(3 * 320 * 800);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 320 * 800; ++i)
            input.f[c * 320 * 800 + i] = float(resized[i * 3 + c]) / 255.f;
    auto& timing = s.timings;
    timing.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    timing.preprocess_ms = ms_since(begin);
    HostStore hv;
    seed_host(s.model, hv);
    hv[s.model.image_input] = std::move(input);
    const auto inference = Clock::now();
    const auto status = execute(s, hv);
    if (status != OK) return status;
    timing.inference_ms = ms_since(inference);
    const auto post = Clock::now();
    const auto& output = hv.at(s.model.graph_outputs[0]);
    if (output.shape != std::vector<int64_t>{1, 192, 78})
        return fail(s, ERR_INFERENCE, "invalid CLRNet output shape");
    result.raw = output.f;
    std::vector<int> order;
    std::array<float, 192> scores{};
    for (int i = 0; i < 192; ++i) {
        const auto* p = output.f.data() + i * 78;
        const float maximum = std::max(p[0], p[1]);
        const float a = std::exp(p[0] - maximum), b = std::exp(p[1] - maximum);
        scores[i] = b / (a + b);
        if (scores[i] >= s.model.conf_threshold) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a > b;
    });
    auto overlaps = [&](int ai, int bi) {
        const auto* a = output.f.data() + ai * 78;
        const auto* b = output.f.data() + bi * 78;
        const int sa = int(double(a[2]) * 71 + .5);
        const int sb = int(double(b[2]) * 71 + .5);
        const float la = a[5] * 71.f, lb = b[5] * 71.f;
        const int start = std::max(sa, sb);
        const int end =
                std::min({int(sa + double(la) - 1 + .5 - (la < 1)),
                          int(sb + double(lb) - 1 + .5 - (lb < 1)), 71});
        if (end < start) return false;
        // NumPy slices clip the exported interval to the coordinate array.
        float distance = 0;
        for (int j = std::max(0, start); j <= end; ++j)
            distance += std::abs(a[6 + j] * 1279.f - b[6 + j] * 1279.f);
        return distance < 50 * (end - start + 1);
    };
    std::vector<int> kept;
    while (!order.empty() && kept.size() < 5) {
        const int best = order.front();
        kept.push_back(best);
        order.erase(order.begin());
        order.erase(std::remove_if(order.begin(), order.end(),
                                   [&](int i) { return overlaps(best, i); }),
                    order.end());
    }
    for (int index : kept) {
        const auto* p = output.f.data() + index * 78;
        const int start =
                std::clamp(int(std::nearbyint(double(p[2]) * 71)), 0, 71);
        const int length = int(std::nearbyint(p[5] * 71.f));
        int stop = std::min(start + length, 72);
        if (stop < 0) stop = std::max(72 + stop, 0);
        int first = start;
        while (first > 0 && p[6 + first - 1] >= 0 && p[6 + first - 1] <= 1)
            --first;
        std::vector<double> xs, ys;
        for (int j = std::min(stop, 72) - 1; j >= first; --j)
            if (p[6 + j] >= 0) {
                xs.push_back(p[6 + j]);
                ys.push_back(((1. - double(j) / 71.) * 560. + 160.) / 720.);
            }
        const int n = int(xs.size());
        if (n < 2) continue;
        // InterpolatedUnivariateSpline uses the not-a-knot cubic boundary.
        // Solve its second-derivative system in double, including
        // extrapolation.
        std::vector<double> second(n, 0), a(size_t(n) * n, 0);
        if (n >= 4) {
            auto cell = [&](int i, int j) -> double& {
                return a[size_t(i) * n + j];
            };
            cell(0, 0) = ys[2] - ys[1];
            cell(0, 1) = -(ys[2] - ys[0]);
            cell(0, 2) = ys[1] - ys[0];
            for (int i = 1; i < n - 1; ++i) {
                const double h0 = ys[i] - ys[i - 1], h1 = ys[i + 1] - ys[i];
                cell(i, i - 1) = h0;
                cell(i, i) = 2 * (h0 + h1);
                cell(i, i + 1) = h1;
                second[i] = 6 * ((xs[i + 1] - xs[i]) / h1 -
                                 (xs[i] - xs[i - 1]) / h0);
            }
            cell(n - 1, n - 3) = ys[n - 1] - ys[n - 2];
            cell(n - 1, n - 2) = -(ys[n - 1] - ys[n - 3]);
            cell(n - 1, n - 1) = ys[n - 2] - ys[n - 3];
            for (int i = 0; i < n; ++i) {
                int pivot = i;
                for (int j = i + 1; j < n; ++j)
                    if (std::abs(cell(j, i)) > std::abs(cell(pivot, i)))
                        pivot = j;
                for (int j = i; j < n; ++j)
                    std::swap(cell(i, j), cell(pivot, j));
                std::swap(second[i], second[pivot]);
                for (int j = i + 1; j < n; ++j) {
                    const double factor = cell(j, i) / cell(i, i);
                    for (int k = i + 1; k < n; ++k)
                        cell(j, k) -= factor * cell(i, k);
                    second[j] -= factor * second[i];
                }
            }
            for (int i = n - 1; i >= 0; --i) {
                for (int j = i + 1; j < n; ++j)
                    second[i] -= cell(i, j) * second[j];
                second[i] /= cell(i, i);
            }
        }
        LaneResult::Lane lane;
        lane.score = scores[index];
        for (int pixel_y = 710; pixel_y > 150; pixel_y -= 10) {
            const double y = double(pixel_y) / 720.;
            if (y < ys.front() - .01 || y > ys.back() + .01) continue;
            double x;
            if (n == 3) {
                x = 0;
                for (int i = 0; i < 3; ++i) {
                    double term = xs[i];
                    for (int j = 0; j < 3; ++j)
                        if (i != j) term *= (y - ys[j]) / (ys[i] - ys[j]);
                    x += term;
                }
            } else {
                const int i = std::clamp(
                        int(std::upper_bound(ys.begin(), ys.end(), y) -
                            ys.begin()) -
                                1,
                        0, n - 2);
                const double h = ys[i + 1] - ys[i], l = (ys[i + 1] - y) / h,
                             r = (y - ys[i]) / h;
                x = l * xs[i] + r * xs[i + 1] +
                    ((l * l * l - l) * second[i] +
                     (r * r * r - r) * second[i + 1]) *
                            h * h / 6;
            }
            if (x < 0 || x >= 1) continue;
            const double px = x * 1280, py = y * 720;
            lane.spline.push_back({float(px), float(py)});
            if (px > 0 && py > 0) {
                if (lane.points.empty()) lane.canonical_first_x = int(px);
                lane.points.push_back(
                        {float(int(int(px) * (double(img.width) / 1280))),
                         float(int(int(py) * (double(img.height) / 720)))});
            }
        }
        if (!lane.points.empty()) result.lanes.push_back(std::move(lane));
    }
    std::stable_sort(result.lanes.begin(), result.lanes.end(),
                     [](const auto& a, const auto& b) {
                         return a.canonical_first_x < b.canonical_first_x;
                     });
    timing.postprocess_ms = ms_since(post);
    timing.e2e_ms = ms_since(begin);
    timing.valid_fields = AICORE_TIMING_PREPROCESS | AICORE_TIMING_INFERENCE |
                          AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E;
    return OK;
}

Status infer_pose(Session& s,
                  const aicore_image_view& image,
                  const std::array<float, 4>& box,
                  PoseResult& result) {
    result = PoseResult{};
    if (!s.ready || !s.model.pose)
        return fail(s, ERR_INVALID_ARG, "a pose model is required");
    for (float v : box)
        if (!std::isfinite(v))
            return fail(s, ERR_INVALID_ARG, "invalid person box");
    if (box[2] <= box[0] || box[3] <= box[1])
        return fail(s, ERR_INVALID_ARG, "empty person box");
    const auto begin = Clock::now();
    auto& timing = result.timings;
    timing.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    aicore::img::Image img;
    if (!aicore::img::image_from_view(image, img) || img.empty())
        return fail(s, ERR_INVALID_ARG, "invalid image view");
    const int w = s.model.input_width, h = s.model.input_height;
    if (s.model.embedded_nms) {
        // Frozen numpy crop indices truncate toward zero, then apply normal
        // negative slice indexing. Rectangles retain the un-clipped integers.
        const int x1 = int(box[0]), y1 = int(box[1]), x2 = int(box[2]),
                  y2 = int(box[3]);
        auto index = [](int i, int extent) {
            return std::clamp(i < 0 ? extent + i : i, 0, extent);
        };
        const int left = index(x1, img.width), right = index(x2, img.width);
        const int top = index(y1, img.height), bottom = index(y2, img.height);
        if (right <= left || bottom <= top) {
            timing.preprocess_ms = ms_since(begin);
            timing.inference_ms = 0;
            timing.postprocess_ms = 0;
            timing.e2e_ms = ms_since(begin);
            timing.valid_fields = 23;
            s.error.clear();
            return OK;
        }
        aicore::img::Image crop;
        crop.width = right - left;
        crop.height = bottom - top;
        crop.borrowed_data = img.row(top) + size_t(left) * img.channels;
        crop.row_stride_bytes = img.stride();
        crop.channels = img.channels;
        crop.bgr = img.bgr;
        const double ratio =
                std::min(double(w) / crop.width, double(h) / crop.height);
        const int nw = int(crop.width * ratio), nh = int(crop.height * ratio);
        std::vector<uint8_t> resized(size_t(nw) * nh * 3);
        aicore::img::cv_resize_linear_u8(crop, resized.data(), nw, nh, 3);
        HostVal input;
        input.shape = {1, 3, h, w};
        input.f.assign(size_t(3) * w * h, 114.f);
        for (int y = 0; y < nh; ++y)
            for (int x = 0; x < nw; ++x)
                for (int c = 0; c < 3; ++c)
                    input.f[size_t(c) * w * h + y * w + x] =
                            resized[(size_t(y) * nw + x) * 3 + c];
        timing.preprocess_ms = ms_since(begin);
        timing.valid_fields = AICORE_TIMING_PREPROCESS;
        const auto infer = Clock::now();
        HostStore values;
        seed_host(s.model, values);
        values[s.model.image_input] = std::move(input);
        const auto status = execute(s, values);
        if (status != OK) return status;
        timing.inference_ms = ms_since(infer);
        timing.valid_fields |= AICORE_TIMING_INFERENCE;
        const auto post = Clock::now();
        const auto& dets = values.at("dets");
        const auto& points = values.at("keypoints");
        if (dets.shape.size() != 3 || dets.shape[2] != 5 ||
            points.shape != std::vector<int64_t>{1, dets.shape[1], 17, 3})
            return fail(s, ERR_INFERENCE, "invalid RTMO outputs");
        result.raw_dets = dets.f;
        result.raw_keypoints = points.f;
        for (int64_t i = 0; i < dets.shape[1]; ++i) {
            if (dets.at(i * 5 + 4) <= .3f) continue;
            for (int j = 0; j < 17; ++j) {
                const int64_t p = (i * 17 + j) * 3;
                // Keep decoded floats; the plugin performs source int
                // truncation.
                result.keypoints.push_back(
                        {points.at(p) / float(ratio) + x1,
                         points.at(p + 1) / float(ratio) + y1,
                         points.at(p + 2)});
            }
            break;
        }
        timing.postprocess_ms = ms_since(post);
        timing.e2e_ms = ms_since(begin);
        timing.valid_fields |= AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E;
        s.error.clear();
        return OK;
    }
    const double cx = (double(box[0]) + box[2]) * .5;
    const double cy = (double(box[1]) + box[3]) * .5;
    double sx = (double(box[2]) - box[0]) * s.model.pose_padding;
    double sy = (double(box[3]) - box[1]) * s.model.pose_padding;
    const double aspect = double(w) / h;
    if (sx > sy * aspect)
        sy = sx / aspect;
    else
        sx = sy * aspect;
    // Frozen get_warp_matrix rounds its three source points to float32,
    // then solves a double affine matrix. Keep that precision through sampling:
    // the shared face-align helper accepts only a float matrix.
    const float x0 = float(cx), y0 = float(cy), y1 = float(cy - sx * .5);
    const float x2 = x0 - (y0 - y1);
    // Solve the same three-point affine system as cv::getAffineTransform.
    // An algebraically equivalent inverse crosses interpolation-table rounding
    // boundaries for some person boxes; retain the frozen LU operation order.
    const double src[3][2] = {{x0, y0}, {x0, y1}, {x2, y1}};
    const double dst[3][2] = {
            {w * .5, h * .5}, {w * .5, h * .5 - w * .5}, {0, h * .5 - w * .5}};
    double a[6][6] = {}, affine[6] = {};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            a[i][j] = src[i][j];
            a[i + 3][j + 3] = src[i][j];
        }
        a[i][2] = a[i + 3][5] = 1;
        affine[i] = dst[i][0];
        affine[i + 3] = dst[i][1];
    }
    for (int i = 0; i < 6; ++i) {
        int pivot = i;
        for (int j = i + 1; j < 6; ++j)
            if (std::abs(a[j][i]) > std::abs(a[pivot][i])) pivot = j;
        if (a[pivot][i] == 0)
            return fail(s, ERR_INVALID_ARG, "singular person crop");
        if (pivot != i) {
            for (int j = i; j < 6; ++j) std::swap(a[i][j], a[pivot][j]);
            std::swap(affine[i], affine[pivot]);
        }
        const double d = -1 / a[i][i];
        for (int j = i + 1; j < 6; ++j) {
            const double alpha = a[j][i] * d;
            for (int k = i + 1; k < 6; ++k) a[j][k] += alpha * a[i][k];
            affine[j] += alpha * affine[i];
        }
    }
    for (int i = 5; i >= 0; --i) {
        for (int j = i + 1; j < 6; ++j) affine[i] -= a[i][j] * affine[j];
        affine[i] /= a[i][i];
    }
    const double det = 1 / (affine[0] * affine[4] - affine[1] * affine[3]);
    const double ix = affine[4] * det, iy = affine[0] * det;
    const double xy = -affine[1] * det, yx = -affine[3] * det;
    const double tx = -ix * affine[2] - xy * affine[5];
    const double ty = -yx * affine[2] - iy * affine[5];
    HostVal input;
    input.shape = {1, 3, h, w};
    input.f.resize(size_t(3) * h * w);
    // OpenCV INTER_LINEAR: 10-bit affine coordinates, 5-bit interpolation
    // table, ties-to-even coordinate rounding, and constant-zero borders.
    auto sample = [&](int x, int y, int c) -> double {
        return x >= 0 && y >= 0 && x < img.width && y < img.height
                       ? img.channel(x, y, 2 - c)
                       : 0.;
    };
    for (int y = 0; y < h; ++y) {
        const long xbase = std::lrint((xy * y + tx) * 1024) + 16;
        const long ybase = std::lrint((iy * y + ty) * 1024) + 16;
        for (int x = 0; x < w; ++x) {
            const long xx = (xbase + std::lrint(ix * x * 1024)) >> 5;
            const long yy = (ybase + std::lrint(yx * x * 1024)) >> 5;
            const int xb = int(xx >> 5), yb = int(yy >> 5);
            const double fx = double(xx & 31) / 32;
            const double fy = double(yy & 31) / 32;
            for (int c = 0; c < 3; ++c) {
                const double value = sample(xb, yb, c) * (1 - fx) * (1 - fy) +
                                     sample(xb + 1, yb, c) * fx * (1 - fy) +
                                     sample(xb, yb + 1, c) * (1 - fx) * fy +
                                     sample(xb + 1, yb + 1, c) * fx * fy;
                input.f[size_t(c) * h * w + y * w + x] =
                        float((std::lround(value) - s.model.pose_mean[c]) /
                              s.model.pose_std[c]);
            }
        }
    }
    timing.preprocess_ms = ms_since(begin);
    timing.valid_fields |= AICORE_TIMING_PREPROCESS;
    HostStore hv;
    seed_host(s.model, hv);
    hv[s.model.image_input] = std::move(input);
    const auto inference = Clock::now();
    const Status st = execute(s, hv);
    if (st != OK) return st;
    timing.inference_ms = ms_since(inference);
    timing.valid_fields |= AICORE_TIMING_INFERENCE;
    const auto post = Clock::now();
    const auto& xs = hv["simcc_x"];
    const auto& ys = hv["simcc_y"];
    const int nx = int(w * s.model.simcc_split_ratio);
    const int ny = int(h * s.model.simcc_split_ratio);
    if (xs.shape != std::vector<int64_t>{1, 133, nx} ||
        ys.shape != std::vector<int64_t>{1, 133, ny})
        return fail(s, ERR_INFERENCE, "invalid SimCC outputs");
    result.simcc_x = xs.f;
    result.simcc_y = ys.f;
    std::vector<std::array<float, 3>> points(133);
    for (int k = 0; k < 133; ++k) {
        const auto xi = std::max_element(xs.f.begin() + k * nx,
                                         xs.f.begin() + (k + 1) * nx);
        const auto yi = std::max_element(ys.f.begin() + k * ny,
                                         ys.f.begin() + (k + 1) * ny);
        const float score = std::min(*xi, *yi);
        const float x = score > 0 ? float(xi - (xs.f.begin() + k * nx)) : -1.f;
        const float y = score > 0 ? float(yi - (ys.f.begin() + k * ny)) : -1.f;
        points[k] = {float(double(x / s.model.simcc_split_ratio) / w * sx + cx -
                           sx * .5),
                     float(double(y / s.model.simcc_split_ratio) / h * sy + cy -
                           sy * .5),
                     score};
    }
    std::array<float, 3> neck = {
            (points[5][0] + points[6][0]) * .5f,
            (points[5][1] + points[6][1]) * .5f,
            float(points[5][2] > .3f && points[6][2] > .3f)};
    points.insert(points.begin() + 17, neck);
    result.keypoints = points;
    const int from[] = {17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3};
    const int to[] = {1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17};
    for (int k = 0; k < 15; ++k) result.keypoints[to[k]] = points[from[k]];
    timing.postprocess_ms = ms_since(post);
    timing.e2e_ms = ms_since(begin);
    timing.valid_fields |= AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E;
    return OK;
}

}  // namespace dfine
