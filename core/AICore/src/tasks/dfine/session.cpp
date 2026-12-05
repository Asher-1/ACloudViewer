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
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

#include "common/aicore_log.hpp"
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
    HostVal v;
    v.is_int = x->is_int;
    v.shape.resize(r);
    for (int d = 0; d < r; ++d) {
        const int64_t rp = rep->is_int ? rep->i[d] : (int64_t)rep->f[d];
        if (expand && shape[d] != 1 && rp != 1 && shape[d] != rp) {
            *err = "Expand broadcast mismatch";
            return false;
        }
        v.shape[d] = expand ? std::max(shape[d], rp) : shape[d] * rp;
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
            else if (nd.op == "And")
                v.i[k] = x != 0 && y != 0;
            else if (nd.op == "Add")
                v.i[k] = x + y;
            else
                v.i[k] = is_div ? (y != 0 ? x / y : 0)
                                : (is_sub ? x - y : x * y);
        } else {
            const float x = a->at(oa), y = b->at(ob);
            v.f[k] = nd.op == "Min"   ? std::min(x, y)
                     : nd.op == "Add" ? x + y
                     : is_div         ? (y != 0.f ? x / y : 0.f)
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
    images.f.assign((size_t)3 * S * S, model.top_left_raw_pixels
                                               ? (model.yolox ? 114.f : 1.f)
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

}  // namespace dfine
