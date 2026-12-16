// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Static shape inference, host/device classification, load-time constant
// folding and segment planning for the D-FINE ONNX topology. Mirrors the
// audited reference analysis (batch fixed to 1): every output shape is derived
// from input shapes + attributes because the GGUF carries no value_info.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/aicore_log.hpp"
#include "tasks/dfine/dfine.hpp"

namespace dfine {
namespace {

/* Read an initializer tensor's elements as floats (shape constants are stored
 * as I64/I32/F32 by the converter; quantised weights are not shape plumbing).
 */
std::vector<float> weight_floats(const Model& m, const std::string& name) {
    std::vector<float> out;
    auto it = m.weights.find(gguf_name(name));
    if (it == m.weights.end()) return out;
    const ggml_tensor* t = it->second;
    const int64_t n = ggml_nelements(t);
    out.resize(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, n * sizeof(float));
    } else if (t->type == GGML_TYPE_I64) {
        const int64_t* p = static_cast<const int64_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
    } else if (t->type == GGML_TYPE_I32) {
        const int32_t* p = static_cast<const int32_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
    } else {
        out.clear();
    }
    return out;
}

/* Constant elements of a value: folded host constants first, then weights.
 * Empty when the value is not a load-time constant (runtime host values are
 * evaluated by the session instead). */
std::vector<float> const_vals(const Model& m, const std::string& name) {
    auto c = m.consts.find(name);
    if (c != m.consts.end()) return c->second.f;
    return weight_floats(m, name);
}

/* Integer elements of a value, read without a float32 round-trip (shape
 * plumbing carries INT64_MAX sentinels that float32 cannot represent). */
std::vector<int64_t> const_ints(const Model& m, const std::string& name) {
    auto c = m.consts.find(name);
    if (c != m.consts.end() && c->second.is_int) return c->second.i;
    std::vector<int64_t> out;
    auto it = m.weights.find(gguf_name(name));
    if (it == m.weights.end()) return out;
    const ggml_tensor* t = it->second;
    const int64_t n = ggml_nelements(t);
    out.resize(n);
    if (t->type == GGML_TYPE_I64) {
        std::memcpy(out.data(), t->data, n * sizeof(int64_t));
    } else if (t->type == GGML_TYPE_I32) {
        const int32_t* p = static_cast<const int32_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[i] = p[i];
    } else if (t->type == GGML_TYPE_F32) {
        const float* p = static_cast<const float*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(p[i]);
    } else {
        out.clear();
    }
    return out;
}

std::vector<int64_t> weight_ints(const Model& m, const std::string& name) {
    return const_ints(m, name);
}

bool is_weight(const Model& m, const std::string& name) {
    return m.weights.count(gguf_name(name)) != 0;
}

const std::vector<int64_t>* shp(const Model& m, const std::string& name) {
    auto it = m.info.find(name);
    return it == m.info.end() ? nullptr : &it->second.shape;
}

std::vector<int64_t> broadcast(const std::vector<int64_t>& a,
                               const std::vector<int64_t>& b) {
    const size_t r = std::max(a.size(), b.size());
    std::vector<int64_t> x(r, 1), y(r, 1), out(r);
    for (size_t i = 0; i < a.size(); ++i) x[r - a.size() + i] = a[i];
    for (size_t i = 0; i < b.size(); ++i) y[r - b.size() + i] = b[i];
    for (size_t i = 0; i < r; ++i) out[i] = x[i] == 1 ? y[i] : x[i];
    return out;
}

int64_t norm_axis(int64_t ax, int64_t rank) { return ax < 0 ? ax + rank : ax; }

/* Infer the output shapes of one node. Returns false when unsupported. */
bool infer_node(const Model& m,
                const Node& n,
                std::vector<std::vector<int64_t>>* outs) {
    const std::string& op = n.op;
    auto in = [&](size_t i) -> const std::vector<int64_t>* {
        return i < n.inputs.size() ? shp(m, n.inputs[i]) : nullptr;
    };
    const std::vector<int64_t>* a0 = in(0);
    auto single = [&](const std::vector<int64_t>& s) {
        outs->assign(n.outputs.size(), s);
        return true;
    };
    auto eltwise = [&]() {
        if (n.inputs.size() >= 2 && in(0) && in(1))
            return single(broadcast(*in(0), *in(1)));
        return a0 ? single(*a0) : false;
    };
    auto unary = [&]() { return a0 ? single(*a0) : false; };

    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" ||
        op == "Pow" || op == "Min" || op == "Max" || op == "And" ||
        op == "Or" || op == "Equal" || op == "Greater" || op == "Less" ||
        op == "Mod")
        return eltwise();
    if (op == "HardSigmoid" || op == "Relu" || op == "Sigmoid" ||
        op == "Tanh" || op == "Erf" || op == "Exp" || op == "Log" ||
        op == "Sqrt" || op == "Abs" || op == "Neg" || op == "Floor" ||
        op == "Ceil" || op == "Clip" || op == "Cast" || op == "Identity" ||
        op == "LeakyRelu" || op == "Softmax" || op == "LogSoftmax" ||
        op == "LayerNormalization" || op == "InstanceNormalization" ||
        op == "Sign" || op == "Not" || op == "Cos" || op == "Sin" ||
        op == "Reciprocal" || op == "Tan" || op == "ScatterND")
        return unary();
    if (op == "GlobalAveragePool")
        return a0 && a0->size() == 4 ? single({(*a0)[0], (*a0)[1], 1, 1})
                                     : false;
    if (op == "Einsum") {
        if (!a0 || !in(1) || attr_str(n, "equation", "") != "bqc,bchw->bqhw" ||
            a0->size() != 3 || in(1)->size() != 4 || (*a0)[0] != (*in(1))[0] ||
            (*a0)[2] != (*in(1))[1])
            return false;
        return single({(*a0)[0], (*a0)[1], (*in(1))[2], (*in(1))[3]});
    }
    if (op == "GatherND") {
        if (!a0 || !in(1) || in(1)->empty() ||
            attr_int(n, "batch_dims", 0) != 0 ||
            in(1)->back() > static_cast<int64_t>(a0->size()))
            return false;
        std::vector<int64_t> result(in(1)->begin(), in(1)->end() - 1);
        result.insert(result.end(), a0->begin() + in(1)->back(), a0->end());
        return single(result);
    }
    if (op == "MatMul") {
        if (in(0) && in(1) && in(0)->size() >= 1 && in(1)->size() >= 1) {
            // ONNX matmul: a 1-D operand is promoted with a 1-dim that is
            // removed again from the result (vector / dot cases). Only the
            // batch dims broadcast; the last two dims are the matrix product.
            std::vector<int64_t> a = *in(0), b = *in(1);
            const bool a1 = a.size() == 1, b1 = b.size() == 1;
            if (a1) a.insert(a.begin(), 1);
            if (b1) b.push_back(1);
            std::vector<int64_t> ba(a.begin(), a.end() - 2),
                    bb(b.begin(), b.end() - 2);
            std::vector<int64_t> s = broadcast(ba, bb);
            s.push_back(a[a.size() - 2]);
            s.push_back(b.back());
            if (a1) s.erase(s.end() - 2);
            if (b1) s.pop_back();
            return single(s);
        }
        return false;
    }
    if (op == "Gemm") {
        if (in(0) && in(1)) {
            const int64_t tb = attr_int(n, "transB", 0);
            const int64_t k = tb ? (*in(1))[0] : in(1)->back();
            return single({(*in(0))[0], k});
        }
        return false;
    }
    if (op == "ConvTranspose") {
        const auto* w = in(1);
        const auto st = attr_ints(n, "strides");
        const auto pads = attr_ints(n, "pads");
        const auto dil = attr_ints(n, "dilations");
        const auto outpad = attr_ints(n, "output_padding");
        if (!a0 || !w || a0->size() != 4 || w->size() != 4 || st.size() != 2 ||
            st[0] <= 0 || st[0] != st[1] || attr_int(n, "group", 1) != 1 ||
            attr_str(n, "auto_pad", "NOTSET") != "NOTSET" ||
            (*a0)[1] != (*w)[0] ||
            std::any_of(pads.begin(), pads.end(),
                        [](int64_t x) { return x != 0; }) ||
            std::any_of(dil.begin(), dil.end(),
                        [](int64_t x) { return x != 1; }) ||
            std::any_of(outpad.begin(), outpad.end(),
                        [](int64_t x) { return x != 0; }) ||
            !attr_ints(n, "output_shape").empty())
            return false;
        return single({(*a0)[0], (*w)[1], ((*a0)[2] - 1) * st[0] + (*w)[2],
                       ((*a0)[3] - 1) * st[1] + (*w)[3]});
    }
    if (op == "Conv") {
        const std::vector<int64_t>* w = in(1);
        if (a0 && w) {
            if (a0->size() == 3 && w->size() == 3 && (*w)[2] == 1 &&
                (*w)[1] == 1 && attr_int(n, "group", 1) == (*a0)[1] &&
                (*w)[0] == (*a0)[1])
                return single(*a0);
            if (a0->size() != 4 || w->size() != 4) return false;
            auto st = attr_ints(n, "strides");
            auto pads = attr_ints(n, "pads");
            auto dil = attr_ints(n, "dilations");
            if (st.empty()) st = {1, 1};
            if (pads.empty()) pads = {0, 0, 0, 0};
            if (dil.empty()) dil = {1, 1};
            const int64_t oh =
                    ((*a0)[2] + pads[0] + pads[2] - dil[0] * ((*w)[2] - 1) -
                     1) / st[0] +
                    1;
            const int64_t ow =
                    ((*a0)[3] + pads[1] + pads[3] - dil[1] * ((*w)[3] - 1) -
                     1) / st[1] +
                    1;
            return single({(*a0)[0], (*w)[0], oh, ow});
        }
        return false;
    }
    if (op == "MaxPool" || op == "AveragePool") {
        if (!a0) return false;
        auto ks = attr_ints(n, "kernel_shape");
        auto st = attr_ints(n, "strides");
        auto pads = attr_ints(n, "pads");
        const int64_t ceil = attr_int(n, "ceil_mode", 0);
        if (st.empty()) st = {1, 1};
        if (pads.empty()) pads = {0, 0, 0, 0};
        auto f = [&](int64_t num, int64_t den) {
            return ceil ? (num + den - 1) / den : num / den;
        };
        const int64_t oh = f((*a0)[2] + pads[0] + pads[2] - ks[0], st[0]) + 1;
        const int64_t ow = f((*a0)[3] + pads[1] + pads[3] - ks[1], st[1]) + 1;
        return single({(*a0)[0], (*a0)[1], oh, ow});
    }
    if (op == "Reshape") {
        if (!a0 || n.inputs.size() < 2) return false;
        auto tgt = weight_ints(m, n.inputs[1]);
        if (tgt.empty()) return false;
        int64_t total = 1;
        for (int64_t d : *a0) total *= d;
        std::vector<int64_t> out;
        int64_t neg = -1, prod = 1;
        for (size_t i = 0; i < tgt.size(); ++i) {
            int64_t d = tgt[i];
            if (d == 0) d = i < a0->size() ? (*a0)[i] : 1;
            if (d == -1) {
                neg = static_cast<int64_t>(i);
                out.push_back(-1);
            } else {
                out.push_back(d);
                prod *= d;
            }
        }
        if (neg >= 0) out[neg] = total / prod;
        return single(out);
    }
    if (op == "Transpose") {
        if (!a0) return false;
        auto perm = attr_ints(n, "perm");
        std::vector<int64_t> out;
        if (perm.empty()) {
            out.assign(a0->rbegin(), a0->rend());
        } else {
            for (int64_t p : perm) out.push_back((*a0)[p]);
        }
        return single(out);
    }
    if (op == "Concat") {
        const int64_t axis = attr_int(n, "axis", 0);
        if (!in(0)) return false;
        const int64_t r = static_cast<int64_t>(in(0)->size());
        const int64_t ax = norm_axis(axis, r);
        std::vector<int64_t> out = *in(0);
        int64_t sum = 0;
        for (size_t i = 0; i < n.inputs.size(); ++i) {
            const auto* s = in(i);
            if (!s) return false;
            sum += (*s)[ax];
        }
        out[ax] = sum;
        return single(out);
    }
    if (op == "Split") {
        if (!a0) return false;
        const int64_t ax = norm_axis(attr_int(n, "axis", 0),
                                     static_cast<int64_t>(a0->size()));
        std::vector<int64_t> sizes;
        if (n.inputs.size() > 1) sizes = weight_ints(m, n.inputs[1]);
        if (sizes.empty()) sizes = attr_ints(n, "split");
        if (sizes.empty()) {
            const int64_t k = static_cast<int64_t>(n.outputs.size());
            sizes.assign(k, (*a0)[ax] / k);
        }
        outs->clear();
        for (int64_t s : sizes) {
            std::vector<int64_t> o = *a0;
            o[ax] = s;
            outs->push_back(o);
        }
        return true;
    }
    if (op == "Squeeze") {
        if (!a0) return false;
        std::vector<int64_t> axes;
        if (n.inputs.size() > 1) axes = weight_ints(m, n.inputs[1]);
        if (axes.empty()) axes = attr_ints(n, "axes");
        std::vector<int64_t> out;
        const int64_t r = static_cast<int64_t>(a0->size());
        if (axes.empty()) {
            for (int64_t d : *a0)
                if (d != 1) out.push_back(d);
        } else {
            for (int64_t i = 0; i < r; ++i) {
                bool drop = false;
                for (int64_t ax : axes)
                    if (norm_axis(ax, r) == i) drop = true;
                if (!drop) out.push_back((*a0)[i]);
            }
        }
        return single(out);
    }
    if (op == "Unsqueeze") {
        if (!a0) return false;
        std::vector<int64_t> axes;
        if (n.inputs.size() > 1) axes = weight_ints(m, n.inputs[1]);
        if (axes.empty()) axes = attr_ints(n, "axes");
        const int64_t r = static_cast<int64_t>(a0->size()) +
                          static_cast<int64_t>(axes.size());
        for (auto& ax : axes) ax = norm_axis(ax, r);
        std::sort(axes.begin(), axes.end());
        std::vector<int64_t> out = *a0;
        for (int64_t ax : axes) out.insert(out.begin() + ax, 1);
        return single(out);
    }
    if (op == "Gather") {
        if (!a0 || !in(1)) return false;
        const int64_t ax = norm_axis(attr_int(n, "axis", 0),
                                     static_cast<int64_t>(a0->size()));
        std::vector<int64_t> out(a0->begin(), a0->begin() + ax);
        out.insert(out.end(), in(1)->begin(), in(1)->end());
        if (ax + 1 < static_cast<int64_t>(a0->size()))
            out.insert(out.end(), a0->begin() + ax + 1, a0->end());
        return single(out);
    }
    if (op == "GatherElements") return in(1) ? single(*in(1)) : false;
    if (op == "Slice") {
        if (!a0) return false;
        auto cv = [&](size_t i) {
            return i < n.inputs.size() ? weight_ints(m, n.inputs[i])
                                       : std::vector<int64_t>{};
        };
        auto starts = cv(1), ends = cv(2), axes = cv(3), steps = cv(4);
        if (starts.empty()) starts = attr_ints(n, "starts");
        if (ends.empty()) ends = attr_ints(n, "ends");
        if (axes.empty()) axes = attr_ints(n, "axes");
        if (steps.empty()) steps = attr_ints(n, "steps");
        if (starts.empty() || ends.empty()) return false;
        const int64_t r = static_cast<int64_t>(a0->size());
        if (axes.empty()) {
            axes.resize(starts.size());
            for (size_t i = 0; i < axes.size(); ++i) axes[i] = i;
        }
        if (steps.empty()) steps.assign(starts.size(), 1);
        std::vector<int64_t> out = *a0;
        for (size_t i = 0; i < starts.size(); ++i) {
            const int64_t ax = norm_axis(axes[i], r);
            const int64_t dim = (*a0)[ax];
            const int64_t st = steps[i];
            int64_t s = starts[i] < 0 ? starts[i] + dim : starts[i];
            int64_t e = ends[i] < 0 ? ends[i] + dim : ends[i];
            e = st > 0 ? std::min(e, dim) : std::max(e, (int64_t)-1);
            s = st > 0 ? std::min(s, dim) : std::max(s, (int64_t)-1);
            out[ax] =
                    std::max((int64_t)0, (e - s + st - (st > 0 ? 1 : -1)) / st);
        }
        return single(out);
    }
    if (op == "Shape") {
        if (!a0) return false;
        return single({static_cast<int64_t>(a0->size())});
    }
    if (op == "ConstantOfShape") {
        if (n.inputs.empty()) return false;
        const auto shape = const_ints(m, n.inputs[0]);
        if (shape.empty() || std::any_of(shape.begin(), shape.end(),
                                         [](int64_t dim) { return dim < 0; }))
            return false;
        return single(shape);
    }
    if (op == "Range") {
        if (n.inputs.size() < 3) return false;
        const auto start = const_vals(m, n.inputs[0]);
        const auto limit = const_vals(m, n.inputs[1]);
        const auto delta = const_vals(m, n.inputs[2]);
        if (start.size() != 1 || limit.size() != 1 || delta.size() != 1 ||
            delta[0] == 0.f)
            return false;
        const double length =
                std::ceil((double(limit[0]) - double(start[0])) / delta[0]);
        return single({std::max(int64_t(0), static_cast<int64_t>(length))});
    }
    if (op == "ReduceMax" || op == "ReduceMean" || op == "ReduceSum") {
        if (!a0) return false;
        std::vector<int64_t> axes;
        if (n.inputs.size() > 1) axes = weight_ints(m, n.inputs[1]);
        if (axes.empty()) axes = attr_ints(n, "axes");
        const int64_t keep = attr_int(n, "keepdims", 1);
        const int64_t r = static_cast<int64_t>(a0->size());
        if (axes.empty()) {
            axes.resize(r);
            for (int64_t i = 0; i < r; ++i) axes[i] = i;
        }
        for (auto& ax : axes) ax = norm_axis(ax, r);
        std::vector<int64_t> out;
        for (int64_t i = 0; i < r; ++i) {
            bool red = false;
            for (int64_t ax : axes)
                if (ax == i) red = true;
            if (red) {
                if (keep) out.push_back(1);
            } else {
                out.push_back((*a0)[i]);
            }
        }
        return single(out);
    }
    if (op == "TopK") {
        if (!a0) return false;
        int64_t k = 0;
        if (n.inputs.size() > 1) {
            auto kv = weight_ints(m, n.inputs[1]);
            if (!kv.empty()) k = kv[0];
        }
        if (k == 0) k = attr_int(n, "k", 0);
        const int64_t ax = norm_axis(attr_int(n, "axis", -1),
                                     static_cast<int64_t>(a0->size()));
        std::vector<int64_t> o = *a0;
        o[ax] = k;
        outs->assign(n.outputs.size(), o);
        return true;
    }
    if (op == "Resize") {
        if (!a0) return false;
        if (n.inputs.size() > 3 && !n.inputs[3].empty()) {
            auto sizes = weight_ints(m, n.inputs[3]);
            if (!sizes.empty()) return single(sizes);
        }
        if (n.inputs.size() > 2 && !n.inputs[2].empty()) {
            auto scales = weight_floats(m, n.inputs[2]);
            if (!scales.empty()) {
                std::vector<int64_t> out;
                for (size_t i = 0; i < a0->size(); ++i)
                    out.push_back(static_cast<int64_t>((*a0)[i] * scales[i]));
                return single(out);
            }
        }
        return false;
    }
    if (op == "GridSample") {
        const std::vector<int64_t>* grid = in(1);
        if (a0 && grid)
            return single({(*a0)[0], (*a0)[1], (*grid)[1], (*grid)[2]});
        return false;
    }
    if (op == "Tile") {
        if (!a0 || n.inputs.size() < 2) return false;
        auto rep = weight_ints(m, n.inputs[1]);
        if (rep.empty()) return false;
        std::vector<int64_t> out;
        for (size_t i = 0; i < a0->size(); ++i)
            out.push_back((*a0)[i] * rep[i]);
        return single(out);
    }
    if (op == "Pad") {
        if (!a0) return false;
        std::vector<int64_t> pads;
        if (n.inputs.size() > 1) pads = weight_ints(m, n.inputs[1]);
        if (pads.empty()) pads = attr_ints(n, "pads");
        const int64_t r = static_cast<int64_t>(a0->size());
        std::vector<int64_t> out;
        for (int64_t i = 0; i < r; ++i)
            out.push_back((*a0)[i] + pads[i] + pads[i + r]);
        return single(out);
    }
    if (op == "Flatten") {
        if (!a0) return false;
        const int64_t ax = norm_axis(attr_int(n, "axis", 1),
                                     static_cast<int64_t>(a0->size()));
        int64_t d0 = 1, d1 = 1;
        for (int64_t i = 0; i < ax; ++i) d0 *= (*a0)[i];
        for (size_t i = ax; i < a0->size(); ++i) d1 *= (*a0)[i];
        return single({d0, d1});
    }
    if (op == "Expand") {
        if (!a0 || n.inputs.size() < 2) return false;
        auto tgt = weight_ints(m, n.inputs[1]);
        if (tgt.empty()) {
            std::string target = n.inputs[1];
            for (size_t depth = 0; depth <= m.nodes.size(); ++depth) {
                const Node* producer_ptr = nullptr;
                for (const Node& candidate : m.nodes) {
                    if (!candidate.outputs.empty() &&
                        candidate.outputs[0] == target) {
                        producer_ptr = &candidate;
                        break;
                    }
                }
                if (!producer_ptr) break;
                const Node& producer = *producer_ptr;
                if (producer.op == "Identity" && !producer.inputs.empty()) {
                    target = producer.inputs[0];
                    continue;
                }
                if (producer.op != "ConstantOfShape" ||
                    producer.outputs.empty() || producer.inputs.empty())
                    break;
                const auto dims = const_ints(m, producer.inputs[0]);
                const Json::Value& value = producer.attrs["value"];
                if (dims.empty() ||
                    std::any_of(dims.begin(), dims.end(),
                                [](int64_t dim) { return dim < 0; }) ||
                    (value.get("dtype", 7).asInt() != 7 &&
                     value.get("dtype", 7).asInt() != 6))
                    break;
                int64_t count = 1;
                for (int64_t dim : dims) count *= dim;
                const int64_t fill = value["values"].empty()
                                             ? 0
                                             : value["values"][0].asInt64();
                // Expand consumes ConstantOfShape's *shape*, not its filled
                // tensor values. A zero-sized shape tensor has no elements,
                // while its static shape may still establish the Expand rank.
                if (count == 0 && dims.size() == 1 && dims[0] > 0)
                    tgt.assign(dims[0], fill);
                else
                    tgt.assign(count, fill);
                break;
            }
        }
        if (tgt.empty() && !n.inputs[1].empty()) {
            const auto shape = shp(m, n.inputs[1]);
            if (shape && shape->size() == 1 && shape->front() > 0 &&
                shape->front() <= 8)
                tgt.assign(static_cast<size_t>(shape->front()), 0);
        }
        if (tgt.empty()) return false;
        return single(broadcast(*a0, tgt));
    }
    if (op == "Where")
        return in(0) && in(1) && in(2)
                       ? single(broadcast(*in(0), broadcast(*in(1), *in(2))))
                       : false;
    return false;
}

/* Evaluate one host node over load-time constants. Returns false when any
 * input is not a known constant (runtime host values are session-evaluated).
 * Covers the audited host op set: Shape/Slice/Concat/Gather/Mul/Unsqueeze/
 * Tile/Cast/Div/Sub/ConstantOfShape plus the identity-like plumbing ops. */
bool eval_host(const Model& m, const Node& n, HostConst* out) {
    const std::string& op = n.op;
    auto cv = [&](size_t i) {
        return i < n.inputs.size() && !n.inputs[i].empty()
                       ? const_vals(m, n.inputs[i])
                       : std::vector<float>{};
    };
    auto ci = [&](size_t i) {
        return i < n.inputs.size() && !n.inputs[i].empty()
                       ? const_ints(m, n.inputs[i])
                       : std::vector<int64_t>{};
    };
    auto shape_of = [&](size_t i) -> const std::vector<int64_t>* {
        if (i >= n.inputs.size()) return nullptr;
        auto c = m.consts.find(n.inputs[i]);
        if (c != m.consts.end()) return &c->second.shape;
        return shp(m, n.inputs[i]);
    };
    auto numel = [](const std::vector<int64_t>& s) {
        int64_t t = 1;
        for (int64_t d : s) t *= d;
        return t;
    };
    // Every non-empty input must be a known constant. Shape only needs the
    // input's static shape, so it may read a device activation.
    if (op != "Shape") {
        for (size_t i = 0; i < n.inputs.size(); ++i) {
            if (n.inputs[i].empty()) continue;
            if (m.consts.count(n.inputs[i]) == 0 && !is_weight(m, n.inputs[i]))
                return false;
        }
    }
    out->f.clear();
    out->i.clear();
    if (op == "Shape") {
        const auto* s = shape_of(0);
        if (!s) return false;
        out->shape = {static_cast<int64_t>(s->size())};
        out->is_int = true;
        out->i = *s;
        for (int64_t d : *s) out->f.push_back(static_cast<float>(d));
    } else if (op == "ConstantOfShape") {
        if (n.inputs.empty()) return false;
        const auto dimensions = ci(0);
        if (dimensions.empty() ||
            std::any_of(dimensions.begin(), dimensions.end(),
                        [](int64_t dim) { return dim < 0; }))
            return false;
        out->shape = dimensions;
        int64_t count = numel(out->shape);
        const Json::Value& value = n.attrs["value"];
        const int dtype = value.get("dtype", 1).asInt();
        const float fill =
                value["values"].empty() ? 0.f : value["values"][0].asFloat();
        if (dtype == 7 || dtype == 6) {
            out->is_int = true;
            out->i.assign(count, static_cast<int64_t>(fill));
        } else {
            out->is_int = false;
            out->f.assign(count, fill);
        }
        return true;
    } else if (op == "Cast" || op == "Identity") {
        out->f = cv(0);
        const auto* s = shape_of(0);
        if (!s) return false;
        out->shape = *s;
    } else if (op == "Transpose") {
        const auto* source_shape = shape_of(0);
        if (!source_shape) return false;
        auto perm = attr_ints(n, "perm");
        const int rank = int(source_shape->size());
        if (perm.empty())
            for (int d = rank - 1; d >= 0; --d) perm.push_back(d);
        auto data = cv(0);
        out->shape.resize(rank);
        std::vector<int64_t> strides(rank, 1);
        for (int d = rank - 2; d >= 0; --d)
            strides[d] = strides[d + 1] * (*source_shape)[d + 1];
        for (int d = 0; d < rank; ++d) out->shape[d] = (*source_shape)[perm[d]];
        out->f.resize(data.size());
        for (int64_t k = 0; k < int64_t(data.size()); ++k) {
            int64_t rem = k, source = 0;
            for (int d = rank - 1; d >= 0; --d) {
                source += (rem % out->shape[d]) * strides[perm[d]];
                rem /= out->shape[d];
            }
            out->f[k] = data[source];
        }
    } else if (op == "Concat") {
        const auto* s0 = shape_of(0);
        if (!s0) return false;
        const int64_t ax = norm_axis(attr_int(n, "axis", 0),
                                     static_cast<int64_t>(s0->size()));
        // Outer = product of dims before axis, inner = product after.
        int64_t outer = 1, inner = 1;
        for (int64_t i = 0; i < ax; ++i) outer *= (*s0)[i];
        for (size_t i = ax + 1; i < s0->size(); ++i) inner *= (*s0)[i];
        out->shape = *s0;
        int64_t sum = 0;
        std::vector<std::vector<float>> parts;
        for (size_t i = 0; i < n.inputs.size(); ++i) {
            const auto* s = shape_of(i);
            if (!s) return false;
            sum += (*s)[ax];
            parts.push_back(cv(i));
        }
        out->shape[ax] = sum;
        out->f.resize(outer * sum * inner);
        int64_t off = 0;
        for (size_t p = 0; p < parts.size(); ++p) {
            const auto* s = shape_of(p);
            const int64_t rows = (*s)[ax] * inner;
            for (int64_t o = 0; o < outer; ++o)
                std::memcpy(out->f.data() + o * sum * inner + off,
                            parts[p].data() + o * rows, rows * sizeof(float));
            off += rows;
        }
    } else if (op == "Gather") {
        const auto* s0 = shape_of(0);
        if (!s0) return false;
        const int64_t ax = norm_axis(attr_int(n, "axis", 0),
                                     static_cast<int64_t>(s0->size()));
        auto data = cv(0);
        auto idx = ci(1);
        int64_t outer = 1, inner = 1;
        for (int64_t i = 0; i < ax; ++i) outer *= (*s0)[i];
        for (size_t i = ax + 1; i < s0->size(); ++i) inner *= (*s0)[i];
        const int64_t dim = s0->empty() ? 1 : (*s0)[ax];
        out->shape.assign(s0->begin(), s0->begin() + ax);
        const auto* si = shape_of(1);
        if (!si) return false;
        out->shape.insert(out->shape.end(), si->begin(), si->end());
        if (ax + 1 < static_cast<int64_t>(s0->size()))
            out->shape.insert(out->shape.end(), s0->begin() + ax + 1,
                              s0->end());
        out->f.resize(outer * idx.size() * inner);
        for (int64_t o = 0; o < outer; ++o)
            for (size_t k = 0; k < idx.size(); ++k) {
                int64_t ix = idx[k] < 0 ? idx[k] + dim : idx[k];
                if (ix < 0 || ix >= dim) return false;
                std::memcpy(out->f.data() + (o * idx.size() + k) * inner,
                            data.data() + (o * dim + ix) * inner,
                            inner * sizeof(float));
            }
    } else if (op == "Slice") {
        const auto* s0 = shape_of(0);
        if (!s0) return false;
        auto starts = ci(1), ends = ci(2), axes = ci(3), steps = ci(4);
        if (starts.empty()) starts = attr_ints(n, "starts");
        if (ends.empty()) ends = attr_ints(n, "ends");
        if (axes.empty()) axes = attr_ints(n, "axes");
        if (steps.empty()) steps = attr_ints(n, "steps");
        if (starts.empty() || ends.empty()) return false;
        const int64_t r = static_cast<int64_t>(s0->size());
        if (axes.empty()) {
            axes.resize(starts.size());
            for (size_t i = 0; i < axes.size(); ++i) axes[i] = i;
        }
        if (steps.empty()) steps.assign(starts.size(), 1);
        std::vector<int64_t> lo(r), hi(r), st(r, 1);
        for (int64_t i = 0; i < r; ++i) {
            lo[i] = 0;
            hi[i] = (*s0)[i];
        }
        for (size_t i = 0; i < starts.size(); ++i) {
            const int64_t ax = norm_axis(axes[i], r);
            const int64_t dim = (*s0)[ax];
            const int64_t step = steps[i];
            int64_t s = starts[i] < 0 ? starts[i] + dim : starts[i];
            int64_t e = ends[i] < 0 ? ends[i] + dim : ends[i];
            e = step > 0 ? std::min(e, dim) : std::max(e, (int64_t)-1);
            s = step > 0 ? std::min(s, dim) : std::max(s, (int64_t)-1);
            lo[ax] = s;
            hi[ax] = e;
            st[ax] = step;
        }
        out->shape.resize(r);
        for (int64_t i = 0; i < r; ++i)
            out->shape[i] = std::max(
                    (int64_t)0,
                    (hi[i] - lo[i] + st[i] - (st[i] > 0 ? 1 : -1)) / st[i]);
        auto data = cv(0);
        out->f.resize(numel(out->shape));
        // Iterate the output in row-major order, mapping to input indices.
        std::vector<int64_t> coord(r, 0);
        for (int64_t k = 0; k < numel(out->shape); ++k) {
            int64_t src = 0, stride = 1;
            for (int64_t i = r - 1; i >= 0; --i) {
                src += (lo[i] + coord[i] * st[i]) * stride;
                stride *= (*s0)[i];
            }
            out->f[k] = data[src];
            for (int64_t i = r - 1; i >= 0; --i) {
                if (++coord[i] < out->shape[i]) break;
                coord[i] = 0;
            }
        }
    } else if (op == "Unsqueeze") {
        const auto* s0 = shape_of(0);
        if (!s0) return false;
        auto axes = ci(1);
        if (axes.empty()) axes = attr_ints(n, "axes");
        const int64_t r = static_cast<int64_t>(s0->size()) +
                          static_cast<int64_t>(axes.size());
        for (auto& ax : axes) ax = norm_axis(ax, r);
        std::sort(axes.begin(), axes.end());
        out->shape = *s0;
        for (int64_t ax : axes) out->shape.insert(out->shape.begin() + ax, 1);
        out->f = cv(0);
    } else if (op == "Squeeze") {
        const auto* s0 = shape_of(0);
        if (!s0) return false;
        auto axes = ci(1);
        if (axes.empty()) axes = attr_ints(n, "axes");
        const int64_t r = static_cast<int64_t>(s0->size());
        out->shape.clear();
        for (int64_t i = 0; i < r; ++i) {
            bool drop = axes.empty() && (*s0)[i] == 1;
            for (int64_t ax : axes)
                if (norm_axis(ax, r) == i) drop = true;
            if (!drop) out->shape.push_back((*s0)[i]);
        }
        out->f = cv(0);
    } else if (op == "Tile" || op == "Expand") {
        const auto* s0 = shape_of(0);
        if (!s0) return false;
        auto rep = ci(1);
        auto data = cv(0);
        std::vector<int64_t> source = *s0;
        if (op == "Tile") {
            if (rep.size() != source.size()) return false;
            out->shape.resize(source.size());
            for (size_t i = 0; i < source.size(); ++i)
                out->shape[i] = source[i] * rep[i];
        } else {
            out->shape = broadcast(source, rep);
            source.insert(source.begin(), out->shape.size() - source.size(), 1);
            for (size_t i = 0; i < source.size(); ++i)
                if (source[i] != 1 && source[i] != out->shape[i]) return false;
        }
        out->f.resize(numel(out->shape));
        const int64_t r = static_cast<int64_t>(source.size());
        std::vector<int64_t> coord(r, 0);
        for (int64_t k = 0; k < numel(out->shape); ++k) {
            int64_t src = 0, stride = 1;
            for (int64_t i = r - 1; i >= 0; --i) {
                src += (coord[i] % source[i]) * stride;
                stride *= source[i];
            }
            out->f[k] = data[src];
            for (int64_t i = r - 1; i >= 0; --i) {
                if (++coord[i] < out->shape[i]) break;
                coord[i] = 0;
            }
        }
    } else if (op == "Reshape") {
        const auto* s0 = shape_of(0);
        if (!s0) return false;
        auto tgt = ci(1);
        if (tgt.empty()) return false;
        const int64_t total = numel(*s0);
        int64_t neg = -1, prod = 1;
        out->shape.clear();
        for (size_t i = 0; i < tgt.size(); ++i) {
            int64_t d = tgt[i];
            if (d == 0) d = i < s0->size() ? (*s0)[i] : 1;
            if (d == -1) {
                neg = static_cast<int64_t>(i);
                out->shape.push_back(-1);
            } else {
                out->shape.push_back(d);
                prod *= d;
            }
        }
        if (neg >= 0) out->shape[neg] = total / prod;
        out->f = cv(0);
    } else if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
        const auto* sa = shape_of(0);
        const auto* sb = shape_of(1);
        if (!sa || !sb) return false;
        auto a = cv(0), b = cv(1);
        const auto* type = n.inputs.empty() ? nullptr : &m.info.at(n.inputs[0]);
        const bool integer = type && (type->dtype == 6 || type->dtype == 7);
        const auto ai = integer ? ci(0) : std::vector<int64_t>{};
        const auto bi = integer ? ci(1) : std::vector<int64_t>{};
        out->shape = broadcast(*sa, *sb);
        const int64_t total = numel(out->shape);
        out->f.resize(total);
        if (integer) out->i.resize(total);
        const int64_t r = static_cast<int64_t>(out->shape.size());
        std::vector<int64_t> pa(r, 1), pb(r, 1);
        for (size_t i = 0; i < sa->size(); ++i)
            pa[r - sa->size() + i] = (*sa)[i];
        for (size_t i = 0; i < sb->size(); ++i)
            pb[r - sb->size() + i] = (*sb)[i];
        std::vector<int64_t> coord(r, 0);
        for (int64_t k = 0; k < total; ++k) {
            int64_t ia = 0, ib = 0, sa_stride = 1, sb_stride = 1;
            for (int64_t i = r - 1; i >= 0; --i) {
                ia += (pa[i] == 1 ? 0 : coord[i]) * sa_stride;
                ib += (pb[i] == 1 ? 0 : coord[i]) * sb_stride;
                sa_stride *= pa[i];
                sb_stride *= pb[i];
            }
            if (integer) {
                const int64_t x = ai[ia], y = bi[ib];
                if (op == "Div" && y == 0) return false;
                out->i[k] = op == "Add"   ? x + y
                            : op == "Sub" ? x - y
                            : op == "Mul" ? x * y
                                          : x / y;
                out->f[k] = static_cast<float>(out->i[k]);
            } else {
                const float x = a[ia], y = b[ib];
                out->f[k] = op == "Add"   ? x + y
                            : op == "Sub" ? x - y
                            : op == "Mul" ? x * y
                                          : x / y;
            }
            for (int64_t i = r - 1; i >= 0; --i) {
                if (++coord[i] < out->shape[i]) break;
                coord[i] = 0;
            }
        }
        if (integer) {
            out->is_int = true;
            return true;
        }
    } else {
        return false;
    }
    out->is_int = true;
    for (float v : out->f)
        if (v != std::floor(v)) out->is_int = false;
    out->i.resize(out->f.size());
    for (size_t k = 0; k < out->f.size(); ++k)
        out->i[k] = static_cast<int64_t>(out->f[k]);
    return true;
}

}  // namespace

bool infer_node_shapes(const Model& m,
                       const Node& node,
                       std::vector<std::vector<int64_t>>* outputs) {
    return infer_node(m, node, outputs);
}

bool evaluate_host_constant(const Model& m, const Node& node, HostConst* out) {
    return eval_host(m, node, out);
}

bool infer_shapes(Model& m, std::string* error) {
    // Residency seeds: weights and orig_target_sizes are host; images device.
    for (const Node& n : m.nodes)
        for (const auto& in : n.inputs)
            if (!in.empty() && is_weight(m, in)) m.info[in].host = true;
    if (m.info.count("orig_target_sizes"))
        m.info["orig_target_sizes"].host = true;
    if (m.info.count(m.image_input)) m.info[m.image_input].host = false;

    const auto is_host = [&](const std::string& name) {
        auto it = m.info.find(name);
        return it != m.info.end() && it->second.host;
    };
    for (size_t i = 0; i < m.nodes.size(); ++i) {
        const Node& n = m.nodes[i];
        std::vector<std::vector<int64_t>> outs;
        if (!infer_node(m, n, &outs)) {
            if (error) {
                *error = "shape inference failed at node " + std::to_string(i) +
                         " (" + n.op + " " + n.name + ")";
                if (n.op == "Expand") {
                    for (const auto& input : n.inputs) {
                        auto c = m.consts.find(input);
                        *error += " [" + input + ":const=" +
                                  (c == m.consts.end() ? "no" : "yes") +
                                  ",weight=" +
                                  (is_weight(m, input) ? "yes" : "no");
                        auto info = m.info.find(input);
                        if (info != m.info.end())
                            *error += std::string(",host=") +
                                      (info->second.host ? "yes" : "no");
                        if (c != m.consts.end())
                            *error += std::string(",int=") +
                                      (c->second.is_int ? "yes" : "no") +
                                      ",n=" +
                                      std::to_string(
                                              c->second.is_int
                                                      ? c->second.i.size()
                                                      : c->second.f.size()) +
                                      ",shape=";
                        if (c != m.consts.end()) {
                            for (int64_t d : c->second.shape)
                                *error += std::to_string(d) + ",";
                            *error += ",values=";
                            if (c->second.is_int) {
                                for (int64_t v : c->second.i)
                                    *error += std::to_string(v) + ",";
                            } else {
                                for (float v : c->second.f)
                                    *error += std::to_string(v) + ",";
                            }
                        }
                        *error += "]";
                    }
                    for (const Node& producer : m.nodes) {
                        if (producer.outputs.size() < 1 ||
                            producer.outputs[0] != n.inputs[1])
                            continue;
                        *error += " [producer=" + producer.op +
                                  ",attrs=" + producer.attrs.toStyledString();
                        for (const auto& input : producer.inputs) {
                            auto c = m.consts.find(input);
                            *error += ",input=" + input + ":";
                            if (c == m.consts.end()) {
                                *error += "no-const";
                            } else {
                                *error += "shape=";
                                for (int64_t d : c->second.shape)
                                    *error += std::to_string(d) + ",";
                                *error += "i=";
                                for (int64_t v : c->second.i)
                                    *error += std::to_string(v) + ",";
                            }
                        }
                        *error += "]";
                    }
                }
            }
            return false;
        }
        for (size_t o = 0; o < n.outputs.size() && o < outs.size(); ++o) {
            if (n.outputs[o].empty()) continue;
            TensorInfo ti;
            ti.shape = outs[o];
            auto ex = m.info.find(n.outputs[o]);
            if (ex != m.info.end())
                ti.dtype = ex->second.dtype;
            else if (!n.inputs.empty() && m.info.count(n.inputs[0]))
                ti.dtype = m.info.at(n.inputs[0]).dtype;
            if (n.op == "Shape") ti.dtype = 7;
            if (n.op == "Cast") ti.dtype = attr_int(n, "to", 1);
            if (n.op == "Equal" || n.op == "Not") ti.dtype = 9;
            m.info[n.outputs[o]] = ti;
        }
        // Inline residency classification (inputs already classified: the
        // node list is topological). Mirrors the audited reference rules.
        const std::string& op = n.op;
        if (op == "Shape" || op == "Constant" || op == "ConstantOfShape") {
            for (const auto& o : n.outputs)
                if (!o.empty()) m.info[o].host = true;
        } else if (op == "TopK") {
            if (n.outputs.size() > 0 && !n.outputs[0].empty())
                m.info[n.outputs[0]].host = false;  // values
            if (n.outputs.size() > 1 && !n.outputs[1].empty())
                m.info[n.outputs[1]].host = true;  // indices
        } else if (op == "GatherElements" || op == "GatherND") {
            for (const auto& o : n.outputs)
                if (!o.empty()) m.info[o].host = false;
        } else {
            bool all_host = true, any = false;
            for (const auto& in : n.inputs) {
                if (in.empty()) continue;
                any = true;
                if (!is_host(in)) all_host = false;
            }
            for (const auto& o : n.outputs)
                if (!o.empty()) m.info[o].host = any ? all_host : true;
        }
        // Fold load-time host constants. Runtime boundaries and values with
        // non-constant inputs stay for the session's host evaluator.
        if (op == "TopK" || op == "GatherElements" || op == "GatherND")
            continue;
        bool all_out_host = true;
        for (const auto& o : n.outputs)
            if (!o.empty() && !m.info[o].host) all_out_host = false;
        if (!all_out_host) continue;
        if (op == "Split") {
            // Audited segmentation exports split packed attention weights.
            // Fold each output independently, reusing constant Slice semantics.
            const auto* shape = shp(m, n.inputs[0]);
            const int64_t axis =
                    norm_axis(attr_int(n, "axis", 0), shape->size());
            int64_t offset = 0;
            for (const auto& output : n.outputs) {
                Node slice;
                slice.op = "Slice";
                slice.inputs = {n.inputs[0]};
                const int64_t size = m.info[output].shape[axis];
                slice.attrs["starts"].append(Json::Int64(offset));
                slice.attrs["ends"].append(Json::Int64(offset + size));
                slice.attrs["axes"].append(Json::Int64(axis));
                HostConst value;
                if (eval_host(m, slice, &value))
                    m.consts[output] = std::move(value);
                offset += size;
            }
            continue;
        }
        HostConst hc;
        if (eval_host(m, n, &hc)) {
            for (const auto& o : n.outputs)
                if (!o.empty()) m.consts[o] = hc;
        }
    }
    return true;
}

bool plan_segments(Model& m, std::string* error) {
    m.boundaries.clear();
    m.segments.clear();
    int begin = -1;
    for (size_t i = 0; i < m.nodes.size(); ++i) {
        const auto& node = m.nodes[i];
        const auto& op = node.op;
        if (op == "TopK" || op == "GatherElements" || op == "GatherND") {
            m.boundaries.push_back(static_cast<int>(i));
            if (begin >= 0) {
                m.segments.push_back({begin, static_cast<int>(i), {}, {}});
                begin = -1;
            }
        } else if (begin < 0) {
            for (const auto& output : node.outputs) {
                const auto* info = m.find(output);
                if (info && !info->host) begin = static_cast<int>(i);
            }
        }
    }
    if (begin >= 0)
        m.segments.push_back({begin, static_cast<int>(m.nodes.size()), {}, {}});
    // Both audited exports have backbone, decoder and LQE/output graphs.
    // Their selector counts differ; derive ranges from actual device nodes.
    if (m.segments.empty() || m.segments.size() > 3) {
        if (error)
            *error = "expected one to three device segments, got " +
                     std::to_string(m.segments.size());
        return false;
    }

    // Compute each segment's cross-boundary inputs/outputs from residency.
    const auto is_dev = [&](const std::string& name) {
        auto it = m.info.find(name);
        return it != m.info.end() && !it->second.host;
    };
    // A host value is a load-time constant when it is a weight or was folded;
    // anything else consumed by a device node is a runtime upload.
    const auto is_const = [&](const std::string& name) {
        return is_weight(m, name) || m.consts.count(name) != 0;
    };
    for (auto& seg : m.segments) {
        // Only device-node outputs count as produced inside the segment: the
        // lowered graph runs device nodes only, so host chains inside the
        // segment are evaluated by the session at runtime and their external
        // dependencies must surface as segment inputs.
        std::map<std::string, bool> produced;
        for (int i = seg.begin; i < seg.end; ++i) {
            const Node& nd = m.nodes[i];
            bool dev_node = false;
            for (const auto& o : nd.outputs)
                if (!o.empty() && is_dev(o)) dev_node = true;
            if (!dev_node) continue;
            for (const auto& o : nd.outputs)
                if (!o.empty()) produced[o] = true;
        }
        std::map<std::string, bool> in_set, out_set;
        for (int i = seg.begin; i < seg.end; ++i) {
            const Node& nd = m.nodes[i];
            bool dev_node = false;
            for (const auto& o : nd.outputs)
                if (!o.empty() && is_dev(o)) dev_node = true;
            if (!dev_node) continue;
            for (const auto& in : nd.inputs) {
                if (in.empty() || is_weight(m, in)) continue;
                if (produced.count(in)) continue;
                if (is_dev(in) || !is_const(in)) in_set[in] = true;
            }
        }
        // outputs: device values produced here and consumed outside the segment
        for (int i = seg.begin; i < seg.end; ++i) {
            const Node& nd = m.nodes[i];
            for (const auto& o : nd.outputs) {
                if (o.empty() || !is_dev(o)) continue;
                for (size_t j = 0; j < m.nodes.size(); ++j) {
                    if (static_cast<int>(j) >= seg.begin &&
                        static_cast<int>(j) < seg.end)
                        continue;
                    const Node& other = m.nodes[j];
                    for (const auto& in : other.inputs)
                        if (in == o) out_set[o] = true;
                }
            }
        }
        // Declared model outputs are external consumers even when no later
        // graph node reads them; they must remain live for typed readback.
        for (const auto& output : m.graph_outputs)
            if (produced.count(output) && is_dev(output))
                out_set[output] = true;
        for (const auto& kv : in_set) seg.inputs.push_back(kv.first);
        for (const auto& kv : out_set) seg.outputs.push_back(kv.first);
    }
    return true;
}

}  // namespace dfine
