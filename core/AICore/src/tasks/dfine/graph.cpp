// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/dfine/graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common/aicore_log.hpp"
#include "ggml-alloc.h"

namespace dfine {

// ---- layout helpers -------------------------------------------------------

namespace {

/* Store the last three logical axes directly and fold preceding axes into
 * ne3. This preserves row-major bytes; high-rank operators explicitly unfold
 * their logical axes before applying a device operation. */
bool shape_ne(const std::vector<int64_t>& s,
              int64_t ne[4],
              std::string* error) {
    for (int i = 0; i < 4; ++i) ne[i] = 1;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] <= 0) {
            if (error) *error = "non-positive tensor dimension";
            return false;
        }
        ne[std::min<size_t>(s.size() - 1 - i, 3)] *= s[i];
    }
    return true;
}

int64_t numel_of(const std::vector<int64_t>& s) {
    int64_t n = 1;
    for (int64_t d : s) n *= d;
    return n;
}

ggml_tensor* cont(ggml_context* ctx, ggml_tensor* t) {
    return ggml_is_contiguous(t) ? t : ggml_cont(ctx, t);
}

/* Materialize `t` under the logical output shape (contiguous view). */
ggml_tensor* reshape_to(ggml_context* ctx,
                        ggml_tensor* t,
                        const std::vector<int64_t>& s) {
    int64_t ne[4];
    if (!shape_ne(s, ne, nullptr) || ggml_nelements(t) != numel_of(s))
        return nullptr;
    return ggml_reshape_4d(ctx, cont(ctx, t), ne[0], ne[1], ne[2], ne[3]);
}

/* Broadcast `t` to the full output ne by materialized repetition. Used only
 * when ggml's modulo-repeat broadcast cannot express the operand directly
 * (non-commutative ops with a smaller left operand, div row constraint). */
ggml_tensor* repeat_to(ggml_context* ctx, ggml_tensor* t, const int64_t ne[4]) {
    if (t->ne[0] == ne[0] && t->ne[1] == ne[1] && t->ne[2] == ne[2] &&
        t->ne[3] == ne[3])
        return t;
    return ggml_repeat_4d(ctx, t, ne[0], ne[1], ne[2], ne[3]);
}

const HostConst* find_const(const Model& m, const std::string& name) {
    auto it = m.consts.find(name);
    return it == m.consts.end() ? nullptr : &it->second;
}

/* Scalar float value of a load-time constant: folded host constant first,
 * then an initializer weight (the audited export keeps scalar leaves such as
 * the GELU sqrt2 / 1.0 / 0.5 factors as initializers). */
bool const_scalar(const Model& m, const std::string& name, float* v) {
    const HostConst* c = find_const(m, name);
    if (c && numel_of(c->shape) == 1) {
        *v = c->is_int ? static_cast<float>(c->i[0]) : c->f[0];
        return true;
    }
    auto it = m.weights.find(gguf_name(name));
    if (it == m.weights.end() || ggml_nelements(it->second) != 1) return false;
    const ggml_tensor* t = it->second;
    if (t->type == GGML_TYPE_F32)
        *v = static_cast<const float*>(t->data)[0];
    else if (t->type == GGML_TYPE_I64)
        *v = static_cast<float>(static_cast<const int64_t*>(t->data)[0]);
    else if (t->type == GGML_TYPE_I32)
        *v = static_cast<float>(static_cast<const int32_t*>(t->data)[0]);
    else
        return false;
    return true;
}

bool const_ints_of(const Model& m,
                   const std::string& name,
                   std::vector<int64_t>* v) {
    const HostConst* c = find_const(m, name);
    if (c && c->is_int) {
        *v = c->i;
        return true;
    }
    auto it = m.weights.find(gguf_name(name));
    if (it == m.weights.end()) return false;
    const ggml_tensor* t = it->second;
    const int64_t n = ggml_nelements(t);
    v->resize(n);
    if (t->type == GGML_TYPE_I64) {
        std::memcpy(v->data(), t->data, n * sizeof(int64_t));
    } else if (t->type == GGML_TYPE_I32) {
        const int32_t* p = static_cast<const int32_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) (*v)[i] = p[i];
    } else if (t->type == GGML_TYPE_F32) {
        const float* p = static_cast<const float*>(t->data);
        for (int64_t i = 0; i < n; ++i) (*v)[i] = static_cast<int64_t>(p[i]);
    } else {
        return false;
    }
    return true;
}

int norm_axis(int64_t axis, int rank) {
    return static_cast<int>(axis < 0 ? axis + rank : axis);
}

}  // namespace

// ---- weight realization ---------------------------------------------------

WeightStore::~WeightStore() {
    if (buf) ggml_backend_buffer_free(buf);
    if (ctx) ggml_free(ctx);
}

bool realize_weights(const Model& m,
                     ggml_backend_buffer_type_t buft,
                     WeightStore* out,
                     std::string* error) {
    const size_t n = m.weights.size();
    ggml_init_params params{};
    params.mem_size = (n + 16) * ggml_tensor_overhead();
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out->ctx = ggml_init(params);
    if (!out->ctx) {
        if (error) *error = "weight context init failed";
        return false;
    }
    // Create every weight descriptor first, then let the allocator bind them
    // into one backend buffer (same pattern as openpcdet/model.cpp).
    for (const auto& kv : m.weights) {
        const ggml_tensor* src = kv.second;
        ggml_tensor* t = ggml_new_tensor(out->ctx, src->type, 4, src->ne);
        ggml_set_name(t, kv.first.c_str());
        out->tensors[kv.first] = t;
    }
    out->buf = ggml_backend_alloc_ctx_tensors_from_buft(out->ctx, buft);
    if (!out->buf) {
        if (error) *error = "weight buffer allocation failed";
        return false;
    }
    for (const auto& kv : m.weights) {
        ggml_tensor* t = out->tensors[kv.first];
        ggml_backend_tensor_set(t, kv.second->data, 0, ggml_nbytes(t));
    }
    return true;
}

SegmentGraph::~SegmentGraph() {
    if (ctx) ggml_free(ctx);  // owns gf and every tensor built here
}

// ---- segment lowering -----------------------------------------------------

namespace {

struct Lower {
    const Model& m;
    const Segment& seg;
    const WeightStore& weights;
    SegmentGraph& g;
    std::string err;
    std::map<std::string, bool> seg_input;
    /* Fuse audited exact-erf GELU decompositions. The half-product may
     * precede or follow the Erf branch. ggml has no standalone Erf op. */
    std::map<int, bool> fused_skip;  // intermediate node idx -> skip
    std::map<int, std::pair<std::string, float>> gelu_at;

    Lower(const Model& m_,
          const Segment& s_,
          const WeightStore& w_,
          SegmentGraph& g_)
        : m(m_), seg(s_), weights(w_), g(g_) {
        for (const auto& in : seg.inputs) seg_input[in] = true;
    }

    bool fail(const std::string& msg) {
        if (err.empty()) err = msg;
        return false;
    }

    ggml_tensor* fail_null(const std::string& msg) {
        fail(msg);
        return nullptr;
    }

    const TensorInfo* info(const std::string& name) { return m.find(name); }

    /* Resolve a device-node input to a graph tensor: an already-lowered
     * value, a realized weight, a folded constant (uploaded leaf) or a
     * segment input (runtime upload leaf, pre-created). */
    ggml_tensor* get(const std::string& name) {
        auto it = g.values.find(name);
        if (it != g.values.end()) return it->second;
        auto wit = weights.tensors.find(gguf_name(name));
        if (wit != weights.tensors.end() &&
            wit->second->type != GGML_TYPE_I64 &&
            wit->second->type != GGML_TYPE_I32)
            return wit->second;
        const TensorInfo* ti = info(name);
        if (!ti) {
            fail("no shape for value " + name);
            return nullptr;
        }
        int64_t ne[4];
        if (!shape_ne(ti->shape, ne, &err)) return nullptr;
        ggml_tensor* t = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, ne[0], ne[1],
                                            ne[2], ne[3]);
        ggml_set_name(t, name.c_str());
        if (seg_input.count(name)) {
            g.values[name] = t;  // session uploads after alloc
            return t;
        }
        HostConst integer;
        const HostConst* c = find_const(m, name);
        if (!c && const_ints_of(m, name, &integer.i)) {
            integer.shape = ti->shape;
            integer.is_int = true;
            c = &integer;
        }
        if (!c) {
            fail("device input " + name +
                 " is neither weight, constant "
                 "nor segment input");
            return nullptr;
        }
        SegmentGraph::Upload up;
        up.t = t;
        ggml_set_input(t);
        const int64_t n = numel_of(c->shape);
        up.data.resize(n);
        if (c->is_int)
            for (int64_t i = 0; i < n; ++i)
                up.data[i] = static_cast<float>(c->i[i]);
        else
            up.data = c->f;
        g.uploads.push_back(std::move(up));
        g.values[name] = t;
        return t;
    }

    ggml_tensor* store_output(const Node& nd, ggml_tensor* t) {
        if (!t) return nullptr;
        const TensorInfo* ti = info(nd.outputs[0]);
        if (ti) {
            int64_t ne[4];
            if (!shape_ne(ti->shape, ne, &err)) return nullptr;
            if (t->ne[0] != ne[0] || t->ne[1] != ne[1] || t->ne[2] != ne[2] ||
                t->ne[3] != ne[3])
                t = reshape_to(g.ctx, t, ti->shape);
            if (!t)
                return fail_null(
                        "output element count differs from inferred shape");
        }
        g.values[nd.outputs[0]] = t;
        return t;
    }

    // -- op lowerings -------------------------------------------------------

    ggml_tensor* binop(const Node& nd, int kind) {
        ggml_tensor* a = get(nd.inputs[0]);
        ggml_tensor* b = get(nd.inputs[1]);
        if (!a || !b) return nullptr;
        const TensorInfo* ti = info(nd.outputs[0]);
        int64_t one[4];
        if (ti->shape.size() > 4) {
            const auto& sa = info(nd.inputs[0])->shape;
            const auto& sb = info(nd.inputs[1])->shape;
            const size_t rank = ti->shape.size();
            std::vector<int64_t> da(rank, 1), db(rank, 1);
            std::copy(sa.begin(), sa.end(), da.end() - sa.size());
            std::copy(sb.begin(), sb.end(), db.end() - sb.size());
            std::vector<int64_t> ca, cb, co;
            int previous = -1;
            for (size_t i = 0; i < rank; ++i) {
                if (ti->shape[i] == 1) continue;
                const int pattern = (da[i] == 1 ? 1 : 0) | (db[i] == 1 ? 2 : 0);
                if (pattern != previous) {
                    ca.push_back(1);
                    cb.push_back(1);
                    co.push_back(1);
                    previous = pattern;
                }
                ca.back() *= da[i];
                cb.back() *= db[i];
                co.back() *= ti->shape[i];
            }
            if (co.size() > 4)
                return fail_null("broadcast needs more than four axis groups");
            a = reshape_to(g.ctx, a, ca);
            b = reshape_to(g.ctx, b, cb);
            if (!shape_ne(co, one, &err)) return nullptr;
        } else if (!shape_ne(ti->shape, one, &err))
            return nullptr;
        if (kind == 0 || kind == 2) {  // Add / Mul: larger operand first
            if (ggml_nelements(a) < ggml_nelements(b)) std::swap(a, b);
            // ONNX also broadcasts orthogonal unit axes, e.g. DWPose's
            // [1,133,1] * [1,1,256]. Neither operand carries the output.
            if (!ggml_can_repeat(b, a)) {
                a = repeat_to(g.ctx, a, one);
                b = repeat_to(g.ctx, b, one);
            }
        } else {  // Sub / Div: left operand must carry the output shape
            a = repeat_to(g.ctx, a, one);
            if (b->ne[0] != a->ne[0])  // ggml_div requires equal rows
                b = ggml_repeat_4d(g.ctx, b, a->ne[0], b->ne[1], b->ne[2],
                                   b->ne[3]);
        }
        // ggml binary kernels require contiguous row inputs. ONNX Transpose
        // views can reach either operand, so materialize both before lowering.
        a = cont(g.ctx, a);
        b = cont(g.ctx, b);
        switch (kind) {
            case 0:
                return ggml_add(g.ctx, a, b);
            case 1:
                return ggml_sub(g.ctx, a, b);
            case 2:
                return ggml_mul(g.ctx, a, b);
            default:
                return ggml_div(g.ctx, a, b);
        }
    }

    ggml_tensor* conv(const Node& nd) {
        ggml_tensor* x = get(nd.inputs[0]);
        auto wit = weights.tensors.find(gguf_name(nd.inputs[1]));
        if (!x || wit == weights.tensors.end()) {
            fail("conv input/weight missing");
            return nullptr;
        }
        // ONNX Transpose is represented by a strided ggml view. Convolution
        // kernels consume contiguous image planes, so materialize before any
        // padding or convolution operation.
        x = cont(g.ctx, x);
        ggml_tensor* w = wit->second;
        const auto strides = attr_ints(nd, "strides");
        const auto pads = attr_ints(nd, "pads");
        const auto dil = attr_ints(nd, "dilations");
        const int64_t group = attr_int(nd, "group", 1);
        if (m.info.at(nd.inputs[0]).shape.size() == 3 &&
            m.info.at(nd.inputs[1]).shape.size() == 3 && group == x->ne[1] &&
            w->ne[0] == 1 && w->ne[1] == 1 && w->ne[2] == group &&
            strides == std::vector<int64_t>{1} &&
            pads == std::vector<int64_t>({0, 0}) &&
            dil == std::vector<int64_t>{1}) {
            auto* out =
                    ggml_mul(g.ctx, x, ggml_reshape_3d(g.ctx, w, 1, group, 1));
            if (nd.inputs.size() > 2)
                out = ggml_add(
                        g.ctx, out,
                        ggml_reshape_3d(g.ctx, get(nd.inputs[2]), 1, group, 1));
            return out;
        }
        if (strides.size() != 2 || pads.size() != 4 || dil.size() != 2) {
            fail("conv attributes");
            return nullptr;
        }
        // ONNX pads = [h_begin, w_begin, h_end, w_end]; ggml padding is
        // symmetric, so asymmetric end pads become a zero pre-pad.
        const int p0 = static_cast<int>(pads[1]);
        const int p1 = static_cast<int>(pads[0]);
        const int dw = static_cast<int>(pads[3] - pads[1]);
        const int dh = static_cast<int>(pads[2] - pads[0]);
        if (dw < 0 || dh < 0) return fail_null("conv negative pad");
        if (dw || dh) x = cont(g.ctx, ggml_pad(g.ctx, x, dw, dh, 0, 0));
        ggml_tensor* out;
        // GGML reverses the logical ONNX dimensions: an ONNX [OC, IC, KH, KW]
        // initializer is already represented as [KW, KH, IC, OC] in memory,
        // exactly the direct-convolution kernel contract. Do not permute it:
        // that would reorder the raw row-major initializer a second time.
        auto direct_kernel = [&]() { return w; };
        // The _direct conv ops keep the whole chain F32: ggml_conv_2d/_dw
        // funnel through ggml_im2col which forces an F16 patch matrix, and
        // the resulting F32-weight x F16-activation mul_mat is rejected by
        // the CUDA scheduler (rfdetr/yolo use the same _direct contract).
        if (group == 1) {
            out = ggml_conv_2d_direct(g.ctx, direct_kernel(), x,
                                      (int)strides[0], (int)strides[1], p0, p1,
                                      (int)dil[0], (int)dil[1]);
        } else if (group == x->ne[2] && w->ne[2] * w->ne[3] == group) {
            // Reversed GGUF dimensions already map ONNX [C,1,KH,KW] to
            // ggml's contiguous depthwise kernel [KW,KH,1,C]. A second
            // permutation would reorder the initializer bytes incorrectly.
            out = ggml_conv_2d_dw_direct(g.ctx, w, x, (int)strides[0],
                                         (int)strides[1], p0, p1, (int)dil[0],
                                         (int)dil[1]);
        } else if (group > 1 && x->ne[2] == group * w->ne[2] &&
                   w->ne[3] % group == 0) {
            // ONNX grouped convolution partitions input and output channels.
            // Keep each partition on the selected device with F32 kernels.
            out = nullptr;
            const int64_t channels = w->ne[3] / group;
            for (int64_t i = 0; i < group; ++i) {
                auto* input = ggml_view_4d(
                        g.ctx, x, x->ne[0], x->ne[1], w->ne[2], x->ne[3],
                        x->nb[1], x->nb[2], x->nb[3], i * w->ne[2] * x->nb[2]);
                auto* kernel = ggml_view_4d(
                        g.ctx, w, w->ne[0], w->ne[1], w->ne[2], channels,
                        w->nb[1], w->nb[2], w->nb[3], i * channels * w->nb[3]);
                auto* part = ggml_conv_2d_direct(
                        g.ctx, kernel, cont(g.ctx, input), int(strides[0]),
                        int(strides[1]), p0, p1, int(dil[0]), int(dil[1]));
                out = out ? ggml_concat(g.ctx, out, part, 2) : part;
            }
        } else {
            return fail_null("unsupported conv group");
        }
        // The direct depthwise op returns channel-interleaved CWHN storage.
        // The following lowered ops use the regular contiguous logical layout.
        if (group > 1) out = cont(g.ctx, out);
        if (nd.inputs.size() > 2 && !nd.inputs[2].empty()) {
            ggml_tensor* bias = get(nd.inputs[2]);
            if (!bias) return nullptr;
            bias = ggml_reshape_4d(g.ctx, bias, 1, 1, bias->ne[0], 1);
            out = ggml_add(g.ctx, out, bias);
        }
        return out;
    }

    ggml_tensor* conv_transpose(const Node& nd) {
        ggml_tensor* x = get(nd.inputs[0]);
        ggml_tensor* w = get(nd.inputs[1]);
        if (!x || !w)
            return fail_null("transpose convolution input/weight missing");
        x = cont(g.ctx, x);
        const auto strides = attr_ints(nd, "strides");
        // Shape inference validates equal positive strides, zero padding,
        // unit dilation and one group before lowering this audited export.
        ggml_tensor* out =
                ggml_conv_transpose_2d_p0(g.ctx, w, x, int(strides[0]));
        ggml_conv_transpose_2d_p0_set_prec(out, GGML_PREC_F32);
        if (nd.inputs.size() > 2 && !nd.inputs[2].empty()) {
            ggml_tensor* bias = get(nd.inputs[2]);
            if (!bias) return nullptr;
            out = ggml_add(g.ctx, out,
                           ggml_reshape_4d(g.ctx, bias, 1, 1, bias->ne[0], 1));
        }
        return out;
    }

    ggml_tensor* matmul(const Node& nd) {
        const TensorInfo* ta = info(nd.inputs[0]);
        const TensorInfo* tb = info(nd.inputs[1]);
        if (!ta || !tb) return fail_null("matmul operand shape");
        ggml_tensor* a = get(nd.inputs[0]);
        ggml_tensor* b = get(nd.inputs[1]);
        if (!a || !b) return nullptr;
        // Materialize views (e.g. Transpose outputs) before any reshape or
        // repeat: those ops act on the physical ne layout, which a view
        // swaps relative to the logical ONNX dims.
        a = cont(g.ctx, a);
        b = cont(g.ctx, b);
        // ONNX 1-D promotion: a left [K] becomes a row [1,K], a right [K]
        // becomes a column [K,1]; the extra dim is removed again by the
        // final reshape to the audited output shape.
        if (ta->shape.size() == 1) a = ggml_reshape_2d(g.ctx, a, 1, a->ne[0]);
        if (tb->shape.size() == 1) b = ggml_reshape_2d(g.ctx, b, b->ne[0], 1);
        // ggml_mul_mat(x, y) result ne = {x.ne1, y.ne1}; the contiguous
        // bytes read row-major equal y_log @ x_log^T (verified empirically
        // and matching rfdetr's mul_mat(k, q) attention pattern). ONNX
        // C[M,N] = A[M,K] @ B[K,N]: need y_log @ x_log^T = A @ B, so
        // y = A (ne0 = K) and x = B^T (ne0 = K). B's bytes [K,N] carry
        // ne0 = N, so B needs a physical axes-0/1 transpose first.
        if (tb->shape.size() > 1)
            b = ggml_cont(g.ctx, ggml_permute(g.ctx, b, 1, 0, 2, 3));
        // The result batch is y's (b's) and must be a multiple of x's (a's);
        // align both sides to the ONNX broadcast batch shape first.
        const int64_t b2 = std::max(a->ne[2], b->ne[2]);
        const int64_t b3 = std::max(a->ne[3], b->ne[3]);
        if (a->ne[2] != b2 || a->ne[3] != b3)
            a = ggml_repeat_4d(g.ctx, a, a->ne[0], a->ne[1], b2, b3);
        if (b->ne[2] != b2 || b->ne[3] != b3)
            b = ggml_repeat_4d(g.ctx, b, b->ne[0], b->ne[1], b2, b3);
        if (b->ne[0] != a->ne[0] || b->ne[2] % a->ne[2] != 0 ||
            b->ne[3] % a->ne[3] != 0) {
            char buf[512];
            snprintf(buf, sizeof(buf),
                     "matmul %s: a ne=[%lld,%lld,%lld,%lld] b ne=[%lld,%lld,"
                     "%lld,%lld] (onnx A %s B %s)",
                     nd.name.c_str(), (long long)a->ne[0], (long long)a->ne[1],
                     (long long)a->ne[2], (long long)a->ne[3],
                     (long long)b->ne[0], (long long)b->ne[1],
                     (long long)b->ne[2], (long long)b->ne[3],
                     nd.inputs[0].c_str(), nd.inputs[1].c_str());
            return fail_null(buf);
        }
        ggml_tensor* out = ggml_mul_mat(g.ctx, b, a);
        // GPU tensor-core defaults round F32 operands to F16, changing
        // low-confidence top-k/NMS membership in the source F32 exports.
        ggml_mul_mat_set_hint(out, GGML_HINT_STRICT_F32);
        return out;
    }

    ggml_tensor* gemm(const Node& nd) {
        if (attr_int(nd, "transA", 0) != 0 || attr_int(nd, "transB", 0) != 1 ||
            attr_float(nd, "alpha", 1.f) != 1.f ||
            attr_float(nd, "beta", 1.f) != 1.f)
            return fail_null("unsupported Gemm layout");
        ggml_tensor* a = get(nd.inputs[0]);
        ggml_tensor* b = get(nd.inputs[1]);
        if (!a || !b) return nullptr;
        // transB=1: C[M,N] = A[M,K] @ B[N,K]^T. mul_mat(x,y) bytes =
        // y_log @ x_log^T; need y=A, x=B (both already expose ne0=K).
        a = cont(g.ctx, a);
        b = cont(g.ctx, b);
        if (b->ne[0] != a->ne[0] || b->ne[2] % a->ne[2] != 0 ||
            b->ne[3] % a->ne[3] != 0) {
            char buf[512];
            snprintf(buf, sizeof(buf),
                     "gemm %s: x(a) ne=[%lld,%lld,%lld,%lld] y(b) ne=[%lld,"
                     "%lld,%lld,%lld]",
                     nd.name.c_str(), (long long)a->ne[0], (long long)a->ne[1],
                     (long long)a->ne[2], (long long)a->ne[3],
                     (long long)b->ne[0], (long long)b->ne[1],
                     (long long)b->ne[2], (long long)b->ne[3]);
            return fail_null(buf);
        }
        ggml_tensor* out = ggml_mul_mat(g.ctx, b, a);
        ggml_mul_mat_set_hint(out, GGML_HINT_STRICT_F32);
        if (nd.inputs.size() > 2 && !nd.inputs[2].empty()) {
            ggml_tensor* c = get(nd.inputs[2]);
            if (!c) return nullptr;
            // Bias [N] broadcasts along the output's ne0 (N) axis.
            c = ggml_reshape_4d(g.ctx, cont(g.ctx, c), c->ne[0], 1, 1, 1);
            out = ggml_add(g.ctx, out, c);
        }
        return out;
    }

    ggml_tensor* layer_norm(const Node& nd) {
        const TensorInfo* ti = info(nd.inputs[0]);
        if (norm_axis(attr_int(nd, "axis", -1), (int)ti->shape.size()) !=
            (int)ti->shape.size() - 1)
            return fail_null("LayerNormalization axis");
        ggml_tensor* x = get(nd.inputs[0]);
        ggml_tensor* scale = get(nd.inputs[1]);
        ggml_tensor* bias = nd.inputs.size() > 2 && !nd.inputs[2].empty()
                                    ? get(nd.inputs[2])
                                    : nullptr;
        if (!x || !scale ||
            (nd.inputs.size() > 2 && !nd.inputs[2].empty() && !bias))
            return nullptr;
        // ggml_norm is mean-subtracted normalization over ne0 (the audited
        // axis=-1), matching ONNX LayerNormalization exactly.
        ggml_tensor* y = ggml_norm(g.ctx, cont(g.ctx, x),
                                   attr_float(nd, "epsilon", 1e-5f));
        y = ggml_mul(g.ctx, y, scale);
        if (bias) y = ggml_add(g.ctx, y, bias);
        return y;
    }

    ggml_tensor* instance_norm(const Node& nd) {
        const TensorInfo* ti = info(nd.inputs[0]);
        if (!ti || ti->shape.size() != 3)
            return fail_null("InstanceNormalization requires [N,C,spatial]");
        auto* x = get(nd.inputs[0]);
        auto* scale = get(nd.inputs[1]);
        auto* bias = get(nd.inputs[2]);
        if (!x || !scale || !bias) return nullptr;
        auto* y = ggml_norm(g.ctx, cont(g.ctx, x),
                            attr_float(nd, "epsilon", 1e-5f));
        scale = ggml_reshape_4d(g.ctx, scale, 1, ti->shape[1], 1, 1);
        bias = ggml_reshape_4d(g.ctx, bias, 1, ti->shape[1], 1, 1);
        return ggml_add(g.ctx, ggml_mul(g.ctx, y, scale), bias);
    }

    ggml_tensor* mask_contract(const Node& nd) {
        if (attr_str(nd, "equation", "") != "bqc,bchw->bqhw")
            return fail_null("unsupported mask contraction");
        auto* query = get(nd.inputs[0]);
        auto* feature = get(nd.inputs[1]);
        if (!query || !feature || query->ne[2] != 1 || feature->ne[3] != 1)
            return fail_null("mask contraction requires batch one");
        auto* pixels = ggml_reshape_2d(g.ctx, cont(g.ctx, feature),
                                       feature->ne[0] * feature->ne[1],
                                       feature->ne[2]);
        pixels = ggml_cont(g.ctx, ggml_transpose(g.ctx, pixels));
        ggml_tensor* out = ggml_mul_mat(g.ctx, pixels, cont(g.ctx, query));
        ggml_mul_mat_set_hint(out, GGML_HINT_STRICT_F32);
        return out;
    }

    ggml_tensor* softmax(const Node& nd) {
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        const int axis = norm_axis(attr_int(nd, "axis", -1), r);
        if (axis < 0 || axis >= r)
            return fail_null("Softmax axis out of range");
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < axis; ++i) outer *= ti->shape[i];
        for (int i = axis + 1; i < r; ++i) inner *= ti->shape[i];
        x = ggml_reshape_3d(g.ctx, cont(g.ctx, x), inner, ti->shape[axis],
                            outer);
        x = cont(g.ctx, ggml_permute(g.ctx, x, 1, 0, 2, 3));
        // All rows are independent. Flatten them into ne1 so CUDA's grid.y
        // does not overflow for large folded batch/spatial dimensions.
        x = ggml_reshape_2d(g.ctx, x, ti->shape[axis], inner * outer);
        x = ggml_soft_max(g.ctx, x);
        x = ggml_reshape_3d(g.ctx, x, ti->shape[axis], inner, outer);
        return ggml_permute(g.ctx, x, 1, 0, 2, 3);
    }

    ggml_tensor* grid_sample(const Node& nd) {
        if (attr_str(nd, "mode", "bilinear") != "bilinear" ||
            attr_str(nd, "padding_mode", "zeros") != "zeros" ||
            attr_int(nd, "align_corners", 0) != 0)
            return fail_null("unsupported GridSample mode");
        ggml_tensor* x = get(nd.inputs[0]);
        ggml_tensor* grid = get(nd.inputs[1]);
        if (!x || !grid) return nullptr;
        // ggml_grid_sample matches ONNX bilinear/zeros/align_corners=False
        // with grid ne={2,Wout,Hout,N} — the audited layout maps directly.
        return ggml_grid_sample(g.ctx, cont(g.ctx, x), cont(g.ctx, grid));
    }

    ggml_tensor* max_pool(const Node& nd) {
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        const auto k = attr_ints(nd, "kernel_shape");
        const auto s = attr_ints(nd, "strides");
        const auto p = attr_ints(nd, "pads");
        if (k.size() != 2 || s.size() != 2 || p.size() != 4)
            return fail_null("MaxPool attributes");
        // ggml pools with floor output sizing; ONNX ceil_mode differs only
        // when (in + 2p - k) is not divisible by the stride. The audited
        // stem pool has stride 1, so both agree; fail loudly otherwise.
        const TensorInfo* ti = info(nd.outputs[0]);
        for (int i = 0; i < 2; ++i) {
            const int64_t in = x->ne[i];
            const int64_t floored = (in + 2 * (int64_t)p[i] - k[i]) / s[i] + 1;
            const int64_t want = ti->shape[ti->shape.size() - 1 - i];
            if (floored != want)
                return fail_null("MaxPool ceil_mode not representable");
        }
        const auto kind =
                nd.op == "AveragePool" ? GGML_OP_POOL_AVG : GGML_OP_POOL_MAX;
        if (nd.op == "AveragePool" &&
            std::any_of(p.begin(), p.end(), [](int64_t v) { return v != 0; }))
            return fail_null(
                    "AveragePool padding requires explicit divisor semantics");
        return ggml_pool_2d(g.ctx, cont(g.ctx, x), kind, (int)k[0], (int)k[1],
                            (int)s[0], (int)s[1], (float)p[1], (float)p[0]);
    }

    ggml_tensor* resize(const Node& nd) {
        const auto mode = attr_str(nd, "mode", "nearest");
        const auto coordinates =
                attr_str(nd, "coordinate_transformation_mode", "asymmetric");
        const bool nearest = mode == "nearest" && coordinates == "asymmetric";
        const bool linear = mode == "linear" && coordinates == "half_pixel";
        if ((!nearest && !linear) || attr_int(nd, "antialias", 0) != 0)
            return fail_null("unsupported Resize mode");
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        const TensorInfo* ti = info(nd.outputs[0]);
        const int r = (int)ti->shape.size();
        // ggml nearest maps i -> floor(i * in / out): ONNX asymmetric/floor.
        return ggml_interpolate(
                g.ctx, cont(g.ctx, x), ti->shape[r - 1], ti->shape[r - 2],
                x->ne[2], x->ne[3],
                nearest ? GGML_SCALE_MODE_NEAREST : GGML_SCALE_MODE_BILINEAR);
    }

    ggml_tensor* reduce_max(const Node& nd) {
        // ggml has no reduce-max op. Exact composition over ne0:
        // argmax -> one-hot rows of an identity matrix -> masked sum.
        std::vector<int64_t> axes;
        if (nd.inputs.size() > 1 && !nd.inputs[1].empty()) {
            if (!const_ints_of(m, nd.inputs[1], &axes))
                return fail_null("ReduceMax axes not constant");
        } else {
            axes = attr_ints(nd, "axes");
        }
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        if (axes.size() != 1 || norm_axis(axes[0], r) != r - 1)
            return fail_null("ReduceMax axes");
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        const int64_t c = x->ne[0];
        const int64_t rows = ggml_nelements(x) / c;
        ggml_tensor* xm = ggml_reshape_2d(g.ctx, cont(g.ctx, x), c, rows);
        ggml_tensor* idx = ggml_argmax(g.ctx, xm);
        // Identity leaf [c, c]; get_rows selects one row per column index.
        ggml_tensor* eye = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, c, c);
        SegmentGraph::Upload up;
        up.t = eye;
        ggml_set_input(eye);
        up.data.assign(c * c, 0.f);
        for (int64_t i = 0; i < c; ++i) up.data[i * c + i] = 1.f;
        g.uploads.push_back(std::move(up));
        ggml_tensor* onehot = ggml_get_rows(g.ctx, eye, idx);
        ggml_tensor* masked = ggml_mul(g.ctx, xm, onehot);
        return ggml_sum_rows(g.ctx, masked);
    }

    ggml_tensor* reduce_sum_mean(const Node& nd, bool mean) {
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        std::vector<int64_t> axes;
        if (nd.inputs.size() > 1 && !nd.inputs[1].empty()) {
            if (!const_ints_of(m, nd.inputs[1], &axes))
                return fail_null("reduce axes not constant");
        } else {
            axes = attr_ints(nd, "axes");
        }
        if (axes.empty())
            for (int i = 0; i < r; ++i) axes.push_back(i);
        auto dims = ti->shape;
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        auto sum_rows = [&](ggml_tensor* input) {
            auto* reduced = ggml_sum_rows(g.ctx, cont(g.ctx, input));
            // The strict CUDA sum kernel only accepts 256 columns. Preserve
            // that numerical path where it is supported; other row lengths
            // use the native general SUM_ROWS kernel.
            if (reduced->src[0]->ne[0] == 256)
                ggml_sum_rows_set_hint(reduced, GGML_HINT_STRICT_F32);
            return reduced;
        };
        if (axes.size() == 1 && norm_axis(axes[0], r) == r - 1) {
            auto* reduced = sum_rows(x);
            return mean ? ggml_scale(g.ctx, reduced, 1.0f / float(dims.back()))
                        : reduced;
        }
        for (int64_t axis : axes) {
            const int a = norm_axis(axis, r);
            if (a < 0 || a >= r) return fail_null("reduce axis out of range");
            int64_t outer = 1, inner = 1;
            for (int i = 0; i < a; ++i) outer *= dims[i];
            for (int i = a + 1; i < r; ++i) inner *= dims[i];
            x = ggml_reshape_3d(g.ctx, cont(g.ctx, x), inner, dims[a], outer);
            x = cont(g.ctx, ggml_permute(g.ctx, x, 1, 0, 2, 3));
            auto* reduced = sum_rows(x);
            x = mean ? ggml_scale(g.ctx, reduced, 1.0f / float(dims[a]))
                     : reduced;
            dims[a] = 1;
        }
        return x;  // store_output restores the logical keepdims contract
    }

    ggml_tensor* gather(const Node& nd) {
        std::vector<int64_t> idx;
        const bool scalar =
                const_ints_of(m, nd.inputs[1], &idx) && idx.size() == 1;
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        const auto& dims = info(nd.inputs[0])->shape;
        const int axis = norm_axis(attr_int(nd, "axis", 0), dims.size());
        if (axis < 0 || axis >= int(dims.size()))
            return fail_null("Gather axis out of range");
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < axis; ++i) outer *= dims[i];
        for (size_t i = axis + 1; i < dims.size(); ++i) inner *= dims[i];
        if (!scalar) {
            if (axis != 0)
                return fail_null("non-scalar Gather requires axis zero");
            auto* indices = get(nd.inputs[1]);
            if (!indices) return nullptr;
            indices = ggml_cast(g.ctx, cont(g.ctx, indices), GGML_TYPE_I32);
            indices = ggml_reshape_1d(g.ctx, indices, ggml_nelements(indices));
            x = ggml_reshape_2d(g.ctx, cont(g.ctx, x), inner, dims[0]);
            return ggml_get_rows(g.ctx, x, indices);
        }
        if (idx[0] < 0) idx[0] += dims[axis];
        if (idx[0] < 0 || idx[0] >= dims[axis])
            return fail_null("Gather index out of range");
        x = ggml_reshape_3d(g.ctx, cont(g.ctx, x), inner, dims[axis], outer);
        return ggml_view_3d(g.ctx, x, inner, 1, outer, x->nb[1], x->nb[2],
                            size_t(idx[0]) * x->nb[1]);
    }

    ggml_tensor* slice(const Node& nd) {
        std::vector<int64_t> starts, ends, axes, steps;
        if (!const_ints_of(m, nd.inputs[1], &starts) ||
            !const_ints_of(m, nd.inputs[2], &ends))
            return fail_null("Slice starts/ends not constant");
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        // A view's logical order follows its nb strides; on a permuted
        // source the axis-0 run is not contiguous, so materialize first.
        x = cont(g.ctx, x);
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        if (nd.inputs.size() > 3 && !nd.inputs[3].empty() &&
            !const_ints_of(m, nd.inputs[3], &axes))
            return fail_null("Slice axes not constant");
        if (axes.empty())
            for (int i = 0; i < (int)starts.size(); ++i) axes.push_back(i);
        if (nd.inputs.size() > 4 && !nd.inputs[4].empty()) {
            if (!const_ints_of(m, nd.inputs[4], &steps))
                return fail_null("Slice steps not constant");
            for (int64_t s : steps)
                if (s <= 0) return fail_null("Slice step must be positive");
        }
        if (steps.empty()) steps.assign(axes.size(), 1);
        if (starts.size() != axes.size() || ends.size() != axes.size() ||
            steps.size() != axes.size())
            return fail_null("Slice parameter sizes");
        auto dims = ti->shape;
        for (size_t k = 0; k < axes.size(); ++k) {
            const int axis = norm_axis(axes[k], r);
            if (axis < 0 || axis >= r)
                return fail_null("Slice axis out of range");
            const int64_t dim = dims[axis];
            int64_t st = starts[k] < 0 ? starts[k] + dim : starts[k];
            int64_t en = ends[k] < 0 ? ends[k] + dim : ends[k];
            st = std::max<int64_t>(0, std::min(st, dim));
            en = std::max<int64_t>(0, std::min(en, dim));
            if (en <= st) return fail_null("Slice empty or negative range");
            int64_t outer = 1, inner = 1;
            for (int i = 0; i < axis; ++i) outer *= dims[i];
            for (int i = axis + 1; i < r; ++i) inner *= dims[i];
            x = ggml_reshape_3d(g.ctx, cont(g.ctx, x), inner, dim, outer);
            dims[axis] = (en - st + steps[k] - 1) / steps[k];
            x = ggml_view_3d(g.ctx, x, inner, dims[axis], outer,
                             x->nb[1] * size_t(steps[k]), x->nb[2],
                             size_t(st) * x->nb[1]);
        }
        return x;
    }

    ggml_tensor* split(const Node& nd, int out_idx) {
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        x = cont(g.ctx, x);  // same view-layout contract as slice()
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        const int axis = norm_axis(attr_int(nd, "axis", 0), r);
        if (axis < 0 || axis >= r) return fail_null("Split axis out of range");
        std::vector<int64_t> sizes;
        if (nd.inputs.size() > 1 && !nd.inputs[1].empty()) {
            if (!const_ints_of(m, nd.inputs[1], &sizes))
                return fail_null("Split sizes not constant");
        } else {
            sizes = attr_ints(nd, "split");
        }
        if (sizes.empty()) {  // equal split across the outputs
            const int64_t n = (int64_t)nd.outputs.size();
            if (ti->shape[axis] % n) return fail_null("Split uneven");
            sizes.assign(n, ti->shape[axis] / n);
        }
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < axis; ++i) outer *= ti->shape[i];
        for (int i = axis + 1; i < r; ++i) inner *= ti->shape[i];
        x = ggml_reshape_3d(g.ctx, x, inner, ti->shape[axis], outer);
        int64_t cum = 0;
        for (int i = 0; i < out_idx; ++i) cum += sizes[i];
        return ggml_view_3d(g.ctx, x, inner, sizes[out_idx], outer, x->nb[1],
                            x->nb[2], size_t(cum) * x->nb[1]);
    }

    ggml_tensor* concat(const Node& nd) {
        const TensorInfo* to = info(nd.outputs[0]);
        const int r = (int)to->shape.size();
        const int axis = norm_axis(attr_int(nd, "axis", 0), r);
        if (axis < 0 || axis >= r) return fail_null("Concat axis out of range");
        int64_t outer = 1, inner = 1;
        for (int i = 0; i < axis; ++i) outer *= to->shape[i];
        for (int i = axis + 1; i < r; ++i) inner *= to->shape[i];
        ggml_tensor* acc = nullptr;
        for (const auto& in : nd.inputs) {
            ggml_tensor* t = get(in);
            if (!t) return nullptr;
            t = ggml_reshape_3d(g.ctx, cont(g.ctx, t), inner,
                                info(in)->shape[axis], outer);
            acc = acc ? ggml_concat(g.ctx, acc, t, 1) : t;
        }
        return acc;
    }

    ggml_tensor* transpose(const Node& nd) {
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        auto perm = attr_ints(nd, "perm");
        if ((int)perm.size() != r) return fail_null("Transpose perm rank");
        if (r > 4) {
            std::vector<int64_t> dims = ti->shape;
            std::vector<int64_t> order(r);
            for (int i = 0; i < r; ++i) order[i] = i;
            for (int out = 0; out < r; ++out) {
                auto at =
                        std::find(order.begin() + out, order.end(), perm[out]);
                if (at == order.end())
                    return fail_null("invalid Transpose axes");
                int position = int(at - order.begin());
                while (position > out) {
                    int64_t outer = 1, inner = 1;
                    for (int i = 0; i < position - 1; ++i) outer *= dims[i];
                    for (int i = position + 1; i < r; ++i) inner *= dims[i];
                    x = ggml_reshape_4d(g.ctx, cont(g.ctx, x), inner,
                                        dims[position], dims[position - 1],
                                        outer);
                    x = ggml_cont(g.ctx, ggml_permute(g.ctx, x, 0, 2, 1, 3));
                    std::swap(dims[position], dims[position - 1]);
                    std::swap(order[position], order[position - 1]);
                    --position;
                }
            }
            return x;
        }
        int eff[4];
        const int er = r;
        for (int i = 0; i < r; ++i) eff[i] = int(perm[i]);
        // ONNX logical dim d sits at ggml axis er-1-d; output ggml axis j
        // receives input ggml axis src[j] = er-1-eff[er-1-j]. ggml_permute's
        // parameter axis_i means "old axis i moves to new axis axis_i"
        // (ne[axis_i] = a->ne[i]), so the call needs the inverse mapping:
        // ax[src[j]] = j. Passing src directly only coincides for involutive
        // swaps; a 3-cycle (e.g. attention perm[1,2,0]) would be reversed.
        const int keep = std::min(er, 4);
        int src[4] = {0, 1, 2, 3};
        for (int j = 0; j < keep; ++j) {
            src[j] = er - 1 - eff[er - 1 - j];
            if (src[j] < 0 || src[j] >= keep)
                return fail_null("Transpose axis out of range");
        }
        int ax[4] = {0, 1, 2, 3};
        for (int j = 0; j < keep; ++j) ax[src[j]] = j;
        return ggml_permute(g.ctx, x, ax[0], ax[1], ax[2], ax[3]);
    }

    ggml_tensor* pad(const Node& nd) {
        if (attr_str(nd, "mode", "constant") != "constant")
            return fail_null("Pad mode");
        std::vector<int64_t> pads;
        if (!const_ints_of(m, nd.inputs[1], &pads) || pads.size() != 8)
            return fail_null("Pad pads");
        if (nd.inputs.size() > 2 && !nd.inputs[2].empty()) {
            float v = 0.f;
            if (!const_scalar(m, nd.inputs[2], &v) || v != 0.f)
                return fail_null("Pad value != 0");
        }
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        // ONNX [begin0..3, end0..3] maps to reversed ggml dimensions.
        return ggml_pad_ext(g.ctx, cont(g.ctx, x), (int)pads[3], (int)pads[7],
                            (int)pads[2], (int)pads[6], (int)pads[1],
                            (int)pads[5], (int)pads[0], (int)pads[4]);
    }

    ggml_tensor* clip(const Node& nd) {
        float lo = -INFINITY, hi = INFINITY;
        if (nd.inputs.size() > 1 && !nd.inputs[1].empty() &&
            !const_scalar(m, nd.inputs[1], &lo))
            return fail_null("Clip min not constant");
        if (nd.inputs.size() > 2 && !nd.inputs[2].empty() &&
            !const_scalar(m, nd.inputs[2], &hi))
            return fail_null("Clip max not constant");
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        return ggml_clamp(g.ctx, cont(g.ctx, x), lo, hi);
    }

    /* Recognize the exact-erf GELU decomposition around each Erf node. */
    bool plan_gelu_fusion() {
        for (int i = seg.begin; i < seg.end; ++i) {
            const Node& erf = m.nodes[i];
            if (erf.op != "Erf") continue;
            // Producer: Div(x, sqrt2) with a single consumer (this Erf).
            int div_idx = -1;
            for (int j = seg.begin; j < i; ++j)
                if (!m.nodes[j].outputs.empty() &&
                    m.nodes[j].outputs[0] == erf.inputs[0])
                    div_idx = j;
            if (div_idx < 0) return fail("Erf producer missing");
            const Node& div = m.nodes[div_idx];
            float sq2 = 0.f;
            if (div.op != "Div" || div.inputs.size() != 2 ||
                !const_scalar(m, div.inputs[1], &sq2) ||
                std::fabs(sq2 - 1.41421356f) > 1e-3f)
                return fail("Erf is not the GELU decomposition");
            const std::string x = div.inputs[0];
            // Chain: Erf -> Add(1) -> Mul(x) -> Mul(0.5), each single-use.
            auto single_consumer = [&](const std::string& val, int after,
                                       int* idx) {
                *idx = -1;
                for (int j = after + 1; j < seg.end; ++j) {
                    const Node& nd = m.nodes[j];
                    for (const auto& in : nd.inputs)
                        if (in == val) {
                            if (*idx >= 0) return false;
                            *idx = j;
                        }
                }
                return *idx >= 0;
            };
            int add_idx = -1, mul_idx = -1, fin_idx = -1;
            if (!single_consumer(erf.outputs[0], i, &add_idx))
                return fail("Erf consumer chain");
            const Node& add = m.nodes[add_idx];
            float one = 0.f;
            if (add.op != "Add" ||
                !(const_scalar(m, add.inputs[0], &one) ||
                  const_scalar(m, add.inputs[1], &one)) ||
                one != 1.f)
                return fail("Erf Add(1) missing");
            if (!single_consumer(add.outputs[0], add_idx, &mul_idx))
                return fail("GELU Mul consumer");
            const Node& mul = m.nodes[mul_idx];
            if (mul.op != "Mul") return fail("GELU first Mul missing");
            const std::string other = mul.inputs[0] == add.outputs[0]
                                              ? mul.inputs[1]
                                              : mul.inputs[0];
            float half = 0.f;
            if (other == x || (const_scalar(m, other, &half) && half == 0.5f)) {
                if (!single_consumer(mul.outputs[0], mul_idx, &fin_idx))
                    return fail("GELU final Mul consumer");
                const Node& fin = m.nodes[fin_idx];
                const std::string operand = fin.inputs[0] == mul.outputs[0]
                                                    ? fin.inputs[1]
                                                    : fin.inputs[0];
                if (fin.op != "Mul" ||
                    (other == x
                             ? !const_scalar(m, operand, &half) || half != 0.5f
                             : operand != x))
                    return fail("GELU Mul(x)/Mul(0.5) chain missing");
            } else {
                // BERT exports the parallel product (x * 0.5) * (1 + erf).
                int scale_idx = -1;
                for (int j = seg.begin; j < mul_idx; ++j)
                    if (!m.nodes[j].outputs.empty() &&
                        m.nodes[j].outputs[0] == other)
                        scale_idx = j;
                if (scale_idx < 0) return fail("GELU half-product missing");
                const Node& scale = m.nodes[scale_idx];
                int consumer = -1;
                if (scale.op != "Mul" ||
                    (scale.inputs[0] != x && scale.inputs[1] != x) ||
                    !const_scalar(m,
                                  scale.inputs[0] == x ? scale.inputs[1]
                                                       : scale.inputs[0],
                                  &half) ||
                    half != 0.5f ||
                    !single_consumer(other, scale_idx, &consumer) ||
                    consumer != mul_idx)
                    return fail("GELU half-product differs");
                fused_skip[scale_idx] = true;
                fin_idx = mul_idx;
            }
            fused_skip[div_idx] = true;
            fused_skip[i] = true;
            fused_skip[add_idx] = true;
            if (mul_idx != fin_idx) fused_skip[mul_idx] = true;
            // F16 exports round sqrt(2). Preserve that source constant:
            // GELU(s*x)/s = x/2 * (1 + erf(x/source_sqrt2)).
            gelu_at[fin_idx] = {x, 1.41421356f / sq2};
        }
        return true;
    }

    bool node(const Node& nd, int idx) {
        if (fused_skip.count(idx)) return true;
        auto git = gelu_at.find(idx);
        if (git != gelu_at.end()) {
            ggml_tensor* x = get(git->second.first);
            if (!x) return false;
            x = cont(g.ctx, x);
            const float scale = git->second.second;
            if (scale != 1.f) x = ggml_scale(g.ctx, x, scale);
            x = ggml_gelu_erf(g.ctx, x);
            if (scale != 1.f) x = ggml_scale(g.ctx, x, 1.f / scale);
            return store_output(nd, x) != nullptr;
        }
        const std::string& op = nd.op;
        ggml_tensor* out = nullptr;
        if (op == "Identity")
            out = get(nd.inputs[0]);
        else if (op == "Cast") {
            auto* x = get(nd.inputs[0]);
            const auto to = attr_int(nd, "to", 1);
            if (to == 1 || to == 10 || to == 6 || to == 7)
                out = (to == 6 || to == 7)
                              ? ggml_cast(g.ctx, cont(g.ctx, x), GGML_TYPE_I32)
                              : ggml_cast(g.ctx, cont(g.ctx, x),
                                          to == 10 ? GGML_TYPE_F16
                                                   : GGML_TYPE_F32);
            else
                return fail("unsupported device Cast dtype");
        } else if (op == "Equal") {
            auto* delta = binop(nd, 1);
            out = ggml_scale_bias(
                    g.ctx, ggml_step(g.ctx, ggml_abs(g.ctx, delta)), -1.f, 1.f);
        } else if (op == "Not") {
            auto* x = cont(g.ctx, get(nd.inputs[0]));
            out = ggml_scale_bias(g.ctx, ggml_step(g.ctx, ggml_abs(g.ctx, x)),
                                  -1.f, 1.f);
        } else if (op == "Add")
            out = binop(nd, 0);
        else if (op == "Sub")
            out = binop(nd, 1);
        else if (op == "Mul")
            out = binop(nd, 2);
        else if (op == "Div")
            out = binop(nd, 3);
        else if (op == "HardSigmoid") {
            auto* x = cont(g.ctx, get(nd.inputs[0]));
            out = ggml_clamp(
                    g.ctx,
                    ggml_scale_bias(g.ctx, x, attr_float(nd, "alpha", 0.2f),
                                    attr_float(nd, "beta", 0.5f)),
                    0.f, 1.f);
        } else if (op == "GlobalAveragePool") {
            auto* x = cont(g.ctx, get(nd.inputs[0]));
            const int64_t spatial = x->ne[0] * x->ne[1];
            out = ggml_scale(
                    g.ctx,
                    ggml_sum_rows(g.ctx, ggml_reshape_2d(g.ctx, x, spatial,
                                                         x->ne[2] * x->ne[3])),
                    1.0f / float(spatial));
        } else if (op == "Conv")
            out = conv(nd);
        else if (op == "ConvTranspose")
            out = conv_transpose(nd);
        else if (op == "MatMul")
            out = matmul(nd);
        else if (op == "Gemm")
            out = gemm(nd);
        else if (op == "LayerNormalization")
            out = layer_norm(nd);
        else if (op == "InstanceNormalization")
            out = instance_norm(nd);
        else if (op == "Einsum")
            out = mask_contract(nd);
        else if (op == "Softmax")
            out = softmax(nd);
        else if (op == "GridSample")
            out = grid_sample(nd);
        else if (op == "MaxPool" || op == "AveragePool")
            out = max_pool(nd);
        else if (op == "Resize")
            out = resize(nd);
        else if (op == "ReduceMax")
            out = reduce_max(nd);
        else if (op == "ReduceSum")
            out = reduce_sum_mean(nd, false);
        else if (op == "ReduceMean")
            out = reduce_sum_mean(nd, true);
        else if (op == "Gather")
            out = gather(nd);
        else if (op == "Slice")
            out = slice(nd);
        else if (op == "Split") {
            for (size_t k = 0; k < nd.outputs.size(); ++k) {
                if (nd.outputs[k].empty()) continue;
                ggml_tensor* t = split(nd, (int)k);
                if (!t) return false;
                const TensorInfo* ti = info(nd.outputs[k]);
                t = reshape_to(g.ctx, t, ti->shape);
                if (!t)
                    return fail("Split shape differs from its element count");
                g.values[nd.outputs[k]] = t;
            }
            return true;
        } else if (op == "Concat")
            out = concat(nd);
        else if (op == "Transpose")
            out = transpose(nd);
        else if (op == "Pad")
            out = pad(nd);
        else if (op == "Expand" || op == "Tile") {
            auto* input = get(nd.inputs[0]);
            const auto* output = info(nd.outputs[0]);
            if (!input || !output) return false;
            auto dims = info(nd.inputs[0])->shape;
            dims.insert(dims.begin(), output->shape.size() - dims.size(), 1);
            for (size_t axis = 0; axis < dims.size(); ++axis) {
                const int64_t target = output->shape[axis];
                if (dims[axis] == target) continue;
                if (dims[axis] <= 0 || target % dims[axis] != 0 ||
                    (op == "Expand" && dims[axis] != 1))
                    return fail("repetition requires compatible input axes");
                int64_t outer = 1, inner = 1;
                for (size_t i = 0; i < axis; ++i) outer *= dims[i];
                for (size_t i = axis + 1; i < dims.size(); ++i)
                    inner *= dims[i];
                input = ggml_reshape_3d(g.ctx, cont(g.ctx, input), inner,
                                        dims[axis], outer);
                input = ggml_repeat_4d(g.ctx, input, inner, target, outer, 1);
                dims[axis] = target;
            }
            out = input;
        } else if (op == "Clip")
            out = clip(nd);
        else if (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze" ||
                 op == "Flatten")
            // store_output() reshapes to the output shape.
            out = get(nd.inputs[0]);
        else if (op == "Relu")
            out = ggml_relu(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Exp")
            out = ggml_exp(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Abs")
            out = ggml_abs(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Neg")
            out = ggml_neg(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Cos")
            out = ggml_cos(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Sin")
            out = ggml_sin(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Tan") {
            auto* x = cont(g.ctx, get(nd.inputs[0]));
            out = ggml_div(g.ctx, ggml_sin(g.ctx, x), ggml_cos(g.ctx, x));
        } else if (op == "Sigmoid")
            // A Transpose may leave the innermost row strided.
            out = ggml_sigmoid(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Log")
            out = ggml_log(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Sqrt")
            out = ggml_sqrt(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Pow") {
            float exponent = 0.f;
            if (!const_scalar(m, nd.inputs[1], &exponent) ||
                (exponent != 2.f && exponent != 0.5f))
                return fail("unsupported Pow exponent");
            auto* x = cont(g.ctx, get(nd.inputs[0]));
            out = exponent == 2.f ? ggml_sqr(g.ctx, x) : ggml_sqrt(g.ctx, x);
        } else if (op == "Floor")
            out = ggml_floor(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Ceil")
            out = ggml_ceil(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else
            return fail("unsupported device op " + op + " at " + nd.name);
        if (!out)
            return err.empty() ? fail("lowering failed: " + nd.name) : false;
        return store_output(nd, out) != nullptr;
    }
};

}  // namespace

bool build_segment_graph(const Model& m,
                         const Segment& seg,
                         const WeightStore& weights,
                         SegmentGraph* out,
                         std::string* error) {
    const size_t n_nodes = (size_t)(seg.end - seg.begin);
    ggml_init_params params{};
    params.mem_size = (n_nodes * 8 + 256) * ggml_tensor_overhead();
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    out->ctx = ggml_init(params);
    if (!out->ctx) {
        if (error) *error = "graph context init failed";
        return false;
    }
    Lower lw(m, seg, weights, *out);
    if (!lw.plan_gelu_fusion()) {
        if (error) *error = lw.err;
        return false;
    }
    // Pre-create the runtime input leaves in segment order. Mark them as
    // graph inputs so gallocr binds their buffers before any compute node
    // (same contract as rfdetr/yolo).
    for (const auto& name : seg.inputs) {
        ggml_tensor* t = lw.get(name);
        if (!t) {
            if (error) *error = lw.err;
            return false;
        }
        ggml_set_input(t);
        out->inputs.push_back(t);
    }
    out->gf = ggml_new_graph_custom(out->ctx, n_nodes * 4 + 256, false);
    for (int i = seg.begin; i < seg.end; ++i) {
        const Node& nd = m.nodes[i];
        bool dev_node = false;
        for (const auto& o : nd.outputs) {
            const TensorInfo* ti = m.find(o);
            if (!o.empty() && ti && !ti->host) dev_node = true;
        }
        if (!dev_node) continue;  // host plumbing: folded or runtime-uploaded
        if (!lw.node(nd, i)) {
            if (error)
                *error = "node " + std::to_string(i) + " (" + nd.name +
                         "): " + (lw.err.empty() ? "unknown" : lw.err);
            return false;
        }
    }
    for (const auto& name : seg.outputs) {
        auto it = out->values.find(name);
        if (it == out->values.end()) {
            if (error) *error = "segment output not produced: " + name;
            return false;
        }
        // Mark every segment output so gallocr never reuses its buffer: the
        // host read-back feeds the next segment, so a reused (overwritten)
        // output would corrupt downstream inference (rfdetr/yolo contract).
        // Host read-back consumes ONNX row-major bytes. A final Transpose
        // may still be a strided view, so materialize it at this boundary.
        auto* output = cont(out->ctx, it->second);
        ggml_set_output(output);
        out->outputs.push_back(output);
        ggml_build_forward_expand(out->gf, output);
    }
    return true;
}

}  // namespace dfine
