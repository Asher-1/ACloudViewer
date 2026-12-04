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

/* ONNX logical dims -> ggml ne (reversed, last four dims; a rank-5 leading
 * batch 1 is folded away). The byte order is unchanged. */
bool shape_ne(const std::vector<int64_t>& s,
              int64_t ne[4],
              std::string* error) {
    if (s.empty() || s.size() > 5) {
        if (error)
            *error = "unsupported tensor rank " + std::to_string(s.size());
        return false;
    }
    if (s.size() == 5 && s[0] != 1) {
        if (error) *error = "rank-5 tensor with non-unit batch";
        return false;
    }
    for (int i = 0; i < 4; ++i) ne[i] = 1;
    const int r = static_cast<int>(s.size());
    const int keep = std::min(r, 4);
    for (int i = 0; i < keep; ++i) ne[i] = s[r - 1 - i];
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
    /* GELU fusion: the single audited Erf is the exact-erf GELU decomposition
     * Div(x, sqrt2) -> Erf -> Add(1) -> Mul(x) -> Mul(0.5). ggml has no
     * standalone erf op, so the chain lowers to one ggml_gelu_erf(x). */
    std::map<int, bool> fused_skip;      // intermediate node idx -> skip
    std::map<int, std::string> gelu_at;  // final Mul idx -> GELU input name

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
        if (wit != weights.tensors.end()) return wit->second;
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
        const HostConst* c = find_const(m, name);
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
        if (!shape_ne(ti->shape, one, &err)) return nullptr;
        if (kind == 0 || kind == 2) {  // Add / Mul: larger operand first
            if (ggml_nelements(a) < ggml_nelements(b)) std::swap(a, b);
        } else {  // Sub / Div: left operand must carry the output shape
            a = repeat_to(g.ctx, a, one);
            if (b->ne[0] != a->ne[0])  // ggml_div requires equal rows
                b = ggml_repeat_4d(g.ctx, b, a->ne[0], b->ne[1], b->ne[2],
                                   b->ne[3]);
        }
        // ggml binary kernels require src0's innermost stride to equal the
        // element size (nb00 == sizeof); src1 may stay broadcastable. Views
        // from permute/reshape can be non-contiguous, so materialise a.
        a = cont(g.ctx, a);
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
        ggml_tensor* w = wit->second;
        const auto strides = attr_ints(nd, "strides");
        const auto pads = attr_ints(nd, "pads");
        const auto dil = attr_ints(nd, "dilations");
        const int64_t group = attr_int(nd, "group", 1);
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
        if (dw || dh) x = ggml_pad(g.ctx, x, dw, dh, 0, 0);
        ggml_tensor* out;
        // The _direct conv ops keep the whole chain F32: ggml_conv_2d/_dw
        // funnel through ggml_im2col which forces an F16 patch matrix, and
        // the resulting F32-weight x F16-activation mul_mat is rejected by
        // the CUDA scheduler (rfdetr/yolo use the same _direct contract).
        if (group == 1) {
            out = ggml_conv_2d_direct(g.ctx, w, x, (int)strides[0],
                                      (int)strides[1], p0, p1, (int)dil[0],
                                      (int)dil[1]);
        } else if (group == x->ne[2] && w->ne[2] * w->ne[3] == group) {
            out = ggml_conv_2d_dw_direct(g.ctx, w, x, (int)strides[0],
                                         (int)strides[1], p0, p1, (int)dil[0],
                                         (int)dil[1]);
        } else {
            return fail_null("unsupported conv group");
        }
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
        ggml_tensor* y = ggml_norm(g.ctx, x, attr_float(nd, "epsilon", 1e-5f));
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
        const int d = r - 1 - norm_axis(attr_int(nd, "axis", -1), r);
        if (d == 0) return ggml_soft_max(g.ctx, cont(g.ctx, x));
        // Move the softmax axis to ne0, normalize, move it back.
        int ax[4] = {0, 1, 2, 3};
        std::swap(ax[0], ax[d]);
        ggml_tensor* t = ggml_permute(g.ctx, x, ax[0], ax[1], ax[2], ax[3]);
        t = ggml_soft_max(g.ctx, cont(g.ctx, t));
        return ggml_permute(g.ctx, t, ax[0], ax[1], ax[2], ax[3]);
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
        if (axes.size() != 1 || norm_axis(axes[0], r) != r - 1)
            return fail_null("reduce axes");
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        ggml_tensor* y = mean ? ggml_mean(g.ctx, x) : ggml_sum_rows(g.ctx, x);
        return y;  // store_output() reshapes to the audited keepdims output
    }

    ggml_tensor* gather(const Node& nd) {
        // Every audited device Gather uses a scalar constant index, so it is
        // an exact strided view along the axis plus a rank reshape.
        std::vector<int64_t> idx;
        if (!const_ints_of(m, nd.inputs[1], &idx) || idx.size() != 1)
            return fail_null("Gather index is not a scalar constant");
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        // Logical dim a sits at ggml axis r-1-a (a folded rank-5 batch has
        // no ggml axis; every audited device Gather is rank <= 4).
        const int ax = norm_axis(attr_int(nd, "axis", 0), r);
        if (r == 5 && ax == 0) return fail_null("Gather on folded batch");
        const int d = r - 1 - ax;
        int64_t ne[4] = {x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
        // ONNX permits negative indices (the audited export uses -1 on the
        // unit batch axis).
        if (idx[0] < 0) idx[0] += ne[d];
        if (idx[0] < 0 || idx[0] >= ne[d])
            return fail_null("Gather index out of range");
        const size_t offset = (size_t)idx[0] * x->nb[d];
        ne[d] = 1;
        ggml_tensor* v = ggml_view_4d(g.ctx, x, ne[0], ne[1], ne[2], ne[3],
                                      x->nb[1], x->nb[2], x->nb[3], offset);
        return v;  // store_output() reshapes to the index-free output shape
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
        int64_t ne[4] = {x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
        size_t nb[4] = {x->nb[0], x->nb[1], x->nb[2], x->nb[3]};
        size_t offset = 0;
        for (size_t k = 0; k < axes.size(); ++k) {
            const int d = r - 1 - norm_axis(axes[k], r);
            int64_t dim = ti->shape[norm_axis(axes[k], r)];
            int64_t st = starts[k] < 0 ? starts[k] + dim : starts[k];
            int64_t en = ends[k] < 0 ? ends[k] + dim : ends[k];
            st = std::max<int64_t>(0, std::min(st, dim));
            en = std::max<int64_t>(0, std::min(en, dim));
            if (en < st) return fail_null("Slice negative range");
            ne[d] = (en - st + steps[k] - 1) / steps[k];
            offset += (size_t)st * x->nb[d];
            nb[d] *= size_t(steps[k]);
        }
        if (nb[0] == x->nb[0])
            return ggml_view_4d(g.ctx, x, ne[0], ne[1], ne[2], ne[3], nb[1],
                                nb[2], nb[3], offset);
        // A scalar leading axis lets the public view API express a stepped
        // innermost run without modifying tensor strides behind ggml's back.
        if (ne[3] != 1)
            return fail_null("stepped innermost Slice needs unit batch");
        ggml_tensor* view = ggml_view_4d(g.ctx, x, 1, ne[0], ne[1], ne[2],
                                         nb[0], nb[1], nb[2], offset);
        return ggml_reshape_4d(g.ctx, ggml_cont(g.ctx, view), ne[0], ne[1],
                               ne[2], ne[3]);
    }

    ggml_tensor* split(const Node& nd, int out_idx) {
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        x = cont(g.ctx, x);  // same view-layout contract as slice()
        const TensorInfo* ti = info(nd.inputs[0]);
        const int r = (int)ti->shape.size();
        const int d = r - 1 - norm_axis(attr_int(nd, "axis", 0), r);
        std::vector<int64_t> sizes;
        if (nd.inputs.size() > 1 && !nd.inputs[1].empty()) {
            if (!const_ints_of(m, nd.inputs[1], &sizes))
                return fail_null("Split sizes not constant");
        } else {
            sizes = attr_ints(nd, "split");
        }
        if (sizes.empty()) {  // equal split across the outputs
            const int64_t n = (int64_t)nd.outputs.size();
            if (x->ne[d] % n) return fail_null("Split uneven");
            sizes.assign(n, x->ne[d] / n);
        }
        int64_t cum = 0;
        for (int i = 0; i < out_idx; ++i) cum += sizes[i];
        int64_t ne[4] = {x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
        ne[d] = sizes[out_idx];
        return ggml_view_4d(g.ctx, x, ne[0], ne[1], ne[2], ne[3], x->nb[1],
                            x->nb[2], x->nb[3], (size_t)cum * x->nb[d]);
    }

    ggml_tensor* concat(const Node& nd) {
        const TensorInfo* to = info(nd.outputs[0]);
        const int r = (int)to->shape.size();
        const int d = r - 1 - norm_axis(attr_int(nd, "axis", 0), r);
        ggml_tensor* acc = nullptr;
        for (const auto& in : nd.inputs) {
            ggml_tensor* t = get(in);
            if (!t) return nullptr;
            t = cont(g.ctx, t);
            acc = acc ? ggml_concat(g.ctx, acc, t, d) : t;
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
        // A rank-5 leading batch 1 is folded away by the layout contract:
        // the permutation must keep that axis fixed, and the remaining
        // entries re-index onto the folded rank-4 logical dims (minus 1).
        int eff[4];
        int er = r;
        if (r == 5) {
            if (perm[0] != 0)
                return fail_null("Transpose permutes the folded batch axis");
            for (int i = 0; i < 4; ++i) eff[i] = (int)perm[i + 1] - 1;
            er = 4;
        } else {
            for (int i = 0; i < r; ++i) eff[i] = (int)perm[i];
        }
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
        for (int i = 0; i < 4; ++i)
            if (pads[i] != 0)
                return fail_null("Pad begin padding not representable");
        if (nd.inputs.size() > 2 && !nd.inputs[2].empty()) {
            float v = 0.f;
            if (!const_scalar(m, nd.inputs[2], &v) || v != 0.f)
                return fail_null("Pad value != 0");
        }
        ggml_tensor* x = get(nd.inputs[0]);
        if (!x) return nullptr;
        // ONNX end pads [d0..d3] map to ggml dims reversed.
        return ggml_pad(g.ctx, x, (int)pads[7], (int)pads[6], (int)pads[5],
                        (int)pads[4]);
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
        return ggml_clamp(g.ctx, x, lo, hi);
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
                std::fabs(sq2 - 1.41421356f) > 1e-4f)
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
            if (!single_consumer(mul.outputs[0], mul_idx, &fin_idx))
                return fail("GELU final Mul consumer");
            const Node& fin = m.nodes[fin_idx];
            float half = 0.f;
            const bool x_first = mul.inputs[0] == x || mul.inputs[1] == x;
            const Node& scale = x_first ? fin : mul;
            const Node& product = x_first ? mul : fin;
            if (fin.op != "Mul" ||
                (product.inputs[0] != x && product.inputs[1] != x) ||
                !(const_scalar(m, scale.inputs[0], &half) ||
                  const_scalar(m, scale.inputs[1], &half)) ||
                half != 0.5f)
                return fail("GELU Mul(x)/Mul(0.5) chain missing");
            fused_skip[div_idx] = true;
            fused_skip[i] = true;
            fused_skip[add_idx] = true;
            fused_skip[mul_idx] = true;
            gelu_at[fin_idx] = x;
        }
        return true;
    }

    bool node(const Node& nd, int idx) {
        if (fused_skip.count(idx)) return true;
        auto git = gelu_at.find(idx);
        if (git != gelu_at.end()) {
            ggml_tensor* x = get(git->second);
            if (!x) return false;
            return store_output(nd, ggml_gelu_erf(g.ctx, x)) != nullptr;
        }
        const std::string& op = nd.op;
        ggml_tensor* out = nullptr;
        if (op == "Add")
            out = binop(nd, 0);
        else if (op == "Sub")
            out = binop(nd, 1);
        else if (op == "Mul")
            out = binop(nd, 2);
        else if (op == "Div")
            out = binop(nd, 3);
        else if (op == "Conv")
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
            int64_t ne[4];
            if (!input || !output || !shape_ne(output->shape, ne, &err))
                return false;
            for (int i = 0; i < 4; ++i) {
                if (ne[i] <= 0 || ne[i] % input->ne[i] != 0)
                    return fail("repetition requires whole input axes");
                if (op == "Expand" && input->ne[i] != 1 &&
                    input->ne[i] != ne[i])
                    return fail("Expand requires unit-axis broadcasting");
            }
            out = repeat_to(g.ctx, input, ne);
        } else if (op == "Clip")
            out = clip(nd);
        else if (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze" ||
                 op == "Flatten")
            // store_output() reshapes to the output shape.
            out = get(nd.inputs[0]);
        else if (op == "Relu")
            out = ggml_relu(g.ctx, get(nd.inputs[0]));
        else if (op == "Neg")
            out = ggml_neg(g.ctx, get(nd.inputs[0]));
        else if (op == "Cos")
            out = ggml_cos(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Sin")
            out = ggml_sin(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Sigmoid")
            // A Transpose may leave the innermost row strided.
            out = ggml_sigmoid(g.ctx, cont(g.ctx, get(nd.inputs[0])));
        else if (op == "Log")
            out = ggml_log(g.ctx, get(nd.inputs[0]));
        else if (op == "Sqrt")
            out = ggml_sqrt(g.ctx, get(nd.inputs[0]));
        else if (op == "Pow") {
            float exponent = 0.f;
            if (!const_scalar(m, nd.inputs[1], &exponent) || exponent != 2.f)
                return fail("unsupported Pow exponent");
            out = ggml_sqr(g.ctx, get(nd.inputs[0]));
        } else if (op == "Floor")
            out = ggml_floor(g.ctx, get(nd.inputs[0]));
        else if (op == "Ceil")
            out = ggml_ceil(g.ctx, get(nd.inputs[0]));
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
