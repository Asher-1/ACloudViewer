// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Ported from loopmap-ggml cpp_ggml/src/sparse_attn.cpp (b466e4a).
#include "tasks/multi_view_recon/multi_view_recon_loopmap_sparse.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace multi_view_recon {
namespace {

constexpr double kLog2e = 1.4426950408889634;
constexpr float kMinDivisor = 1e-30f;
constexpr int kQueriesPerCluster = 164;
constexpr int kMaxClusters = 800;
constexpr int kMinClusterSize = 2;
constexpr int kMinBudget = 2;
constexpr int kKmeansIterations = 4;
constexpr int kSeedingRounds = 4;
constexpr int kSeedingPoolPerCluster = 64;
constexpr int kSubsampleSize = 4096;
constexpr float kStartMargin = 1e-6f;
constexpr float kGumbelMargin = 1e-6f;
constexpr int kProbBits = 24;
constexpr int kProbOne = 1 << kProbBits;
constexpr int kSafetySlots = 2;
constexpr float kMinRemainingBudget = 1.0f;
constexpr float kMaxStepScale = 1152921504606846976.0f;  // 2^60
constexpr int kProgramsPerSm = 4;
constexpr int kMinBudgetPerSplit = 2;
constexpr int kRowBlock = 64;
constexpr int kMeasureKeyBlock = 128;
constexpr int kSampledKeyAlign = 128;
constexpr int kAttnQueryTile = 64;
constexpr float kMaskedMax = -1e30f;

inline float bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return x;  // inf / nan
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    memcpy(&x, &u, sizeof(x));
    return x;
}

// 4-lane unrolled f32 dot product (compiler-vectorizable).
inline float dot_f32(const float* a, const float* b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    const int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

// xoshiro256** seeded with SplitMix64.
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; i++) {
            seed += 0x9e3779b97f4a7c15ull;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            s[i] = z ^ (z >> 31);
        }
    }
    static uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
    uint64_t next() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
    double uniform01() {
        return (double)(next() >> 11) * (1.0 / 9007199254740992.0);
    }
    int uniform_int(int n) {
        if (n <= 1) return 0;
        const uint64_t un = (uint64_t)n;
        const uint64_t limit = std::numeric_limits<uint64_t>::max() -
                               (std::numeric_limits<uint64_t>::max() % un);
        uint64_t r;
        do {
            r = next();
        } while (r >= limit);
        return (int)(r % un);
    }
};

std::vector<int> randperm(int n, Rng& rng) {
    std::vector<int> p((size_t)n);
    for (int i = 0; i < n; i++) p[(size_t)i] = i;
    for (int i = n - 1; i > 0; i--) {
        const int j = rng.uniform_int(i + 1);
        std::swap(p[(size_t)i], p[(size_t)j]);
    }
    return p;
}

inline float log_add(float a, float b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    const float m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

float logsumexp(const float* v,
                int n,
                const std::vector<int>* skip = nullptr,
                std::vector<char>* skipped_mask = nullptr) {
    float m = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (skipped_mask && (*skipped_mask)[(size_t)i]) continue;
        if (v[i] > m) m = v[i];
    }
    (void)skip;
    if (m == -INFINITY) return -INFINITY;
    float s = 0.0f;
    for (int i = 0; i < n; i++) {
        if (skipped_mask && (*skipped_mask)[(size_t)i]) continue;
        s += std::exp(v[i] - m);
    }
    return m + std::log(s);
}

// top-k indices sorted by score descending (ties broken by lower index).
std::vector<int> topk_indices(const float* scores, int n, int k) {
    std::vector<int> idx((size_t)n);
    for (int i = 0; i < n; i++) idx[(size_t)i] = i;
    auto cmp = [scores](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    };
    if (k < n)
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp);
    else
        std::sort(idx.begin(), idx.end(), cmp);
    idx.resize((size_t)k);
    return idx;
}

// Build the ordered key layout: candidate patch keys first, special keys last.
void build_key_order(int tokens_per_view,
                     int patch_token_start,
                     int global_views,
                     std::vector<int>& key_order) {
    const int ncr = patch_token_start;
    key_order.clear();
    key_order.reserve((size_t)global_views * tokens_per_view);
    for (int v = 0; v < global_views; v++)
        for (int t = ncr; t < tokens_per_view; t++)
            key_order.push_back(v * tokens_per_view + t);
    for (int v = 0; v < global_views; v++)
        for (int t = 0; t < ncr; t++)
            key_order.push_back(v * tokens_per_view + t);
}

// D^2 + Gumbel seeding of `G` centroids per head on `q` (head-major).
void seed_centroids(const float* q,
                    int nh,
                    int N,
                    int G,
                    int dh,
                    Rng& rng,
                    std::vector<float>& seeds) {
    seeds.assign((size_t)nh * G * dh, 0.0f);
    const int pool_size = std::min(N, kSeedingPoolPerCluster * G);
    std::vector<int> perm = randperm(N, rng);
    perm.resize((size_t)pool_size);
    const int rounds = std::min(kSeedingRounds, G);
    std::vector<int> batch_sizes((size_t)rounds);
    for (int r = 0; r < rounds; r++)
        batch_sizes[(size_t)r] = G / rounds + (r < (G % rounds) ? 1 : 0);

    const int b0 = batch_sizes[0];
    for (int h = 0; h < nh; h++) {
        const float* qh = q + (size_t)h * N * dh;
        for (int s = 0; s < b0; s++) {
            const float* src = qh + (size_t)perm[(size_t)s] * dh;
            memcpy(&seeds[((size_t)h * G + (size_t)s) * dh], src,
                   (size_t)dh * sizeof(float));
        }
    }
    std::vector<float> pool_sq((size_t)nh * pool_size);
    for (int h = 0; h < nh; h++) {
        const float* qh = q + (size_t)h * N * dh;
        for (int j = 0; j < pool_size; j++) {
            const float* qp = qh + (size_t)perm[(size_t)j] * dh;
            double sn = 0.0;
            for (int d = 0; d < dh; d++) sn += (double)qp[d] * qp[d];
            pool_sq[(size_t)h * pool_size + (size_t)j] = (float)sn;
        }
    }
    int seed_cnt = b0;
    std::vector<float> best((size_t)nh * pool_size);
    std::vector<float> uniform((size_t)nh * pool_size);
    std::vector<int> chosen((size_t)nh * (G > 0 ? G : 1));
    for (int r = 1; r < rounds; r++) {
        const int bs = batch_sizes[(size_t)r];
        // assign pool queries to the current seeds (bf16-rounded centroids)
        for (int h = 0; h < nh; h++) {
            const float* qh = q + (size_t)h * N * dh;
            std::vector<float> cb((size_t)seed_cnt * dh);
            std::vector<float> hn((size_t)seed_cnt);
            for (int s = 0; s < seed_cnt; s++) {
                const float* c = &seeds[((size_t)h * G + (size_t)s) * dh];
                float* dst = &cb[(size_t)s * dh];
                double acc = 0.0;
                for (int d = 0; d < dh; d++) {
                    dst[d] = bf16_round(c[d]);
                    acc += (double)dst[d] * dst[d];
                }
                hn[(size_t)s] = (float)(0.5 * acc);
            }
            for (int j = 0; j < pool_size; j++) {
                const float* qp = qh + (size_t)perm[(size_t)j] * dh;
                float bv = -INFINITY;
                for (int s = 0; s < seed_cnt; s++) {
                    const float sc = dot_f32(qp, &cb[(size_t)s * dh], dh) -
                                     hn[(size_t)s];
                    if (sc > bv) bv = sc;
                }
                best[(size_t)h * pool_size + (size_t)j] = bv;
            }
        }
        // torch.rand(num_heads, pool_size) -> linear row-major draw order
        for (size_t i = 0; i < uniform.size(); i++)
            uniform[i] = (float)rng.uniform01();
        for (int h = 0; h < nh; h++) {
            std::vector<float> key((size_t)pool_size);
            for (int j = 0; j < pool_size; j++) {
                const float sqd = std::max(
                        pool_sq[(size_t)h * pool_size + (size_t)j] -
                                2.0f * best[(size_t)h * pool_size + (size_t)j],
                        kMinDivisor);
                float u = uniform[(size_t)h * pool_size + (size_t)j];
                u = std::min(std::max(u, kMinDivisor), 1.0f - kGumbelMargin);
                key[(size_t)j] = std::log(sqd) - std::log(-std::log(u));
            }
            const std::vector<int> top =
                    topk_indices(key.data(), pool_size, bs);
            for (int t = 0; t < bs; t++)
                chosen[(size_t)h * G + (size_t)(seed_cnt + t)] = top[(size_t)t];
        }
        for (int h = 0; h < nh; h++) {
            const float* qh = q + (size_t)h * N * dh;
            for (int t = 0; t < bs; t++) {
                const int pj = chosen[(size_t)h * G + (size_t)(seed_cnt + t)];
                const float* src = qh + (size_t)perm[(size_t)pj] * dh;
                memcpy(&seeds[((size_t)h * G + (size_t)(seed_cnt + t)) * dh],
                       src, (size_t)dh * sizeof(float));
            }
        }
        seed_cnt += bs;
    }
}

// Lloyd iterations on queries `q` (head-major) with `centroids` (nh*G*dh,
// FP32) updated in place; fills `assignment` (nh*N) on the last iteration.
void lloyd_centroids(const float* q,
                     int nh,
                     int N,
                     int G,
                     int dh,
                     std::vector<float>& centroids,
                     int iters,
                     std::vector<int32_t>& assignment) {
    assignment.assign((size_t)nh * N, 0);
    std::vector<float> next = centroids;
    for (int it = 0; it < iters; it++) {
        const bool last = it == iters - 1;
        for (int h = 0; h < nh; h++) {
            const float* qh = q + (size_t)h * N * dh;
            const float* c_h = &centroids[(size_t)h * G * dh];
            float* n_h = &next[(size_t)h * G * dh];
            std::vector<float> cb((size_t)G * dh);
            std::vector<float> hn((size_t)G);
            for (int g = 0; g < G; g++) {
                const float* c = c_h + (size_t)g * dh;
                float* dst = &cb[(size_t)g * dh];
                double acc = 0.0;
                for (int d = 0; d < dh; d++) {
                    dst[d] = bf16_round(c[d]);
                    acc += (double)dst[d] * dst[d];
                }
                hn[(size_t)g] = (float)(0.5 * acc);
            }
            std::vector<float> sums((size_t)G * dh, 0.0f);
            std::vector<int32_t> sizes((size_t)G, 0);
            for (int qi = 0; qi < N; qi++) {
                const float* qp = qh + (size_t)qi * dh;
                float best = -INFINITY;
                int bg = 0;
                for (int g = 0; g < G; g++) {
                    const float sc = dot_f32(qp, &cb[(size_t)g * dh], dh) -
                                     hn[(size_t)g];
                    if (sc > best) {
                        best = sc;
                        bg = g;
                    }
                }
                float* srow = &sums[(size_t)bg * dh];
                for (int d = 0; d < dh; d++) srow[d] += qp[d];
                sizes[(size_t)bg]++;
                if (last) assignment[(size_t)h * N + (size_t)qi] = bg;
            }
            for (int g = 0; g < G; g++) {
                float* dst = n_h + (size_t)g * dh;
                if (sizes[(size_t)g] > 0) {
                    const float inv = 1.0f / (float)sizes[(size_t)g];
                    const float* srow = &sums[(size_t)g * dh];
                    for (int d = 0; d < dh; d++) dst[d] = srow[d] * inv;
                } else {
                    memcpy(dst, c_h + (size_t)g * dh,
                           (size_t)dh * sizeof(float));
                }
            }
        }
        centroids.swap(next);
    }
}

}  // namespace

void sparse_bf16_round_inplace(float* data, size_t n) {
    for (size_t i = 0; i < n; i++) data[i] = bf16_round(data[i]);
}

int sparse_count_query_clusters(int num_queries) {
    const int by_ratio = (int)std::nearbyint((double)num_queries /
                                             (double)kQueriesPerCluster);
    const int by_size = num_queries / kMinClusterSize;
    return std::max(1, std::min({kMaxClusters, by_ratio, by_size}));
}

bool sparse_global_attention(const float* q,
                             const float* k,
                             const float* v,
                             float* out,
                             const LoopMapSparseAttentionConfig& cfg,
                             std::vector<float>* centroids_io,
                             LoopMapSparseAttentionStats* stats) {
    const int nh = cfg.num_heads, dh = cfg.head_dim;
    const int N = cfg.local_tokens;
    const int G = sparse_count_query_clusters(N);
    const int num_keys = cfg.num_candidates;
    const int exact_end = cfg.exact_end;
    if (nh <= 0 || dh <= 0 || N <= 0 || G <= 0 || num_keys <= 0 ||
        exact_end < num_keys || !q || !k || !v || !out)
        return false;

    Rng rng((uint64_t)(uint32_t)cfg.seed * 0x9e3779b97f4a7c15ull + 1u);
    std::vector<int> key_order;
    build_key_order(cfg.tokens_per_view, cfg.patch_token_start,
                    cfg.global_views, key_order);
    if ((int)key_order.size() != exact_end) return false;

    // ---- per-head query clustering (seeding + Lloyd) ----
    std::vector<float> centroids((size_t)nh * G * dh, 0.0f);
    int km_iters = kKmeansIterations;
    bool warm_ok = cfg.warm_start_kmeans && cfg.step >= 2 && centroids_io &&
                   centroids_io->size() == centroids.size();
    if (warm_ok) {
        centroids = *centroids_io;
        km_iters = cfg.step == 2 ? 2 : 1;
    } else {
        seed_centroids(q, nh, N, G, dh, rng, centroids);
    }
    std::vector<int32_t> assignment;
    lloyd_centroids(q, nh, N, G, dh, centroids, km_iters, assignment);
    if (cfg.warm_start_kmeans && centroids_io) *centroids_io = centroids;

    // BF16-rounded centroids used by the sampling planner / attention weights
    const int rows = nh * G;
    std::vector<float> cb((size_t)rows * dh);
    for (int r = 0; r < rows; r++) {
        const float* src = &centroids[(size_t)r * dh];
        float* dst = &cb[(size_t)r * dh];
        for (int d = 0; d < dh; d++) dst[d] = bf16_round(src[d]);
    }

    // ---- sampling layout / budget ----
    const float scale = 1.0f / std::sqrt((float)dh);
    const double eff_budget =
            (double)cfg.budget * (double)exact_end / (double)num_keys;
    const long long budget_raw =
            (long long)std::nearbyint(eff_budget * (double)num_keys);
    int budget = (int)std::min<long long>(
            (long long)num_keys,
            std::max<long long>(
                    (long long)kMinBudget,
                    std::max<long long>((long long)cfg.min_sampled_keys,
                                        budget_raw)));
    if (budget < 1) budget = 1;
    const int blocks = (num_keys + kMeasureKeyBlock - 1) / kMeasureKeyBlock;
    const int programs = kProgramsPerSm * std::max(1, cfg.sm_count);
    const int programs_per_split = nh * ((G + kRowBlock - 1) / kRowBlock);
    const int by_programs =
            programs_per_split > 0
                    ? (programs + programs_per_split - 1) / programs_per_split
                    : 1;
    const int splits =
            std::max(1, std::min({blocks, std::max(1, by_programs),
                                  std::max(1, budget / kMinBudgetPerSplit)}));
    const int split_keys = ((blocks + splits - 1) / splits) * kMeasureKeyBlock;
    const int num_splits = (num_keys + split_keys - 1) / split_keys;
    if (stats) {
        stats->num_clusters = G;
        stats->budget = budget;
        stats->num_splits = splits;
        stats->max_keys = 0;
        stats->sampled_keys_total = 0;
    }

    // Random key subsample for the initial water-filling threshold estimate.
    const int sub_size = std::min(num_keys, kSubsampleSize);
    std::vector<int> sub_idx = randperm(num_keys, rng);
    sub_idx.resize((size_t)sub_size);
    std::vector<float> ksub((size_t)nh * sub_size * dh);
    for (int h = 0; h < nh; h++) {
        const float* kh = k + (size_t)h * exact_end * dh;
        for (int j = 0; j < sub_size; j++) {
            const int orig = key_order[(size_t)sub_idx[(size_t)j]];
            memcpy(&ksub[((size_t)h * sub_size + (size_t)j) * dh],
                   kh + (size_t)orig * dh, (size_t)dh * sizeof(float));
        }
    }

    // ---- initial water-filling thresholds ----
    const double sampled_budget =
            (double)budget * (double)sub_size / (double)num_keys;
    int n_certain = (int)std::ceil(sampled_budget);
    if (n_certain < 1) n_certain = 1;
    if (n_certain > sub_size) n_certain = sub_size;
    std::vector<float> start_tau((size_t)rows);
    for (int r = 0; r < rows; r++) {
        const int h = r / G;
        const float* cbase = &cb[(size_t)r * dh];
        const float* ksh = &ksub[(size_t)h * sub_size * dh];
        std::vector<float> scores((size_t)sub_size);
        for (int j = 0; j < sub_size; j++) {
            const float d = dot_f32(cbase, &ksh[(size_t)j * dh], dh);
            scores[(size_t)j] = bf16_round(d) * scale;
        }
        const std::vector<int> top =
                topk_indices(scores.data(), sub_size, n_certain);
        std::vector<char> skipped((size_t)sub_size, 0);
        for (int idx : top) skipped[(size_t)idx] = 1;
        const float log_rest =
                logsumexp(scores.data(), sub_size, nullptr, &skipped);
        std::vector<float> top_val((size_t)n_certain);
        for (int j = 0; j < n_certain; j++)
            top_val[(size_t)j] = scores[(size_t)top[(size_t)j]];
        // logsumexp of top[j:] (reverse cumulative log-add)
        std::vector<float> log_suffix((size_t)n_certain);
        float acc_log = -INFINITY;
        for (int j = n_certain - 1; j >= 0; j--) {
            acc_log = log_add(acc_log, top_val[(size_t)j]);
            log_suffix[(size_t)j] = acc_log;
        }
        float tau = 0.0f;
        for (int j = 0; j < n_certain; j++) {
            const float log_tail = log_add(log_rest, log_suffix[(size_t)j]);
            const float denom = (float)(sampled_budget - (double)j);
            const float thr = log_tail - std::log(denom);
            if (top_val[(size_t)j] < thr || j == n_certain - 1) {
                tau = thr;
                break;
            }
        }
        start_tau[(size_t)r] = tau;
    }

    // ---- measure certain / tail counts per (row, split) ----
    const size_t n_rs = (size_t)rows * (size_t)num_splits;
    std::vector<float> certain(n_rs, 0.0f);
    std::vector<float> tail(n_rs, 0.0f);
    const int n_tasks = (int)n_rs;
    for (int task = 0; task < n_tasks; task++) {
        const int r = task / num_splits;
        const int s = task % num_splits;
        const int h = r / G;
        const int k_start = s * split_keys;
        const int k_end = std::min(num_keys, (s + 1) * split_keys);
        const float* cbase = &cb[(size_t)r * dh];
        const float* kh = k + (size_t)h * exact_end * dh;
        const float tau = start_tau[(size_t)r];
        float c = 0.0f, t = 0.0f;
        for (int kk = k_start; kk < k_end; kk++) {
            const int orig = key_order[(size_t)kk];
            const float sc = dot_f32(cbase, kh + (size_t)orig * dh, dh) * scale;
            const float ex = (sc - tau) * (float)kLog2e;
            float pi = std::exp2f(ex);
            if (pi > 1.0f) pi = 1.0f;
            if (pi >= 1.0f)
                c += 1.0f;
            else
                t += pi;
        }
        certain[(size_t)task] = c;
        tail[(size_t)task] = t;
    }

    // ---- region sizes / thresholds ----
    std::vector<int> region_start(n_rs, 0), region_end(n_rs, 0);
    std::vector<float> threshold_final((size_t)rows, 0.0f);
    std::vector<float> scale_row((size_t)rows, 1.0f);
    int max_region_end = 0;
    for (int r = 0; r < rows; r++) {
        float csum = 0.0f, tsum = 0.0f;
        for (int s = 0; s < num_splits; s++) {
            csum += certain[(size_t)r * num_splits + (size_t)s];
            tsum += tail[(size_t)r * num_splits + (size_t)s];
        }
        const float num = std::max(budget - csum, kMinRemainingBudget);
        const float den = std::max(tsum, kMinDivisor);
        const float sc = std::min(num / den, kMaxStepScale);
        scale_row[(size_t)r] = sc;
        threshold_final[(size_t)r] = start_tau[(size_t)r] - std::log(sc);
        int acc = 0;
        for (int s = 0; s < num_splits; s++) {
            const float szf =
                    std::floor(certain[(size_t)r * num_splits + (size_t)s] +
                               sc * tail[(size_t)r * num_splits + (size_t)s]);
            const int sz = (int)szf + kSafetySlots;
            region_start[(size_t)r * num_splits + (size_t)s] = acc;
            acc += sz;
            region_end[(size_t)r * num_splits + (size_t)s] = acc;
        }
        if (acc > max_region_end) max_region_end = acc;
    }
    const int max_keys =
            ((max_region_end + kSampledKeyAlign - 1) / kSampledKeyAlign) *
            kSampledKeyAlign;
    if (stats) stats->max_keys = max_keys;

    // ---- random start offsets (one per row) ----
    std::vector<float> start_offset((size_t)rows);
    for (int r = 0; r < rows; r++) {
        float u = (float)rng.uniform01();
        u = std::min(std::max(u, kStartMargin), 1.0f - kStartMargin);
        start_offset[(size_t)r] = u;
    }

    // ---- systematic fixed-point key sampling + tail correction ----
    const size_t plan_n = (size_t)rows * (size_t)max_keys;
    std::vector<int32_t> key_index(plan_n, 0);
    std::vector<float> log_weight(plan_n, INFINITY);
    std::vector<int32_t> key_count((size_t)rows, 0);
    std::vector<float> mass_gap((size_t)rows, 0.0f);
    std::vector<float> sample_mass((size_t)rows, 0.0f);
    std::vector<float> value_gap((size_t)rows * dh, 0.0f);
    for (int r = 0; r < rows; r++) {
        const int h = r / G;
        const float* cbase = &cb[(size_t)r * dh];
        const float* kh = k + (size_t)h * exact_end * dh;
        const float* vh = v + (size_t)h * exact_end * dh;
        const float thr = threshold_final[(size_t)r];
        const int64_t start_fixed =
                (int64_t)(start_offset[(size_t)r] * (float)kProbOne);
        const size_t rowbase = (size_t)r * (size_t)max_keys;
        float mg = 0.0f, sm = 0.0f;
        std::vector<float> vg((size_t)dh, 0.0f);
        for (int s = 0; s < num_splits; s++) {
            const int k_start = s * split_keys;
            const int k_end = std::min(num_keys, (s + 1) * split_keys);
            const int rbase = region_start[(size_t)r * num_splits + (size_t)s];
            const int rlim = region_end[(size_t)r * num_splits + (size_t)s];
            int64_t cum = 0;
            for (int kk = k_start; kk < k_end; kk++) {
                const int orig = key_order[(size_t)kk];
                const float* krow = kh + (size_t)orig * dh;
                const float* vrow = vh + (size_t)orig * dh;
                const float sc = dot_f32(cbase, krow, dh) * scale;
                const float ex = (sc - thr) * (float)kLog2e;
                float pi = std::exp2f(ex);
                if (pi > 1.0f) pi = 1.0f;
                const int32_t p_fixed = (int32_t)(pi * (float)kProbOne + 0.5f);
                const int64_t prev = cum;
                cum += p_fixed;
                const int64_t before = floor_div(prev - start_fixed, kProbOne);
                const int64_t after = floor_div(cum - start_fixed, kProbOne);
                bool is_hit = after > before && pi > 0.0f;
                if (is_hit) {
                    const int64_t slot = (int64_t)rbase + after;
                    if (slot >= 0 && slot < rlim && slot < max_keys) {
                        key_index[rowbase + (size_t)slot] = kk;
                        log_weight[rowbase + (size_t)slot] = pi;
                    } else {
                        is_hit = false;
                    }
                }
                if (pi < 1.0f) {
                    const float gap = pi - (is_hit ? 1.0f : 0.0f);
                    mg += gap;
                    if (is_hit) sm += 1.0f;
                    // Upstream dots the gap against BF16 values through a
                    // two-term BF16 decomposition (_sample_keys_kernel).
                    const float g_hi = bf16_round(gap);
                    const float g_lo = bf16_round(gap - g_hi);
                    const float g = g_hi + g_lo;
                    for (int d = 0; d < dh; d++) vg[(size_t)d] += g * vrow[d];
                }
            }
        }
        // compact valid slots (upstream _compact_slots_kernel)
        const int end_slots = std::min(
                max_keys,
                region_end[(size_t)r * num_splits + (size_t)num_splits - 1]);
        int write = 0;
        for (int slot = 0; slot < end_slots; slot++) {
            const float raw = log_weight[rowbase + (size_t)slot];
            if (std::isfinite(raw)) {
                const int32_t ki = key_index[rowbase + (size_t)slot];
                key_index[rowbase + (size_t)write] = ki;
                log_weight[rowbase + (size_t)write] = -std::log2(raw);
                write++;
            }
        }
        key_count[(size_t)r] = write;
        mass_gap[(size_t)r] = mg;
        sample_mass[(size_t)r] = sm;
        memcpy(&value_gap[(size_t)r * dh], vg.data(),
               (size_t)dh * sizeof(float));
    }
    if (stats) {
        long long total = 0;
        for (int r = 0; r < rows; r++) total += key_count[(size_t)r];
        stats->sampled_keys_total = (int)std::min<long long>(
                total, (long long)std::numeric_limits<int>::max());
    }

    // ---- attention: exact special keys + sampled patch keys ----
    // CSR buckets of local query indices per (head, cluster) row.
    std::vector<int32_t> row_counts((size_t)rows, 0);
    for (int h = 0; h < nh; h++)
        for (int qi = 0; qi < N; qi++) {
            const int g = assignment[(size_t)h * N + (size_t)qi];
            row_counts[(size_t)(h * G + g)]++;
        }
    std::vector<int32_t> row_off((size_t)rows + 1, 0);
    for (int r = 0; r < rows; r++)
        row_off[(size_t)r + 1] = row_off[(size_t)r] + row_counts[(size_t)r];
    std::vector<int32_t> row_queries((size_t)row_off[(size_t)rows]);
    {
        std::vector<int32_t> cursor(row_off.begin(), row_off.end() - 1);
        for (int h = 0; h < nh; h++)
            for (int qi = 0; qi < N; qi++) {
                const int g = assignment[(size_t)h * N + (size_t)qi];
                const int r = h * G + g;
                row_queries[(size_t)cursor[(size_t)r]++] = qi;
            }
    }
    const float scale_log2 = scale * (float)kLog2e;
    const float* q_base = q;
    for (int r = 0; r < rows; r++) {
        const int h = r / G;
        const int qb = row_off[(size_t)r];
        const int qe = row_off[(size_t)r + 1];
        const int nq = qe - qb;
        if (nq <= 0) continue;
        const float* kh = k + (size_t)h * exact_end * dh;
        const float* vh = v + (size_t)h * exact_end * dh;
        const int cnt = key_count[(size_t)r];
        const size_t pbase = (size_t)r * (size_t)max_keys;
        const float sm = sample_mass[(size_t)r];
        const float mg = mass_gap[(size_t)r];
        const float* vg = &value_gap[(size_t)r * dh];

        std::vector<float> qs((size_t)kAttnQueryTile * dh);
        std::vector<float> acc((size_t)kAttnQueryTile * dh);
        std::vector<float> rmax((size_t)kAttnQueryTile);
        std::vector<float> rsum((size_t)kAttnQueryTile);
        std::vector<float> tmass((size_t)kAttnQueryTile);
        for (int t0 = 0; t0 < nq; t0 += kAttnQueryTile) {
            const int qt = std::min(kAttnQueryTile, nq - t0);
            for (int q = 0; q < qt; q++) {
                const int qi = row_queries[(size_t)qb + (size_t)t0 + (size_t)q];
                const float* qsrc = q_base + ((size_t)h * N + (size_t)qi) * dh;
                float* qd = &qs[(size_t)q * dh];
                for (int d = 0; d < dh; d++)
                    qd[d] = bf16_round(qsrc[d] * scale_log2);
                memset(&acc[(size_t)q * dh], 0, (size_t)dh * sizeof(float));
                rmax[(size_t)q] = kMaskedMax;
                rsum[(size_t)q] = 0.0f;
                tmass[(size_t)q] = 0.0f;
            }
            // exact special keys (ordered range [num_candidates, exact_end))
            for (int sk = num_keys; sk < exact_end; sk++) {
                const int orig = key_order[(size_t)sk];
                const float* krow = kh + (size_t)orig * dh;
                const float* vrow = vh + (size_t)orig * dh;
                for (int q = 0; q < qt; q++) {
                    const float score = dot_f32(&qs[(size_t)q * dh], krow, dh);
                    const float nm = std::max(rmax[(size_t)q], score);
                    const float rescale = std::exp2f(rmax[(size_t)q] - nm);
                    const float probs = std::exp2f(score - nm);
                    // Upstream's exact kernel sums FP32 probs but casts them
                    // to the BF16 V dtype for the dot product.
                    const float probs_bf = bf16_round(probs);
                    rsum[(size_t)q] = rsum[(size_t)q] * rescale + probs;
                    rmax[(size_t)q] = nm;
                    float* a = &acc[(size_t)q * dh];
                    for (int d = 0; d < dh; d++)
                        a[d] = a[d] * rescale + probs_bf * vrow[d];
                }
            }
            // normalize the exact part and convert to the sampled state
            for (int q = 0; q < qt; q++) {
                const bool has = rsum[(size_t)q] > 0.0f;
                const float inv = has ? 1.0f / rsum[(size_t)q] : 1.0f;
                float* a = &acc[(size_t)q * dh];
                for (int d = 0; d < dh; d++) a[d] *= inv;
                rmax[(size_t)q] =
                        has ? rmax[(size_t)q] + std::log2(rsum[(size_t)q])
                            : -INFINITY;
                rsum[(size_t)q] = 1.0f;
                tmass[(size_t)q] = 0.0f;
            }
            // sampled patch keys
            for (int slot = 0; slot < cnt; slot++) {
                const int ki = key_index[pbase + (size_t)slot];
                const float logw = log_weight[pbase + (size_t)slot];
                const int orig = key_order[(size_t)ki];
                const float* krow = kh + (size_t)orig * dh;
                const float* vrow = vh + (size_t)orig * dh;
                const bool is_tail_key = logw > 0.0f;
                for (int q = 0; q < qt; q++) {
                    const float score =
                            dot_f32(&qs[(size_t)q * dh], krow, dh) + logw;
                    float nm = std::max(rmax[(size_t)q], score);
                    if (nm == -INFINITY) nm = kMaskedMax;
                    const float rescale = std::exp2f(rmax[(size_t)q] - nm);
                    const float probs = std::exp2f(score - nm);
                    const float probs_bf = bf16_round(probs);
                    rsum[(size_t)q] = rsum[(size_t)q] * rescale + probs;
                    tmass[(size_t)q] = tmass[(size_t)q] * rescale +
                                       (is_tail_key ? probs : 0.0f);
                    rmax[(size_t)q] = nm;
                    float* a = &acc[(size_t)q * dh];
                    for (int d = 0; d < dh; d++)
                        a[d] = a[d] * rescale + probs_bf * vrow[d];
                }
            }
            // tail ratio correction and output write
            for (int q = 0; q < qt; q++) {
                const int qi = row_queries[(size_t)qb + (size_t)t0 + (size_t)q];
                const float ratio = sm > 0.0f ? tmass[(size_t)q] / sm : 0.0f;
                const float sum = rsum[(size_t)q] + ratio * mg;
                const float inv = sum > 0.0f ? 1.0f / sum : 1.0f;
                const float* a = &acc[(size_t)q * dh];
                float* dst = out + ((size_t)qi * nh + (size_t)h) * dh;
                for (int d = 0; d < dh; d++)
                    dst[d] = (a[d] + ratio * vg[d]) * inv;
            }
        }
    }
    return true;
}

}  // namespace multi_view_recon
