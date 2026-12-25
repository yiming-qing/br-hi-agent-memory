// Production Dual-Prime F_p Mergeable Linear Basis Engine (C++17)
// Supports two zero-division Mersenne prime fields:
//   1. Fast Mode:          p = 2^61 - 1  (64-bit elements, negligible collision for M, T <= 10^6)
//   2. Cryptographic Mode: p = 2^127 - 1 (128-bit elements, collision bound <= (M^2 + T^2) / 2^128)
//
// Compiled with MinGW g++ -O3 -shared for ESORICS 2027 Bounded-Revocation History Independence.
// Zero O(M+T) dictionary: accepts direct keyed-hash field elements from BLAKE2b.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define API_EXPORT extern "C" __declspec(dllexport)
#else
#define API_EXPORT extern "C"
#endif

// ============================================================================
// Field 1: Mersenne Prime p = 2^61 - 1 (64-bit zero-division arithmetic)
// ============================================================================
static constexpr uint64_t P61 = (1ULL << 61) - 1ULL;

static inline uint64_t add61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s >= P61) s -= P61;
    return s;
}

static inline uint64_t sub61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + (P61 - b));
}

static inline uint64_t mul61(uint64_t a, uint64_t b) {
    __uint128_t prod = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    uint64_t lo = static_cast<uint64_t>(prod) & P61;
    uint64_t hi = static_cast<uint64_t>(prod >> 61);
    uint64_t res = lo + hi;
    res = (res & P61) + (res >> 61);
    if (res >= P61) res -= P61;
    return res;
}

static inline uint64_t sq_mul61(uint64_t base, int sqs, uint64_t mult) {
    uint64_t r = base;
    for (int i = 0; i < sqs; ++i) r = mul61(r, r);
    return mul61(r, mult);
}

static inline uint64_t inv61(uint64_t a) {
    // 2^61 - 3 = 4*(2^59 - 1) + 1; 59 = 32 + 16 + 8 + 2 + 1
    uint64_t x1 = a;
    uint64_t x2 = sq_mul61(x1, 1, x1);
    uint64_t x4 = sq_mul61(x2, 2, x2);
    uint64_t x8 = sq_mul61(x4, 4, x4);
    uint64_t x16 = sq_mul61(x8, 8, x8);
    uint64_t x32 = sq_mul61(x16, 16, x16);
    uint64_t t = sq_mul61(x32, 16, x16);  // 48
    t = sq_mul61(t, 8, x8);               // 56
    t = sq_mul61(t, 2, x2);               // 58
    t = sq_mul61(t, 1, x1);               // 59 -> 2^59 - 1
    t = mul61(t, t);                      // 2^60 - 2
    t = mul61(t, t);                      // 2^61 - 4
    return mul61(t, a);                   // 2^61 - 3
}

struct Fp61BasisState {
    int k;
    int b;
    int dim;
    int rank;
    std::vector<int> pivot_cols;
    std::vector<uint64_t> basis_rows;
    std::vector<uint64_t> scratch_vec;
    std::vector<uint64_t> t_pows;

    Fp61BasisState(int k_, int b_)
        : k(k_), b(b_), dim(k_ * (b_ + 1)), rank(0),
          basis_rows(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0ULL),
          scratch_vec(dim, 0ULL),
          t_pows(k_, 1ULL) {
        pivot_cols.reserve(dim);
    }

    void reset() {
        rank = 0;
        pivot_cols.clear();
    }

    bool try_insert(uint64_t s_fp, uint64_t t_fp) {
        if (rank >= dim) return false;
        if (s_fp >= P61) s_fp %= P61;
        if (t_fp >= P61) t_fp %= P61;

        t_pows[0] = 1ULL;
        for (int j = 1; j < k; ++j) {
            t_pows[j] = mul61(t_pows[j - 1], t_fp);
        }
        uint64_t s_pow = 1ULL;
        int offset = 0;
        for (int i = 0; i <= b; ++i) {
            for (int j = 0; j < k; ++j) {
                scratch_vec[offset + j] = mul61(s_pow, t_pows[j]);
            }
            offset += k;
            s_pow = mul61(s_pow, s_fp);
        }

        const int n_piv = static_cast<int>(pivot_cols.size());
        uint64_t* vec = scratch_vec.data();
        for (int p_idx = 0; p_idx < n_piv; ++p_idx) {
            const int col = pivot_cols[p_idx];
            const uint64_t factor = vec[col];
            if (factor != 0ULL) {
                const uint64_t* prow = basis_rows.data() + static_cast<size_t>(col) * dim;
                vec[col] = 0ULL;
                for (int idx = col + 1; idx < dim; ++idx) {
                    const uint64_t pv = prow[idx];
                    if (pv != 0ULL) {
                        vec[idx] = sub61(vec[idx], mul61(factor, pv));
                    }
                }
            }
        }

        int new_col = -1;
        for (int idx = 0; idx < dim; ++idx) {
            if (vec[idx] != 0ULL) {
                new_col = idx;
                break;
            }
        }
        if (new_col < 0) return false;

        const uint64_t inv = inv61(vec[new_col]);
        uint64_t* dst = basis_rows.data() + static_cast<size_t>(new_col) * dim;
        std::memset(dst, 0, static_cast<size_t>(new_col) * sizeof(uint64_t));
        dst[new_col] = 1ULL;
        for (int idx = new_col + 1; idx < dim; ++idx) {
            dst[idx] = (vec[idx] != 0ULL) ? mul61(vec[idx], inv) : 0ULL;
        }

        auto it = std::lower_bound(pivot_cols.begin(), pivot_cols.end(), new_col);
        pivot_cols.insert(it, new_col);
        rank += 1;
        return true;
    }
};

// ============================================================================
// Field 2: Mersenne Prime p = 2^127 - 1 (128-bit zero-division arithmetic)
// ============================================================================
using u128 = __uint128_t;
static constexpr u128 P127 = (static_cast<u128>(1) << 127) - static_cast<u128>(1);

static inline u128 from_u64_pair(uint64_t lo, uint64_t hi) {
    u128 v = (static_cast<u128>(hi) << 64) | static_cast<u128>(lo);
    // Reduce modulo 2^127 - 1 in constant time
    v = (v & P127) + (v >> 127);
    if (v >= P127) v -= P127;
    return v;
}

static inline u128 sub127(u128 a, u128 b) {
    return (a >= b) ? (a - b) : (a + (P127 - b));
}

static inline u128 mul127(u128 a, u128 b) {
    // Exact 254-bit product of a, b < 2^127 - 1, folded modulo 2^127 - 1 with zero division.
    const uint64_t a0 = static_cast<uint64_t>(a);
    const uint64_t a1 = static_cast<uint64_t>(a >> 64);
    const uint64_t b0 = static_cast<uint64_t>(b);
    const uint64_t b1 = static_cast<uint64_t>(b >> 64);

    const u128 p00 = static_cast<u128>(a0) * static_cast<u128>(b0);
    const u128 p01 = static_cast<u128>(a0) * static_cast<u128>(b1);
    const u128 p10 = static_cast<u128>(a1) * static_cast<u128>(b0);
    const u128 p11 = static_cast<u128>(a1) * static_cast<u128>(b1);

    const u128 mid = (p00 >> 64) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
    const u128 L = (static_cast<u128>(static_cast<uint64_t>(mid)) << 64) | static_cast<uint64_t>(p00);
    const u128 H = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);

    // Since a*b <= (2^127 - 2)^2 < (2^127 - 3)*2^127, hi127 < P127 and lo127 <= P127 -> no overflow!
    const u128 lo127 = L & P127;
    const u128 hi127 = (H << 1) | (L >> 127);
    u128 res = lo127 + hi127;
    res = (res & P127) + (res >> 127);
    if (res >= P127) res -= P127;
    return res;
}

static inline u128 sq_mul127(u128 base, int sqs, u128 mult) {
    u128 r = base;
    for (int i = 0; i < sqs; ++i) r = mul127(r, r);
    return mul127(r, mult);
}

static inline u128 inv127(u128 a) {
    // Fermat inverse a^(2^127 - 3) mod (2^127 - 1) using optimal addition chain (126 sq + 12 mul)
    // 2^127 - 3 = 4*(2^125 - 1) + 1; 125 = 64 + 32 + 16 + 8 + 4 + 1
    u128 x1 = a;
    u128 x2 = sq_mul127(x1, 1, x1);
    u128 x4 = sq_mul127(x2, 2, x2);
    u128 x8 = sq_mul127(x4, 4, x4);
    u128 x16 = sq_mul127(x8, 8, x8);
    u128 x32 = sq_mul127(x16, 16, x16);
    u128 x64 = sq_mul127(x32, 32, x32);
    u128 t = sq_mul127(x64, 32, x32);  // 96
    t = sq_mul127(t, 16, x16);         // 112
    t = sq_mul127(t, 8, x8);           // 120
    t = sq_mul127(t, 4, x4);           // 124
    t = sq_mul127(t, 1, x1);           // 125 -> 2^125 - 1
    t = mul127(t, t);                  // 2^126 - 2
    t = mul127(t, t);                  // 2^127 - 4
    return mul127(t, a);               // 2^127 - 3
}

struct Fp127BasisState {
    int k;
    int b;
    int dim;
    int rank;
    std::vector<int> pivot_cols;
    std::vector<u128> basis_rows;
    std::vector<u128> scratch_vec;
    std::vector<u128> t_pows;

    Fp127BasisState(int k_, int b_)
        : k(k_), b(b_), dim(k_ * (b_ + 1)), rank(0),
          basis_rows(static_cast<size_t>(dim) * static_cast<size_t>(dim), static_cast<u128>(0)),
          scratch_vec(dim, static_cast<u128>(0)),
          t_pows(k_, static_cast<u128>(1)) {
        pivot_cols.reserve(dim);
    }

    void reset() {
        rank = 0;
        pivot_cols.clear();
    }

    bool try_insert(u128 s_fp, u128 t_fp) {
        if (rank >= dim) return false;

        t_pows[0] = static_cast<u128>(1);
        for (int j = 1; j < k; ++j) {
            t_pows[j] = mul127(t_pows[j - 1], t_fp);
        }
        u128 s_pow = static_cast<u128>(1);
        int offset = 0;
        for (int i = 0; i <= b; ++i) {
            for (int j = 0; j < k; ++j) {
                scratch_vec[offset + j] = mul127(s_pow, t_pows[j]);
            }
            offset += k;
            s_pow = mul127(s_pow, s_fp);
        }

        const int n_piv = static_cast<int>(pivot_cols.size());
        u128* vec = scratch_vec.data();
        for (int p_idx = 0; p_idx < n_piv; ++p_idx) {
            const int col = pivot_cols[p_idx];
            const u128 factor = vec[col];
            if (factor != 0) {
                const u128* prow = basis_rows.data() + static_cast<size_t>(col) * dim;
                vec[col] = 0;
                for (int idx = col + 1; idx < dim; ++idx) {
                    const u128 pv = prow[idx];
                    if (pv != 0) {
                        vec[idx] = sub127(vec[idx], mul127(factor, pv));
                    }
                }
            }
        }

        int new_col = -1;
        for (int idx = 0; idx < dim; ++idx) {
            if (vec[idx] != 0) {
                new_col = idx;
                break;
            }
        }
        if (new_col < 0) return false;

        const u128 inv = inv127(vec[new_col]);
        u128* dst = basis_rows.data() + static_cast<size_t>(new_col) * dim;
        for (int idx = 0; idx < new_col; ++idx) dst[idx] = 0;
        dst[new_col] = static_cast<u128>(1);
        for (int idx = new_col + 1; idx < dim; ++idx) {
            dst[idx] = (vec[idx] != 0) ? mul127(vec[idx], inv) : static_cast<u128>(0);
        }

        auto it = std::lower_bound(pivot_cols.begin(), pivot_cols.end(), new_col);
        pivot_cols.insert(it, new_col);
        rank += 1;
        return true;
    }
};

// ============================================================================
// C ABI Exports: Field 1 (p = 2^61 - 1)
// ============================================================================
API_EXPORT void* fp61_create(int k, int b) {
    if (k <= 0 || b < 0) return nullptr;
    return new Fp61BasisState(k, b);
}

API_EXPORT void fp61_destroy(void* handle) {
    delete static_cast<Fp61BasisState*>(handle);
}

API_EXPORT void fp61_reset(void* handle) {
    if (handle) static_cast<Fp61BasisState*>(handle)->reset();
}

API_EXPORT int fp61_rank(void* handle) {
    return handle ? static_cast<Fp61BasisState*>(handle)->rank : 0;
}

API_EXPORT int fp61_try_insert(void* handle, uint64_t s_fp, uint64_t t_fp) {
    return (handle && static_cast<Fp61BasisState*>(handle)->try_insert(s_fp, t_fp)) ? 1 : 0;
}

API_EXPORT int fp61_filter_stream(
    int n, const uint64_t* sources, const uint64_t* keys,
    int k, int b, int32_t* out_indices
) {
    if (n <= 0 || k <= 0 || b < 0) return 0;
    Fp61BasisState state(k, b);
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (state.rank >= state.dim) break;
        if (state.try_insert(sources[i], keys[i])) {
            out_indices[kept++] = i;
        }
    }
    return kept;
}

API_EXPORT int fp61_filter_with_handle(
    void* handle, int n, const uint64_t* sources, const uint64_t* keys, int32_t* out_indices
) {
    if (!handle || n <= 0) return 0;
    auto* state = static_cast<Fp61BasisState*>(handle);
    state->reset();
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (state->rank >= state->dim) break;
        if (state->try_insert(sources[i], keys[i])) {
            out_indices[kept++] = i;
        }
    }
    return kept;
}

// ============================================================================
// C ABI Exports: Field 2 (p = 2^127 - 1)
// ============================================================================
API_EXPORT void* fp127_create(int k, int b) {
    if (k <= 0 || b < 0) return nullptr;
    return new Fp127BasisState(k, b);
}

API_EXPORT void fp127_destroy(void* handle) {
    delete static_cast<Fp127BasisState*>(handle);
}

API_EXPORT void fp127_reset(void* handle) {
    if (handle) static_cast<Fp127BasisState*>(handle)->reset();
}

API_EXPORT int fp127_rank(void* handle) {
    return handle ? static_cast<Fp127BasisState*>(handle)->rank : 0;
}

API_EXPORT int fp127_try_insert(
    void* handle, uint64_t s_lo, uint64_t s_hi, uint64_t t_lo, uint64_t t_hi
) {
    if (!handle) return 0;
    return static_cast<Fp127BasisState*>(handle)->try_insert(
        from_u64_pair(s_lo, s_hi), from_u64_pair(t_lo, t_hi)
    ) ? 1 : 0;
}

API_EXPORT int fp127_filter_stream(
    int n,
    const uint64_t* s_lo, const uint64_t* s_hi,
    const uint64_t* t_lo, const uint64_t* t_hi,
    int k, int b, int32_t* out_indices
) {
    if (n <= 0 || k <= 0 || b < 0) return 0;
    Fp127BasisState state(k, b);
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (state.rank >= state.dim) break;
        if (state.try_insert(from_u64_pair(s_lo[i], s_hi[i]), from_u64_pair(t_lo[i], t_hi[i]))) {
            out_indices[kept++] = i;
        }
    }
    return kept;
}

API_EXPORT int fp127_filter_with_handle(
    void* handle, int n,
    const uint64_t* s_lo, const uint64_t* s_hi,
    const uint64_t* t_lo, const uint64_t* t_hi,
    int32_t* out_indices
) {
    if (!handle || n <= 0) return 0;
    auto* state = static_cast<Fp127BasisState*>(handle);
    state->reset();
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (state->rank >= state->dim) break;
        if (state->try_insert(from_u64_pair(s_lo[i], s_hi[i]), from_u64_pair(t_lo[i], t_hi[i]))) {
            out_indices[kept++] = i;
        }
    }
    return kept;
}

// Arithmetic self-test exports (for unit tests verifying 128-bit arithmetic against Python bigints)
API_EXPORT void fp127_mul_test(
    uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi,
    uint64_t* out_lo, uint64_t* out_hi
) {
    u128 r = mul127(from_u64_pair(a_lo, a_hi), from_u64_pair(b_lo, b_hi));
    *out_lo = static_cast<uint64_t>(r);
    *out_hi = static_cast<uint64_t>(r >> 64);
}

API_EXPORT void fp127_inv_test(
    uint64_t a_lo, uint64_t a_hi, uint64_t* out_lo, uint64_t* out_hi
) {
    u128 r = inv127(from_u64_pair(a_lo, a_hi));
    *out_lo = static_cast<uint64_t>(r);
    *out_hi = static_cast<uint64_t>(r >> 64);
}

// ============================================================================
// Same-Language C++17 B5 Candidate-Union Baselines (Round 2 Apples-to-Apples)
//   1. `b5_naive_enum_compact`: enumerates all subsets of active sources |D| <= b
//   2. `b5_visible_branch_compact`: Reviewer's exact O(k^b) visible-source branching
//      with canonical sorted-subset memoization (strictly independent of M!).
// Both use identical zero-allocation flat stamp-array top-k scans & timeout guard.
// ============================================================================
#include <chrono>
#include <unordered_set>

namespace {

struct VecHash {
    size_t operator()(const std::vector<int32_t>& v) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t x : v) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(x));
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

// Fast O(scan) top-k distinct selection using flat timestamp arrays (zero heap alloc per call).
// Writes selected record indices into `vis_idx` (length <= k) and distinct visible sources into `vis_src`.
static inline int fast_select_topk(
    int n,
    const int32_t* sources,
    const int32_t* keys,
    int k,
    const std::vector<uint8_t>& revoked_src,
    std::vector<int32_t>& key_stamp,
    int32_t& cur_stamp,
    std::vector<uint8_t>& kept_mask,
    std::vector<int32_t>* out_vis_sources
) {
    cur_stamp += 1;
    if (cur_stamp == 0) {
        std::fill(key_stamp.begin(), key_stamp.end(), 0);
        cur_stamp = 1;
    }
    if (out_vis_sources) out_vis_sources->clear();
    int found = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t s = sources[i];
        if (revoked_src[s]) continue;
        const int32_t t = keys[i];
        if (key_stamp[t] == cur_stamp) continue;
        key_stamp[t] = cur_stamp;
        kept_mask[i] = 1;
        if (out_vis_sources) {
            bool dup_s = false;
            for (int32_t existing : *out_vis_sources) {
                if (existing == s) { dup_s = true; break; }
            }
            if (!dup_s) out_vis_sources->push_back(s);
        }
        if (++found == k) break;
    }
    return found;
}

}  // namespace

API_EXPORT int b5_naive_enum_compact(
    int n,
    const int32_t* sources,
    const int32_t* keys,
    int k,
    int b,
    double timeout_ms,
    int32_t* out_indices,
    uint64_t* out_nodes_visited,
    int32_t* out_timed_out
) {
    if (out_nodes_visited) *out_nodes_visited = 0;
    if (out_timed_out) *out_timed_out = 0;
    if (n <= 0 || k <= 0 || b < 0) return 0;

    int32_t max_s = 0, max_t = 0;
    for (int i = 0; i < n; ++i) {
        if (sources[i] > max_s) max_s = sources[i];
        if (keys[i] > max_t) max_t = keys[i];
    }

    std::vector<uint8_t> seen_src(max_s + 1, 0);
    std::vector<int32_t> active_sources;
    active_sources.reserve(max_s + 1);
    for (int i = 0; i < n; ++i) {
        if (!seen_src[sources[i]]) {
            seen_src[sources[i]] = 1;
            active_sources.push_back(sources[i]);
        }
    }
    const int m_act = static_cast<int>(active_sources.size());

    std::vector<uint8_t> revoked_src(max_s + 1, 0);
    std::vector<int32_t> key_stamp(max_t + 1, 0);
    std::vector<uint8_t> kept_mask(n, 0);
    int32_t cur_stamp = 0;
    uint64_t visited = 0;
    bool timed_out = false;
    const auto t0 = std::chrono::steady_clock::now();

    auto check_timeout = [&]() -> bool {
        if (timeout_ms > 0.0 && (visited & 4095ULL) == 0ULL) {
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0
            ).count();
            if (ms > timeout_ms) {
                timed_out = true;
                return true;
            }
        }
        return false;
    };

    // Subset size 0
    visited += 1;
    fast_select_topk(n, sources, keys, k, revoked_src, key_stamp, cur_stamp, kept_mask, nullptr);

    // Subsets of size 1..min(b, m_act) via iterative combination indices
    const int max_r = std::min(b, m_act);
    std::vector<int> comb;
    for (int r = 1; r <= max_r && !timed_out; ++r) {
        comb.resize(r);
        for (int i = 0; i < r; ++i) comb[i] = i;
        while (true) {
            for (int i = 0; i < r; ++i) revoked_src[active_sources[comb[i]]] = 1;
            visited += 1;
            fast_select_topk(n, sources, keys, k, revoked_src, key_stamp, cur_stamp, kept_mask, nullptr);
            for (int i = 0; i < r; ++i) revoked_src[active_sources[comb[i]]] = 0;

            if (check_timeout()) break;

            int pos = r - 1;
            while (pos >= 0 && comb[pos] == m_act - r + pos) --pos;
            if (pos < 0) break;
            comb[pos] += 1;
            for (int j = pos + 1; j < r; ++j) comb[j] = comb[j - 1] + 1;
        }
    }

    if (out_nodes_visited) *out_nodes_visited = visited;
    if (out_timed_out) *out_timed_out = timed_out ? 1 : 0;

    if (timed_out) {
        for (int i = 0; i < n; ++i) out_indices[i] = i;
        return n;
    }
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (kept_mask[i]) out_indices[kept++] = i;
    }
    return kept;
}

API_EXPORT int b5_visible_branch_compact(
    int n,
    const int32_t* sources,
    const int32_t* keys,
    int k,
    int b,
    double timeout_ms,
    int32_t* out_indices,
    uint64_t* out_nodes_visited,
    uint64_t* out_memo_entries,
    int32_t* out_timed_out
) {
    if (out_nodes_visited) *out_nodes_visited = 0;
    if (out_memo_entries) *out_memo_entries = 0;
    if (out_timed_out) *out_timed_out = 0;
    if (n <= 0 || k <= 0 || b < 0) return 0;

    int32_t max_s = 0, max_t = 0;
    for (int i = 0; i < n; ++i) {
        if (sources[i] > max_s) max_s = sources[i];
        if (keys[i] > max_t) max_t = keys[i];
    }

    std::vector<uint8_t> revoked_src(max_s + 1, 0);
    std::vector<int32_t> key_stamp(max_t + 1, 0);
    std::vector<uint8_t> kept_mask(n, 0);
    int32_t cur_stamp = 0;
    uint64_t visited = 0;
    bool timed_out = false;
    const auto t0 = std::chrono::steady_clock::now();

    // Canonical sorted-subset memoization eliminates duplicate permutations of the same D!
    std::unordered_set<std::vector<int32_t>, VecHash> seen_subsets;
    seen_subsets.reserve(1024);

    // Pre-allocated per-depth visible-source scratch buffers (zero inner heap churn)
    std::vector<std::vector<int32_t>> depth_vis(b + 1);
    for (int d = 0; d <= b; ++d) depth_vis[d].reserve(k);
    std::vector<int32_t> cur_rev;
    cur_rev.reserve(b);

    auto dfs = [&](auto&& self, int depth) -> void {
        if (timed_out) return;
        visited += 1;
        if (timeout_ms > 0.0 && (visited & 4095ULL) == 0ULL) {
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0
            ).count();
            if (ms > timeout_ms) {
                timed_out = true;
                return;
            }
        }

        auto& vis_sources = depth_vis[depth];
        fast_select_topk(
            n, sources, keys, k, revoked_src, key_stamp, cur_stamp, kept_mask,
            (depth < b) ? &vis_sources : nullptr
        );
        if (depth >= b) return;

        for (int32_t s : vis_sources) {
            if (timed_out) return;
            // Construct sorted canonical key for cur_rev U {s}
            std::vector<int32_t> next_key;
            next_key.reserve(cur_rev.size() + 1);
            bool inserted = false;
            for (int32_t x : cur_rev) {
                if (!inserted && s < x) {
                    next_key.push_back(s);
                    inserted = true;
                }
                next_key.push_back(x);
            }
            if (!inserted) next_key.push_back(s);

            if (!seen_subsets.insert(std::move(next_key)).second) {
                continue;  // Already explored with identical remaining budget (b - depth - 1)!
            }

            revoked_src[s] = 1;
            // Maintain cur_rev sorted via insertion
            auto it = std::lower_bound(cur_rev.begin(), cur_rev.end(), s);
            cur_rev.insert(it, s);

            self(self, depth + 1);

            cur_rev.erase(std::lower_bound(cur_rev.begin(), cur_rev.end(), s));
            revoked_src[s] = 0;
        }
    };

    seen_subsets.insert(std::vector<int32_t>{});
    dfs(dfs, 0);

    if (out_nodes_visited) *out_nodes_visited = visited;
    if (out_memo_entries) *out_memo_entries = static_cast<uint64_t>(seen_subsets.size());
    if (out_timed_out) *out_timed_out = timed_out ? 1 : 0;

    if (timed_out) {
        for (int i = 0; i < n; ++i) out_indices[i] = i;
        return n;
    }
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (kept_mask[i]) out_indices[kept++] = i;
    }
    return kept;
}

// Zero-memo O(n + k + b)-workspace binary-decision DFS for exact B5 candidate union.
// Scans priority-ordered records once per branch: at the first usable record r=(s,t),
// (1) keeps r (fixing s alive, consuming 1 key slot) and
// (2) if s is undecided and b_rem > 0, revokes s (consuming 1 revocation slot).
// Recursion depth <= k + b; strictly O(n + k + b) workspace with zero memo hash table.
API_EXPORT int b5_dfs_nomemo_compact(
    int n,
    const int32_t* sources,
    const int32_t* keys,
    int k,
    int b,
    double timeout_ms,
    int32_t* out_indices,
    uint64_t* out_nodes_visited,
    int32_t* out_timed_out
) {
    if (out_nodes_visited) *out_nodes_visited = 0;
    if (out_timed_out) *out_timed_out = 0;
    if (n <= 0 || k <= 0 || b < 0) return 0;

    // Dense coordinate compression inside batch so workspace is strictly O(n + k + b)
    std::vector<int32_t> uniq_s(sources, sources + n);
    std::sort(uniq_s.begin(), uniq_s.end());
    uniq_s.erase(std::unique(uniq_s.begin(), uniq_s.end()), uniq_s.end());
    std::vector<int32_t> uniq_t(keys, keys + n);
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());

    std::vector<int32_t> ds(n), dt(n);
    for (int i = 0; i < n; ++i) {
        ds[i] = static_cast<int32_t>(
            std::lower_bound(uniq_s.begin(), uniq_s.end(), sources[i]) - uniq_s.begin()
        );
        dt[i] = static_cast<int32_t>(
            std::lower_bound(uniq_t.begin(), uniq_t.end(), keys[i]) - uniq_t.begin()
        );
    }

    std::vector<uint8_t> src_state(uniq_s.size(), 0);  // 0=undecided, 1=fixed-alive, 2=revoked
    std::vector<uint8_t> key_used(uniq_t.size(), 0);
    std::vector<uint8_t> kept_mask(n, 0);

    uint64_t visited = 0;
    bool timed_out = false;
    const auto t0 = std::chrono::steady_clock::now();

    auto dfs = [&](auto&& self, int pos, int k_rem, int b_rem) -> void {
        if (timed_out) return;
        visited += 1;
        if (timeout_ms > 0.0 && (visited & 4095ULL) == 0ULL) {
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0
            ).count();
            if (ms > timeout_ms) {
                timed_out = true;
                return;
            }
        }
        if (k_rem == 0) return;

        int idx = pos;
        while (idx < n && (src_state[ds[idx]] == 2 || key_used[dt[idx]])) {
            ++idx;
        }
        if (idx >= n) return;

        const int32_t s = ds[idx];
        const int32_t t = dt[idx];
        const uint8_t prev_s = src_state[s];

        // Branch 1: keep record idx (fix s alive, consume 1 key slot)
        kept_mask[idx] = 1;
        src_state[s] = 1;
        key_used[t] = 1;
        self(self, idx + 1, k_rem - 1, b_rem);
        key_used[t] = 0;
        src_state[s] = prev_s;

        // Branch 2: revoke s if still undecided and budget allows
        if (!timed_out && prev_s == 0 && b_rem > 0) {
            src_state[s] = 2;
            self(self, idx + 1, k_rem, b_rem - 1);
            src_state[s] = 0;
        }
    };

    dfs(dfs, 0, k, b);

    if (out_nodes_visited) *out_nodes_visited = visited;
    if (out_timed_out) *out_timed_out = timed_out ? 1 : 0;

    if (timed_out) {
        for (int i = 0; i < n; ++i) out_indices[i] = i;
        return n;
    }
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (kept_mask[i]) out_indices[kept++] = i;
    }
    return kept;
}
