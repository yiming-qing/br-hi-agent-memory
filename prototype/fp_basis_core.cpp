// Fast F_p (Mersenne Prime p = 2^61 - 1) Incremental Row-Echelon Basis Kernel
// Compiled with MinGW g++ -O3 -shared for ESORICS 2027 Bounded-Revocation History Independence.
//
// Zero-division Mersenne reduction:
//   For 128-bit product x < p^2 < 2^122, x mod (2^61 - 1) = (lo + hi) folded at most twice.
//   Eliminates expensive hardware 128-bit division entirely!

#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

#ifdef _WIN32
#define API_EXPORT extern "C" __declspec(dllexport)
#else
#define API_EXPORT extern "C"
#endif

static constexpr uint64_t P61 = (1ULL << 61) - 1ULL;

static inline uint64_t add_mod(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s >= P61) s -= P61;
    return s;
}

static inline uint64_t sub_mod(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + P61 - b);
}

static inline uint64_t mul_mod(uint64_t a, uint64_t b) {
    __uint128_t prod = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    uint64_t lo = static_cast<uint64_t>(prod) & P61;
    uint64_t hi = static_cast<uint64_t>(prod >> 61);
    uint64_t res = lo + hi;
    // Since prod <= (P61 - 1)^2 < 2^122, hi < 2^61, so res < 2^62; one fold suffices if res >= P61
    res = (res & P61) + (res >> 61);
    if (res >= P61) res -= P61;
    return res;
}

static inline uint64_t pow_mod(uint64_t base, uint64_t exp) {
    uint64_t res = 1ULL;
    base %= P61;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base);
        base = mul_mod(base, base);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t inv_mod(uint64_t a) {
    return pow_mod(a, P61 - 2ULL);
}

struct FpBasisState {
    int k;
    int b;
    int dim;
    int rank;
    // Dense row-echelon table: pivot_present[col] = 1 iff pivot exists at `col`.
    // Row for pivot `col` is stored at basis_rows[col * dim ... col * dim + dim - 1].
    std::vector<uint8_t> pivot_present;
    std::vector<int> pivot_cols;
    std::vector<uint64_t> basis_rows;
    std::vector<uint64_t> scratch_vec;
    std::vector<uint64_t> t_pows;

    FpBasisState(int k_, int b_)
        : k(k_), b(b_), dim(k_ * (b_ + 1)), rank(0),
          pivot_present(dim, 0),
          basis_rows(static_cast<size_t>(dim) * static_cast<size_t>(dim), 0ULL),
          scratch_vec(dim, 0ULL),
          t_pows(k_, 1ULL) {
        pivot_cols.reserve(dim);
    }

    void reset() {
        rank = 0;
        std::fill(pivot_present.begin(), pivot_present.end(), 0);
        pivot_cols.clear();
    }

    bool try_insert(uint64_t s_fp, uint64_t t_fp) {
        if (rank >= dim) return false;
        s_fp %= P61;
        t_fp %= P61;

        // Build Vandermonde vector phi(s, t) = (s^i * t^j mod P61)
        t_pows[0] = 1ULL;
        for (int j = 1; j < k; ++j) {
            t_pows[j] = mul_mod(t_pows[j - 1], t_fp);
        }
        uint64_t s_pow = 1ULL;
        int offset = 0;
        for (int i = 0; i <= b; ++i) {
            for (int j = 0; j < k; ++j) {
                scratch_vec[offset + j] = mul_mod(s_pow, t_pows[j]);
            }
            offset += k;
            s_pow = mul_mod(s_pow, s_fp);
        }

        // Eliminate against existing pivots in ascending pivot-column order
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
                        vec[idx] = sub_mod(vec[idx], mul_mod(factor, pv));
                    }
                }
            }
        }

        // Find first nonzero entry
        int new_col = -1;
        for (int idx = 0; idx < dim; ++idx) {
            if (vec[idx] != 0ULL) {
                new_col = idx;
                break;
            }
        }
        if (new_col < 0) return false;

        // Normalize pivot row so vec[new_col] == 1
        const uint64_t inv = inv_mod(vec[new_col]);
        uint64_t* dst = basis_rows.data() + static_cast<size_t>(new_col) * dim;
        std::memset(dst, 0, static_cast<size_t>(new_col) * sizeof(uint64_t));
        dst[new_col] = 1ULL;
        for (int idx = new_col + 1; idx < dim; ++idx) {
            dst[idx] = (vec[idx] != 0ULL) ? mul_mod(vec[idx], inv) : 0ULL;
        }

        pivot_present[new_col] = 1;
        // Insert new_col keeping pivot_cols sorted
        auto it = std::lower_bound(pivot_cols.begin(), pivot_cols.end(), new_col);
        pivot_cols.insert(it, new_col);
        rank += 1;
        return true;
    }
};

API_EXPORT void* fp_basis_create(int k, int b) {
    if (k <= 0 || b < 0) return nullptr;
    return new FpBasisState(k, b);
}

API_EXPORT void fp_basis_destroy(void* handle) {
    delete static_cast<FpBasisState*>(handle);
}

API_EXPORT void fp_basis_reset(void* handle) {
    if (!handle) return;
    static_cast<FpBasisState*>(handle)->reset();
}

API_EXPORT int fp_basis_rank(void* handle) {
    if (!handle) return 0;
    return static_cast<FpBasisState*>(handle)->rank;
}

API_EXPORT int fp_basis_try_insert(void* handle, uint64_t s_fp, uint64_t t_fp) {
    if (!handle) return 0;
    return static_cast<FpBasisState*>(handle)->try_insert(s_fp, t_fp) ? 1 : 0;
}

// Single-pass stream filter: scans `n` records in priority order and writes kept record indices to `out_indices`.
// Returns number of kept records (<= k*(b+1)).
API_EXPORT int fp_filter_stream(
    int n,
    const uint64_t* sources,
    const uint64_t* keys,
    int k,
    int b,
    int32_t* out_indices
) {
    if (n <= 0 || k <= 0 || b < 0) return 0;
    FpBasisState state(k, b);
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (state.rank >= state.dim) break;
        if (state.try_insert(sources[i], keys[i])) {
            out_indices[kept++] = i;
        }
    }
    return kept;
}

// Timed batch insertion helper: records per-call nanoseconds if `out_ns` is non-null (optional in Python,
// or Python can call fp_basis_try_insert per record for exact end-to-end Python+C latency).
API_EXPORT uint64_t fp_get_prime() {
    return P61;
}
