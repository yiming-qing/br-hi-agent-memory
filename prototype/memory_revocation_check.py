"""Finite-model & F_p Mergeable Linear-Basis Verification for Bounded-Revocation History Independence.

Implements:
1. Reference operator `select(rows, k, revoked)` (exact API compatible with esorics2027.md Appendix).
2. Method 1: `winner_union(rows, k, b)` — exact minimal instance-level witness set via recursive revocation.
3. Method 2 (upgraded): `representative_rows(rows, k, b, prime=...)` — streaming O(1)-in-(M,T)
   finite-field F_p bivariate Vandermonde linear basis (Alon Two Families / Representative Sets).
   Supports both injective integer IDs and zero-dictionary keyed universal hashing into F_p
   (p = 2^61 - 1 or p = 2^127 - 1) so no O(M + T) mapping table is stored.
4. New Theoretical Extension: `MergeableLinearBasisSketch` — proves and verifies exact mergeability
   under arbitrary strict priority orders (FIFO, LIFO/Recency, Salience/CVSS), out-of-order streaming
   with amortized O(k^2 (b+1)^2) batch compaction (total space <= 2k(b+1)), distributed shard merge,
   and dynamic interleaved write/revoke budget accounting.
5. Numerical stability demonstration comparing naive float64 Vandermonde vs F_p at large (k, b).

Run directly:
    python prototype/memory_revocation_check.py
"""

from __future__ import annotations

import hashlib
import itertools
import random
import struct
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

# Default Mersenne primes:
# P61 = 2^61 - 1 fits easily in 64-bit integers (product fits in uint128)
# P127 = 2^127 - 1 gives cryptographically negligible hash collision (< 2^-126 per pair)
MERSENNE_61 = (1 << 61) - 1
MERSENNE_127 = (1 << 127) - 1

Row = Tuple[Hashable, Hashable, object]  # (source_id, key_id, payload)


def select(
    rows: Sequence[Row],
    k: int,
    revoked: Optional[Set[Hashable]] = None,
) -> Tuple[Row, ...]:
    """Operator V_k(H \\ D): filter out revoked sources, dedup by key keeping first occurrence, take top-k."""
    if k <= 0:
        return ()
    rev = revoked or set()
    seen_keys: Set[Hashable] = set()
    out: List[Row] = []
    for row in rows:
        src, key = row[0], row[1]
        if src in rev or key in seen_keys:
            continue
        seen_keys.add(key)
        out.append(row)
        if len(out) == k:
            break
    return tuple(out)


def winner_union(rows: Sequence[Row], k: int, b: int) -> Tuple[Row, ...]:
    """Method 1: Recursive revocation union — instance-minimal complete backup set preserving original order."""
    if k <= 0 or not rows:
        return ()
    kept_indices: Set[int] = set()
    memo: Set[Tuple[int, frozenset]] = set()

    def explore(revoked_fset: frozenset, rem_budget: int) -> None:
        state = (rem_budget, revoked_fset)
        if state in memo:
            return
        memo.add(state)

        seen_keys: Set[Hashable] = set()
        selected_sources: List[Hashable] = []
        for idx, row in enumerate(rows):
            src, key = row[0], row[1]
            if src in revoked_fset or key in seen_keys:
                continue
            seen_keys.add(key)
            kept_indices.add(idx)
            if src not in selected_sources:
                selected_sources.append(src)
            if len(seen_keys) == k:
                break

        if rem_budget > 0:
            for src in selected_sources:
                explore(revoked_fset | {src}, rem_budget - 1)

    explore(frozenset(), b)
    return tuple(rows[i] for i in sorted(kept_indices))


def _map_to_fp(
    val: Hashable,
    prime: int,
    salt: bytes,
    use_hash: bool,
) -> int:
    """Zero-dictionary mapping of a source/key identifier into F_p.

    - If use_hash=False and val is an int with 0 <= val < prime: direct injective embedding.
    - Otherwise: keyed BLAKE2b hash into F_p (no O(M+T) dictionary stored).
    """
    if not use_hash and isinstance(val, int) and not isinstance(val, bool) and 0 <= val < prime:
        return val
    raw = f"{type(val).__qualname__}:{val!r}".encode("utf-8")
    digest = hashlib.blake2b(raw, key=salt, digest_size=16).digest()
    lo, hi = struct.unpack("<QQ", digest)
    x = (hi << 64) | lo
    return x % prime


def _vandermonde_vector_fp(s_fp: int, t_fp: int, k: int, b: int, prime: int) -> List[int]:
    """Compute phi(s, t) = (s^i * t^j mod p)_{0<=i<=b, 0<=j<k} in F_p^{k(b+1)}."""
    t_pows = [1] * k
    for j in range(1, k):
        t_pows[j] = (t_pows[j - 1] * t_fp) % prime

    vec: List[int] = [0] * (k * (b + 1))
    s_pow = 1
    offset = 0
    for _i in range(b + 1):
        for j in range(k):
            vec[offset + j] = (s_pow * t_pows[j]) % prime
        offset += k
        s_pow = (s_pow * s_fp) % prime
    return vec


class FpIncrementalBasis:
    """Incremental row-echelon basis over F_p of dimension D = k(b+1).

    Maintains pivot_col -> normalized basis row (with pivot entry == 1 mod p).
    Space: O(D^2) field elements, strictly independent of M and T.
    """

    def __init__(self, dim: int, prime: int = MERSENNE_61) -> None:
        self.dim = dim
        self.prime = prime
        # Store pivots in ascending column order as dict[pivot_col, list[int]]
        self.pivots: dict[int, List[int]] = {}
        self.pivot_cols: List[int] = []

    @property
    def rank(self) -> int:
        return len(self.pivots)

    def try_insert(self, vec: List[int]) -> bool:
        """Eliminate `vec` against existing pivots. Insert and return True iff linearly independent."""
        if self.rank >= self.dim:
            return False
        p = self.prime
        dim = self.dim
        # Eliminate against existing pivots in pivot-column order
        for col in self.pivot_cols:
            factor = vec[col]
            if factor:
                prow = self.pivots[col]
                for idx in range(col, dim):
                    val = vec[idx] - factor * prow[idx]
                    vec[idx] = val % p

        # Find first nonzero entry
        new_col = -1
        for idx in range(dim):
            if vec[idx] != 0:
                new_col = idx
                break
        if new_col == -1:
            return False

        inv = pow(vec[new_col], p - 2, p)
        vec[new_col] = 1
        for idx in range(new_col + 1, dim):
            if vec[idx]:
                vec[idx] = (vec[idx] * inv) % p

        self.pivots[new_col] = vec
        # Keep pivot_cols sorted for strict triangular elimination
        self.pivot_cols.append(new_col)
        self.pivot_cols.sort()
        return True


def representative_rows(
    rows: Sequence[Row],
    k: int,
    b: int,
    prime: int = MERSENNE_61,
    use_hash: bool = False,
    salt_src: bytes = b"esorics2027-src!",
    salt_key: bytes = b"esorics2027-key!",
) -> Tuple[Row, ...]:
    """Method 2: Streaming single-pass F_p linear basis backup selector.

    Guarantees:
      1. |C_b(H)| <= k(b+1) (tight bound independent of total sources M and total keys T).
      2. For all D with |D| <= b: select(C_b(H), k, D) == select(H, k, D).
      3. Zero O(M+T) mapping dictionary when using fixed-bit integer IDs or keyed hash into F_p.
    """
    if k <= 0 or not rows:
        return ()
    dim = k * (b + 1)
    basis = FpIncrementalBasis(dim=dim, prime=prime)
    kept: List[Row] = []
    for row in rows:
        if basis.rank >= dim:
            break
        s_fp = _map_to_fp(row[0], prime, salt_src, use_hash)
        t_fp = _map_to_fp(row[1], prime, salt_key, use_hash)
        vec = _vandermonde_vector_fp(s_fp, t_fp, k, b, prime)
        if basis.try_insert(vec):
            kept.append(row)
    return tuple(kept)


@dataclass(frozen=True)
class PrioritizedRecord:
    """Record equipped with an arbitrary static priority key (smaller priority_key = higher priority)."""

    priority_key: Tuple
    source: Hashable
    key: Hashable
    payload: object

    def as_row(self) -> Row:
        return (self.source, self.key, self.payload)


class MergeableLinearBasisSketch:
    """Mergeable F_p Linear-Basis Sketch supporting arbitrary static priority orders & dynamic revocation.

    Supports:
    - Arbitrary priority orders: FIFO (timestamp ASC), LIFO/Recency (-timestamp), Salience (-score, timestamp).
    - Out-of-order streaming ingestion with staging buffer of size <= D = k(b+1) (total buffer <= 2k(b+1)),
      giving amortized O(k^2 (b+1)^2) field operations per record.
    - Distributed shard merging: merge(sketch1, sketch2) preserves exact (k, b)-recovery.
    - Dynamic interleaved revocations: revoke(sources) purges sources from both compacted & staging buffers
      and decrements remaining budget b_rem <- b_rem - |new_revoked|.
    """

    def __init__(
        self,
        k: int,
        b: int,
        prime: int = MERSENNE_61,
        use_hash: bool = False,
        staging_limit: Optional[int] = None,
    ) -> None:
        self.k = k
        self.initial_b = b
        self.remaining_b = b
        self.prime = prime
        self.use_hash = use_hash
        self.dim = k * (b + 1)
        self.staging_limit = staging_limit if staging_limit is not None else max(1, self.dim)
        self.compacted: List[PrioritizedRecord] = []
        self.staging: List[PrioritizedRecord] = []
        self.revoked: Set[Hashable] = set()
        self.compaction_count: int = 0
        self.total_ingested: int = 0

    @property
    def stored_count(self) -> int:
        return len(self.compacted) + len(self.staging)

    def ingest(self, record: PrioritizedRecord) -> None:
        """Ingest a record arriving in arbitrary order relative to priority_key."""
        self.total_ingested += 1
        if record.source in self.revoked:
            return
        self.staging.append(record)
        if len(self.staging) >= self.staging_limit:
            self.compact()

    def compact(self) -> None:
        """Merge staging into compacted in priority order and compress to <= k(remaining_b + 1)."""
        if not self.staging:
            return
        merged = sorted(self.compacted + self.staging, key=lambda r: r.priority_key)
        self.staging.clear()
        self.compaction_count += 1
        if self.remaining_b < 0:
            # Budget exhausted: retain top-k active records only (explicit degradation)
            kept_rows = select([r.as_row() for r in merged], self.k, self.revoked)
            kept_set = set(kept_rows)
            self.compacted = [r for r in merged if r.as_row() in kept_set]
            return
        dim = self.k * (self.remaining_b + 1)
        basis = FpIncrementalBasis(dim=dim, prime=self.prime)
        new_compacted: List[PrioritizedRecord] = []
        for rec in merged:
            if rec.source in self.revoked:
                continue
            if basis.rank >= dim:
                break
            s_fp = _map_to_fp(rec.source, self.prime, b"esorics2027-src!", self.use_hash)
            t_fp = _map_to_fp(rec.key, self.prime, b"esorics2027-key!", self.use_hash)
            vec = _vandermonde_vector_fp(s_fp, t_fp, self.k, self.remaining_b, self.prime)
            if basis.try_insert(vec):
                new_compacted.append(rec)
        self.compacted = new_compacted

    def revoke(self, sources: Iterable[Hashable]) -> bool:
        """Revoke one or more sources. Returns True if within exact budget, False if budget exceeded."""
        new_rev = set(sources) - self.revoked
        if not new_rev:
            return self.remaining_b >= 0
        self.revoked |= new_rev
        self.remaining_b -= len(new_rev)
        self.compacted = [r for r in self.compacted if r.source not in self.revoked]
        self.staging = [r for r in self.staging if r.source not in self.revoked]
        return self.remaining_b >= 0

    def active_view(self, extra_revoked: Optional[Set[Hashable]] = None) -> Tuple[Row, ...]:
        """Compute current active top-k view V_k without modifying internal state."""
        rev = self.revoked | (extra_revoked or set())
        merged = sorted(self.compacted + self.staging, key=lambda r: r.priority_key)
        return select([r.as_row() for r in merged], self.k, rev)

    @classmethod
    def merge(
        cls,
        left: "MergeableLinearBasisSketch",
        right: "MergeableLinearBasisSketch",
    ) -> "MergeableLinearBasisSketch":
        """Distributed shard merge: C_b(C_b(H_1) (+) C_b(H_2))."""
        assert left.k == right.k and left.prime == right.prime
        b_eff = min(left.remaining_b, right.remaining_b)
        out = cls(k=left.k, b=max(0, b_eff), prime=left.prime, use_hash=(left.use_hash or right.use_hash))
        out.revoked = left.revoked | right.revoked
        out.remaining_b = b_eff
        out.compacted = [r for r in (left.compacted + left.staging) if r.source not in out.revoked]
        out.staging = [r for r in (right.compacted + right.staging) if r.source not in out.revoked]
        out.compact()
        return out


# =============================================================================
# Comprehensive Verification Suite
# =============================================================================


def _all_revocation_sets(sources: Set[Hashable], b: int) -> List[Set[Hashable]]:
    src_list = sorted(sources, key=str)
    out: List[Set[Hashable]] = []
    for r in range(0, min(b, len(src_list)) + 1):
        for comb in itertools.combinations(src_list, r):
            out.append(set(comb))
    return out


def verify_section_1_examples() -> None:
    """Verify Section 1.1 (dedup missingness + order negative control) and Section 1.2 (write truncation)."""
    # 1.1: Dedup missingness when private arrives first, disappears when public arrives first
    public_catalog = ((1, 0, "Public-A"), (1, 1, "Public-B"))
    views_private_first = {}
    views_public_first = {}
    for secret_key in (0, 1):
        # Simulate naive dedup without multi-provenance: first-seen key wins and subsequent duplicates are dropped
        h_priv_first = ((0, secret_key, "Private"),) + public_catalog
        dedup_stored_pf = select(h_priv_first, k=10)  # dedup without capacity truncation
        views_private_first[secret_key] = select(dedup_stored_pf, k=10, revoked={0})

        h_pub_first = public_catalog + ((0, secret_key, "Private"),)
        dedup_stored_pbf = select(h_pub_first, k=10)
        views_public_first[secret_key] = select(dedup_stored_pbf, k=10, revoked={0})

    # Private first -> distinguishable negative hole!
    assert views_private_first[0] == ((1, 1, "Public-B"),)
    assert views_private_first[1] == ((1, 0, "Public-A"),)
    assert views_private_first[0] != views_private_first[1]
    # Negative control (public first) -> identical!
    assert views_public_first[0] == public_catalog
    assert views_public_first[1] == public_catalog

    # 1.2: Appendix snippet — exact verification that active-view multi-provenance FAILS under write truncation
    public = ((1, 1, "乙"), (1, 2, "丙"), (1, 0, "甲"))
    for secret in (0, 2):
        rows = ((0, secret, "私有"),) + public
        keys = {r[1] for r in select(rows, 2)}
        visible_keys_only = tuple(r for r in rows if r[1] in keys)
        baseline = select(visible_keys_only, 2, {0})
        reference = select(rows, 2, {0})
        assert (baseline != reference) == (secret == 0)
        for method in (winner_union, representative_rows):
            assert select(method(rows, 2, 1), 2, {0}) == reference
    print("[PASS] Section 1.1 & 1.2 counterexamples + arrival-order negative control")


def verify_exhaustive_small() -> int:
    """Reproduce Section 5 exhaustive check: 5 records, 3 sources, 2 keys, k,b in {1,2}."""
    pairs = list(itertools.product(range(3), range(2)))  # 6 possible (source, key)
    configs = 0
    checks = 0
    all_sources = {0, 1, 2}
    for seq in itertools.product(pairs, repeat=5):  # 6^5 = 7,776 sequences
        rows = tuple((s, t, f"r{idx}") for idx, (s, t) in enumerate(seq))
        for k in (1, 2):
            for b in (1, 2):
                configs += 1
                wu = winner_union(rows, k, b)
                rep = representative_rows(rows, k, b)
                assert len(rep) <= k * (b + 1)
                assert len(wu) <= k * (b + 1)
                for D in _all_revocation_sets(all_sources, b):
                    checks += 1
                    ref = select(rows, k, D)
                    assert select(wu, k, D) == ref
                    assert select(rep, k, D) == ref
    assert configs == 31104
    assert checks == 171072
    print(f"[PASS] Exhaustive small model: {configs:,} configs, {checks:,} checks (100% exact)")
    return checks


def verify_seeded_random(seed: int = 20261220, num_configs: int = 400) -> int:
    """Reproduce Section 5 seeded random verification + string-key zero-dictionary hash mode."""
    rng = random.Random(seed)
    checks = 0
    for cfg_idx in range(num_configs):
        n_rows = rng.randint(5, 30)
        n_sources = rng.randint(2, 8)
        n_keys = rng.randint(2, 10)
        k = rng.randint(1, 5)
        b = rng.randint(1, 3)
        use_str = (cfg_idx % 2 == 1)
        rows = tuple(
            (
                f"src_{rng.randrange(n_sources)}" if use_str else rng.randrange(n_sources),
                f"CVE-2026-{rng.randrange(n_keys):04d}" if use_str else rng.randrange(n_keys),
                f"p{i}",
            )
            for i in range(n_rows)
        )
        sources = {r[0] for r in rows}
        wu = winner_union(rows, k, b)
        rep = representative_rows(rows, k, b, prime=MERSENNE_127 if use_str else MERSENNE_61, use_hash=use_str)
        assert len(rep) <= k * (b + 1)
        assert len(wu) <= k * (b + 1)
        for D in _all_revocation_sets(sources, b):
            checks += 1
            ref = select(rows, k, D)
            assert select(wu, k, D) == ref
            assert select(rep, k, D) == ref
    print(f"[PASS] Seeded random (seed={seed}, int + string-hash modes): {num_configs} configs, {checks:,} checks")
    return checks


def verify_tightness_worst_case() -> None:
    """Verify exact tightness |C_b(H)| == k(b+1) for (1,1), (2,1), (4,3), (8,4), (20,3)."""
    for k, b in [(1, 1), (2, 1), (4, 3), (8, 4), (20, 3)]:
        # b+1 sources each provide the exact same k keys -> every single record is strictly needed
        rows = tuple((s, t, f"s{s}_t{t}") for s in range(b + 1) for t in range(k))
        rep = representative_rows(rows, k, b)
        assert len(rep) == k * (b + 1), f"Expected {k*(b+1)}, got {len(rep)}"
        # Verify exact recovery for sample revocation subsets (all subsets for small b)
        if b <= 4:
            for D in _all_revocation_sets(set(range(b + 1)), b):
                assert select(rep, k, D) == select(rows, k, D)
        if k <= 4 and b <= 3:
            wu = winner_union(rows, k, b)
            assert len(wu) == k * (b + 1)
    print("[PASS] Tightness worst-case bound k(b+1) verified for (1,1), (2,1), (4,3), (8,4), (20,3)")


def verify_mergeable_and_dynamic_interleaved(seed: int = 20270420) -> int:
    """Verify Theorem 3: Mergeable Sketch across FIFO/LIFO/Salience, distributed merge, & dynamic write/revoke."""
    rng = random.Random(seed)
    checks = 0

    # Part A: Out-of-order streaming & 3-way distributed shard merge across FIFO, LIFO, Salience
    for mode in ("FIFO", "LIFO", "SALIENCE"):
        for trial in range(120):
            k = rng.randint(1, 6)
            b = rng.randint(1, 3)
            n_rows = rng.randint(15, 60)
            n_sources = rng.randint(3, 9)
            n_keys = rng.randint(3, 12)

            records: List[PrioritizedRecord] = []
            for ts in range(n_rows):
                src = f"user_{rng.randrange(n_sources)}"
                key = f"CVE-{rng.randrange(n_keys):03d}"
                salience = rng.randint(1, 100)
                if mode == "FIFO":
                    pkey = (ts,)
                elif mode == "LIFO":
                    pkey = (-ts,)
                else:
                    pkey = (-salience, ts)
                records.append(PrioritizedRecord(pkey, src, key, f"val_{ts}"))

            # Ground-truth sorted stream
            truth_sorted = [r.as_row() for r in sorted(records, key=lambda r: r.priority_key)]

            # 1) Single sketch ingesting in RANDOM arrival order (out-of-order!)
            shuffled = list(records)
            rng.shuffle(shuffled)
            sketch = MergeableLinearBasisSketch(k=k, b=b, prime=MERSENNE_61, use_hash=True)
            for rec in shuffled:
                sketch.ingest(rec)
                assert sketch.stored_count <= 2 * k * (b + 1)

            # 2) Distributed 3-shard parallel ingestion + tree merge
            shards = [
                MergeableLinearBasisSketch(k=k, b=b, prime=MERSENNE_61, use_hash=True)
                for _ in range(3)
            ]
            for idx, rec in enumerate(shuffled):
                shards[idx % 3].ingest(rec)
            merged_sketch = MergeableLinearBasisSketch.merge(
                MergeableLinearBasisSketch.merge(shards[0], shards[1]),
                shards[2],
            )
            assert merged_sketch.stored_count <= k * (b + 1)

            sources = {r.source for r in records}
            rev_sets = _all_revocation_sets(sources, b)
            # Sample if huge, else check all
            if len(rev_sets) > 64:
                rev_sets = rng.sample(rev_sets, 64)
            for D in rev_sets:
                checks += 1
                ref = select(truth_sorted, k, D)
                assert sketch.active_view(D) == ref
                assert merged_sketch.active_view(D) == ref

    # Part B: Dynamic interleaved write -> revoke -> write -> revoke -> write -> final revoke (total <= b)
    for trial in range(150):
        k = rng.randint(2, 6)
        b = rng.randint(2, 4)
        n_sources = rng.randint(b + 2, b + 7)
        n_keys = rng.randint(k + 2, k + 10)

        sketch = MergeableLinearBasisSketch(k=k, b=b, prime=MERSENNE_61, use_hash=True)
        full_history: List[PrioritizedRecord] = []
        revoked_so_far: Set[str] = set()
        ts = 0

        # Run b+1 epochs of writes interleaved with b single-source revocations
        for epoch in range(b + 1):
            batch_sz = rng.randint(5, 20)
            for _ in range(batch_sz):
                src = f"src_{rng.randrange(n_sources)}"
                key = f"key_{rng.randrange(n_keys)}"
                score = rng.randint(0, 50)
                rec = PrioritizedRecord((-score, ts), src, key, f"e{epoch}_t{ts}")
                ts += 1
                if src not in revoked_so_far:
                    full_history.append(rec)
                sketch.ingest(rec)
                assert sketch.stored_count <= 2 * k * (b + 1)

            # Check active view matches counterfactual full history after each epoch
            truth_now = [r.as_row() for r in sorted(full_history, key=lambda r: r.priority_key)]
            checks += 1
            assert sketch.active_view() == select(truth_now, k, revoked_so_far)

            if epoch < b:
                active_srcs = [f"src_{i}" for i in range(n_sources) if f"src_{i}" not in revoked_so_far]
                victim = rng.choice(active_srcs)
                revoked_so_far.add(victim)
                ok = sketch.revoke([victim])
                assert ok is True
                checks += 1
                assert sketch.active_view() == select(truth_now, k, revoked_so_far)

    print(f"[PASS] Mergeable Sketch (FIFO/LIFO/Salience + 3-shard merge) & Dynamic Interleaved Write/Revoke: {checks:,} checks")
    return checks


def verify_float64_failure_vs_fp_success() -> None:
    """Demonstrate why real/float64 Vandermonde fails at moderate (k=20, b=2) while F_p is 100% exact."""
    try:
        import numpy as np
    except ImportError:
        print("[SKIP] numpy not installed; skipping float64 ill-conditioning demo")
        return

    k, b = 20, 2
    dim = k * (b + 1)
    # Tight worst-case instance with 3 sources and 20 keys (all 60 records must be linearly independent!)
    rows = tuple((s + 1, t + 1, f"s{s}_t{t}") for s in range(b + 1) for t in range(k))

    # Build real float64 Vandermonde matrix
    mat = np.zeros((len(rows), dim), dtype=np.float64)
    for r_idx, (s, t, _) in enumerate(rows):
        col = 0
        for i in range(b + 1):
            for j in range(k):
                mat[r_idx, col] = (float(s) ** i) * (float(t) ** j)
                col += 1
    float_rank = int(np.linalg.matrix_rank(mat))
    fp_kept = representative_rows(rows, k, b, prime=MERSENNE_61)
    assert len(fp_kept) == dim
    assert float_rank < dim, "Expected float64 Vandermonde rank deficiency due to ill-conditioning"
    print(
        f"[PASS] Numerical stability check (k={k}, b={b}, true rank={dim}): "
        f"float64 rank collapsed to {float_rank}/{dim} (FAIL!), F_p rank = {len(fp_kept)}/{dim} (EXACT!)"
    )


def main() -> None:
    print("=" * 78)
    print("ESORICS 2027 Prototype Verification Suite (F_p Linear Basis + Mergeable Sketch)")
    print("=" * 78)
    verify_section_1_examples()
    c1 = verify_exhaustive_small()
    c2 = verify_seeded_random(seed=20261220, num_configs=400)
    verify_tightness_worst_case()
    c3 = verify_mergeable_and_dynamic_interleaved()
    verify_float64_failure_vs_fp_success()
    print("-" * 78)
    print(f"ALL CHECKS PASSED! Total counterfactual assertions verified: {c1 + c2 + c3:,}")


if __name__ == "__main__":
    main()
