"""Automated pytest suite for Phase 0 prototype & C++17 F_p accelerated kernel."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype"))

from fp_basis_fast import FastFpIncrementalBasis, get_lib, representative_rows_fast
from memory_revocation_check import (
    MERSENNE_61,
    MERSENNE_127,
    MergeableLinearBasisSketch,
    PrioritizedRecord,
    representative_rows,
    select,
    winner_union,
)


def test_section_1_2_appendix_verbatim() -> None:
    public = ((1, 1, "乙"), (1, 2, "丙"), (1, 0, "甲"))
    for secret in (0, 2):
        rows = ((0, secret, "私有"),) + public
        keys = {r[1] for r in select(rows, 2)}
        visible_keys_only = tuple(r for r in rows if r[1] in keys)
        baseline = select(visible_keys_only, 2, {0})
        reference = select(rows, 2, {0})
        assert (baseline != reference) == (secret == 0)
        for method in (winner_union, representative_rows, representative_rows_fast):
            assert select(method(rows, 2, 1), 2, {0}) == reference


@pytest.mark.parametrize("k,b", [(1, 1), (2, 1), (4, 3), (8, 4), (15, 2)])
def test_tight_worst_case_bound(k: int, b: int) -> None:
    rows = tuple((s, t, f"s{s}_t{t}") for s in range(b + 1) for t in range(k))
    py_rep = representative_rows(rows, k, b, prime=MERSENNE_61)
    cpp_rep = representative_rows_fast(rows, k, b)
    assert len(py_rep) == k * (b + 1)
    assert cpp_rep == py_rep


def test_cpp_matches_python_int_and_hash() -> None:
    assert get_lib().fp_get_prime() == MERSENNE_61
    rng = random.Random(20261224)
    for trial in range(50):
        k = rng.randint(1, 10)
        b = rng.randint(1, 3)
        use_hash = (trial % 2 == 1)
        rows = tuple(
            (
                f"user_{rng.randrange(12)}" if use_hash else rng.randrange(12),
                f"CVE-{rng.randrange(20)}" if use_hash else rng.randrange(20),
                i,
            )
            for i in range(60)
        )
        assert representative_rows_fast(rows, k, b, use_hash=use_hash) == representative_rows(
            rows, k, b, prime=MERSENNE_61, use_hash=use_hash
        )


def test_p127_cryptographic_hash_mode() -> None:
    rng = random.Random(99)
    rows = tuple((f"tenant_{rng.randrange(8)}", f"doc_{rng.randrange(15)}", i) for i in range(80))
    rep = representative_rows(rows, k=4, b=2, prime=MERSENNE_127, use_hash=True)
    assert len(rep) <= 4 * (2 + 1)
    for s1 in range(8):
        for s2 in range(s1 + 1, 8):
            D = {f"tenant_{s1}", f"tenant_{s2}"}
            assert select(rep, 4, D) == select(rows, 4, D)


@pytest.mark.parametrize("mode", ["FIFO", "LIFO", "SALIENCE"])
def test_mergeable_sketch_out_of_order_and_sharded(mode: str) -> None:
    rng = random.Random(hash(mode) & 0xFFFF)
    k, b = 4, 2
    records = []
    for ts in range(45):
        src = f"s{rng.randrange(7)}"
        key = f"k{rng.randrange(10)}"
        score = rng.randint(1, 100)
        pkey = (ts,) if mode == "FIFO" else ((-ts,) if mode == "LIFO" else (-score, ts))
        records.append(PrioritizedRecord(pkey, src, key, f"v{ts}"))

    truth = [r.as_row() for r in sorted(records, key=lambda r: r.priority_key)]
    shuffled = list(records)
    rng.shuffle(shuffled)

    s_all = MergeableLinearBasisSketch(k=k, b=b, prime=MERSENNE_61, use_hash=True)
    s1 = MergeableLinearBasisSketch(k=k, b=b, prime=MERSENNE_61, use_hash=True)
    s2 = MergeableLinearBasisSketch(k=k, b=b, prime=MERSENNE_61, use_hash=True)
    for idx, rec in enumerate(shuffled):
        s_all.ingest(rec)
        (s1 if idx % 2 == 0 else s2).ingest(rec)
        assert s_all.stored_count <= 2 * k * (b + 1)

    merged = MergeableLinearBasisSketch.merge(s1, s2)
    assert merged.stored_count <= k * (b + 1)

    for a in range(7):
        for c in range(a + 1, 7):
            D = {f"s{a}", f"s{c}"}
            ref = select(truth, k, D)
            assert s_all.active_view(D) == ref
            assert merged.active_view(D) == ref


def test_dynamic_interleaved_budget_exhaustion() -> None:
    sketch = MergeableLinearBasisSketch(k=2, b=1, prime=MERSENNE_61, use_hash=True)
    for idx, (s, key) in enumerate([("u0", "A"), ("u1", "B"), ("u1", "C"), ("u2", "A")]):
        sketch.ingest(PrioritizedRecord((idx,), s, key, f"{s}:{key}"))
    assert sketch.revoke(["u0"]) is True  # within budget b=1
    assert [r[1] for r in sketch.active_view()] == ["B", "C"]
    # Second revocation exceeds b=1 -> returns False (explicit degradation signal) while still purging u1!
    assert sketch.revoke(["u1"]) is False
    assert all(r[0] != "u1" for r in sketch.active_view())


def test_fast_incremental_basis_rank_and_reset() -> None:
    basis = FastFpIncrementalBasis(k=5, b=2)
    assert basis.rank == 0
    for s in range(3):
        for t in range(5):
            assert basis.try_insert_fp(s + 1, t + 1) is True
    assert basis.rank == 15
    assert basis.try_insert_fp(99, 99) is False
    basis.reset()
    assert basis.rank == 0
