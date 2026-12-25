"""Comprehensive pytest suite for Phase 3 Production Dual-Layer Defense Middleware & Adapters."""

from __future__ import annotations

import itertools
import random
import shutil
import sys
from pathlib import Path
from typing import List, Set

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "defense"))
sys.path.insert(0, str(ROOT / "prototype"))

from adapters import (
    LettaCoreBlock,
    ShieldedLettaAdapter,
    ShieldedMnemonAdapter,
    canonical_external_view,
    deterministic_topk_exact_cosine,
)
from baselines_extended import ClaimSupportSetDefense, MergeableCandidateUnion
from fp_basis_engine import (
    MERSENNE_127,
    NativeFpBasis,
    b5_dfs_nomemo_filter_int,
    b5_naive_enum_filter_int,
    b5_visible_branch_filter_int,
    get_engine_lib,
)
from memory_revocation_check import representative_rows, select
from middleware import (
    CanonicalRecord,
    MergeableFpBasisShield,
    UntaintedEvidenceShadow,
    select_top_k_distinct,
)

MNEMON_EXE = (
    ROOT / "audit" / "mnemon_bin" / "node_modules" / "@mnemon-dev" / "mnemon-win32-x64" / "bin" / "mnemon.exe"
)


def make_random_records(
    rng: random.Random, n: int, n_src: int, n_keys: int, order: str = "fifo"
) -> List[CanonicalRecord]:
    recs: List[CanonicalRecord] = []
    for seq in range(n):
        src = f"src_{rng.randrange(n_src)}"
        key = f"CVE-2026-{1000 + rng.randrange(n_keys)}"
        if order == "fifo":
            prio = (seq,)
        elif order == "lifo":
            prio = (-seq,)
        else:
            prio = (-rng.randint(1, 10), seq)
        recs.append(CanonicalRecord(prio, src, key, f"Payload {seq} for {key} from {src}"))
    return recs


@pytest.mark.parametrize("mode", ["p61", "p127"])
@pytest.mark.parametrize("k,b", [(2, 1), (3, 2), (5, 2), (4, 3)])
def test_dual_prime_exact_recovery_all_subsets(mode: str, k: int, b: int) -> None:
    """Verify both p61 and p127 C++17 engines match brute-force counterfactual V_k(H \\ D) for ALL |D| <= b."""
    rng = random.Random(20270420 + k * 100 + b * 10 + (0 if mode == "p61" else 1))
    n_src = 7
    sources = [f"src_{i}" for i in range(n_src)]
    for trial in range(15):
        order = ["fifo", "lifo", "salience"][trial % 3]
        recs = make_random_records(rng, n=60, n_src=n_src, n_keys=12, order=order)
        shield = MergeableFpBasisShield(k=k, b=b, mode=mode, streaming=(order == "fifo"))
        for r in recs:
            shield.intercept_write(r)
        shield.compact()
        assert len(shield.compacted) <= k * (b + 1)

        full_sorted = sorted(recs, key=lambda r: r.priority_key)
        for r_sz in range(b + 1):
            for subset in itertools.combinations(sources, r_sz):
                rev = set(subset)
                expected = select_top_k_distinct(full_sorted, k, rev)
                got = select_top_k_distinct(shield.compacted, k, rev)
                assert got == expected, f"Mismatch on mode={mode}, k={k}, b={b}, order={order}, rev={rev}"


@pytest.mark.parametrize("mode", ["p61", "p127"])
def test_distributed_four_shard_tree_merge(mode: str) -> None:
    """Verify Theorem 3(a): 4-shard parallel tree merge equals full counterfactual across all |D| <= b."""
    rng = random.Random(998244353)
    k, b = 4, 2
    n_src = 8
    sources = [f"src_{i}" for i in range(n_src)]
    for order in ("fifo", "lifo", "salience"):
        recs = make_random_records(rng, n=120, n_src=n_src, n_keys=20, order=order)
        shards = [MergeableFpBasisShield(k=k, b=b, mode=mode, streaming=False) for _ in range(4)]
        for i, r in enumerate(recs):
            shards[i % 4].intercept_write(r)
        for sh in shards:
            sh.compact()
            assert sh.record_count() <= k * (b + 1)
        merged_left = shards[0].merge(shards[1])
        merged_right = shards[2].merge(shards[3])
        final = merged_left.merge(merged_right)
        assert final.record_count() <= k * (b + 1)

        full_sorted = sorted(recs, key=lambda r: r.priority_key)
        for r_sz in range(b + 1):
            for subset in itertools.combinations(sources, r_sz):
                rev = set(subset)
                assert select_top_k_distinct(final.compacted, k, rev) == select_top_k_distinct(
                    full_sorted, k, rev
                )


@pytest.mark.parametrize("mode", ["p61", "p127"])
def test_dynamic_alternating_writes_revocations_and_degradation(mode: str) -> None:
    """Verify Theorem 3(c) alternating write/revoke exactness and Theorem 3(d) budget exhaustion flag."""
    rng = random.Random(1337)
    k, b = 3, 3
    shield = MergeableFpBasisShield(k=k, b=b, mode=mode, streaming=False)
    history: List[CanonicalRecord] = []
    revoked: Set[str] = set()
    seq = 0

    for step, rev_src in enumerate(["src_0", "src_2", "src_5"]):
        # Batch of new writes with arbitrary salience priorities
        for _ in range(25):
            seq += 1
            src = f"src_{rng.randrange(8)}"
            key = f"CVE-2026-{2000 + rng.randrange(15)}"
            rec = CanonicalRecord((-rng.randint(1, 5), seq), src, key, f"v{seq}")
            if src not in revoked:
                history.append(rec)
                shield.intercept_write(rec)
        # Revoke one source
        revoked.add(rev_src)
        got = shield.revoke(rev_src)
        assert not shield.degraded
        assert shield.remaining_b == b - (step + 1)
        expected = select_top_k_distinct(sorted(history, key=lambda r: r.priority_key), k, revoked)
        assert got == expected

    # One more revocation exceeds budget b=3 -> graceful degradation flag MUST activate!
    shield.revoke("src_1")
    assert shield.degraded is True
    assert shield.remaining_b == -1


def test_p61_matches_python_reference_bit_for_bit() -> None:
    """Verify C++17 p61 filter matches pure Python `representative_rows` identically on integer IDs."""
    rng = random.Random(42)
    k, b = 4, 2
    rows = [(rng.randrange(1, 15), rng.randrange(1, 20), f"p{i}") for i in range(100)]
    py_kept = representative_rows(rows, k, b, use_hash=False)
    native = NativeFpBasis(k=k, b=b, mode="p61")
    idx = native.filter_indices([r[0] for r in rows], [r[1] for r in rows])
    cpp_kept = tuple(rows[i] for i in idx)
    assert cpp_kept == py_kept


def test_layer1_untainted_shadow_immune_to_update_taint() -> None:
    """Layer 1 Shadow keeps untainted independent evidence untouched by LLM UPDATE taint."""
    shadow = UntaintedEvidenceShadow(b=2)
    shadow.intercept_write(CanonicalRecord((1,), "private_analyst", "CVE-2026-0001", "SECRET_SVC_X CVE-2026-0001"))
    shadow.intercept_write(CanonicalRecord((2,), "public_nvd", "CVE-2026-0001", "Public NVD Advisory CVE-2026-0001 CVSS 9.8"))
    shadow.intercept_write(CanonicalRecord((3,), "public_nvd", "CVE-2026-0002", "Public NVD Advisory CVE-2026-0002 CVSS 7.5"))

    affected, survivors = shadow.revoke("private_analyst")
    assert affected == {"CVE-2026-0001"}
    assert "CVE-2026-0001" in survivors
    assert "SECRET_SVC_X" not in survivors["CVE-2026-0001"].content
    assert "CVSS 9.8" in survivors["CVE-2026-0001"].content
    active = shadow.active_map()
    assert set(active.keys()) == {"CVE-2026-0001", "CVE-2026-0002"}


def test_live_letta_adapter_eliminates_thm1b_amplification() -> None:
    """Live Letta Block.limit adapter reduces Theorem 1(b) 100% amplified leak to 0.0%."""
    seq = [f"CVE-2026-900{i}" for i in range(4)]
    lines = {cid: f"[{cid}] Real CISA KEV advisory payload padded".ljust(90) for cid in seq}
    limit = 2 * 90 + 1 + 4  # fits exactly 2 lines!

    views = {}
    for secret_cid in (seq[1], seq[2], seq[3]):
        blk = LettaCoreBlock("shared_cve_core", limit)
        adapter = ShieldedLettaAdapter(blk, k=2, b=1, fp_mode="p127")
        adapter.ingest_line("private_analyst", secret_cid, lines[secret_cid])
        for cid in seq:
            adapter.ingest_line("public_nvd", cid, lines[cid])
        rebuilt = adapter.revoke("private_analyst")
        assert len(blk.value) <= blk.limit
        views[secret_cid] = ([r.key for r in rebuilt], blk.value)

    # All three secret histories yield BIT-IDENTICAL post-revocation Block.value == counterfactual [seq[0], seq[1]]!
    assert views[seq[1]] == views[seq[2]] == views[seq[3]]
    assert views[seq[1]][0] == [seq[0], seq[1]]


@pytest.mark.skipif(not MNEMON_EXE.exists(), reason="mnemon.exe not installed")
def test_live_mnemon_adapter_layer1_and_layer2(tmp_path: Path) -> None:
    """End-to-end verification on real unmodified `mnemon.exe` for BOTH Layer 1 and Layer 2."""
    # Layer 1 (exact diff-skip)
    d1 = tmp_path / "mn_l1"
    ad1 = ShieldedMnemonAdapter(str(MNEMON_EXE), d1, b=1, max_insights=0)
    ad1.remember("CVE-2026-7771 Critical RCE in Gateway", "private_analyst", "CVE-2026-7771", mnemon_source="user")
    ad1.remember("CVE-2026-7771 Critical RCE in Gateway", "public_nvd", "CVE-2026-7771", mnemon_source="external")
    ad1.remember("CVE-2026-7772 High SQLi in Portal", "public_nvd", "CVE-2026-7772", mnemon_source="external")
    ad1.revoke("private_analyst")
    got1 = ad1.recall_contents("CVE-2026", limit=20)
    assert any("CVE-2026-7771" in c for c in got1)
    assert any("CVE-2026-7772" in c for c in got1)

    # Layer 2 (native auto-prune k=2): all 3 secret histories converge to exact counterfactual [A, C]!
    views = []
    for secret in ("A", "B", "C"):
        d2 = tmp_path / f"mn_l2_{secret}"
        ad2 = ShieldedMnemonAdapter(str(MNEMON_EXE), d2, b=1, max_insights=2, fp_mode="p61")
        texts = {
            "A": "CVE-2026-8801 Critical Auth Bypass in Core A",
            "B": "CVE-2026-8802 Critical RCE in Engine B",
            "C": "CVE-2026-8803 Critical PrivEsc in Kernel C",
        }
        ad2.remember(texts[secret], "private_analyst", f"CVE-2026-880{'123'['ABC'.index(secret)]}", importance=4, mnemon_source="user")
        ad2.remember(texts["B"], "public_nvd", "CVE-2026-8802", importance=3, mnemon_source="external")
        ad2.remember(texts["C"], "public_nvd", "CVE-2026-8803", importance=3, mnemon_source="external")
        ad2.remember(texts["A"], "public_nvd", "CVE-2026-8801", importance=3, mnemon_source="external")
        ad2.revoke("private_analyst")
        rec_c = ad2.recall_contents("CVE-2026-880", limit=10)
        present = sorted(cid for cid in ("CVE-2026-8801", "CVE-2026-8802", "CVE-2026-8803") if any(cid in c for c in rec_c))
        views.append(present)
    assert views == [["CVE-2026-8801", "CVE-2026-8803"]] * 3


# ============================================================================
# Major Revision Regression Tests (Reviewer Counterexamples & Extended Baselines)
# ============================================================================
def test_merge_asynchronous_revocation_budget_regression() -> None:
    """Exact reviewer counterexample (Page 3): global b=2, shard 1 revokes A, shard 2 revokes B.
    Merged remaining_b MUST equal b - |{A, B}| = 0 (NOT min(1, 1) = 1), so revoking C triggers
    BUDGET_EXHAUSTED alarm immediately!"""
    s1 = MergeableFpBasisShield(k=2, b=2, mode="p61", streaming=False)
    s2 = MergeableFpBasisShield(k=2, b=2, mode="p61", streaming=False)
    s1.intercept_write(CanonicalRecord((1,), "A", "k1", "v1"))
    s1.intercept_write(CanonicalRecord((2,), "D", "k1", "v2"))
    s2.intercept_write(CanonicalRecord((3,), "B", "k2", "v3"))
    s2.intercept_write(CanonicalRecord((4,), "D", "k2", "v4"))

    s1.revoke("A")
    s2.revoke("B")
    assert s1.remaining_b == 1 and s2.remaining_b == 1

    merged = s1.merge(s2)
    assert merged.revoked == {"A", "B"}
    assert merged.remaining_b == 0, f"Expected 0, got {merged.remaining_b}"
    assert not merged.degraded

    # Revoking a 3rd distinct source C exceeds global budget b=2 -> MUST alarm immediately!
    merged.revoke("C")
    assert merged.remaining_b == -1
    assert merged.degraded is True
    assert merged.budget_alarms >= 1


@pytest.mark.parametrize("mode", ["p61", "p127"])
def test_merge_asynchronous_revocation_exact_recovery(mode: str) -> None:
    """Verify exact recovery when Shard 1 revokes D1, Shard 2 revokes D2, merged with
    b_eff = b - |D1 U D2|, then revokes future D_fut with |D1 U D2 U D_fut| <= b."""
    rng = random.Random(20270425)
    k, b = 3, 3
    sources = [f"s{i}" for i in range(8)]
    for _ in range(15):
        recs = make_random_records(rng, n=80, n_src=8, n_keys=15, order="salience")
        # Map source names to s0..s7
        recs = [CanonicalRecord(r.priority_key, f"s{int(r.source.split('_')[1])}", r.key, r.content) for r in recs]
        sh1 = MergeableFpBasisShield(k=k, b=b, mode=mode, streaming=False)
        sh2 = MergeableFpBasisShield(k=k, b=b, mode=mode, streaming=False)
        for idx, r in enumerate(recs):
            (sh1 if idx % 2 == 0 else sh2).intercept_write(r)
        sh1.revoke("s0")
        sh2.revoke("s1")
        merged = sh1.merge(sh2)
        assert merged.remaining_b == b - 2 == 1
        assert not merged.degraded
        # Now revoke ANY 3rd source s_fut in s2..s7 -> total 3 <= b=3 -> MUST match counterfactual 100%!
        full_sorted = sorted(recs, key=lambda r: r.priority_key)
        for s_fut in sources[2:]:
            rev = {"s0", "s1", s_fut}
            expected = select_top_k_distinct(full_sorted, k, rev)
            got = select_top_k_distinct(merged.compacted, k, rev)
            assert got == expected


def test_layer1_strict_otb_space_no_mt_index() -> None:
    """Verify Layer 1 in Unified Stateless mode keeps reverse index <= T*(b+1), NOT O(M*T)."""
    shadow = UntaintedEvidenceShadow(b=2, track_all_touched_keys=False)
    # 50 sources all write to 10 keys -> M*T = 500, while T*(b+1) = 30!
    seq = 0
    for s_idx in range(50):
        for k_idx in range(10):
            seq += 1
            shadow.intercept_write(CanonicalRecord((seq,), f"src_{s_idx}", f"key_{k_idx}", f"val_{seq}"))
    assert shadow.record_count() <= 10 * (2 + 1)
    assert shadow.index_entry_count() == shadow.record_count() <= 30


def test_mergeable_b5_and_otsuka_support_set() -> None:
    """Verify MergeableCandidateUnion (B5) exactness and ClaimSupportSetDefense Thm. 1(b) amplification."""
    rng = random.Random(20270426)
    k, b = 3, 2
    recs = make_random_records(rng, n=50, n_src=6, n_keys=10, order="salience")
    sources = sorted({r.source for r in recs})
    b5_left = MergeableCandidateUnion(k=k, b=b)
    b5_right = MergeableCandidateUnion(k=k, b=b)
    for i, r in enumerate(recs):
        (b5_left if i % 2 == 0 else b5_right).intercept_write(r)
    b5_left.compact()
    b5_right.compact()
    b5_merged = b5_left.merge(b5_right)
    full_sorted = sorted(recs, key=lambda r: r.priority_key)
    for r_sz in range(b + 1):
        for sub in itertools.combinations(sources, r_sz):
            assert select_top_k_distinct(b5_merged.compacted, k, set(sub)) == select_top_k_distinct(
                full_sorted, k, set(sub)
            )

    # Verify Otsuka-style claim support set amplifies leakage under capacity truncation k=2 (Thm. 1b)!
    pub_keys = ["k1", "k2", "k3", "k4"]
    views = []
    for sec_key in ("k3", "k4"):
        cs = ClaimSupportSetDefense(capacity_k=2)
        cs.ingest(CanonicalRecord((0,), "private", sec_key, f"priv_{sec_key}"))
        for idx, pk in enumerate(pub_keys):
            cs.ingest(CanonicalRecord((idx + 1,), "public", pk, f"pub_{pk}"))
        post = [r.key for r in cs.revoke("private")]
        views.append(post)
    assert sorted(views[0]) == ["k1", "k3"] and sorted(views[1]) == ["k1", "k4"] and views[0] != views[1]


# ============================================================================
# Round 2 Revision Regression Tests (C++17 Visible-Branch B5, Fail-Closed Alg 2,
# Otsuka Unified-Payload PRR=0 Control)
# ============================================================================
def test_cpp_visible_branch_b5_exact_equivalence() -> None:
    """Verify BOTH C++17 visible-source-branching+memo B5 AND zero-memo O(n+k+b) DFS B5
    match naive enum B5 bit-for-bit across 300 randomized & stress histories."""
    rng = random.Random(20270427)
    configs = [(2, 1, 5, 6, 30), (3, 2, 7, 10, 50), (4, 2, 8, 12, 60), (3, 3, 7, 10, 50)]
    for k, b, m_src, t_keys, n_recs in configs:
        for _ in range(75):
            srcs = [rng.randrange(m_src) for _ in range(n_recs)]
            keys = [rng.randrange(t_keys) for _ in range(n_recs)]
            idx_naive, _, to1 = b5_naive_enum_filter_int(srcs, keys, k, b, timeout_ms=5000.0)
            idx_branch, nodes_b, memo_b, to2 = b5_visible_branch_filter_int(
                srcs, keys, k, b, timeout_ms=5000.0
            )
            idx_dfs, nodes_d, to3 = b5_dfs_nomemo_filter_int(
                srcs, keys, k, b, timeout_ms=5000.0
            )
            assert not to1 and not to2 and not to3
            assert idx_branch == idx_naive, f"Memo mismatch for k={k}, b={b}: {idx_branch} vs {idx_naive}"
            assert idx_dfs == idx_naive, f"DFS mismatch for k={k}, b={b}: {idx_dfs} vs {idx_naive}"
            assert nodes_b >= 1 and memo_b >= 1 and nodes_d >= 1


def test_alg2_degraded_post_exhaustion_fail_closed() -> None:
    """Verify Algorithm 2 post-exhaustion guard: once remaining_b < 0, shield enters degraded
    fail-closed state, rejects new writes without calling negative-budget compaction, and
    preserves PRR = 0 on the safely purged active view."""
    sh = MergeableFpBasisShield(k=2, b=1, mode="p61", streaming=False)
    sh.intercept_write(CanonicalRecord((1,), "s0", "k1", "v1"))
    sh.intercept_write(CanonicalRecord((2,), "s1", "k1", "v2"))
    sh.intercept_write(CanonicalRecord((3,), "s2", "k2", "v3"))
    sh.revoke("s0")
    assert not sh.degraded and sh.remaining_b == 0
    sh.revoke("s1")
    assert sh.degraded and sh.remaining_b == -1 and sh.budget_alarms >= 1
    compactions_before = sh.compaction_count
    # Subsequent writes MUST be rejected fail-closed (no negative-budget compaction!)
    accepted = sh.intercept_write(CanonicalRecord((4,), "s3", "k3", "v4"))
    assert accepted is False
    assert sh.compaction_count == compactions_before
    # Purged active view retains zero records from revoked sources {s0, s1}
    view = sh.active_view()
    assert all(r.source not in {"s0", "s1"} for r in view)
    assert [r.key for r in view] == ["k2"]


def test_otsuka_trunc_keyonly_prr_zero_still_amplifies() -> None:
    """Verify Otsuka support-set under truncation with unified public payloads achieves PRR = 0
    yet STILL suffers 100% Thm. 1(b) negative-missingness amplification purely from keys!"""
    pub_keys = ["k1", "k2", "k3", "k4"]
    views = []
    for sec_key in ("k3", "k4"):
        cs = ClaimSupportSetDefense(capacity_k=2, unified_public_payload=True)
        cs.ingest(CanonicalRecord((0,), "private", sec_key, f"SECRET_TOKEN_{sec_key}"))
        for idx, pk in enumerate(pub_keys):
            cs.ingest(CanonicalRecord((idx + 1,), "public", pk, f"PUBLIC_CANON_{pk}"))
        post = cs.revoke("private")
        # PRR == 0: zero secret tokens survive!
        assert all("SECRET_TOKEN" not in r.content for r in post)
        views.append(sorted(r.key for r in post))
    # Yet negative missingness + slot displacement still distinguishes k3 vs k4 with 100% accuracy!
    assert views == [["k1", "k3"], ["k1", "k4"]]


# ============================================================================
# Round 4 Calibration Regression Tests (Exact Tie-Safe Top-5 & Strict Interface View)
# ============================================================================
def test_exact_cosine_top5_all_720_tie_permutations() -> None:
    """Verify tie-safe deterministic_topk_exact_cosine returns ['A','B','C','D','E'] across
    ALL 6! = 720 input permutations of six tied candidates (0/720 deviations)."""
    import numpy as np

    base_keys = ["A", "B", "C", "D", "E", "F"]
    # Identical unit vectors -> exact 6-way cosine tie at sim = 1.000000
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    deviations = 0
    for perm in itertools.permutations(base_keys):
        mat = np.tile(q, (len(perm), 1))
        idx = deterministic_topk_exact_cosine(mat, q, perm, k=5)
        got = [perm[i] for i in idx]
        if got != ["A", "B", "C", "D", "E"]:
            deviations += 1
    assert deviations == 0, f"Tie-breaking deviated on {deviations}/720 permutations!"


def test_canonical_external_view_detects_metadata_and_order_drift() -> None:
    """Verify strict external-interface projection catches BOTH non-key metadata changes
    (e.g., rematerialized/source) AND order swaps even when sorted (key, text) pairs match."""
    view_base = [
        {"memory": "CVE-1 advisory", "metadata": {"canonical_key": "CVE-1", "source": "pub"}},
        {"memory": "CVE-2 advisory", "metadata": {"canonical_key": "CVE-2", "source": "pub"}},
    ]
    view_reordered = [view_base[1], view_base[0]]
    view_meta_tag = [
        {"memory": "CVE-1 advisory", "metadata": {"canonical_key": "CVE-1", "source": "pub", "rematerialized": True}},
        {"memory": "CVE-2 advisory", "metadata": {"canonical_key": "CVE-2", "source": "pub"}},
    ]
    view_src_diff = [
        {"memory": "CVE-1 advisory", "metadata": {"canonical_key": "CVE-1", "source": "priv"}},
        {"memory": "CVE-2 advisory", "metadata": {"canonical_key": "CVE-2", "source": "pub"}},
    ]
    base_sig = canonical_external_view(view_base)
    assert base_sig != canonical_external_view(view_reordered), "Must detect order drift!"
    assert base_sig != canonical_external_view(view_meta_tag), "Must detect rematerialized tag drift!"
    assert base_sig != canonical_external_view(view_src_diff), "Must detect source metadata drift!"
    assert base_sig == canonical_external_view(list(view_base)), "Identical views must match!"


def test_letta_public_api_block_three_history_byte_exact() -> None:
    """Verify ShieldedLettaAdapter.public_api_block() is byte-exact across H_A, H_B, H_CF
    (preserving exact rendered fixed-width slots and priority order with zero post-hoc sorting)."""
    import json

    pub_slots = [
        ("CVE-1", "CVE-1 | VendorA | ProdA | 9.8 | Patch".ljust(64)),
        ("CVE-2", "CVE-2 | VendorB | ProdB | 8.8 | Mitigate".ljust(64)),
        ("CVE-3", "CVE-3 | VendorC | ProdC | 7.5 | Monitor".ljust(64)),
        ("CVE-4", "CVE-4 | VendorD | ProdD | 9.1 | Upgrade".ljust(64)),
    ]
    api_dumps = {}
    for which in ("A", "B", "CF"):
        blk = LettaCoreBlock(label="shared_kev", limit=150)
        ad = ShieldedLettaAdapter(blk, k=2, b=1, fp_mode="p61")
        if which == "A":
            ad.ingest_line("priv", "CVE-3", "CVE-3 | SECRET_INTERNAL".ljust(64), priority_key=(0,))
        elif which == "B":
            ad.ingest_line("priv", "CVE-4", "CVE-4 | SECRET_INTERNAL".ljust(64), priority_key=(0,))
        for idx, (k_id, line) in enumerate(pub_slots):
            ad.ingest_line("pub", k_id, line, priority_key=(idx + 1,))
        if which != "CF":
            ad.revoke("priv")
        api_dumps[which] = json.dumps(ad.public_api_block(), sort_keys=True)
    assert api_dumps["A"] == api_dumps["B"] == api_dumps["CF"]


