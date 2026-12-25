"""Extended Baselines for Major Revision:
  1. `MergeableCandidateUnion` (Incremental/Mergeable B5 via Lemma 3: U(H1 (+) H2) = U(U(H1) (+) U(H2)))
  2. `ClaimSupportSetDefense`  (Otsuka et al., arXiv:2612.28144 / SAC 2027 style claim support sets)
"""

from __future__ import annotations

import itertools
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from middleware import CanonicalRecord, select_top_k_distinct


class MergeableCandidateUnion:
    """Incremental/Mergeable B5 Candidate Union exploiting Lemma 3:
        U(H_1 (+) H_2) = U(U(H_1) (+) U(H_2)).

    Exact instance-minimal backup, but compaction/merge enumerates all subsets of active sources
    of size <= b_rem, incurring O(M_active^b * |U|) exponential time complexity in b!
    """

    def __init__(self, k: int, b: int, staging_limit: Optional[int] = None) -> None:
        if k <= 0 or b < 0:
            raise ValueError(f"Invalid (k={k}, b={b})")
        self.k = k
        self.global_b = b
        self.remaining_b = b
        self.revoked: Set[str] = set()
        self.compacted: List[CanonicalRecord] = []
        self.staging: List[CanonicalRecord] = []
        self.staging_limit = staging_limit if staging_limit is not None else max(1, k * (b + 1))
        self.total_subsets_evaluated: int = 0
        self.timed_out: bool = False

    def _compute_union(
        self, sorted_recs: Sequence[CanonicalRecord], b_eff: int, timeout_s: Optional[float] = None
    ) -> List[CanonicalRecord]:
        if b_eff < 0:
            return select_top_k_distinct(sorted_recs, self.k, self.revoked)
        active_sources = sorted({r.source for r in sorted_recs if r.source not in self.revoked})
        id_to_idx = {id(r): idx for idx, r in enumerate(sorted_recs)}
        kept_idx: Set[int] = set()
        t_start = time.perf_counter()

        for r_sz in range(min(b_eff, len(active_sources)) + 1):
            for subset in itertools.combinations(active_sources, r_sz):
                self.total_subsets_evaluated += 1
                if timeout_s is not None and (self.total_subsets_evaluated & 1023) == 0:
                    if (time.perf_counter() - t_start) > timeout_s:
                        self.timed_out = True
                        return list(sorted_recs)
                rev = self.revoked | set(subset)
                for rec in select_top_k_distinct(sorted_recs, self.k, rev):
                    kept_idx.add(id_to_idx[id(rec)])

        return [sorted_recs[i] for i in sorted(kept_idx)]

    def intercept_write(self, rec: CanonicalRecord, timeout_s: Optional[float] = None) -> bool:
        if rec.source in self.revoked:
            return False
        self.staging.append(rec)
        if len(self.staging) >= self.staging_limit:
            self.compact(timeout_s=timeout_s)
        return True

    def compact(self, timeout_s: Optional[float] = None) -> None:
        if not self.staging and not self.compacted:
            return
        merged = sorted(
            (r for r in (self.compacted + self.staging) if r.source not in self.revoked),
            key=lambda r: r.priority_key,
        )
        self.staging.clear()
        self.compacted = self._compute_union(merged, self.remaining_b, timeout_s=timeout_s)

    def merge(
        self, other: "MergeableCandidateUnion", timeout_s: Optional[float] = None
    ) -> "MergeableCandidateUnion":
        combined_rev = self.revoked | other.revoked
        eff_b = self.global_b - len(combined_rev)
        out = MergeableCandidateUnion(self.k, self.global_b, staging_limit=self.staging_limit)
        out.revoked = set(combined_rev)
        out.remaining_b = eff_b
        merged = sorted(
            (
                r
                for r in (self.compacted + self.staging + other.compacted + other.staging)
                if r.source not in combined_rev
            ),
            key=lambda r: r.priority_key,
        )
        out.compacted = out._compute_union(merged, eff_b, timeout_s=timeout_s)
        out.total_subsets_evaluated += self.total_subsets_evaluated + other.total_subsets_evaluated
        out.timed_out = self.timed_out or other.timed_out or out.timed_out
        return out

    def revoke(self, source: str, recompacting: bool = True, timeout_s: Optional[float] = None) -> List[CanonicalRecord]:
        if source not in self.revoked:
            self.revoked.add(source)
            self.remaining_b = self.global_b - len(self.revoked)
        self.compacted = [r for r in self.compacted if r.source not in self.revoked]
        self.staging = [r for r in self.staging if r.source not in self.revoked]
        merged = sorted(self.compacted + self.staging, key=lambda r: r.priority_key)
        self.staging.clear()
        if recompacting:
            self.compacted = self._compute_union(merged, self.remaining_b, timeout_s=timeout_s)
        else:
            self.compacted = merged
        return select_top_k_distinct(self.compacted, self.k, self.revoked)

    def record_count(self) -> int:
        return len(self.compacted) + len(self.staging)

    def serialized_bytes(self) -> int:
        return sum(r.approx_bytes() for r in self.compacted) + sum(
            r.approx_bytes() for r in self.staging
        )

    def total_peak_bytes(self) -> int:
        return self.serialized_bytes()


class ClaimSupportSetDefense:
    """Otsuka et al. (arXiv:2612.28144, SAC 2027) style Claim-Level Support-Set Tracking.

    Tracks explicit supporting source sets per stored claim and prunes support sets on revocation.
    - When `capacity_k is None` (unbounded store): stores all T claims with full support sets
      (space O(T * avg_support)); avoids over-redaction on exact/unfused claims, but still
      suffers positive/negative deadlock when fused claims mix private & public text unless
      untainted per-source payloads are stored separately.
    - When `capacity_k is not None` (write-truncated active view of size k): attaches support sets
      ONLY to claims residing in the active k-slot store -> exhibits Theorem 1(b) Multi-Provenance
      Leakage Amplification when high-priority private writes displace a top-k public claim!
    """

    def __init__(
        self, capacity_k: Optional[int] = None, unified_public_payload: bool = False
    ) -> None:
        self.capacity_k = capacity_k
        self.unified_public_payload = unified_public_payload
        self.revoked: Set[str] = set()
        # key -> (primary_record, support_sources_set, untainted_by_source_optional)
        self._claims: Dict[str, CanonicalRecord] = {}
        self._support_sets: Dict[str, Set[str]] = {}
        self._tainted_keys: Set[str] = set()

    def ingest(self, rec: CanonicalRecord, is_fused_taint: bool = False) -> bool:
        if rec.source in self.revoked:
            return False
        if rec.key in self._claims:
            self._support_sets[rec.key].add(rec.source)
            if self.unified_public_payload and not is_fused_taint:
                # Replace private text with surviving public canonical payload (isolating PRR=0!)
                existing = self._claims[rec.key]
                self._claims[rec.key] = CanonicalRecord(
                    priority_key=existing.priority_key,
                    source=rec.source,
                    key=rec.key,
                    content=rec.content,
                    metadata=rec.metadata,
                )
            if is_fused_taint:
                self._tainted_keys.add(rec.key)
            return True

        # New key: check capacity truncation
        if self.capacity_k is not None and len(self._claims) >= self.capacity_k:
            # Priority-ordered active store: accept only if higher priority than worst active claim
            worst_key = max(self._claims, key=lambda k_id: self._claims[k_id].priority_key)
            if rec.priority_key < self._claims[worst_key].priority_key:
                del self._claims[worst_key]
                del self._support_sets[worst_key]
                self._tainted_keys.discard(worst_key)
            else:
                return False

        self._claims[rec.key] = rec
        self._support_sets[rec.key] = {rec.source}
        if is_fused_taint:
            self._tainted_keys.add(rec.key)
        return True

    def revoke(self, source: str, delete_tainted: bool = True) -> List[CanonicalRecord]:
        self.revoked.add(source)
        for key in list(self._claims.keys()):
            sup = self._support_sets[key]
            was_supported_by_src = source in sup
            sup.discard(source)
            if not sup:
                del self._claims[key]
                del self._support_sets[key]
                self._tainted_keys.discard(key)
            elif was_supported_by_src and (key in self._tainted_keys) and delete_tainted:
                # Fused tainted claim cannot safely survive without leaking private text
                del self._claims[key]
                del self._support_sets[key]
                self._tainted_keys.discard(key)

        out = sorted(self._claims.values(), key=lambda r: r.priority_key)
        return out[: self.capacity_k] if self.capacity_k is not None else out

    def record_count(self) -> int:
        return len(self._claims)

    def total_peak_bytes(self) -> int:
        claim_b = sum(r.approx_bytes() for r in self._claims.values())
        sup_b = sum(sum(len(s.encode("utf-8")) + 8 for s in ss) for ss in self._support_sets.values())
        return claim_b + sup_b
