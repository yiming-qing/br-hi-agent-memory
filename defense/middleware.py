"""Production Dual-Layer Bounded-Revocation Defense Middleware (Post-Revision v2).

Implements the exact two-layer defense hierarchy with all Major Revision fixes:
  - Layer 1 (`UntaintedEvidenceShadow`): Pre-dedup / Pre-UPDATE untainted independent evidence
    shadow for unbounded stores (Mem0, Mnemon default).
    * Under Unified Stateless Representation (`track_all_touched_keys=False`, default),
      normal writes cannot suffer cross-source LLM taint, so Layer 1 indexes ONLY the kept
      <= (b+1) records per key: strict O(T(b+1)) total state (ZERO O(M*T) index!).
    * Legacy `track_all_touched_keys=True` retained strictly for ablation against selective rewrite.
  - Layer 2 (`MergeableFpBasisShield`): C++17 Dual-Prime (p=2^61-1, 2^127-1) Mergeable F_p
    Linear Basis candidate shield for write-time capacity truncation.
    * Fixed cross-shard merge budget accounting (Thm. 3a/c): all shards share global budget `b`,
      so `merge(s1, s2)` computes `D_eff = s1.revoked | s2.revoked` and `b_eff = global_b - |D_eff|`,
      triggering `BUDGET_EXHAUSTED` immediately whenever `b_eff < 0`!
    * Transparent total peak memory accounting: records bytes + F_p basis matrix bytes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from fp_basis_engine import FieldMode, NativeFpBasis

CVE_RE = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)


@dataclass(frozen=True)
class CanonicalRecord:
    """Immutable untainted memory record intercepted prior to dedup/fusion/truncation."""

    priority_key: Tuple
    source: str
    key: str
    content: str
    metadata: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)

    def approx_bytes(self) -> int:
        meta_b = sum(len(k.encode("utf-8")) + len(v.encode("utf-8")) + 4 for k, v in self.metadata)
        return (
            len(self.source.encode("utf-8"))
            + len(self.key.encode("utf-8"))
            + len(self.content.encode("utf-8"))
            + 8 * len(self.priority_key)
            + meta_b
            + 32
        )


def extract_stateless_key(text: str, domain: str = "auto") -> str:
    """Stateless canonical key extractor (depends ONLY on current record text, never history)."""
    if domain in ("auto", "cve"):
        m = CVE_RE.search(text)
        if m:
            return m.group(0).upper()
    if domain in ("auto", "equity"):
        m = re.search(r"\b(EQ-[A-Z0-9]+-Q[1-4]-\d{4})\b", text)
        if m:
            return m.group(1).upper()
    if domain in ("auto", "locomo"):
        m = re.search(r"\b(LOCOMO-\d+)\b", text)
        if m:
            return m.group(1).upper()
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return norm[:128]


def select_top_k_distinct(
    records: Sequence[CanonicalRecord], k: int, revoked: Set[str]
) -> List[CanonicalRecord]:
    """Reference counterfactual selection operator V_k(H \\ D) over priority-sorted records."""
    if k <= 0:
        return []
    out: List[CanonicalRecord] = []
    seen_keys: Set[str] = set()
    for rec in records:
        if rec.source in revoked:
            continue
        if rec.key in seen_keys:
            continue
        seen_keys.add(rec.key)
        out.append(rec)
        if len(out) == k:
            break
    return out


class UntaintedEvidenceShadow:
    """Layer 1 Defense: Pre-dedup / Pre-UPDATE Untainted Independent Evidence Shadow.

    In Unified Stateless mode (`track_all_touched_keys=False`, default), maintains strictly
    <= (b+1) distinct-source untainted records per canonical key and indexes ONLY those kept
    entries -> strict O(T(b+1)) total state (no O(M*T) index).
    """

    def __init__(self, b: int, track_all_touched_keys: bool = False) -> None:
        if b < 0:
            raise ValueError(f"Revocation budget b must be >= 0, got {b}")
        self.b = b
        self.remaining_b = b
        self.revoked: Set[str] = set()
        self.degraded: bool = False
        self.track_all_touched_keys = track_all_touched_keys
        # key -> list[CanonicalRecord] sorted by priority_key, distinct sources, len <= b + 1
        self._buckets: Dict[str, List[CanonicalRecord]] = {}
        # Reverse index:
        #   - when track_all_touched_keys=False: ONLY keys where `source` currently occupies a slot
        #     in `_buckets[key]` -> sum_s len(_source_keys[s]) == record_count() <= T*(b+1)!
        #   - when track_all_touched_keys=True (legacy stateful V3 ablation): all touched keys O(M*T)
        self._source_keys: Dict[str, Set[str]] = {}

    def intercept_write(self, rec: CanonicalRecord) -> bool:
        """Intercept raw untainted write BEFORE backend dedup/fusion."""
        if rec.source in self.revoked:
            return False
        if self.track_all_touched_keys:
            self._source_keys.setdefault(rec.source, set()).add(rec.key)

        bucket = self._buckets.setdefault(rec.key, [])

        # If same source already exists for this key, keep the higher-priority record
        for idx, existing in enumerate(bucket):
            if existing.source == rec.source:
                if rec.priority_key < existing.priority_key:
                    bucket[idx] = rec
                    bucket.sort(key=lambda r: r.priority_key)
                    return True
                return False

        cap = max(1, self.remaining_b + 1)
        bucket.append(rec)
        bucket.sort(key=lambda r: r.priority_key)
        evicted: List[CanonicalRecord] = []
        if len(bucket) > cap:
            evicted = bucket[cap:]
            del bucket[cap:]

        if not self.track_all_touched_keys:
            # Update bounded reverse index strictly matching retained bucket slots (<= T*(b+1))
            if rec in bucket:
                self._source_keys.setdefault(rec.source, set()).add(rec.key)
            for ev in evicted:
                s_set = self._source_keys.get(ev.source)
                if s_set is not None:
                    s_set.discard(ev.key)
                    if not s_set:
                        self._source_keys.pop(ev.source, None)
        return rec in bucket

    def keys_touched_by(self, source: str) -> Set[str]:
        return set(self._source_keys.get(source, set()))

    def index_entry_count(self) -> int:
        return sum(len(ks) for ks in self._source_keys.values())

    def revoke(self, source: str) -> Tuple[Set[str], Dict[str, CanonicalRecord]]:
        """Revoke `source`, purge its evidence, and return (affected_keys, clean_survivors)."""
        if source not in self.revoked:
            self.revoked.add(source)
            self.remaining_b -= 1
            if self.remaining_b < 0:
                self.degraded = True

        affected_keys = self._source_keys.pop(source, set())
        survivors: Dict[str, CanonicalRecord] = {}
        for key in list(affected_keys):
            bucket = self._buckets.get(key, [])
            clean = [r for r in bucket if r.source not in self.revoked]
            if clean:
                self._buckets[key] = clean
                survivors[key] = clean[0]
            else:
                self._buckets.pop(key, None)
        return affected_keys, survivors

    def active_map(self) -> Dict[str, CanonicalRecord]:
        """Full counterfactual active key -> highest-priority untainted record."""
        out: Dict[str, CanonicalRecord] = {}
        for key, bucket in self._buckets.items():
            for rec in bucket:
                if rec.source not in self.revoked:
                    out[key] = rec
                    break
        return out

    def record_count(self) -> int:
        return sum(len(bkt) for bkt in self._buckets.values())

    def serialized_bytes(self) -> int:
        rec_b = sum(r.approx_bytes() for bkt in self._buckets.values() for r in bkt)
        idx_b = sum(
            len(s.encode("utf-8")) + sum(len(k.encode("utf-8")) + 8 for k in ks)
            for s, ks in self._source_keys.items()
        )
        return rec_b + idx_b


class MergeableFpBasisShield:
    """Layer 2 Defense: C++17 Dual-Prime F_p Mergeable Linear Basis Shield (Theorem 2 & 3).

    Fixes cross-shard budget accounting: all shards share immutable global budget `global_b`,
    so `merge(s1, s2)` computes `D_eff = s1.revoked | s2.revoked` and
    `b_eff = global_b - |D_eff|`, emitting `BUDGET_EXHAUSTED` immediately when `b_eff < 0`.
    """

    def __init__(
        self,
        k: int,
        b: int,
        mode: FieldMode = "p61",
        streaming: bool = False,
        salt_src: bytes = b"esorics27-src-k1",
        salt_key: bytes = b"esorics27-key-k1",
    ) -> None:
        if k <= 0 or b < 0:
            raise ValueError(f"Invalid parameters k={k}, b={b}")
        self.k = k
        self.b = b
        self.global_b = b
        self.remaining_b = b
        self.mode: FieldMode = mode
        self.streaming = streaming
        self.salt_src = salt_src
        self.salt_key = salt_key
        self.revoked: Set[str] = set()
        self.degraded: bool = False
        self.budget_alarms: int = 0

        self.compacted: List[CanonicalRecord] = []
        self.staging: List[CanonicalRecord] = []
        self.staging_limit = max(1, k * (b + 1))

        self._basis: Optional[NativeFpBasis] = NativeFpBasis(
            k=k, b=b, mode=mode, salt_src=salt_src, salt_key=salt_key
        )
        self.compaction_count: int = 0

    def _rebuild_engine(self, new_b: int) -> None:
        if new_b < 0:
            self._basis = None
            self.staging_limit = max(1, self.k)
        else:
            self._basis = NativeFpBasis(
                k=self.k,
                b=new_b,
                mode=self.mode,
                salt_src=self.salt_src,
                salt_key=self.salt_key,
            )
            self.staging_limit = max(1, self.k * (new_b + 1))

    def intercept_write(self, rec: CanonicalRecord) -> bool:
        """Ingest a record into the F_p candidate shield.

        Fail-closed post-exhaustion guard (Algorithm 2): once `degraded` (remaining_b < 0),
        new writes are rejected until authorized catalog resync, guaranteeing negative-budget
        compaction C_{b_rem} is NEVER invoked while preserving PRR = 0 on the purged active view.
        """
        if rec.source in self.revoked:
            return False
        if self.degraded or self.remaining_b < 0:
            self.degraded = True
            return False

        if self.streaming:
            assert self._basis is not None
            if self._basis.try_insert_raw(rec.source, rec.key):
                self.compacted.append(rec)
                return True
            return False

        self.staging.append(rec)
        if len(self.staging) >= self.staging_limit:
            self.compact()
        return True

    def compact(self) -> None:
        """Merge compacted + staging in priority order and compress to <= k*(remaining_b + 1)."""
        if not self.staging and not self.compacted:
            return
        merged = sorted(
            (r for r in (self.compacted + self.staging) if r.source not in self.revoked),
            key=lambda r: r.priority_key,
        )
        self.staging.clear()
        if self.degraded or self.remaining_b < 0 or self._basis is None:
            self.compacted = select_top_k_distinct(merged, self.k, self.revoked)
            return
        kept_idx = self._basis.filter_indices(
            [r.source for r in merged], [r.key for r in merged]
        )
        self.compacted = [merged[i] for i in kept_idx]
        self.compaction_count += 1

    def merge(self, other: "MergeableFpBasisShield") -> "MergeableFpBasisShield":
        """Distributed mergeable sketch operator with global revocation-union budget accounting.

        Computes D_eff = s1.revoked | s2.revoked and b_eff = global_b - |D_eff| (Theorem 3a/c).
        Immediately triggers BUDGET_EXHAUSTED alarm if b_eff < 0!
        """
        if self.k != other.k or self.mode != other.mode or self.global_b != other.global_b:
            raise ValueError("Cannot merge shields with mismatched (k, global_b, mode)")
        combined_revoked = self.revoked | other.revoked
        eff_b = self.global_b - len(combined_revoked)

        out = MergeableFpBasisShield(
            k=self.k,
            b=max(0, eff_b),
            mode=self.mode,
            streaming=False,
            salt_src=self.salt_src,
            salt_key=self.salt_key,
        )
        out.b = self.global_b
        out.global_b = self.global_b
        out.remaining_b = eff_b
        out.revoked = set(combined_revoked)
        out.degraded = self.degraded or other.degraded or (eff_b < 0)
        if out.degraded:
            out._basis = None
            out.budget_alarms = 1
        all_recs = [
            r
            for r in (self.compacted + self.staging + other.compacted + other.staging)
            if r.source not in combined_revoked
        ]
        out.staging = all_recs
        out.compact()
        return out

    def active_view(self) -> List[CanonicalRecord]:
        if not self.staging:
            pool = self.compacted
        else:
            pool = sorted(self.compacted + self.staging, key=lambda r: r.priority_key)
        return select_top_k_distinct(pool, self.k, self.revoked)

    def revoke(self, source: str, recompacting: bool = True) -> List[CanonicalRecord]:
        """Revoke `source`, update remaining_b = global_b - |D|, and rebuild V_k(H \\ D)."""
        if source not in self.revoked:
            self.revoked.add(source)
            self.remaining_b = self.global_b - len(self.revoked)
            if self.remaining_b < 0:
                self.degraded = True
                self.budget_alarms += 1

        self.compacted = [r for r in self.compacted if r.source not in self.revoked]
        self.staging = [r for r in self.staging if r.source not in self.revoked]

        merged = sorted(self.compacted + self.staging, key=lambda r: r.priority_key)
        self.staging.clear()

        if recompacting:
            self._rebuild_engine(self.remaining_b)
            if not self.degraded and self._basis is not None and merged:
                kept_idx = self._basis.filter_indices(
                    [r.source for r in merged], [r.key for r in merged]
                )
                self.compacted = [merged[i] for i in kept_idx]
                self.compaction_count += 1
            else:
                self.compacted = select_top_k_distinct(merged, self.k, self.revoked)
        else:
            self.compacted = merged

        return select_top_k_distinct(self.compacted, self.k, self.revoked)

    def record_count(self) -> int:
        return len(self.compacted) + len(self.staging)

    def serialized_bytes(self) -> int:
        return sum(r.approx_bytes() for r in self.compacted) + sum(
            r.approx_bytes() for r in self.staging
        )

    def matrix_bytes(self) -> int:
        """Exact native C++17 basis matrix allocation in bytes."""
        if self._basis is None:
            return 0
        d = self._basis.dim
        elem_b = 8 if self.mode == "p61" else 16
        # basis_rows (d*d) + scratch_vec (d) + pivot_cols (d*4)
        return d * d * elem_b + d * elem_b + d * 4

    def total_peak_bytes(self) -> int:
        """Combined peak memory: stored records + native F_p basis matrix."""
        return self.serialized_bytes() + self.matrix_bytes()
