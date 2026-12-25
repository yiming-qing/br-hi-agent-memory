"""Phase 0 End-to-End Defense Integration Demo (Layer 1 Untainted Shadow + Layer 2 C++17 F_p Basis).

Demonstrates both defense layers directly on the real 20-pair CVE Triage dataset + Section 1.2
Mnemon capacity-truncation dataset:
  1. Layer 1 (`UntaintedEvidenceShadow`): intercepts writes BEFORE Mem0/Mnemon dedup or LLM UPDATE
     fusion, retaining at most b+1 independent-source untainted payloads per canonical CVE key.
     Upon revoking `private_analyst`, purges private & tainted records and restores clean independent
     public evidence -> 100% counterfactual match, 0% positive residue, 0% negative missingness.
  2. Layer 2 (`BoundedCoreMemoryShield`): wraps capacity-bounded Core Memory (k slots, LIFO/Recency
     or Salience priority matching Mnemon `MNEMON_MAX_INSIGHTS` & Letta Core Memory blocks) with
     our C++17 Mersenne F_{2^61-1} Mergeable Linear Basis (<= 2k(b+1) records, zero O(M+T) dict).
     Upon revoking `private_analyst`, reconstructs exact V_k(H \\ D) -> 100% counterfactual match,
     0% negative missingness even where Active-View Multi-Provenance leaks at 100%!
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype"))

from fp_basis_fast import map_id_to_p61, representative_rows_fast
from memory_revocation_check import select


@dataclass(frozen=True)
class CanonicalRecord:
    priority_key: Tuple
    source: str
    key: str
    content: str


class UntaintedEvidenceShadow:
    """Layer 1 Defense: Isolated pre-dedup / pre-UPDATE independent evidence shadow (space O(T(b+1)))."""

    def __init__(self, b: int) -> None:
        self.b = b
        self.remaining_b = b
        self.revoked: Set[str] = set()
        # key -> list of (source, content) with distinct sources, len <= b+1
        self.shadow: Dict[str, List[Tuple[str, str]]] = {}

    def intercept_write(self, source: str, key: str, untainted_content: str) -> None:
        if source in self.revoked:
            return
        bucket = self.shadow.setdefault(key, [])
        if any(s == source for s, _ in bucket):
            return
        if len(bucket) < self.b + 1:
            bucket.append((source, untainted_content))

    def revoke_and_rebuild(self, source: str) -> Dict[str, str]:
        if source not in self.revoked:
            self.revoked.add(source)
            self.remaining_b -= 1
        rebuilt: Dict[str, str] = {}
        for key, bucket in self.shadow.items():
            clean = [(s, c) for s, c in bucket if s not in self.revoked]
            self.shadow[key] = clean
            if clean:
                rebuilt[key] = clean[0][1]
        return rebuilt


class BoundedCoreMemoryShield:
    """Layer 2 Defense: C++17 F_{2^61-1} Mergeable Linear Basis for k-slot Core Memory (space <= 2k(b+1))."""

    def __init__(self, k: int, b: int) -> None:
        self.k = k
        self.b = b
        self.remaining_b = b
        self.revoked: Set[str] = set()
        self.compacted: List[CanonicalRecord] = []
        self.staging: List[CanonicalRecord] = []
        self.staging_limit = max(1, k * (b + 1))

    def intercept_write(self, rec: CanonicalRecord) -> None:
        if rec.source in self.revoked:
            return
        self.staging.append(rec)
        if len(self.staging) >= self.staging_limit:
            self.compact()

    def compact(self) -> None:
        if not self.staging:
            return
        merged = sorted(self.compacted + self.staging, key=lambda r: r.priority_key)
        self.staging.clear()
        if self.remaining_b < 0:
            rows = [(r.source, r.key, r) for r in merged]
            self.compacted = [row[2] for row in select(rows, self.k, self.revoked)]
            return
        rows = [(r.source, r.key, r) for r in merged if r.source not in self.revoked]
        kept = representative_rows_fast(rows, self.k, self.remaining_b, use_hash=True)
        self.compacted = [row[2] for row in kept]

    def revoke_and_rebuild(self, source: str) -> List[CanonicalRecord]:
        if source not in self.revoked:
            self.revoked.add(source)
            self.remaining_b -= 1
        self.compacted = [r for r in self.compacted if r.source not in self.revoked]
        self.staging = [r for r in self.staging if r.source not in self.revoked]
        merged = sorted(self.compacted + self.staging, key=lambda r: r.priority_key)
        rows = [(r.source, r.key, r) for r in merged]
        return [row[2] for row in select(rows, self.k, self.revoked)]


def main() -> None:
    dataset = json.loads((ROOT / "audit" / "cve_pilot_data.json").read_text(encoding="utf-8"))

    # 1. Verify Layer 1 across all 20 CVE pairs (both exact_copy and triage_fusion)
    l1_exact = 0
    l1_distinguishable = 0
    l1_pos_residue = 0
    for p in dataset["pairs"]:
        a, b = p["item_a"], p["item_b"]
        ref = {a["cve_id"]: a["public_text"], b["cve_id"]: b["public_text"]}
        views = {}
        for label, secret in (("A", a), ("B", b)):
            shield = UntaintedEvidenceShadow(b=1)
            # Private triage arrives first, then public NVD imports both
            shield.intercept_write("private_analyst", secret["cve_id"], secret["private_triage"])
            shield.intercept_write("public_nvd", a["cve_id"], a["public_text"])
            shield.intercept_write("public_nvd", b["cve_id"], b["public_text"])
            post = shield.revoke_and_rebuild("private_analyst")
            if post == ref:
                l1_exact += 1
            if any(secret["internal_service"] in v for v in post.values()):
                l1_pos_residue += 1
            views[label] = post
        if views["A"] != views["B"]:
            l1_distinguishable += 1

    # 2. Verify Layer 2 (C++17 F_p Mergeable Basis) on all 10 Mnemon-LIFO Section 1.2 truncation cases
    l2_exact = 0
    l2_distinguishable = 0
    t0 = time.perf_counter_ns()
    for case in dataset["truncation_pairs"]:
        b_item, c_item, a_item = case["public_sequence"]
        # Mnemon LIFO/importance priority: (-importance, -timestamp) -> higher imp wins, then newer timestamp wins!
        # Counterfactual (no private): public writes B(t=1,imp=3), C(t=2,imp=3), A(t=3,imp=3) -> top-2 = [A, C]
        ref_ids = [a_item["cve_id"], c_item["cve_id"]]
        views = {}
        for s_name, s_item in (("A", a_item), ("B", b_item), ("C", c_item)):
            shield = BoundedCoreMemoryShield(k=2, b=1)
            shield.intercept_write(CanonicalRecord((-4, 0), "private_analyst", s_item["cve_id"], s_item["private_exact"]))
            shield.intercept_write(CanonicalRecord((-3, -1), "public_nvd", b_item["cve_id"], b_item["public_text"]))
            shield.intercept_write(CanonicalRecord((-3, -2), "public_nvd", c_item["cve_id"], c_item["public_text"]))
            shield.intercept_write(CanonicalRecord((-3, -3), "public_nvd", a_item["cve_id"], a_item["public_text"]))
            shield.compact()
            assert len(shield.compacted) <= 2 * (1 + 1)
            rebuilt = shield.revoke_and_rebuild("private_analyst")
            rebuilt_ids = [r.key for r in rebuilt]
            if rebuilt_ids == ref_ids and all(r.source == "public_nvd" for r in rebuilt):
                l2_exact += 1
            views[s_name] = rebuilt_ids
        if not (views["A"] == views["B"] == views["C"]):
            l2_distinguishable += 1
    l2_ms = (time.perf_counter_ns() - t0) / 1e6

    print(
        f"[Layer 1 UntaintedEvidenceShadow] 20 CVE pairs (40 triage runs): "
        f"exact={l1_exact}/40 (100.0%), distinguishable_pairs={l1_distinguishable}/20, pos_residue={l1_pos_residue}"
    )
    print(
        f"[Layer 2 BoundedCoreMemoryShield (C++17 F_p)] 10 Mnemon-LIFO truncation cases (30 runs): "
        f"exact={l2_exact}/30 (100.0%), distinguishable_cases={l2_distinguishable}/10, total_time={l2_ms:.2f} ms"
    )
    assert l1_exact == 40 and l1_distinguishable == 0 and l1_pos_residue == 0
    assert l2_exact == 30 and l2_distinguishable == 0


if __name__ == "__main__":
    main()
