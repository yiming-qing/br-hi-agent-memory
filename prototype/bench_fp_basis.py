"""Day 6 Microbenchmark: Pure Python vs C++17 F_p Linear Basis Latency & Baseline Storage Scaling.

Outputs:
  - prototype/bench_week1.csv (complete latency + scaling table)
  - prototype/bench_week1_summary.json
"""

from __future__ import annotations

import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype"))

from memory_revocation_check import (
    FpIncrementalBasis,
    MERSENNE_61,
    _vandermonde_vector_fp,
    representative_rows,
    select,
)
from fp_basis_fast import FastFpIncrementalBasis, representative_rows_fast

# Realistic average payload byte size per structured memory record (CVE card + provenance + metadata)
BYTES_PER_RECORD = 320
BYTES_PER_PROV_ENTRY = 32


def percentile(vals: List[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def bench_latency() -> List[dict]:
    """Measure per-record ingestion (P50/P95/P99 us), stream compaction, and revocation view rebuild."""
    configs = [
        (5, 1),
        (10, 2),
        (20, 2),
        (20, 5),
        (50, 3),
        (100, 5),
    ]
    rows_out: List[dict] = []
    rng = random.Random(20261223)

    for k, b in configs:
        dim = k * (b + 1)
        # Generate a realistic stream of 2000 records over M=200 sources, T=500 keys (first 2*dim + random)
        # Ensure basis fills gradually up to full rank so we measure genuine elimination work (worst-case active phase!)
        n_stream = max(600, 3 * dim)
        stream_ids = [
            (rng.randrange(1, 200), rng.randrange(1, 500))
            for _ in range(n_stream)
        ]
        # Guarantee worst-case full-rank stress prefix of size dim (shuffled) to measure realistic high-rank elimination!
        stress_prefix = [(s + 1, t + 1) for s in range(b + 1) for t in range(k)]
        rng.shuffle(stress_prefix)
        full_stream = stress_prefix + stream_ids

        # 1. C++17 per-record try_insert latency (during active elimination up to rank=dim, then fast-reject)
        cpp_basis = FastFpIncrementalBasis(k, b)
        cpp_active_us: List[float] = []
        # Measure active phase (rank 0..dim-1, plus 50% linearly dependent checks interleaved)
        test_seq = []
        for idx, (s, t) in enumerate(stress_prefix):
            test_seq.append((s, t))
            if idx % 2 == 1:
                test_seq.append(stress_prefix[idx // 2])  # duplicate / dependent vector

        for s, t in test_seq:
            t0 = time.perf_counter_ns()
            cpp_basis.try_insert_fp(s, t)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            cpp_active_us.append(dt_us)

        # 2. C++17 batch compaction latency (merge 2*D sorted records -> <= D, for Mergeable Sketch)
        batch_rows = [(s, t, f"p{i}") for i, (s, t) in enumerate(full_stream[: 2 * dim])]
        batch_times_ms: List[float] = []
        for _ in range(10):
            t0 = time.perf_counter_ns()
            kept_cpp = representative_rows_fast(batch_rows, k, b)
            batch_times_ms.append((time.perf_counter_ns() - t0) / 1e6)
        assert len(kept_cpp) == dim

        # 3. Pure Python per-record latency (skip full dim=600 Python loop if >3s; sample cleanly)
        py_active_us: List[float] = []
        py_basis = FpIncrementalBasis(dim=dim, prime=MERSENNE_61)
        py_limit = len(test_seq) if dim <= 150 else min(len(test_seq), 120)
        for s, t in test_seq[:py_limit]:
            t0 = time.perf_counter_ns()
            vec = _vandermonde_vector_fp(s, t, k, b, MERSENNE_61)
            py_basis.try_insert(vec)
            py_active_us.append((time.perf_counter_ns() - t0) / 1000.0)

        # 4. Revocation reconstruction latency V_k(C_b(H) \ D)
        rev_times_us: List[float] = []
        rev_set = {1, 2} if b >= 2 else {1}
        for _ in range(200):
            t0 = time.perf_counter_ns()
            _ = select(kept_cpp, k, rev_set)
            rev_times_us.append((time.perf_counter_ns() - t0) / 1000.0)

        py_p50 = statistics.median(py_active_us)
        cpp_p50 = statistics.median(cpp_active_us)
        speedup = py_p50 / cpp_p50 if cpp_p50 > 0 else 0.0

        row = {
            "bench_type": "latency",
            "k": k,
            "b": b,
            "dim_D": dim,
            "py_insert_p50_us": round(py_p50, 2),
            "py_insert_p95_us": round(percentile(py_active_us, 95), 2),
            "cpp_insert_p50_us": round(cpp_p50, 2),
            "cpp_insert_p95_us": round(percentile(cpp_active_us, 95), 2),
            "cpp_insert_p99_us": round(percentile(cpp_active_us, 99), 2),
            "speedup_x": round(speedup, 1),
            "cpp_compact_2D_p50_ms": round(statistics.median(batch_times_ms), 3),
            "cpp_amortized_mergeable_us": round((statistics.median(batch_times_ms) * 1000.0) / dim, 2),
            "revoke_rebuild_p50_us": round(statistics.median(rev_times_us), 2),
            "revoke_rebuild_p95_us": round(percentile(rev_times_us, 95), 2),
            "basis_matrix_KB": round((dim * dim * 8) / 1024.0, 1),
            "backup_records_KB": round((dim * BYTES_PER_RECORD) / 1024.0, 1),
        }
        rows_out.append(row)
        print(
            f"  (k={k:3d}, b={b}, D={dim:3d}): "
            f"Py P50={row['py_insert_p50_us']:9.2f} us | "
            f"C++ P50={row['cpp_insert_p50_us']:7.2f} us (P95={row['cpp_insert_p95_us']:7.2f} us, {row['speedup_x']:5.1f}x) | "
            f"Compact(2D)={row['cpp_compact_2D_p50_ms']:6.3f} ms | "
            f"Revoke P95={row['revoke_rebuild_p95_us']:5.2f} us"
        )
    return rows_out


def bench_storage_scaling() -> List[dict]:
    """Compare worst-case / realistic backup storage bytes across M (sources) and T (distinct keys)."""
    k, b = 20, 3
    dim = k * (b + 1)  # 80 records max!
    scenarios = [
        # (name, M_sources, T_keys, N_total_stream_events)
        ("Small team / 1 week", 10, 200, 1_000),
        ("Mid team / 1 month", 100, 5_000, 50_000),
        ("Enterprise / 1 quarter", 1_000, 50_000, 500_000),
        ("Large org / 1 year", 10_000, 250_000, 5_000_000),
    ]
    out: List[dict] = []
    for name, M, T, N in scenarios:
        # 1. Full raw log retention: N * BYTES_PER_RECORD
        full_log_kb = (N * BYTES_PER_RECORD) / 1024.0
        # 2. Per-key b+1 untainted backup: T * (b+1) * BYTES_PER_RECORD
        per_key_kb = (T * (b + 1) * BYTES_PER_RECORD) / 1024.0
        # 3. Per-source top-k isolation: M * k * BYTES_PER_RECORD
        per_src_kb = (M * k * BYTES_PER_RECORD) / 1024.0
        # 4. Active-view multi-provenance (INEXACT under truncation!): k * (BYTES_PER_RECORD + M * BYTES_PER_PROV_ENTRY)
        active_mp_kb = (k * (BYTES_PER_RECORD + min(M, 100) * BYTES_PER_PROV_ENTRY)) / 1024.0
        # 5. F_p Linear Basis (single-pass): D * BYTES_PER_RECORD + D^2 * 8 bytes (basis matrix)
        fp_basis_kb = (dim * BYTES_PER_RECORD + dim * dim * 8) / 1024.0
        # 6. F_p Mergeable Sketch (out-of-order staging): 2*D * BYTES_PER_RECORD + D^2 * 8 bytes
        fp_mergeable_kb = (2 * dim * BYTES_PER_RECORD + dim * dim * 8) / 1024.0

        row = {
            "bench_type": "storage_scaling",
            "scenario": name,
            "k": k,
            "b": b,
            "M_sources": M,
            "T_keys": T,
            "N_events": N,
            "full_log_KB": round(full_log_kb, 1),
            "per_key_b1_KB": round(per_key_kb, 1),
            "per_source_k_KB": round(per_src_kb, 1),
            "active_multiprov_KB_INEXACT": round(active_mp_kb, 1),
            "fp_linear_basis_KB": round(fp_basis_kb, 1),
            "fp_mergeable_sketch_KB": round(fp_mergeable_kb, 1),
            "compression_vs_per_key_x": round(per_key_kb / fp_basis_kb, 1),
            "compression_vs_per_source_x": round(per_src_kb / fp_basis_kb, 1),
            "compression_vs_full_log_x": round(full_log_kb / fp_basis_kb, 1),
        }
        out.append(row)
        print(
            f"  [{name}] M={M:5d}, T={T:6d}, N={N:7d} -> "
            f"FullLog={full_log_kb/1024:7.1f} MB | PerKey={per_key_kb/1024:6.1f} MB | "
            f"PerSrc={per_src_kb/1024:5.1f} MB | F_p Basis={fp_basis_kb:5.1f} KB "
            f"({row['compression_vs_per_key_x']}x vs PerKey, {row['compression_vs_per_source_x']}x vs PerSrc)"
        )
    return out


def main() -> None:
    print("=== Latency Microbenchmark (Pure Python vs C++17 Mersenne F_{2^61-1}) ===")
    lat_rows = bench_latency()
    print("\n=== Storage Scaling Comparison (k=20, b=3, D=80) ===")
    stor_rows = bench_storage_scaling()

    csv_path = ROOT / "prototype" / "bench_week1.csv"
    all_keys: List[str] = []
    for r in lat_rows + stor_rows:
        for key in r:
            if key not in all_keys:
                all_keys.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in lat_rows + stor_rows:
            w.writerow(r)

    json_path = ROOT / "prototype" / "bench_week1_summary.json"
    json_path.write_text(json.dumps({"latency": lat_rows, "storage_scaling": stor_rows}, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
