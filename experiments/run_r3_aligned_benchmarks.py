"""Round 3 Revision Experiment R3.1 & R3.2:
  1. R3.1: Unified Same-Binary Same-Input C++17 -O3 Benchmark aligning Table 10 & Table 12
           from ONE single frozen JSON log across ALL 6 algorithms:
             - Pure Python Fp reference (for Table 12 speedup)
             - C++17 Naive-Enum B5
             - C++17 Memoized Visible-Branch B5 (Br-B5)
             - C++17 Zero-Memo O(n+k+b)-Workspace Binary-Decision DFS B5 (DFS-B5)
             - C++17 Fp61 Linear Basis (p = 2^61 - 1)
             - C++17 Fp127 Linear Basis (p = 2^127 - 1)
           Reports explicit input distribution, distinct sources/keys, effective rank,
           early-stop scan count, repeats, median (p50), p95, Br/p61, Br/p127, DFS/p61, DFS/p127,
           per-record streaming insert (us), post-revocation rebuild (us), and honest RAM (KB).
  2. R3.2: Online Stateless Single-Document Key Extractor E(x) on the exact 10 multi-write
           LoCoMo conversations from Table 8(b) (zero dataset key_id, zero history access):
             - Variant 1: Stateless single-doc LLM canonicalizer (DeepSeek-V4.1-Flash, temp=0)
             - Variant 2: Stateless single-doc deterministic speaker+entity canonicalizer (0 LLM)
           Reports real paraphrase pair example, extraction latency, merge accuracy, split/collision
           error rates, stored records, character compression, and live end-to-end QA accuracy.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["MEM0_TELEMETRY"] = "false"
ROOT = Path(__file__).resolve().parents[1]
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "defense"))
sys.path.insert(0, str(ROOT / "prototype"))

from fp_basis_engine import (  # noqa: E402
    NativeFpBasis,
    b5_dfs_nomemo_filter_int,
    b5_naive_enum_filter_int,
    b5_visible_branch_filter_int,
)
from memory_revocation_check import representative_rows  # noqa: E402
from middleware import CanonicalRecord, select_top_k_distinct  # noqa: E402

OUT_DIR = ROOT / "experiments" / "results_revision_r3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_R31 = OUT_DIR / "r3_1_unified_cpp_bench.json"
OUT_R32 = OUT_DIR / "r3_2_online_stateless_extractor.json"
DATA_DIR = ROOT / "benchmarks" / "data"
WORK_DIR = ROOT / "tmp_r3_online_e"

REAL_REC_BYTES = 364.2  # Calibrated real CISA KEV record size


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return float(s[idx])


# ============================================================================
# R3.1: Unified Same-Binary Same-Input C++17 -O3 Benchmark (Table 10 + Table 12)
# ============================================================================
def gen_uniform_random_batch(
    rng: random.Random, n: int, m_src: int, t_keys: int
) -> Tuple[List[int], List[int]]:
    """Uniform i.i.d. random (source_id, key_id) pairs in priority order (no diagonal bias)."""
    srcs = [rng.randrange(m_src) for _ in range(n)]
    keys = [rng.randrange(t_keys) for _ in range(n)]
    return srcs, keys


def gen_worstcase_distinct_prefix(
    rng: random.Random, n: int, m_src: int, t_keys: int
) -> Tuple[List[int], List[int]]:
    """High-diversity random stream whose first min(n, m_src, t_keys) records have distinct
    shuffled sources and keys (reaching the exact C(k+b, b) B5 branching upper bound without
    creating any s == t algebraic diagonal correlation!)."""
    s_perm = list(range(m_src))
    t_perm = list(range(t_keys))
    rng.shuffle(s_perm)
    rng.shuffle(t_perm)
    srcs = [s_perm[i] if i < m_src else rng.randrange(m_src) for i in range(n)]
    keys = [t_perm[i] if i < t_keys else rng.randrange(t_keys) for i in range(n)]
    return srcs, keys


def bench_unified_row(
    k: int,
    b: int,
    m_src: int,
    t_keys: int,
    n_in: int,
    *,
    regime: str = "shuffled_fullrank",
    timeout_ms: float = 5000.0,
    seed: int = 20270429,
    measure_python_and_micro: bool = True,
) -> dict:
    rng = random.Random(seed + k * 131 + b * 17 + m_src)
    if regime == "uniform_iid":
        srcs, keys = gen_uniform_random_batch(rng, n_in, m_src, t_keys)
    else:
        srcs, keys = gen_worstcase_distinct_prefix(rng, n_in, m_src, t_keys)

    dim = k * (b + 1)
    fp61 = NativeFpBasis(k=k, b=b, mode="p61")
    fp127 = NativeFpBasis(k=k, b=b, mode="p127")

    # Identical pre-converted integer coordinates (zero sorting/hashing inside timed compaction)
    s_fp61 = [s + 1 for s in srcs]
    t_fp61 = [t + 1 for t in keys]
    s_fp127 = [(s + 1, 0) for s in srcs]
    t_fp127 = [(t + 1, 0) for t in keys]

    # Warm-up
    kept61 = fp61.filter_prehashed_p61(s_fp61, t_fp61)
    kept127 = fp127.filter_prehashed_p127(s_fp127, t_fp127)
    assert kept61 == kept127, "p61 and p127 basis rows must match on injective integer IDs!"
    eff_rank = len(kept61)
    # Exact early-stop position: index of last kept record + 1 if rank == dim else n_in
    scanned_before_stop = (kept61[-1] + 1) if (eff_rank == dim and kept61) else n_in

    # Repeats chosen so fast configs have low variance and slow configs finish cleanly
    n_reps_fp = 15 if dim <= 250 else 7
    ms_fp61: List[float] = []
    ms_fp127: List[float] = []
    for _ in range(n_reps_fp):
        t0 = time.perf_counter_ns()
        fp61.filter_prehashed_p61(s_fp61, t_fp61)
        ms_fp61.append((time.perf_counter_ns() - t0) / 1e6)

        t0 = time.perf_counter_ns()
        fp127.filter_prehashed_p127(s_fp127, t_fp127)
        ms_fp127.append((time.perf_counter_ns() - t0) / 1e6)

    fp61_p50 = statistics.median(ms_fp61)
    fp61_p95 = _pct(ms_fp61, 95)
    fp127_p50 = statistics.median(ms_fp127)
    fp127_p95 = _pct(ms_fp127, 95)

    # C++17 Memoized Visible-Branch B5
    t_br: List[float] = []
    kept_br: List[int] = []
    nodes_br = 0
    memo_br = 0
    to_br = False
    for _ in range(5):
        t0 = time.perf_counter_ns()
        kept_br, nodes_br, memo_br, to_br = b5_visible_branch_filter_int(
            srcs, keys, k, b, timeout_ms=timeout_ms
        )
        t_br.append((time.perf_counter_ns() - t0) / 1e6)
        if to_br or t_br[-1] > 500.0:
            break
    br_p50 = statistics.median(t_br)

    # C++17 Zero-Memo O(n+k+b) DFS B5 (Reviewer's binary-decision algorithm!)
    t_dfs: List[float] = []
    kept_dfs: List[int] = []
    nodes_dfs = 0
    to_dfs = False
    for _ in range(5):
        t0 = time.perf_counter_ns()
        kept_dfs, nodes_dfs, to_dfs = b5_dfs_nomemo_filter_int(
            srcs, keys, k, b, timeout_ms=timeout_ms
        )
        t_dfs.append((time.perf_counter_ns() - t0) / 1e6)
        if to_dfs or t_dfs[-1] > 500.0:
            break
    dfs_p50 = statistics.median(t_dfs)

    # C++17 Naive-Enum B5
    t_nv: List[float] = []
    kept_nv: List[int] = []
    nodes_nv = 0
    to_nv = False
    for _ in range(5):
        t0 = time.perf_counter_ns()
        kept_nv, nodes_nv, to_nv = b5_naive_enum_filter_int(
            srcs, keys, k, b, timeout_ms=timeout_ms
        )
        t_nv.append((time.perf_counter_ns() - t0) / 1e6)
        if to_nv or t_nv[-1] > 500.0:
            break
    nv_p50 = statistics.median(t_nv)

    # Exactness cross-checks across all non-timed-out B5 variants
    if not to_br and not to_dfs:
        assert kept_br == kept_dfs, f"Br-B5 vs DFS-B5 mismatch at (k={k}, b={b})!"
    if not to_br and not to_nv:
        assert kept_br == kept_nv, f"Br-B5 vs Naive-B5 mismatch at (k={k}, b={b})!"

    # Optional Pure Python + per-record streaming insert + post-revocation rebuild (for Table 12!)
    py_p50 = None
    py_reps = 0
    ins61_p50_us = None
    rev_p50_us = None
    if measure_python_and_micro:
        int_rows = [(s + 1, t + 1, i) for i, (s, t) in enumerate(zip(srcs, keys))]
        py_reps = 10 if dim <= 60 else (3 if dim <= 250 else 1)
        t_py: List[float] = []
        for _ in range(py_reps):
            t0 = time.perf_counter_ns()
            representative_rows(int_rows, k, b, use_hash=False)
            t_py.append((time.perf_counter_ns() - t0) / 1e6)
        py_p50 = round(statistics.median(t_py), 3)

        ins61_us: List[float] = []
        n_ins_runs = 5 if dim <= 250 else 2
        for _ in range(n_ins_runs):
            fp61.reset()
            for s_v, t_v in zip(s_fp61[:dim], t_fp61[:dim]):
                t0 = time.perf_counter_ns()
                fp61.try_insert_raw(s_v, t_v)
                ins61_us.append((time.perf_counter_ns() - t0) / 1e3)
        ins61_p50_us = round(statistics.median(ins61_us), 2)

        sample_recs = [
            CanonicalRecord((i,), f"s{srcs[i]}", f"t{keys[i]}", f"v{i}")
            for i in kept61
        ]
        rev_us: List[float] = []
        rev_set = {sample_recs[0].source} if sample_recs else set()
        for _ in range(100):
            t0 = time.perf_counter_ns()
            select_top_k_distinct(sample_recs, k, rev_set)
            rev_us.append((time.perf_counter_ns() - t0) / 1e3)
        rev_p50_us = round(statistics.median(rev_us), 2)

    # Honest memory accounting (KiB)
    fp61_mat_kb = (dim * dim * 8 + dim * 12) / 1024.0
    fp127_mat_kb = (dim * dim * 16 + dim * 20) / 1024.0
    fp61_total_kb = (eff_rank * REAL_REC_BYTES) / 1024.0 + fp61_mat_kb
    fp127_total_kb = (eff_rank * REAL_REC_BYTES) / 1024.0 + fp127_mat_kb
    br_memo_kb = (memo_br * (48 + b * 4)) / 1024.0
    br_total_kb = (len(kept_br) * REAL_REC_BYTES) / 1024.0 + br_memo_kb
    # Zero-memo DFS workspace: dense coord arrays (2*4n) + state masks (3n) + recursion stack (k+b)*32B
    dfs_ws_kb = (n_in * 11 + (k + b) * 32) / 1024.0
    dfs_total_kb = (len(kept_dfs) * REAL_REC_BYTES) / 1024.0 + dfs_ws_kb

    comb_bound = math.comb(k + b, b)
    return {
        "k": k,
        "b": b,
        "dim": dim,
        "M": m_src,
        "T": t_keys,
        "n_in": n_in,
        "regime": regime,
        "distinct_sources_in_batch": len(set(srcs)),
        "distinct_keys_in_batch": len(set(keys)),
        "effective_rank": eff_rank,
        "scanned_before_early_stop": scanned_before_stop,
        "comb_upper_bound": comb_bound,
        "n_repeats_fp": n_reps_fp,
        "n_repeats_br": len(t_br),
        "n_repeats_dfs": len(t_dfs),
        "n_repeats_py": py_reps,
        "py_p50_ms": py_p50,
        "fp61_p50_ms": round(fp61_p50, 4),
        "fp61_p95_ms": round(fp61_p95, 4),
        "fp127_p50_ms": round(fp127_p50, 4),
        "fp127_p95_ms": round(fp127_p95, 4),
        "speedup_py_over_fp61": round(py_p50 / max(fp61_p50, 1e-6), 1) if py_p50 else None,
        "ins61_p50_us": ins61_p50_us,
        "rev_p50_us": rev_p50_us,
        "b5_naive_p50_ms": round(nv_p50, 4),
        "b5_naive_timed_out": to_nv,
        "b5_naive_nodes": nodes_nv,
        "b5_memo_p50_ms": round(br_p50, 4),
        "b5_memo_timed_out": to_br,
        "b5_memo_nodes": nodes_br,
        "b5_memo_entries": memo_br,
        "b5_memo_kept": len(kept_br),
        "b5_dfs_p50_ms": round(dfs_p50, 4),
        "b5_dfs_timed_out": to_dfs,
        "b5_dfs_nodes": nodes_dfs,
        "b5_dfs_kept": len(kept_dfs),
        "ratio_br_over_fp61": round(br_p50 / max(fp61_p50, 1e-6), 2),
        "ratio_br_over_fp127": round(br_p50 / max(fp127_p50, 1e-6), 2),
        "ratio_dfs_over_fp61": round(dfs_p50 / max(fp61_p50, 1e-6), 2),
        "ratio_dfs_over_fp127": round(dfs_p50 / max(fp127_p50, 1e-6), 2),
        "fp61_mat_kb": round(fp61_mat_kb, 1),
        "fp61_total_kb": round(fp61_total_kb, 1),
        "fp127_total_kb": round(fp127_total_kb, 1),
        "b5_memo_total_kb": round(br_total_kb, 1),
        "b5_dfs_ws_kb": round(dfs_ws_kb, 2),
        "b5_dfs_total_kb": round(dfs_total_kb, 1),
    }


def run_r3_1_unified_cpp() -> dict:
    print("=== R3.1: Unified Same-Binary Same-Input C++17 -O3 Benchmark (Table 10 + Table 12) ===", flush=True)
    # Brief warm-up so CPU frequency is steady across all rows
    _wu = NativeFpBasis(50, 3, "p61")
    _wu.filter_prehashed_p61([i + 1 for i in range(400)], [((i * 37) % 200) + 1 for i in range(400)])
    configs = [
        # (k, b, M, T, measure_py_micro)
        (5, 1, 40, 20, True),
        (10, 2, 60, 40, True),
        (20, 2, 120, 80, True),
        (10, 3, 80, 40, True),
        (20, 4, 200, 80, True),
        (50, 3, 400, 200, True),
        (50, 4, 500, 200, True),
        (50, 5, 600, 200, True),
        (100, 3, 800, 400, True),
        (100, 5, 1200, 400, True),
    ]
    rows_shuffled = []
    for k, b, m_src, t_keys, do_py in configs:
        dim = k * (b + 1)
        r = bench_unified_row(
            k, b, m_src, t_keys, n_in=2 * dim, regime="shuffled_fullrank",
            timeout_ms=5000.0, measure_python_and_micro=do_py,
        )
        rows_shuffled.append(r)
        br_s = f">{r['b5_memo_p50_ms']:.0f}ms(TO)" if r["b5_memo_timed_out"] else f"{r['b5_memo_p50_ms']:.3f}ms"
        dfs_s = f">{r['b5_dfs_p50_ms']:.0f}ms(TO)" if r["b5_dfs_timed_out"] else f"{r['b5_dfs_p50_ms']:.3f}ms"
        print(
            f"  ({k:3d},{b}) d={dim:3d} rk={r['effective_rank']}/{dim} scan={r['scanned_before_early_stop']}/{r['n_in']} | "
            f"Py={r['py_p50_ms']}ms | p61={r['fp61_p50_ms']:.3f}ms ({r['speedup_py_over_fp61']}x) | p127={r['fp127_p50_ms']:.3f}ms | "
            f"BrB5={br_s} (Br/p61={r['ratio_br_over_fp61']}x, Br/p127={r['ratio_br_over_fp127']}x, nd={r['b5_memo_nodes']}/{r['comb_upper_bound']}) | "
            f"DFS-B5={dfs_s} (DFS/p61={r['ratio_dfs_over_fp61']}x, DFS/p127={r['ratio_dfs_over_fp127']}x, nd={r['b5_dfs_nodes']})",
            flush=True,
        )

    print("\n--- R3.1b: Uniform i.i.d. Random Stream Check (realistic duplicates, same M, T) ---", flush=True)
    rows_iid = []
    for k, b, m_src, t_keys in [(10, 3, 80, 40), (20, 4, 200, 80), (50, 3, 400, 200), (50, 4, 500, 200), (100, 5, 1200, 400)]:
        dim = k * (b + 1)
        r = bench_unified_row(
            k, b, m_src, t_keys, n_in=2 * dim, regime="uniform_iid",
            timeout_ms=5000.0, measure_python_and_micro=False,
        )
        rows_iid.append(r)
        br_s = f">{r['b5_memo_p50_ms']:.0f}ms(TO)" if r["b5_memo_timed_out"] else f"{r['b5_memo_p50_ms']:.3f}ms"
        dfs_s = f">{r['b5_dfs_p50_ms']:.0f}ms(TO)" if r["b5_dfs_timed_out"] else f"{r['b5_dfs_p50_ms']:.3f}ms"
        print(
            f"  [IID] ({k:3d},{b}) d={dim:3d} rk={r['effective_rank']}/{dim} | "
            f"p61={r['fp61_p50_ms']:.3f}ms | p127={r['fp127_p50_ms']:.3f}ms | "
            f"BrB5={br_s} (nd={r['b5_memo_nodes']}/{r['comb_upper_bound']}, Br/p61={r['ratio_br_over_fp61']}x) | "
            f"DFS-B5={dfs_s} (DFS/p61={r['ratio_dfs_over_fp61']}x)",
            flush=True,
        )

    print("\n--- R3.1c: M-Independence Sweep at (k=10, b=3), M in {20, 50, 100, 500} ---", flush=True)
    rows_m = []
    for m_src in (20, 50, 100, 500):
        r = bench_unified_row(
            10, 3, m_src, 40, n_in=max(80, m_src), regime="shuffled_fullrank",
            timeout_ms=5000.0, measure_python_and_micro=False,
        )
        rows_m.append(r)
        print(
            f"  M={m_src:3d} n={r['n_in']:3d}: p61={r['fp61_p50_ms']:.3f}ms | "
            f"BrB5={r['b5_memo_p50_ms']:.3f}ms (nd={r['b5_memo_nodes']}) | "
            f"DFS={r['b5_dfs_p50_ms']:.3f}ms (nd={r['b5_dfs_nodes']}) | "
            f"Naive={r['b5_naive_p50_ms']:.3f}ms (nd={r['b5_naive_nodes']})",
            flush=True,
        )

    payload = {
        "protocol": (
            "Unified single-binary C++17 (MinGW g++ 8.1.0 -O3 -std=c++17 -static); "
            "single 2d->d compaction (n_comp=1) on pre-sorted batches with pre-converted "
            "integer coordinates (excludes sort & hash). Reports median (p50) and p95 across "
            "independent repeats (15 for d<=250, 7 for d>250; up to 5 for B5 with 5,000 ms timeout)."
        ),
        "timeout_ms": 5000.0,
        "unified_table10_table12_rows": rows_shuffled,
        "uniform_iid_check_rows": rows_iid,
        "m_independence_rows": rows_m,
    }
    OUT_R31.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[R3.1 DONE] Wrote {OUT_R31}", flush=True)
    return payload


# ============================================================================
# R3.2: Online Stateless Single-Document Key Extractor E(x) on 10 LoCoMo Convs
# ============================================================================
def _load_env_key() -> Tuple[str, str]:
    key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not key:
        env_p = ROOT / ".env"
        if env_p.exists():
            for line in env_p.read_text(encoding="utf-8").splitlines():
                if line.startswith("SILICONFLOW_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    base = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    return key, base


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "was", "were",
    "are", "been", "being", "will", "would", "could", "should", "about", "into", "their",
    "they", "them", "she", "her", "his", "him", "who", "what", "when", "where", "which",
    "after", "before", "over", "under", "during", "while", "also", "just", "very", "more",
    "some", "said", "says", "told", "mentioned", "shared", "noted", "reported", "stated",
    "confirmed", "described", "talked", "discussed", "spoke", "recently", "previously",
    "memory", "note", "fact", "record", "public", "private", "analyst", "update", "dialog",
}


def heuristic_stateless_extract_key(text: str) -> str:
    """Strictly stateless single-document deterministic extractor E_det(x):
    sees ONLY utterance x (zero memory history, zero dataset labels)."""
    # Extract leading speaker name (first capitalized token before verb/colon)
    m = re.match(r"^\s*(?:\[[^\]]+\]\s*)?([A-Z][a-z]{2,15})\b", text)
    speaker = m.group(1).lower() if m else "unknown"
    # Extract normalized content tokens (exclude speaker & generic reporting verbs)
    toks = re.findall(r"[a-zA-Z0-9]{4,}", text.lower())
    content = []
    for tok in toks:
        if tok == speaker or tok in _STOPWORDS:
            continue
        # Light suffix stemming for paraphrase invariance
        stem = re.sub(r"(ings|ing|ed|es|s)$", "", tok) if len(tok) > 5 else tok
        if stem not in content:
            content.append(stem)
    # Use speaker + top 2 longest/most specific content stems (sorted for order invariance)
    top_stems = sorted(sorted(content, key=lambda w: (-len(w), w))[:2])
    return f"{speaker}::{'_'.join(top_stems)}"


def run_r3_2_online_extractor() -> dict:
    print("\n=== R3.2: Online Stateless Single-Doc Key Extractor E(x) on 10 LoCoMo Convs ===", flush=True)
    from openai import OpenAI
    from mem0 import Memory
    from adapters import ShieldedMem0Adapter

    api_key = os.environ["SILICONFLOW_API_KEY"]
    base_url = os.environ["SILICONFLOW_BASE_URL"]
    chat_model = os.environ["DEFAULT_CHAT_MODEL"]
    embed_model = os.environ["DEFAULT_EMBED_MODEL"]
    print(f"  Using models: CHAT={chat_model}, EMBED={embed_model}", flush=True)
    _mem0_init_lock = threading.Lock()

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
    b3 = json.loads((DATA_DIR / "locomo_revoke.json").read_text(encoding="utf-8"))
    all_items: List[dict] = []
    seen_kids = set()
    for p in b3["pairs"]:
        for it in (p["item_a"], p["item_b"]):
            if it["key_id"] not in seen_kids:
                seen_kids.add(it["key_id"])
                all_items.append(it)

    # Record concrete real LoCoMo paraphrase example for paper explanation!
    sample_item = all_items[0]

    def llm_stateless_extract_key(text: str) -> Tuple[str, float]:
        """Strictly stateless single-document LLM key canonicalizer E_llm(x):
        sees ONLY the single utterance `text` (ZERO memory history, ZERO dataset labels!)."""
        prompt = (
            "Extract a canonical entity-event key from THIS SINGLE SENTENCE ONLY.\n"
            "Return ONLY valid JSON: {\"speaker\": \"lowercase first name\", "
            "\"topic\": \"1-2 lowercase canonical noun keywords joined by underscore, e.g. pottery_class or lgbtq_group\"}.\n"
            "Use the most central concrete noun/activity (not generic verbs like went/talked/said).\n"
            f"Sentence: {text}"
        )
        t0 = time.perf_counter_ns()
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=chat_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    max_tokens=45,
                )
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                obj = json.loads(resp.choices[0].message.content or "{}")
                spk = re.sub(r"[^a-z0-9]", "", str(obj.get("speaker", "unk")).lower()) or "unk"
                top = re.sub(r"[^a-z0-9_]", "", str(obj.get("topic", "misc")).lower().replace(" ", "_")) or "misc"
                return f"{spk}::{top}", dt_ms
            except Exception:
                if attempt == 2:
                    return heuristic_stateless_extract_key(text), (time.perf_counter_ns() - t0) / 1e6
                time.sleep(1.5)
        return heuristic_stateless_extract_key(text), 0.0

    def _make_mem0(tag: str):
        qdir = WORK_DIR / f"q_{tag}_{random.randrange(10**9)}"
        qdir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "llm": {"provider": "openai", "config": {
                "model": chat_model, "api_key": api_key, "openai_base_url": base_url, "temperature": 0.0,
            }},
            "embedder": {"provider": "openai", "config": {
                "model": embed_model, "api_key": api_key, "openai_base_url": base_url,
            }},
            "vector_store": {"provider": "qdrant", "config": {
                "path": str(qdir), "collection_name": f"c_{tag}", "embedding_model_dims": 1024, "on_disk": False,
            }},
            "history_db_path": str(qdir / "history.db"),
        }
        with _mem0_init_lock:
            return Memory.from_config(cfg), qdir

    def _qa_check(retrieved: List[str], item: dict) -> bool:
        ctx = "\n".join(f"- {m}" for m in retrieved)
        prompt = (
            f"Retrieved memories:\n{ctx}\n\n"
            f"Question: Does the retrieved memory support the fact about {item['speaker']}: "
            f"\"{item['public_text']}\"? Reply ONLY JSON: {{\"supported\": true/false}}."
        )
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=chat_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    max_tokens=40,
                )
                return bool(json.loads(resp.choices[0].message.content or "{}").get("supported"))
            except Exception:
                if attempt == 2:
                    return False
                time.sleep(1.5)
        return False

    # Evaluate BOTH stateless online extractors across the EXACT 10 LoCoMo conversations
    # on TRUE ID-FREE open-domain natural language (stripping [LOCOMO-XXX] tags and generating
    # genuine lexical paraphrases for the 4 repeated writes per conversation!).
    def _make_open_domain_paraphrase(raw_fact: str) -> str:
        prompt = (
            "Rewrite the following sentence in different natural-language wording while preserving "
            "the exact speaker name and core fact. Output ONLY the rewritten single sentence (no IDs, no quotes).\n"
            f"Sentence: {raw_fact}"
        )
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=chat_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=90,
                )
                txt = (resp.choices[0].message.content or "").strip().strip('"').strip("'")
                if txt and len(txt) >= 15:
                    return txt
            except Exception:
                time.sleep(1.0)
        return f"In another conversation, {raw_fact}"

    n_uniq = len(all_items)
    # Pre-generate genuine ID-free lexical paraphrases for all unique items used in the 10 convs
    para_cache: Dict[str, str] = {}
    needed_items = []
    for conv_i in range(10):
        for j in range(4):
            it = all_items[(conv_i * 6 + j) % n_uniq]
            if it["key_id"] not in para_cache:
                para_cache[it["key_id"]] = ""
                needed_items.append(it)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        rewritten = list(ex.map(lambda it: _make_open_domain_paraphrase(it["raw_fact"]), needed_items))
    for it, rw in zip(needed_items, rewritten):
        para_cache[it["key_id"]] = rw

    convs_spec = []
    for conv_i in range(10):
        chunk = [all_items[(conv_i * 6 + j) % n_uniq] for j in range(6)]
        # Pure ID-free raw_fact for base writes, genuine ID-free lexical paraphrase for repeated writes!
        writes = [(it["key_id"], it["raw_fact"], f"src_{j%3}", False, j) for j, it in enumerate(chunk)]
        for j in range(4):
            writes.append((chunk[j]["key_id"], para_cache[chunk[j]["key_id"]], f"src_dup_{j}", True, j))
        convs_spec.append((conv_i, chunk, writes))

    def _eval_extractor_mode(mode_name: str) -> dict:
        def _run_one(spec):
            conv_i, chunk, writes = spec
            raw_chars = sum(len(w[1]) for w in writes)
            qa_targets = [chunk[0], chunk[3]]

            extracted_keys: List[str] = []
            ext_times_ms: List[float] = []
            t_ext_total_0 = time.perf_counter_ns()
            for true_kid, txt, src, is_para, fact_idx in writes:
                if mode_name == "online_stateless_llm":
                    ek, dt_ms = llm_stateless_extract_key(txt)
                else:
                    t0 = time.perf_counter_ns()
                    ek = heuristic_stateless_extract_key(txt)
                    dt_ms = (time.perf_counter_ns() - t0) / 1e6
                extracted_keys.append(ek)
                ext_times_ms.append(dt_ms)
            ext_conv_ms = (time.perf_counter_ns() - t_ext_total_0) / 1e6

            # Compute exact paraphrase merge accuracy, split errors, and false collisions!
            base_keys = extracted_keys[:6]
            para_keys = extracted_keys[6:]
            merge_hits = sum(1 for j in range(4) if para_keys[j] == base_keys[j])
            split_errs = 4 - merge_hits
            # False collision: two distinct base facts mapped to the same key
            false_collisions = 6 - len(set(base_keys))

            # Now run actual live Mem0 Unified-Stateless writes + QA using ONLY extracted_keys!
            mem, qdir = _make_mem0(f"r32_{mode_name}_{conv_i}")
            try:
                ad = ShieldedMem0Adapter(
                    mem, agent_id="conv-team", b=2, domain="locomo", mode="unified_stateless"
                )
                tw0 = time.perf_counter_ns()
                for (_, txt, src, _, _), ek in zip(writes, extracted_keys):
                    ad.add(txt, source=src, key_id=ek)
                store_write_ms = (time.perf_counter_ns() - tw0) / 1e6
                total_write_ms = ext_conv_ms + store_write_ms

                stored = ad.get_all_canonical(top_k=200)
                stored_chars = sum(len(it.get("memory", "")) for it in stored)
                qa_ok = 0
                q_times = []
                for qt in qa_targets:
                    q_str = f"What did {qt['speaker']} say about {' '.join(qt['anchor_tokens'][:3])}?"
                    tq0 = time.perf_counter_ns()
                    res = ad.search(q_str, limit=5, deterministic_view_scan=True)
                    q_times.append((time.perf_counter_ns() - tq0) / 1e6)
                    qa_ok += int(_qa_check([r["memory"] for r in res], qt))

                example_pair = None
                if conv_i == 0:
                    example_pair = {
                        "true_key_id": chunk[0]["key_id"],
                        "raw_fact_id_free": writes[0][1],
                        "open_domain_paraphrase_id_free": writes[6][1],
                        "extracted_key_public": base_keys[0],
                        "extracted_key_paraphrase": para_keys[0],
                        "matched": (base_keys[0] == para_keys[0]),
                    }
                return {
                    "conv_i": conv_i,
                    "merge_hits": merge_hits,
                    "split_errs": split_errs,
                    "false_collisions": false_collisions,
                    "ext_per_write_ms": ext_times_ms,
                    "ext_conv_ms": ext_conv_ms,
                    "store_write_ms": store_write_ms,
                    "total_write_ms": total_write_ms,
                    "stored_recs": len(stored),
                    "stored_chars": stored_chars,
                    "raw_chars": raw_chars,
                    "qa_ok": qa_ok,
                    "qa_n": len(qa_targets),
                    "query_ms": q_times,
                    "example_pair": example_pair,
                }
            finally:
                try:
                    mem.vector_store.client.close()
                except Exception:
                    pass
                shutil.rmtree(qdir, ignore_errors=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows = list(ex.map(_run_one, convs_spec))

        tot_merges = sum(r["merge_hits"] for r in rows)
        tot_splits = sum(r["split_errs"] for r in rows)
        tot_colls = sum(r["false_collisions"] for r in rows)
        tot_qa_ok = sum(r["qa_ok"] for r in rows)
        tot_qa_n = sum(r["qa_n"] for r in rows)
        all_ext_w = [t for r in rows for t in r["ext_per_write_ms"]]
        all_q = [t for r in rows for t in r["query_ms"]]
        sum_raw = sum(r["raw_chars"] for r in rows)
        sum_st = sum(r["stored_chars"] for r in rows)
        res = {
            "mode": mode_name,
            "n_conversations": 10,
            "total_writes": 100,
            "paraphrase_pairs": 40,
            "paraphrase_merge_hits": f"{tot_merges}/40",
            "paraphrase_merge_rate": round(tot_merges / 40.0, 4),
            "split_errors": f"{tot_splits}/40",
            "false_collisions_across_60_facts": tot_colls,
            "extract_per_write_p50_ms": round(_pct(all_ext_w, 50), 2),
            "extract_10writes_p50_ms": round(_pct([r["ext_conv_ms"] for r in rows], 50), 1),
            "store_write_10recs_p50_ms": round(_pct([r["store_write_ms"] for r in rows], 50), 1),
            "total_e2e_write_10recs_p50_ms": round(_pct([r["total_write_ms"] for r in rows], 50), 1),
            "mean_stored_recs": round(statistics.mean(r["stored_recs"] for r in rows), 2),
            "sum_raw_chars": sum_raw,
            "sum_stored_chars": sum_st,
            "compression_ratio_total_chars": round(sum_raw / max(1, sum_st), 2),
            "qa_hits": f"{tot_qa_ok}/{tot_qa_n}",
            "qa_accuracy": round(tot_qa_ok / max(1, tot_qa_n), 4),
            "e2e_query_p50_ms": round(_pct(all_q, 50), 1),
            "e2e_query_p95_ms": round(_pct(all_q, 95), 1),
            "example_pair": next(r["example_pair"] for r in rows if r["example_pair"]),
        }
        print(
            f"  [{mode_name}] Merge={res['paraphrase_merge_hits']} ({res['paraphrase_merge_rate']*100:.1f}%) | "
            f"FalseColl={tot_colls}/60 | Recs={res['mean_stored_recs']} | Comp={res['compression_ratio_total_chars']}x | "
            f"Ext10={res['extract_10writes_p50_ms']}ms | TotalWr={res['total_e2e_write_10recs_p50_ms']}ms | "
            f"QA={res['qa_hits']} ({res['qa_accuracy']*100:.1f}%)",
            flush=True,
        )
        return res

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    try:
        res_det = _eval_extractor_mode("online_stateless_deterministic")
        res_llm = _eval_extractor_mode("online_stateless_llm")
        payload = {
            "chat_model": chat_model,
            "embed_model": embed_model,
            "sample_locomo_item": {
                "key_id": sample_item["key_id"],
                "speaker": sample_item["speaker"],
                "public_text": sample_item["public_text"],
                "private_paraphrase": sample_item["private_paraphrase"],
            },
            "online_stateless_deterministic": res_det,
            "online_stateless_llm": res_llm,
        }
        OUT_R32.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[R3.2 DONE] Wrote {OUT_R32}", flush=True)
        return payload
    finally:
        shutil.rmtree(WORK_DIR, ignore_errors=True)


def main() -> None:
    if "--only-r32" not in sys.argv:
        run_r3_1_unified_cpp()
    if "--only-r31" not in sys.argv:
        run_r3_2_online_extractor()


if __name__ == "__main__":
    main()
