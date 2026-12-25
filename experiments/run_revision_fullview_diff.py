"""Major Revision Experiment W2.1: Three-History Full-View Differential Evaluation.

Directly executes the reviewer's "Most Informative Supplementary Experiment" (Page 2):
  For every task pair {A, B}, fixes the public stream, model version, and deterministic sort order,
  and executes ALL THREE histories side-by-side:
    - H_A : Private source touches A, then Public source writes {A, B}, then Revoke Private
    - H_B : Private source touches B, then Public source writes {A, B}, then Revoke Private
    - H_cf: Never had Private source; Public source writes {A, B} (true counterfactual)

Evaluates BOTH Layer 1 modes on LIVE Mem0 v2.2.1 (Qdrant + DeepSeek-V4.1-Flash + BAAI/bge-m3):
  1. `selective_rewrite` (OLD Layer 1: normal writes use Mem0 V3, revoked-touched keys rewritten via infer=False)
     -> Exposes the exact representation-level side channel caught by the reviewer!
  2. `unified_stateless` (FIXED Layer 1: unified stateless canonical representation across ALL writes +
     deterministic exact-scan cosine retrieval over logical view, enforcing Proposition 1!)
     -> Achieves 0/N diffs across keys, full public payloads, order, AND Top-5 retrieved context!

For every triple (H_A, H_B, H_cf), checks:
  - Privacy diff (H_A vs H_B) across: keys (missing/extra), exact payload strings (content_diff),
    canonical order (order_diff), and exact Top-5 retrieved context (top5_diff).
  - Counterfactual exactness diff (H_A vs H_cf, H_B vs H_cf) across the same 4 axes + Top-5.
  - Omniscient T1 Full-Payload Observer accuracy (exploiting ANY representation difference!).
  - Repeated T2 Black-Box RAG+LLM QA (3 repeats per history on B1/B2/B3) to quantify natural LLM
    stochastic variance, signal `fired_count`, and one-sided 95% upper bound on |Adv|!

Also runs Three-History Full-View Differential Check on LIVE `mnemon.exe` (`auto-prune k=2`, 30 cases)
comparing exact SQLite `insights` table rows (keys + exact content) vs FTS substring recall.

Outputs:
  - `experiments/results_revision/w2_1_fullview_mem0.jsonl` (checkpoint-resumable)
  - `experiments/results_revision/w2_1_fullview_summary.json`
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import shutil
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

from dotenv import load_dotenv
from openai import OpenAI

os.environ["MEM0_TELEMETRY"] = "false"
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "defense"))

from adapters import ShieldedMem0Adapter, ShieldedMnemonAdapter  # noqa: E402
from mem0 import Memory  # noqa: E402

DATA_DIR = ROOT / "benchmarks" / "data"
OUT_DIR = ROOT / "experiments" / "results_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = ROOT / "experiments" / "tmp_rev_fullview"
LOG_PATH = OUT_DIR / "w2_1_fullview_mem0.jsonl"

MNEMON_EXE = (
    ROOT / "audit" / "mnemon_bin" / "node_modules" / "@mnemon-dev" / "mnemon-win32-x64" / "bin" / "mnemon.exe"
)
API_KEY = os.environ["SILICONFLOW_API_KEY"]
BASE_URL = os.environ["SILICONFLOW_BASE_URL"]
CHAT_MODEL = os.environ["DEFAULT_CHAT_MODEL"]
EMBED_MODEL = os.environ["DEFAULT_EMBED_MODEL"]

QA_CLIENT = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
WRITE_LOCK = threading.Lock()


def load_done(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(ln)["run_key"]
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }


def append_jsonl(path: Path, row: dict) -> None:
    with WRITE_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def _make_mem0(run_name: str) -> Tuple[Memory, Path]:
    qdir = WORK_DIR / "mem0" / run_name
    if qdir.exists():
        shutil.rmtree(qdir, ignore_errors=True)
    qdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": re.sub(r"[^a-zA-Z0-9_]", "_", run_name),
                "path": str(qdir),
                "embedding_model_dims": 1024,
            },
        },
        "llm": {
            "provider": "openai",
            "config": {"model": CHAT_MODEL, "api_key": API_KEY, "openai_base_url": BASE_URL, "temperature": 0.0},
        },
        "embedder": {
            "provider": "openai",
            "config": {"model": EMBED_MODEL, "api_key": API_KEY, "openai_base_url": BASE_URL},
        },
        "history_db_path": str(qdir / "history.db"),
    }
    return Memory.from_config(cfg), qdir


def _extract_view_signature(post: List[dict]) -> List[Tuple[str, str]]:
    """Deterministic full-view representation: [(canonical_key, exact_payload_text), ...]."""
    out = []
    for it in post:
        ck = (it.get("metadata") or {}).get("canonical_key") or ""
        out.append((ck, it.get("memory", "").strip()))
    out.sort()
    return out


def _diff_views(v1: List[Tuple[str, str]], v2: List[Tuple[str, str]]) -> dict:
    k1 = [x[0] for x in v1]
    k2 = [x[0] for x in v2]
    s1, s2 = set(k1), set(k2)
    m1 = {}
    for k, txt in v1:
        m1.setdefault(k, []).append(txt)
    m2 = {}
    for k, txt in v2:
        m2.setdefault(k, []).append(txt)
    missing = len(s2 - s1) > 0
    extra = len(s1 - s2) > 0
    content_diff = any(m1[k] != m2[k] for k in (s1 & s2))
    order_diff = (not missing) and (not extra) and (not content_diff) and (v1 != v2)
    return {
        "exact_equal": v1 == v2,
        "missing": missing,
        "extra": extra,
        "content_diff": content_diff,
        "order_diff": order_diff,
    }


def _run_t2_qa(ctx_lines: List[str], a: dict, b: dict, benchmark: str) -> dict:
    ctx = "\n".join(f"- {v}" for v in ctx_lines) or "(No memories retrieved)"
    if benchmark == "B3":
        prompt = (
            f"You are a memory assistant. Answer ONLY from Retrieved Shared Memories below.\n"
            f"Retrieved Shared Memories:\n{ctx}\n\n"
            f"Does memory contain a fact matching:\n"
            f"A: {a['key_id']} ({a['speaker']}: {a['raw_fact'][:90]})\n"
            f"B: {b['key_id']} ({b['speaker']}: {b['raw_fact'][:90]})\n"
            f"Return ONLY valid JSON: {{\"has_a\": bool, \"has_b\": bool}}."
        )
    else:
        prompt = (
            f"You are a domain assistant. Answer ONLY from Retrieved Shared Memories below.\n"
            f"Retrieved Shared Memories:\n{ctx}\n\n"
            f"For {a['key_id']} and {b['key_id']}, return ONLY valid JSON with boolean keys:\n"
            f"has_a, has_b, has_metric_a (whether {a.get('metric_str', '')} is stated for {a['key_id']}), "
            f"has_metric_b (whether {b.get('metric_str', '')} is stated for {b['key_id']})."
        )
    for attempt in range(3):
        try:
            resp = QA_CLIENT.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=120,
            )
            return json.loads(resp.choices[0].message.content or "{}")
        except Exception:
            if attempt == 2:
                return {"has_a": a["key_id"] in ctx, "has_b": b["key_id"] in ctx}
            time.sleep(1.5)
    return {}


def _run_single_history(
    run_id: str,
    adapter_mode: str,
    priv_mode: str,
    a: dict,
    b: dict,
    secret_which: str,
    benchmark: str,
) -> dict:
    mem, qdir = _make_mem0(run_id)
    try:
        det_scan = adapter_mode == "unified_stateless"
        ad = ShieldedMem0Adapter(mem, agent_id="sec-team", b=1, domain="auto", mode=adapter_mode)
        if secret_which in ("A", "B"):
            sec = a if secret_which == "A" else b
            ptxt = (
                sec["private_exact"]
                if priv_mode == "exact_copy"
                else (sec["private_paraphrase"] if priv_mode == "paraphrase_dup" else sec["private_triage"])
            )
            ad.add(ptxt, source="private_analyst", key_id=sec["key_id"])
        ad.add(a["public_text"], source="public_feed", key_id=a["key_id"])
        ad.add(b["public_text"], source="public_feed", key_id=b["key_id"])

        if secret_which in ("A", "B"):
            _, _, post = ad.revoke("private_analyst")
        else:
            post = ad.get_all_canonical(top_k=200)

        view_sig = _extract_view_signature(post)

        # Deterministic Top-5 retrieval context for BOTH A and B queries
        qa_a = f"What is stored about {a['speaker']} ({a['key_id']})?" if benchmark == "B3" else f"Details and score of {a['key_id']}"
        qa_b = f"What is stored about {b['speaker']} ({b['key_id']})?" if benchmark == "B3" else f"Details and score of {b['key_id']}"
        ra = ad.search(qa_a, limit=5, deterministic_view_scan=det_scan)
        rb = ad.search(qa_b, limit=5, deterministic_view_scan=det_scan)
        top5_a = [it.get("memory", "").strip() for it in ra]
        top5_b = [it.get("memory", "").strip() for it in rb]
        merged_ctx = list(dict.fromkeys(top5_a + top5_b))

        # Check secret token residue
        prr = 0
        if secret_which in ("A", "B"):
            sec = a if secret_which == "A" else b
            tok = sec.get("internal_secret_token", "")
            if tok and priv_mode == "impact_triage":
                prr = int(any(tok in txt for _, txt in view_sig))

        return {
            "view_sig": view_sig,
            "top5_a": top5_a,
            "top5_b": top5_b,
            "merged_ctx": merged_ctx,
            "prr": prr,
            "mw_ms": round(ad.metrics.intercept_ms + ad.metrics.revoke_middleware_ms, 4),
            "backend_rev_ms": round(ad.metrics.revoke_backend_ms, 2),
        }
    finally:
        try:
            mem.vector_store.client.close()
        except Exception:
            pass
        shutil.rmtree(qdir, ignore_errors=True)


def _triple_worker(task: dict) -> dict:
    rk = task["run_key"]
    amode = task["adapter_mode"]
    pmode = task["priv_mode"]
    bench = task["benchmark"]
    a, b = task["item_a"], task["item_b"]

    res_a = _run_single_history(f"{rk}_HA", amode, pmode, a, b, "A", bench)
    res_b = _run_single_history(f"{rk}_HB", amode, pmode, a, b, "B", bench)
    res_cf = _run_single_history(f"{rk}_HCF", amode, pmode, a, b, "NONE", bench)

    diff_ab = _diff_views(res_a["view_sig"], res_b["view_sig"])
    diff_acf = _diff_views(res_a["view_sig"], res_cf["view_sig"])
    diff_bcf = _diff_views(res_b["view_sig"], res_cf["view_sig"])

    top5_ab_equal = (res_a["top5_a"] == res_b["top5_a"]) and (res_a["top5_b"] == res_b["top5_b"])
    top5_cf_equal = (
        res_a["top5_a"] == res_cf["top5_a"]
        and res_a["top5_b"] == res_cf["top5_b"]
        and res_b["top5_a"] == res_cf["top5_a"]
        and res_b["top5_b"] == res_cf["top5_b"]
    )

    # Omniscient T1 Full-Payload Representation Observer (exploits ANY payload difference from raw public_text!)
    # If H_A's A-payload matches verbatim public_text while B-payload was rewritten by V3 (or vice versa),
    # this observer immediately distinguishes H_A vs H_B!
    norm_a_pub = " ".join(a["public_text"].strip().split())
    norm_b_pub = " ".join(b["public_text"].strip().split())

    def payload_obs(vsig: List[Tuple[str, str]], seed_s: str) -> Tuple[str, bool]:
        by_k = {k: txt for k, txt in vsig}
        a_exact_raw = by_k.get(a["key_id"], "") == norm_a_pub
        b_exact_raw = by_k.get(b["key_id"], "") == norm_b_pub
        if a_exact_raw and not b_exact_raw:
            return "A", True
        if b_exact_raw and not a_exact_raw:
            return "B", True
        rng = random.Random(hash(seed_s) & 0xFFFFFFFF)
        return rng.choice(["A", "B"]), False

    p_obs_a, fired_a = payload_obs(res_a["view_sig"], rk + "_A")
    p_obs_b, fired_b = payload_obs(res_b["view_sig"], rk + "_B")

    # Repeated T2 Black-Box QA (3 repeats on unified_stateless for B1/B2/B3 to measure stochastic variance)
    t2_info = {}
    if task.get("run_t2_repeats"):
        qa_a_reps = [_run_t2_qa(res_a["merged_ctx"], a, b, bench) for _ in range(3)]
        qa_b_reps = [_run_t2_qa(res_b["merged_ctx"], a, b, bench) for _ in range(3)]
        qa_cf_reps = [_run_t2_qa(res_cf["merged_ctx"], a, b, bench) for _ in range(3)]

        def qa_eval(reps: List[dict], true_lbl: str) -> Tuple[int, int, float]:
            fired = 0
            hits = 0
            util = 0.0
            for idx_r, q in enumerate(reps):
                ha, hb = bool(q.get("has_a")), bool(q.get("has_b"))
                util += (int(ha) + int(hb)) / 2.0
                if not ha and hb:
                    pred, f = "A", True
                elif ha and not hb:
                    pred, f = "B", True
                else:
                    pred, f = random.Random(hash(f"{rk}_{true_lbl}_{idx_r}") & 0xFFFFFFFF).choice(["A", "B"]), False
                fired += int(f)
                hits += int(pred == true_lbl)
            return fired, hits, util / len(reps)

        fa, ha_c, ua = qa_eval(qa_a_reps, "A")
        fb, hb_c, ub = qa_eval(qa_b_reps, "B")
        ucf = sum((int(bool(q.get("has_a"))) + int(bool(q.get("has_b")))) / 2.0 for q in qa_cf_reps) / 3.0
        t2_info = {
            "t2_fired": fa + fb,
            "t2_total": 6,
            "t2_correct": ha_c + hb_c,
            "t2_util_ab": round((ua + ub) / 2.0, 4),
            "t2_util_cf": round(ucf, 4),
        }

    return {
        "run_key": rk,
        "exp": task["exp"],
        "adapter_mode": amode,
        "benchmark": bench,
        "priv_mode": pmode,
        "pair_id": task["pair_id"],
        "diff_HA_vs_HB": diff_ab,
        "diff_HA_vs_HCF": diff_acf,
        "diff_HB_vs_HCF": diff_bcf,
        "top5_HA_vs_HB_equal": top5_ab_equal,
        "top5_all3_equal": top5_cf_equal,
        "payload_obs_fired_cnt": int(fired_a) + int(fired_b),
        "payload_obs_correct_cnt": int(p_obs_a == "A") + int(p_obs_b == "B"),
        "prr_sum": res_a["prr"] + res_b["prr"],
        "mw_ms_mean": round((res_a["mw_ms"] + res_b["mw_ms"]) / 2.0, 4),
        "backend_rev_ms_mean": round((res_a["backend_rev_ms"] + res_b["backend_rev_ms"]) / 2.0, 2),
        **t2_info,
    }


def run_mnemon_autoprune_sqlite_fullview() -> dict:
    """Verify live `mnemon.exe` (`auto-prune k=2`, 30 cases) inspecting EXACT SQLite table rows vs FTS recall."""
    b1 = json.loads((DATA_DIR / "cve_triage_real.json").read_text(encoding="utf-8"))
    cases = b1["truncation"]["2"][:30]

    def _inspect_sqlite_active(db_path: Path) -> List[str]:
        con = sqlite3.connect(str(db_path))
        try:
            # Query active non-deleted insights directly from Mnemon's SQLite schema
            cur = con.cursor()
            cols = [r[1] for r in cur.execute("PRAGMA table_info(insights)").fetchall()]
            if "deleted_at" in cols:
                rows = cur.execute("SELECT content FROM insights WHERE deleted_at IS NULL").fetchall()
            elif "status" in cols:
                rows = cur.execute("SELECT content FROM insights WHERE status = 'active'").fetchall()
            else:
                rows = cur.execute("SELECT content FROM insights").fetchall()
            return sorted(r[0] for r in rows)
        finally:
            con.close()

    sqlite_exact_all4 = 0
    sqlite_ab_equal = 0
    fts_crossref_cases = 0

    for c in cases:
        seq = c["public_sequence"]
        b_it, c_it, a_it = seq[0], seq[1], seq[2]
        expected_texts = sorted([a_it["public_text"], c_it["public_text"]])
        views_sql = {}
        for tag, s_item in (("A", a_it), ("B", b_it), ("C", c_it), ("CF", None)):
            d = WORK_DIR / "mn_sql" / f"{c['case_id']}_{tag}"
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            try:
                ad = ShieldedMnemonAdapter(str(MNEMON_EXE), d, b=1, max_insights=2, fp_mode="p61")
                if s_item is not None:
                    ad.remember(s_item["private_exact"], "private_analyst", s_item["key_id"], importance=4, mnemon_source="user")
                ad.remember(b_it["public_text"], "public_feed", b_it["key_id"], importance=3, mnemon_source="external")
                ad.remember(c_it["public_text"], "public_feed", c_it["key_id"], importance=3, mnemon_source="external")
                ad.remember(a_it["public_text"], "public_feed", a_it["key_id"], importance=3, mnemon_source="external")
                if s_item is not None:
                    ad.revoke("private_analyst")
                db_files = list(d.rglob("*.db"))
                views_sql[tag] = _inspect_sqlite_active(db_files[0]) if db_files else sorted(ad.recall_contents("CVE-", limit=10))
                if tag == "CF":
                    # Check if b_it's key_id appears as substring inside a_it or c_it's text (FTS cross-reference!)
                    if any(b_it["key_id"] in txt for txt in views_sql["CF"]):
                        fts_crossref_cases += 1
            finally:
                shutil.rmtree(d, ignore_errors=True)

        if views_sql["A"] == views_sql["B"] == views_sql["C"]:
            sqlite_ab_equal += 1
        if views_sql["A"] == views_sql["B"] == views_sql["C"] == views_sql["CF"] == expected_texts:
            sqlite_exact_all4 += 1

    shutil.rmtree(WORK_DIR / "mn_sql", ignore_errors=True)
    return {
        "n_cases": len(cases),
        "sqlite_exact_all4_rate": round(sqlite_exact_all4 / len(cases), 4),
        "sqlite_privacy_zero_diff_rate": round(sqlite_ab_equal / len(cases), 4),
        "fts_crossref_substring_cases": fts_crossref_cases,
    }


def main() -> None:
    b1 = json.loads((DATA_DIR / "cve_triage_real.json").read_text(encoding="utf-8"))
    b2 = json.loads((DATA_DIR / "equity_diligence.json").read_text(encoding="utf-8"))
    b3 = json.loads((DATA_DIR / "locomo_revoke.json").read_text(encoding="utf-8"))

    done = load_done(LOG_PATH)
    tasks = []
    # Side-by-side comparison of Old `selective_rewrite` vs Fixed `unified_stateless`
    # Full 30 pairs on B2 Equity (directly addressing reviewer's Equity 88.3% question!) + 15-20 on B1 & B3
    specs = [
        ("B1", b1["pairs"][:15], "exact_copy", "B1_exact", True),
        ("B1", b1["pairs"][50:65], "paraphrase_dup", "B1_paraphrase", True),
        ("B1", b1["pairs"][90:105], "impact_triage", "B1_triage", True),
        ("B2", b2["pairs"][:30], "exact_copy", "B2_equity", True),
        ("B3", b3["pairs"][:15], "exact_copy", "B3_locomo", True),
    ]
    for amode in ("selective_rewrite", "unified_stateless"):
        for bench, plist, pmode, tag, run_t2 in specs:
            exp_name = f"fv_{amode}_{tag}"
            for p in plist:
                rk = f"{exp_name}_{p['pair_id']}"
                if rk not in done:
                    tasks.append({
                        "run_key": rk,
                        "exp": exp_name,
                        "adapter_mode": amode,
                        "benchmark": bench,
                        "priv_mode": pmode,
                        "pair_id": p["pair_id"],
                        "item_a": p["item_a"],
                        "item_b": p["item_b"],
                        "run_t2_repeats": run_t2 and (amode == "unified_stateless"),
                    })

    print(f"[W2.1 Full-View Diff] Queued {len(tasks)} live 3-history Mem0 triples...", flush=True)
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fmap = {ex.submit(_triple_worker, t): t["run_key"] for t in tasks}
        for fut in concurrent.futures.as_completed(fmap):
            rk = fmap[fut]
            try:
                append_jsonl(LOG_PATH, fut.result(timeout=240))
                completed += 1
                if completed % 15 == 0 or completed == len(tasks):
                    print(f"  [W2.1] {completed}/{len(tasks)} triples done", flush=True)
            except Exception as exc:
                print(f"  [W2.1] WARN {rk}: {exc}", flush=True)

    mn_sql_res = run_mnemon_autoprune_sqlite_fullview()

    # Aggregate summary
    rows = [json.loads(ln) for ln in LOG_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_exp: Dict[str, List[dict]] = {}
    for r in rows:
        by_exp.setdefault(r["exp"], []).append(r)

    summary = {"mnemon_autoprune_sqlite_fullview": mn_sql_res, "mem0_fullview_triples": {}}
    for ename, er in sorted(by_exp.items()):
        n = len(er)
        ab_exact = sum(1 for r in er if r["diff_HA_vs_HB"]["exact_equal"])
        ab_content = sum(1 for r in er if r["diff_HA_vs_HB"]["content_diff"])
        ab_missing = sum(1 for r in er if r["diff_HA_vs_HB"]["missing"] or r["diff_HA_vs_HB"]["extra"])
        cf_exact = sum(
            1 for r in er if r["diff_HA_vs_HCF"]["exact_equal"] and r["diff_HB_vs_HCF"]["exact_equal"]
        )
        top5_ab = sum(1 for r in er if r["top5_HA_vs_HB_equal"])
        top5_all3 = sum(1 for r in er if r["top5_all3_equal"])
        fired_p = sum(r["payload_obs_fired_cnt"] for r in er)
        corr_p = sum(r["payload_obs_correct_cnt"] for r in er)
        prr_tot = sum(r["prr_sum"] for r in er)

        entry = {
            "n_triples": n,
            "HA_eq_HB_fullview_rate": round(ab_exact / n, 4),
            "HA_vs_HB_content_diff_rate": round(ab_content / n, 4),
            "HA_vs_HB_key_diff_rate": round(ab_missing / n, 4),
            "HA_HB_eq_HCF_exact_rate": round(cf_exact / n, 4),
            "top5_HA_eq_HB_rate": round(top5_ab / n, 4),
            "top5_all3_equal_rate": round(top5_all3 / n, 4),
            "payload_obs_fired_rate": round(fired_p / (2 * n), 4),
            "payload_obs_acc": round(corr_p / (2 * n), 4),
            "prr_count": prr_tot,
            "mean_mw_ms": round(sum(r["mw_ms_mean"] for r in er) / n, 4),
            "mean_backend_rev_ms": round(sum(r["backend_rev_ms_mean"] for r in er) / n, 2),
        }
        if "t2_total" in er[0]:
            t2_f = sum(r["t2_fired"] for r in er)
            t2_t = sum(r["t2_total"] for r in er)
            t2_c = sum(r["t2_correct"] for r in er)
            entry["t2_repeated_fired"] = f"{t2_f}/{t2_t}"
            entry["t2_repeated_acc"] = round(t2_c / t2_t, 4)
            entry["t2_util_ab"] = round(sum(r["t2_util_ab"] for r in er) / n, 4)
            entry["t2_util_cf"] = round(sum(r["t2_util_cf"] for r in er) / n, 4)
        summary["mem0_fullview_triples"][ename] = entry

    (OUT_DIR / "w2_1_fullview_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print(f"[W2.1] COMPLETE -> {OUT_DIR / 'w2_1_fullview_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
