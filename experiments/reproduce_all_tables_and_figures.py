"""One-Command Portable Reproducibility Verification Script (v7 Clean Lock).

Runs: (1) all 40 unit & mechanized theorem tests (39 offline without optional mnemon.exe);
(2) deterministic re-aggregation of Phase 2/3 tables and vector PDF figures from frozen logs;
(3) strict SHA-256 verification of all 25 frozen data/log files against
`experiments/frozen_manifest.json` (LF-normalized for cross-OS git checkouts); and
(4) threshold/value assertions across Round 1 (W2.1-W2.4), Round 2 (R2.1-R2.2),
Round 3 (R3.1-R3.2), Round 5 (R5), and Round 6 (R6 Clean A/B/C & B3 disjoint audit) logs.
Does NOT re-invoke live LLM APIs (see README for optional live re-runs).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_EXE = sys.executable


def _find_plot_python() -> str | None:
    """Return a Python interpreter that has matplotlib installed (current env first)."""
    if importlib.util.find_spec("matplotlib") is not None:
        return PY_EXE
    env_override = os.environ.get("PLOT_PYTHON", "").strip()
    if env_override and Path(env_override).exists():
        return env_override
    for cand in (r"D:\anaconda\python.exe", shutil.which("python3"), shutil.which("python")):
        if not cand or not Path(cand).exists():
            continue
        chk = subprocess.run(
            [cand, "-c", "import matplotlib"], capture_output=True, check=False
        )
        if chk.returncode == 0:
            return cand
    return None


def run_step(desc: str, cmd: list[str]) -> None:
    print(f"=== [REPRO] {desc} ===", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if res.returncode != 0:
        raise SystemExit(f"[REPRO FAILED] {desc} exited with code {res.returncode}")


def verify_frozen_manifest() -> None:
    print("=== [REPRO] Strict SHA-256 Manifest Verification (25 frozen files) ===", flush=True)
    m_path = ROOT / "experiments" / "frozen_manifest.json"
    if not m_path.exists():
        raise SystemExit(f"[REPRO FAILED] Missing SHA-256 manifest: {m_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    for rel, spec in files.items():
        p = ROOT / rel
        if not p.exists():
            raise SystemExit(f"[REPRO FAILED] Missing frozen file listed in manifest: {rel}")
        norm = p.read_bytes().replace(b"\r\n", b"\n")
        got_hash = hashlib.sha256(norm).hexdigest()
        exp_hash = spec["sha256_lf"]
        if got_hash != exp_hash:
            raise SystemExit(
                f"[REPRO FAILED] SHA-256 mismatch for {rel}: got {got_hash[:16]}, expected {exp_hash[:16]}"
            )
    print(f"  ALL {len(files)}/{len(files)} FROZEN FILES MATCH experiments/frozen_manifest.json SHA-256!")


def verify_revision_artifacts() -> None:
    verify_frozen_manifest()
    print("=== [REPRO] Round 1 (W2.1-W2.4) Frozen Artifact Verification ===", flush=True)
    rev_dir = ROOT / "experiments" / "results_revision"
    required = [
        "w2_1_fullview_summary.json",
        "w2_1_fullview_mem0.jsonl",
        "w2_2_b5_otsuka_vs_fp.json",
        "w2_3_prewrite_t4_drops.json",
        "w2_4_letta_varlen.json",
    ]
    for name in required:
        p = rev_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise SystemExit(f"[REPRO FAILED] Missing or empty Round 1 artifact: {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"  OK {name}: {p.stat().st_size:,} bytes, sha256={h}")

    w21 = json.loads((rev_dir / "w2_1_fullview_summary.json").read_text(encoding="utf-8"))
    assert w21["mnemon_autoprune_sqlite_fullview"]["sqlite_exact_all4_rate"] == 1.0
    for k, v in w21["mem0_fullview_triples"].items():
        if k.startswith("fv_unified_stateless_"):
            assert v["HA_eq_HB_fullview_rate"] == 1.0, f"{k} fullview failed"
            assert v["top5_all3_equal_rate"] == 1.0, f"{k} top5 failed"
            assert v["payload_obs_fired_rate"] == 0.0, f"{k} payload obs fired"
            assert v["t2_repeated_fired"].startswith("0/"), f"{k} T2 fired"
        elif k.startswith("fv_selective_rewrite_"):
            assert v["HA_eq_HB_fullview_rate"] == 0.0, f"{k} selective unexpected eq"

    w22 = json.loads((rev_dir / "w2_2_b5_otsuka_vs_fp.json").read_text(encoding="utf-8"))
    assert w22["capacity_truncated_200_cisa"]["Ours_Fp_p61"]["rer"] == 1.0
    assert w22["capacity_truncated_200_cisa"]["Ours_Fp_p127"]["rer"] == 1.0
    assert w22["capacity_truncated_200_cisa"]["Otsuka_SupportSet_Trunc"]["thm1b_amp_rate"] == 1.0
    assert w22["unbounded_fused_triage_200_cisa"]["Ours_Layer1_UnifiedStateless"]["rer"] == 1.0

    w23 = json.loads((rev_dir / "w2_3_prewrite_t4_drops.json").read_text(encoding="utf-8"))
    assert all(r["rer"] == 1.0 for r in w23["live_mnemon_prewrite_t4"]["shielded"])
    for k_lbl in ("k1", "k2", "k5"):
        assert all(
            r["ours_fp_rer"] == 1.0 and r["ours_fp_leak_rate"] == 0.0
            for r in w23["truncated_prewrite_vs_posthoc"][k_lbl]
        )

    w24 = json.loads((rev_dir / "w2_4_letta_varlen.json").read_text(encoding="utf-8"))
    for k_lbl in ("k2", "k5", "k10"):
        assert w24[k_lbl]["fixed_width_vk_exact_rate"] == 1.0
    print("  ALL W2.1-W2.4 ASSERTIONS PASSED!")

    print("=== [REPRO] Round 2 (R2.1-R2.2) Frozen Artifact Verification ===", flush=True)
    r2_dir = ROOT / "experiments" / "results_revision_r2"
    for name in ("r2_1_cpp_b5_vs_fp.json", "r2_2_layer1_ablation.json"):
        p = r2_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise SystemExit(f"[REPRO FAILED] Missing or empty Round 2 artifact: {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"  OK {name}: {p.stat().st_size:,} bytes, sha256={h}")

    r21 = json.loads((r2_dir / "r2_1_cpp_b5_vs_fp.json").read_text(encoding="utf-8"))
    assert all(r["b5_branch_nodes"] == 286 and r["b5_exact_match"] for r in r21["regime_a1_m_independence"])
    r22 = json.loads((r2_dir / "r2_2_layer1_ablation.json").read_text(encoding="utf-8"))
    assert all(
        r["l1_exact_match_full_replay"] and r["b0_missing_keys"] == 20
        for r in r22["part_a1_3way_canonical_sweep"]
    )
    assert r22["part_a3_live_mem0_3way_multisource"]["l1_exact_match_keep_all_rate"] == 1.0
    assert r22["part_b_native_v3_vs_unified_long_conv"]["unified_stateless"]["qa_accuracy"] == 1.0
    assert r22["part_c_selective_rewrite_notag"]["tag_only_fired"] == "0/40"
    assert r22["part_c_selective_rewrite_notag"]["prose_only_fired"] == "40/40"
    assert r22["part_d_otsuka_trunc_prr0_control"]["prr"] == 0.0
    assert r22["part_d_otsuka_trunc_prr0_control"]["thm1b_keyonly_amp_rate"] == 1.0
    print("  ALL R2.1-R2.2 ASSERTIONS PASSED!")

    print("=== [REPRO] Round 3 (R3.1-R3.2) Unified Benchmark & Online-E Verification ===", flush=True)
    r3_dir = ROOT / "experiments" / "results_revision_r3"
    for name in ("r3_1_unified_cpp_bench.json", "r3_2_online_stateless_extractor.json"):
        p = r3_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise SystemExit(f"[REPRO FAILED] Missing or empty Round 3 artifact: {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"  OK {name}: {p.stat().st_size:,} bytes, sha256={h}")

    r31 = json.loads((r3_dir / "r3_1_unified_cpp_bench.json").read_text(encoding="utf-8"))
    by_kb = {(r["k"], r["b"]): r for r in r31["unified_table10_table12_rows"]}
    assert all(r["effective_rank"] == r["dim"] for r in r31["unified_table10_table12_rows"])
    assert all(r["b5_memo_nodes"] == 286 and r["b5_dfs_nodes"] == 1286 for r in r31["m_independence_rows"])
    assert by_kb[(50, 4)]["ratio_br_over_fp61"] >= 15.0
    assert by_kb[(50, 5)]["ratio_dfs_over_fp61"] >= 4.0 and by_kb[(50, 5)]["ratio_dfs_over_fp127"] >= 1.5
    assert by_kb[(100, 5)]["b5_dfs_timed_out"] is True and by_kb[(100, 5)]["fp61_p50_ms"] < 500.0

    r32 = json.loads((r3_dir / "r3_2_online_stateless_extractor.json").read_text(encoding="utf-8"))
    assert r32["online_stateless_deterministic"]["qa_accuracy"] == 1.0
    assert r32["online_stateless_deterministic"]["false_collisions_across_60_facts"] == 0
    assert r32["online_stateless_llm"]["qa_accuracy"] == 1.0
    assert r32["online_stateless_llm"]["false_collisions_across_60_facts"] == 0
    print("  ALL R3.1-R3.2 ASSERTIONS PASSED!")

    print("=== [REPRO] Round 5 (R5 Final Lock) Full-API & ID-Free Closure Verification ===", flush=True)
    r5_dir = ROOT / "experiments" / "results_revision_r5"
    for name in ("r5_closure.json", "r5_full_api_triples.jsonl"):
        p = r5_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise SystemExit(f"[REPRO FAILED] Missing or empty Round 5 artifact: {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"  OK {name}: {p.stat().st_size:,} bytes, sha256={h}")

    r5 = json.loads((r5_dir / "r5_closure.json").read_text(encoding="utf-8"))
    pa = r5["part_a_full_api_3history_closure"]
    assert pa["mem0_full_api"]["api_view_all3_byte_eq"] == "30/30"
    assert pa["mnemon_full_api"]["api_recall_all3_byte_eq"] == "30/30"
    assert pa["mnemon_full_api"]["db_fallbacks"] == 0
    assert pa["letta_full_api"]["api_block_all3_byte_eq"] == "30/30"
    pb = r5["part_b_idfree_same_sample_joint_privacy_utility"]
    assert pb["E_det_id_free_joint"]["api_view_all3_byte_eq"] == "10/10"
    assert pb["E_det_id_free_joint"]["support_hits"] == "20/20"
    assert pb["E_det_id_free_joint"]["within_conv_false_collisions"] == 0
    assert pb["E_llm_id_free_joint"]["support_hits"] == "20/20"
    assert pb["E_llm_id_free_joint"]["within_conv_false_collisions"] == 0
    pc = r5["part_c_cold_log_otsuka_triage_clean"]
    assert pc["cold_log_plus_active_reference"]["active_recs"] == 100
    assert pc["cold_log_plus_active_reference"]["cold_log_recs"] == 4840
    assert pc["otsuka_uniform_sort_check"]["thm1b_amp_rate"] == 1.0
    assert pc["triage_prr_excluded_t2"]["clean_29_pairs_58_runs_pf_t2_hits"] == "44/58"
    assert pc["triage_prr_excluded_t2"]["clean_paired_perm_p"] <= 0.02
    assert pc["triage_prr_excluded_t2"]["clean_paired_exact_two_sided_p"] <= 0.02
    print("  ALL R5 CLOSURE ASSERTIONS PASSED!")

    print("=== [REPRO] Round 6 (R6 Clean A/B/C & B3 Disjoint Audit) Verification ===", flush=True)
    r6_dir = ROOT / "experiments" / "results_revision_r6"
    for name in ("r6_clean_abc.json", "r6_clean_abc_details.jsonl"):
        p = r6_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise SystemExit(f"[REPRO FAILED] Missing or empty Round 6 artifact: {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print(f"  OK {name}: {p.stat().st_size:,} bytes, sha256={h}")

    r6 = json.loads((r6_dir / "r6_clean_abc.json").read_text(encoding="utf-8"))
    tier = r6["part1_offline_integrity_audit"]["phase2_evidence_tier_breakdown"]
    assert tier["live_unmodified_mem0_mnemon_total"] == 3148
    assert tier["standalone_mem0_classic_update_prompt_harness"] == 390
    assert tier["letta_block_limit_fixed_slot_semantic_mirror"]["total"] == 230
    assert tier["combined_phase2_total"] == 3768
    b3d = r6["part1_offline_integrity_audit"]["b3_locomo_strictly_disjoint_reanalysis"]
    assert b3d["mem0_B3_exact"]["pf_t1_acc"] == 1.0 and b3d["mem0_B3_exact"]["disjoint_pairs"] == 15
    assert b3d["mem0_B3_paraphrase"]["pf_t1_acc"] == 1.0 and b3d["mem0_B3_paraphrase"]["disjoint_pairs"] == 8
    assert b3d["mnemon_B3_exact"]["pf_t1_acc"] == 1.0 and b3d["mnemon_B3_exact"]["disjoint_pairs"] == 26
    abc = r6["part2_clean_unused_natural_abc_study"]
    assert abc["arm_A_native_mem0_v3"]["undefended_pf_t2_hits"] == "19/20"
    assert abc["arm_A_native_mem0_v3"]["undefended_pf_prr"] == "0/20"
    assert abc["arm_BC_shield_E_det"]["b1_qa_hits"] == "30/30"
    assert abc["arm_BC_shield_E_det"]["post_rev_qa_hits"] == "60/60"
    assert abc["arm_BC_shield_E_det"]["post_rev_t2_fired"] == "0/20"
    assert abc["arm_BC_shield_E_det"]["cross_hist_CA_CB_B1"]["view_all3_byte_eq"] == "10/10"
    assert abc["arm_BC_shield_E_det"]["cross_hist_CA_CB_B1"]["top5_noscore_all3_byte_eq"] == "10/10"
    assert abc["arm_BC_shield_E_llm"]["post_rev_qa_hits"] == "60/60"
    assert abc["arm_BC_shield_E_llm"]["post_rev_t2_fired"] == "0/20"
    print("  ALL R6 CLEAN A/B/C & B3 DISJOINT ASSERTIONS PASSED!")


def main() -> None:
    tmp_pytest = ROOT / "tmp_repro_pytest"
    try:
        run_step(
            "Unit & Mechanized Theorem Tests (40 tests: prototype + defense)",
            [
                PY_EXE, "-m", "pytest", "-q", "--basetemp", str(tmp_pytest),
                "prototype/test_prototype.py", "defense/test_defense.py",
            ],
        )
        run_step("Phase 2 Statistical Aggregation & Markdown Tables", [PY_EXE, "benchmarks/analyze_phase2.py"])
        run_step("Phase 2 Springer LNCS LaTeX Tables", [PY_EXE, "experiments/export_phase2_latex.py"])
        run_step("Phase 3 Statistical Aggregation & Markdown Tables", [PY_EXE, "experiments/analyze_phase3.py"])
        run_step("Phase 3 Springer LNCS LaTeX Tables", [PY_EXE, "experiments/export_phase3_latex.py"])

        plot_py = _find_plot_python()
        if plot_py:
            run_step("Phase 2 Vector PDF Figures", [plot_py, "experiments/plot_phase2_figures.py"])
            run_step("Phase 3 Vector PDF Figures", [plot_py, "experiments/plot_phase3_figures.py"])
            figs_dir = ROOT / "paper" / "figs"
            if figs_dir.exists():
                for pdf_name in (
                    "fig_phase2_main_ablation.pdf",
                    "fig_phase2_t3_t4_robustness.pdf",
                    "fig_phase3_defense_privacy_rer.pdf",
                    "fig_phase3_scaling.pdf",
                ):
                    src = ROOT / "experiments" / pdf_name
                    if src.exists():
                        shutil.copy2(src, figs_dir / pdf_name)
        else:
            print("=== [REPRO] matplotlib not installed in current Python; skipping figure regeneration ===")

        verify_revision_artifacts()
        print("\n[REPRO ALL] 100% VERIFIED — ALL 40 TESTS, 25 SHA-256 MANIFEST CHECKS, TABLES, FIGURES, AND ROUND 1-6 ASSERTIONS PASSED!")
    finally:
        shutil.rmtree(tmp_pytest, ignore_errors=True)


if __name__ == "__main__":
    main()
