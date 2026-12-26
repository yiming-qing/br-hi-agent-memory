# What Is Missing After Revocation? Bounded-Revocation History Independence for Deduplicated Agent Memory

Official reproducibility artifact for the ESORICS 2027 submission. This repository contains the complete source code, zero-division C++17 dual-prime Mersenne $\mathbb{F}_p$ linear-basis engine (plus same-language C++17 naive, memoized visible-source-branched, and zero-memo $O(n+k+b)$ DFS $B_5$ implementations), production framework adapters (Mem0 v2.2.1, Mnemon v1.0.0, Letta v0.16.8), frozen benchmark datasets, all per-case JSONL/JSON experimental logs, the standalone formal proof document (`docs/formal_proofs.pdf`), and a one-command offline verification script.

---

## 1. Quick Start (<60s Full Offline Verification)

No API keys or network access are required to verify all 40 mechanized theorem/defense tests (39 offline without optional `mnemon.exe`), strict SHA-256 integrity of all 25 frozen data/log files against `experiments/frozen_manifest.json`, deterministic offline log re-aggregation of tables/figures, and Round 1–6 threshold assertions:

```bash
pip install -r requirements.txt
python experiments/reproduce_all_tables_and_figures.py
```

**Cross-platform C++17 engine:** `defense/fp_basis_engine.py` automatically compiles `defense/fp_basis_engine.cpp` with `g++`/`clang++ -O3 -std=c++17 -shared` into `.so` (Linux), `.dylib` (macOS), or `.dll` (Windows) if a precompiled binary for your OS is not present. Manual build:
```bash
# Linux
g++ -O3 -std=c++17 -shared -fPIC -o defense/fp_basis_engine.so defense/fp_basis_engine.cpp
# macOS
clang++ -O3 -std=c++17 -shared -fPIC -o defense/fp_basis_engine.dylib defense/fp_basis_engine.cpp
# Windows (MinGW-w64)
g++ -O3 -std=c++17 -shared -static -o defense/fp_basis_engine.dll defense/fp_basis_engine.cpp
```

> **Note on Mnemon binary test:** `defense/test_defense.py::test_live_mnemon_adapter_layer1_and_layer2` automatically skips if `@mnemon-dev/mnemon@1.0.0` is not installed locally; all 39 remaining C++17, theorem, tie-safe Top-5 (720 permutations), strict metadata/order drift, Letta full-API block byte-equality, write-closed exhaustion, async-merge, and Otsuka $\mathsf{PRR}=0$ tests run completely offline (40/40 pass with Mnemon installed).

---

## 2. Repository Structure & Paper Table/Figure Mapping

| Path | Paper Artifacts Covered |
|---|---|
| `defense/fp_basis_engine.cpp`, `defense/fp_basis_engine.py` | C++17 zero-division $p_{61}=2^{61}-1$ & $p_{127}=2^{127}-1$ engine + C++17 `b5_naive_enum_compact`, `b5_visible_branch_compact` (memoized), and `b5_dfs_nomemo_compact` (zero-memo $O(n+k+b)$ DFS) |
| `defense/middleware.py`, `defense/adapters.py`, `defense/baselines_extended.py` | Layer 1 Unified Stateless Shadow, Layer 2 Mergeable Dynamic $\mathbb{F}_p$ Sketch (Alg. 2 fail-closed `degraded` guard), Mem0/Mnemon/Letta adapters, Otsuka support-set baseline (`unified_public_payload`) |
| `prototype/test_prototype.py`, `defense/test_defense.py` | Full 40-test suite (15,055-case 128-bit arithmetic verification, C++17 300-history $B_5$ equivalence across naive/memo/DFS, 720-permutation tie-safe Top-5, strict external-interface metadata/order drift, Letta full-API block byte-equality, write-closed post-exhaustion, async shard merge, $O(T(b+1))$ strict space, Otsuka $\mathsf{PRR}=0$) |
| `experiments/frozen_manifest.json` | LF-normalized SHA-256 manifest verified strictly for all 25 frozen benchmark/result files by `experiments/reproduce_all_tables_and_figures.py` |
| `benchmarks/data/` | SHA-256 frozen benchmarks (`cve_triage_real.json`, `equity_diligence.json`, `locomo_revoke.json`, `manifest.json`) |
| `benchmarks/results/*.jsonl` | 3,768 undefended RQ1/RQ2 per-case live runs (**Tables 3–5, Figs. 1–2**) |
| `experiments/results_phase3/` | 1,645 Phase 3 live baseline defense runs + 7-baseline stress & space scaling (**Tables 6 & 9, Figs. 4–5**) |
| `experiments/results_revision/` | Round 1 logs: `w2_1_fullview_mem0.jsonl` & `w2_1_fullview_summary.json` (**Table 7**), `w2_2_b5_otsuka_vs_fp.json`, `w2_3_prewrite_t4_drops.json` (1,000 live Mnemon pre-write T4 drops), `w2_4_letta_varlen.json` (200-case Letta audit) |
| `experiments/results_revision_r2/` | Round 2 logs: `r2_1_cpp_b5_vs_fp.json`, `r2_2_layer1_ablation.json` (**Table 7 No-Tag, Table 8(a)/(b) & local NumPy scan, Table 9 Otsuka $\mathsf{PRR}=0$ control**) |
| `experiments/results_revision_r3/` | Round 3 unified logs: `r3_1_unified_cpp_bench.json` (**unified source for Tables 10 & 12 and Fig. 5(c)**, incl. memoized `Br-B5` and zero-memo `DFS-B5`), `r3_2_online_stateless_extractor.json` (**Table 8(b) ID-free open-domain online $E_{\mathrm{det}}/E_{\mathrm{LLM}}$**) |
| `experiments/results_revision_r5/` | Round 5 logs: `r5_closure.json` & `r5_full_api_triples.jsonl` (**Table 7 full-API closure across Mem0, Mnemon, and Letta fixed-slot mirror; Table 8(a) cold-log+active baseline; Table 9 priority-resorted Otsuka; Table 3 clean 29-pair two-sided triage sensitivity**) |
| `experiments/results_revision_r6/` | Round 6 clean integrity & A/B/C logs: `r6_clean_abc.json` & `r6_clean_abc_details.jsonl` (**exact Phase 2 evidence-tier breakdown 3,148 live + 390 Classic UPDATE harness + 230 Letta mirror; strictly fact-disjoint B3 LoCoMo reanalysis; Table 8(b) 10-conv unused, zero-overlap, ID-free natural LoCoMo A/A_PF/B1-B2/C_A-C_B distractor study with Top-5 competition & same-history noise control**) |
| `docs/formal_proofs.pdf`, `docs/formal_proofs.tex` | Standalone 19-page complete formal proofs for all definitions, lemmas, theorems, and propositions |

---

## 3. Per-Case JSONL Log Schema

All per-case live runs in `benchmarks/results/*.jsonl`, `experiments/results_phase3/*.jsonl`, and `experiments/results_revision/w2_1_fullview_mem0.jsonl` follow a flat JSONL structure (one JSON object per trial/scenario):

- `run_key` / `pair_id`: Unique deterministic case identifier (linking to `benchmarks/data/*.json`).
- `mode`: Execution configuration (e.g., `unified_stateless`, `selective_rewrite`, `selective_rewrite_notag`, `pf`, `pbf`).
- `view_sig` / `HA_eq_HB`: Canonical serialized active-view digest and three-history ($H_A, H_B, H_{\mathrm{CF}}$) equality indicator.
- `top5`: Deterministic top-5 retrieved key/text list used for T2 black-box QA evaluation.
- `fired` / `acc` / `prr`: Observer rule firing flag, distinguishing accuracy, and positive residue rate.
- `mw_ms`, `backend_rev_ms`: Middleware latency and end-to-end backend revocation latency (ms).

---

## 4. Re-Running Live LLM Experiments (Optional)

All offline verification, C++17 benchmarks (`experiments/run_r3_aligned_benchmarks.py --only-r31`), table exports, and unit tests run without API keys. To re-run live LLM benchmarks (Mem0/Letta/online $E_{\mathrm{LLM}}$), copy `.env.example` to `.env`, populate an OpenAI-compatible endpoint key, and install `mem0ai==2.2.1`, `qdrant-client==1.21.0`, `letta==0.16.8`, and `@mnemon-dev/mnemon@1.0.0`:

```bash
cp .env.example .env
# Edit .env with your API key and endpoint
python experiments/run_r3_aligned_benchmarks.py --only-r31   # Offline C++17 unified Table 10 & 12
python experiments/run_r3_aligned_benchmarks.py --only-r32   # Live ID-free online E(x) (requires API key)
```
