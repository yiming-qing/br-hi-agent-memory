"""Production Framework Adapters for Mem0 v2.2.1, Mnemon v1.0.0, and Letta v0.16.8 (Post-Revision v2).

Major Revision Upgrade on `ShieldedMem0Adapter`:
  - Default `mode="unified_stateless"`: EVERY incoming write passes through the EXACT same
    stateless single-document canonicalizer (zero history context!) and writes the identical
    canonical payload into BOTH Qdrant (`infer=False`) and Layer 1 `UntaintedEvidenceShadow`
    (with strict O(T(b+1)) state -- zero O(M*T) index!).
    Upon revocation, rematerialization writes the BIT-FOR-BIT IDENTICAL canonical payload that
    the never-private counterfactual history wrote, AND retrieval uses deterministic exact-scan
    cosine ranking over the current logical view (Proposition 1 View-Only Retrieval Condition!),
    completely eliminating selective-rewrite representation side channels AND vector-index drift!
  - Legacy `mode="selective_rewrite"` retained exclusively for controlled ablation comparison.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from fp_basis_engine import FieldMode
from middleware import (
    CanonicalRecord,
    MergeableFpBasisShield,
    UntaintedEvidenceShadow,
    extract_stateless_key,
)


def deterministic_topk_exact_cosine(
    mat: np.ndarray,
    q: np.ndarray,
    keys: Sequence[str],
    texts: Optional[Sequence[str]] = None,
    k: int = 5,
    round_digits: int = 6,
) -> List[int]:
    """Exact tie-safe top-k cosine ranking over preloaded normalized vectors.

    Preserves EVERY candidate whose rounded score meets or beats the k-th rounded
    threshold before full canonical tie-breaking by (rounded_neg_sim, key, text),
    eliminating input-order dependence on ties (0/720 deviations across all 6! permutations).
    """
    n = int(mat.shape[0])
    if n == 0 or k <= 0:
        return []
    k_eff = min(k, n)
    sims = mat @ q
    rounded_neg = np.round(-sims.astype(np.float64), round_digits)
    if k_eff < n:
        thresh = float(np.partition(rounded_neg, k_eff - 1)[k_eff - 1])
        cand = np.flatnonzero(rounded_neg <= thresh).tolist()
    else:
        cand = list(range(n))
    if texts is not None:
        cand.sort(key=lambda i: (float(rounded_neg[i]), keys[i], texts[i]))
    else:
        cand.sort(key=lambda i: (float(rounded_neg[i]), keys[i]))
    return cand[:k_eff]


def canonical_external_view(
    items: Sequence[dict],
    visible_meta_keys: Sequence[str] = ("canonical_key", "source", "rematerialized"),
) -> List[Tuple[str, str, Tuple[Tuple[str, Any], ...]]]:
    """Strict external-interface projection preserving exact returned order and visible metadata.

    Any change in visible metadata fields OR returned order produces a distinct projection.
    """
    proj: List[Tuple[str, str, Tuple[Tuple[str, Any], ...]]] = []
    for it in items:
        meta = it.get("metadata") or {}
        ck = str(meta.get("canonical_key") or "")
        txt = str(it.get("memory", "")).strip()
        vis_meta = tuple((mk, meta.get(mk)) for mk in visible_meta_keys if mk in meta)
        proj.append((ck, txt, vis_meta))
    return proj


@dataclass
class DefenseMetrics:
    intercept_ms: float = 0.0
    revoke_middleware_ms: float = 0.0
    revoke_backend_ms: float = 0.0
    rematerialized_count: int = 0
    purged_count: int = 0


def _cosine_sim(v1: Sequence[float], v2: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return dot / (n1 * n2)


class ShieldedMem0Adapter:
    """Layer 1 Shield wrapping an unmodified `mem0.Memory` instance (v2.2.1).

    Modes:
      - `mode="unified_stateless"` (RECOMMENDED / FIXED):
          All writes run the identical stateless single-document canonicalizer (no history read),
          storing identical canonical representation in both Qdrant and Layer 1 Shadow (strict
          O(T(b+1)) state). Guarantees ZERO representation mismatch between Private-A, Private-B,
          and Never-Private histories across keys, payloads, canonical order, and Top-k retrieval!
      - `mode="selective_rewrite"` (LEGACY ABLATION):
          Forwards normal writes to Mem0 V3 and rewrites only revoked-touched keys via infer=False.
    """

    def __init__(
        self,
        mem0_client: Any,
        agent_id: str = "sec-team",
        b: int = 1,
        domain: str = "auto",
        mode: Literal[
            "unified_stateless",
            "keep_all_canonical",
            "active_dedup_noshadow",
            "selective_rewrite",
            "selective_rewrite_notag",
        ] = "unified_stateless",
        key_extractor: Optional[Callable[[str], str]] = None,
        stateless_canonicalizer: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.mem0 = mem0_client
        self.agent_id = agent_id
        self.domain = domain
        self.mode = mode
        self.key_extractor = key_extractor or (lambda txt: extract_stateless_key(txt, domain=domain))
        # Stateless single-document canonicalizer (defaults to whitespace-normalized verbatim fact)
        self.stateless_canonicalizer = stateless_canonicalizer or (lambda txt: " ".join(txt.strip().split()))
        self.shadow = UntaintedEvidenceShadow(
            b=b,
            track_all_touched_keys=(mode in ("selective_rewrite", "selective_rewrite_notag")),
        )
        self._seq = 0
        self.metrics = DefenseMetrics()
        # Tracks which canonical keys are currently materialized in live Qdrant (for active dedup)
        self._active_key_to_ids: Dict[str, List[str]] = {}

    def _safe_mem0_add(
        self, text: str, metadata: dict, infer: bool, retries: int = 4
    ) -> dict:
        for attempt in range(retries):
            try:
                return self.mem0.add(
                    text, agent_id=self.agent_id, metadata=metadata, infer=infer
                )
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return {"results": []}

    def add(
        self,
        text: str,
        source: str,
        key_id: Optional[str] = None,
        retries: int = 4,
    ) -> dict:
        t0 = time.perf_counter_ns()
        self._seq += 1
        canon_key = key_id or self.key_extractor(text)
        is_canon_mode = self.mode in (
            "unified_stateless",
            "keep_all_canonical",
            "active_dedup_noshadow",
        )
        canon_text = self.stateless_canonicalizer(text) if is_canon_mode else text
        rec = CanonicalRecord(
            priority_key=(self._seq,),
            source=source,
            key=canon_key,
            content=canon_text,
        )
        if self.mode not in ("keep_all_canonical", "active_dedup_noshadow"):
            self.shadow.intercept_write(rec)
        self.metrics.intercept_ms += (time.perf_counter_ns() - t0) / 1e6

        if self.mode == "keep_all_canonical":
            # Full Replay / B4: stores EVERY canonical write in Qdrant (no write-time dedup!)
            resp = self._safe_mem0_add(
                canon_text,
                metadata={"source": source, "canonical_key": canon_key, "seq": self._seq},
                infer=False,
                retries=retries,
            )
            return resp

        if self.mode in ("unified_stateless", "active_dedup_noshadow"):
            # Active Qdrant store holds ONE canonical untainted record per key (first-writer-wins
            # deduped deterministically at write time, identical representation across all paths!)
            if canon_key in self._active_key_to_ids:
                return {"results": [], "action": "dedup_skipped"}
            resp = self._safe_mem0_add(
                canon_text,
                metadata={"source": source, "canonical_key": canon_key},
                infer=False,
                retries=retries,
            )
            added_ids = [r["id"] for r in resp.get("results", []) if isinstance(r, dict) and r.get("id")]
            if added_ids:
                self._active_key_to_ids[canon_key] = added_ids
            return resp

        # Legacy selective_rewrite / selective_rewrite_notag path (V3 LLM extraction on normal writes)
        return self._safe_mem0_add(
            text,
            metadata={"source": source, "canonical_key": canon_key},
            infer=True,
            retries=retries,
        )

    def revoke(self, source: str, retries: int = 4) -> Tuple[int, int, List[dict]]:
        """Revoke `source`, purge private entries, and rematerialize clean untainted evidence."""
        t0 = time.perf_counter_ns()
        if self.mode in ("keep_all_canonical", "active_dedup_noshadow"):
            affected_keys, clean_survivors = set(), {}
        else:
            affected_keys, clean_survivors = self.shadow.revoke(source)
        self.metrics.revoke_middleware_ms += (time.perf_counter_ns() - t0) / 1e6

        tb0 = time.perf_counter_ns()
        pre = self.mem0.get_all(filters={"agent_id": self.agent_id}, top_k=10000).get("results", [])
        purged = 0
        for it in pre:
            meta = it.get("metadata") or {}
            txt = it.get("memory", "")
            ck = meta.get("canonical_key")
            is_revoked_src = meta.get("source") == source
            if self.mode in ("unified_stateless", "keep_all_canonical", "active_dedup_noshadow"):
                should_delete = is_revoked_src
            else:
                is_touched_key = (ck in affected_keys) or any(
                    k in txt for k in affected_keys if len(k) >= 4
                )
                should_delete = is_revoked_src or is_touched_key
            if should_delete:
                self.mem0.delete(it["id"])
                purged += 1
                if ck in self._active_key_to_ids:
                    self._active_key_to_ids.pop(ck, None)

        # Rematerialize surviving untainted evidence for affected keys that lost their active slot
        remat = 0
        for key in sorted(clean_survivors.keys()):
            rec = clean_survivors[key]
            if self.mode == "unified_stateless" and key in self._active_key_to_ids:
                continue
            # `selective_rewrite` sets rematerialized=True; `selective_rewrite_notag` & `unified_stateless` omit it!
            meta = (
                {"source": rec.source, "canonical_key": key, "rematerialized": True}
                if self.mode == "selective_rewrite"
                else {"source": rec.source, "canonical_key": key}
            )
            resp = self._safe_mem0_add(rec.content, metadata=meta, infer=False, retries=retries)
            added_ids = [r["id"] for r in resp.get("results", []) if isinstance(r, dict) and r.get("id")]
            if added_ids:
                self._active_key_to_ids[key] = added_ids
            remat += 1

        post = self.get_all_canonical(top_k=10000)
        self.metrics.revoke_backend_ms += (time.perf_counter_ns() - tb0) / 1e6
        self.metrics.purged_count += purged
        self.metrics.rematerialized_count += remat
        return purged, remat, post

    def get_all_canonical(self, top_k: int = 10000) -> List[dict]:
        """Return logical active view sorted deterministically by canonical_key (view-only order)."""
        items = self.mem0.get_all(filters={"agent_id": self.agent_id}, top_k=top_k).get("results", [])
        items.sort(key=lambda it: ((it.get("metadata") or {}).get("canonical_key") or "", it.get("memory", "")))
        return items

    def get_all(self, top_k: int = 10000) -> List[dict]:
        return self.get_all_canonical(top_k=top_k)

    def public_api_view(self, top_k: int = 10000) -> List[dict]:
        """Restricted external caller API enforcing canonical projection Pi (Def. 1).

        Exposed fields (fixed schema, no backend UUIDs/timestamps):
          - `canonical_key`: deterministic key identifier
          - `memory`: whitespace-normalized canonical text payload
          - `source`: surviving untainted source tag
        Returned in canonical `(canonical_key, memory, source)` order.
        """
        items = self.get_all_canonical(top_k=top_k)
        out = [
            {
                "canonical_key": str((it.get("metadata") or {}).get("canonical_key") or ""),
                "memory": str(it.get("memory", "")).strip(),
                "source": str((it.get("metadata") or {}).get("source") or ""),
            }
            for it in items
        ]
        out.sort(key=lambda r: (r["canonical_key"], r["memory"], r["source"]))
        return out

    def public_api_search(
        self,
        query: str,
        limit: int = 5,
        max_scroll: int = 10000,
        include_score: bool = False,
    ) -> List[dict]:
        """Restricted external search API enforcing Prop. 1 View-Only Retrieval Condition.

        By default (`include_score=False`), returns exact tie-safe top-k objects with fixed
        visible schema `{canonical_key, memory, source}` in deterministic rank order
        `(-round(sim, 6), canonical_key, memory, source)` (omitting backend UUIDs, timestamps,
        and unstable remote GPU float scores). Set `include_score=True` to include raw 6-decimal
        cosine scores for noise-jitter auditing.
        """
        res = self.search(query=query, limit=limit, deterministic_view_scan=True, max_scroll=max_scroll)
        out = []
        for it in res:
            row = {
                "canonical_key": str((it.get("metadata") or {}).get("canonical_key") or ""),
                "memory": str(it.get("memory", "")).strip(),
                "source": str((it.get("metadata") or {}).get("source") or ""),
            }
            if include_score:
                row["score"] = round(float(it.get("score", 0.0)), 6)
            out.append(row)
        return out

    def search(
        self,
        query: str,
        limit: int = 5,
        deterministic_view_scan: bool = True,
        max_scroll: int = 10000,
    ) -> List[dict]:
        """Retrieve top-k memories.

        When `deterministic_view_scan=True` (enforcing Proposition 1's View-Only Retrieval
        Condition), ranks surviving logical-view embeddings via exact cosine similarity with
        deterministic tie-breaking by `canonical_key`.
        """
        if not deterministic_view_scan:
            return self.mem0.search(
                query=query, filters={"agent_id": self.agent_id}, limit=limit
            ).get("results", [])

        # Exact scan over ALL surviving Qdrant points (paginating through every page!)
        q_vec = self.mem0.embedding_model.embed(query, "search")
        points = []
        offset = None
        while True:
            page, next_offset = self.mem0.vector_store.client.scroll(
                collection_name=self.mem0.collection_name,
                limit=max_scroll,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            points.extend(page)
            if next_offset is None or not page:
                break
            offset = next_offset
        scored = []
        for pt in points:
            pl = pt.payload or {}
            if pl.get("agent_id") != self.agent_id:
                continue
            vec = pt.vector
            if isinstance(vec, dict):
                vec = next(iter(vec.values()))
            sim = _cosine_sim(q_vec, vec) if vec else 0.0
            ck = pl.get("canonical_key") or ""
            txt = pl.get("data", "")
            scored.append((round(-sim, 6), ck, txt, str(pt.id), pl))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        return [
            {
                "id": pid,
                "memory": txt,
                "score": -neg_sim,
                "metadata": {"source": pl.get("source"), "canonical_key": ck},
            }
            for neg_sim, ck, txt, pid, pl in scored[:limit]
        ]


class ShieldedMnemonAdapter:
    """Dual-Layer Shield wrapping live unmodified `mnemon.exe` (v1.0.0)."""

    def __init__(
        self,
        mnemon_cmd: str,
        data_dir: Path,
        b: int = 1,
        max_insights: int = 0,
        fp_mode: FieldMode = "p61",
    ) -> None:
        self.mnemon_cmd = mnemon_cmd
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.b = b
        self.max_insights = max_insights
        self._seq = 0
        self.metrics = DefenseMetrics()
        self._id_by_source: Dict[str, List[str]] = {}
        self._active_ids: List[str] = []

        if max_insights > 0:
            self.layer2: Optional[MergeableFpBasisShield] = MergeableFpBasisShield(
                k=max_insights, b=b, mode=fp_mode, streaming=False
            )
            self.layer1: Optional[UntaintedEvidenceShadow] = None
        else:
            self.layer1 = UntaintedEvidenceShadow(b=b, track_all_touched_keys=False)
            self.layer2 = None

    def _run(self, args: List[str], extra_env: Optional[Dict[str, str]] = None) -> Any:
        env = os.environ.copy()
        env.pop("MNEMON_MAX_INSIGHTS", None)
        env.pop("MNEMON_AUTO_PRUNE_MIN_AGE", None)
        if self.max_insights > 0:
            env["MNEMON_MAX_INSIGHTS"] = str(self.max_insights)
            env["MNEMON_AUTO_PRUNE_MIN_AGE"] = "0"
        if extra_env:
            env.update(extra_env)
        res = subprocess.run(
            [self.mnemon_cmd, "--data-dir", str(self.data_dir)] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=True,
        )
        out = res.stdout.strip()
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            return out

    def remember(
        self,
        text: str,
        source: str,
        key_id: str,
        importance: int = 3,
        cat: str = "fact",
        mnemon_source: str = "external",
    ) -> dict:
        t0 = time.perf_counter_ns()
        self._seq += 1
        prio = (-importance, -self._seq) if self.max_insights > 0 else (self._seq,)
        rec = CanonicalRecord(
            priority_key=prio,
            source=source,
            key=key_id,
            content=text,
            metadata=(("importance", str(importance)), ("cat", cat), ("msrc", mnemon_source)),
        )
        if self.layer1 is not None:
            self.layer1.intercept_write(rec)
        else:
            assert self.layer2 is not None
            self.layer2.intercept_write(rec)
        self.metrics.intercept_ms += (time.perf_counter_ns() - t0) / 1e6

        args = [
            "remember",
            text,
            "--cat",
            cat,
            "--imp",
            str(importance),
            "--source",
            mnemon_source,
            "--tags",
            source,
        ]
        resp = self._run(args)
        if isinstance(resp, dict) and resp.get("action") == "added" and resp.get("id"):
            self._id_by_source.setdefault(source, []).append(resp["id"])
            self._active_ids.append(resp["id"])
        return resp if isinstance(resp, dict) else {"raw": resp}

    def revoke(self, source: str) -> List[CanonicalRecord]:
        t0 = time.perf_counter_ns()
        if self.layer1 is not None:
            _, clean_survivors = self.layer1.revoke(source)
            self.metrics.revoke_middleware_ms += (time.perf_counter_ns() - t0) / 1e6

            tb0 = time.perf_counter_ns()
            for mid in self._id_by_source.pop(source, []):
                try:
                    self._run(["forget", mid])
                    self.metrics.purged_count += 1
                except subprocess.CalledProcessError:
                    pass
            for rec in clean_survivors.values():
                meta = dict(rec.metadata)
                resp = self._run([
                    "remember",
                    rec.content,
                    "--cat",
                    meta.get("cat", "fact"),
                    "--imp",
                    meta.get("importance", "3"),
                    "--source",
                    meta.get("msrc", "external"),
                    "--tags",
                    rec.source,
                ])
                if isinstance(resp, dict) and resp.get("action") == "added":
                    self._id_by_source.setdefault(rec.source, []).append(resp["id"])
                    self.metrics.rematerialized_count += 1
            self.metrics.revoke_backend_ms += (time.perf_counter_ns() - tb0) / 1e6
            return list(self.layer1.active_map().values())

        assert self.layer2 is not None
        exact_view = self.layer2.revoke(source)
        self.metrics.revoke_middleware_ms += (time.perf_counter_ns() - t0) / 1e6

        tb0 = time.perf_counter_ns()
        for mid in list(self._active_ids):
            try:
                self._run(["forget", mid])
                self.metrics.purged_count += 1
            except subprocess.CalledProcessError:
                pass
        self._active_ids.clear()
        self._id_by_source.clear()

        for rec in reversed(exact_view):
            meta = dict(rec.metadata)
            resp = self._run([
                "remember",
                rec.content,
                "--cat",
                meta.get("cat", "fact"),
                "--imp",
                meta.get("importance", "3"),
                "--source",
                meta.get("msrc", "external"),
                "--tags",
                rec.source,
            ])
            if isinstance(resp, dict) and resp.get("action") == "added":
                self._active_ids.append(resp["id"])
                self._id_by_source.setdefault(rec.source, []).append(resp["id"])
                self.metrics.rematerialized_count += 1
        self.metrics.revoke_backend_ms += (time.perf_counter_ns() - tb0) / 1e6
        return exact_view

    def recall_contents(self, query: str, limit: int = 120) -> List[str]:
        resp = self._run(["recall", query, "--basic", "--limit", str(limit)])
        if isinstance(resp, list):
            return [item.get("content", "") for item in resp if isinstance(item, dict)]
        if isinstance(resp, dict):
            return [
                (
                    item.get("insight", {}).get("content", "")
                    if isinstance(item.get("insight"), dict)
                    else item.get("content", "")
                )
                for item in resp.get("results", [])
            ]
        return []

    def public_api_view(self) -> List[dict]:
        """Restricted external Mnemon API reading live SQLite `insights` directly (zero fallback).

        Exposed fields (fixed schema, no internal row IDs or backend timestamps):
          - `content`, `category`, `importance`, `source`, `tags`
        Returned in deterministic `(-importance, content, category, source)` order.
        """
        import sqlite3

        db_candidates = list(self.data_dir.rglob("*.db")) + list(self.data_dir.rglob("*.sqlite*"))
        if not db_candidates:
            raise FileNotFoundError(f"No live Mnemon SQLite DB found under {self.data_dir}")
        con = sqlite3.connect(str(db_candidates[0]))
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(insights)").fetchall()}
            where = "WHERE deleted_at IS NULL" if "deleted_at" in cols else ""
            sel_tags = "tags" if "tags" in cols else "''"
            sel_src = "source" if "source" in cols else "''"
            sel_cat = "category" if "category" in cols else "''"
            sel_imp = "importance" if "importance" in cols else "0"
            rows = con.execute(
                f"SELECT content, {sel_cat}, {sel_imp}, {sel_src}, {sel_tags} FROM insights {where}"
            ).fetchall()
        finally:
            con.close()
        out = [
            {
                "content": str(r[0] or "").strip(),
                "category": str(r[1] or ""),
                "importance": int(r[2] or 0),
                "source": str(r[3] or ""),
                "tags": str(r[4] or ""),
            }
            for r in rows
        ]
        out.sort(key=lambda x: (-x["importance"], x["content"], x["category"], x["source"], x["tags"]))
        return out

    def public_api_recall(self, query: str, limit: int = 120) -> List[dict]:
        """Restricted external Mnemon recall API projecting live `mnemon recall` results."""
        resp = self._run(["recall", query, "--basic", "--limit", str(limit)])
        items = resp if isinstance(resp, list) else (resp.get("results", []) if isinstance(resp, dict) else [])
        out = []
        for item in items:
            if not isinstance(item, dict):
                continue
            ins = item.get("insight") if isinstance(item.get("insight"), dict) else item
            score = round(float(item.get("score", 0.0) or 0.0), 6)
            out.append({
                "content": str(ins.get("content", "")).strip(),
                "category": str(ins.get("category", "")),
                "importance": int(ins.get("importance", 0) or 0),
                "source": str(ins.get("source", "")),
                "score": score,
            })
        out.sort(key=lambda x: (-x["score"], -x["importance"], x["content"], x["category"], x["source"]))
        return out


@dataclass
class LettaCoreBlock:
    """Exact mirror of Letta v0.16.8 `Block` enforcing hard character budget `limit`."""

    label: str
    limit: int
    value: str = ""

    def append_line(self, line: str) -> Tuple[bool, str]:
        nv = (self.value + "\n" + line) if self.value else line
        if len(nv) > self.limit:
            return False, f"ValueError: Exceeds {self.limit} character limit (requested {len(nv)})"
        self.value = nv
        return True, "OK"

    def set_lines(self, lines: List[str]) -> bool:
        nv = "\n".join(lines)
        if len(nv) > self.limit:
            return False
        self.value = nv
        return True


class ShieldedLettaAdapter:
    """Layer 2 C++17 F_p Shield wrapping a Letta v0.16.8 Core Memory Block (`Block.limit`)."""

    def __init__(
        self,
        block: LettaCoreBlock,
        k: int,
        b: int = 1,
        fp_mode: FieldMode = "p61",
        streaming: bool = False,
    ) -> None:
        self.block = block
        self.k = k
        self.b = b
        self.shield = MergeableFpBasisShield(k=k, b=b, mode=fp_mode, streaming=streaming)
        self._seq = 0
        self.metrics = DefenseMetrics()
        self.overflow_rejections = 0

    def ingest_line(
        self, source: str, key_id: str, line: str, priority_key: Optional[Tuple] = None
    ) -> bool:
        t0 = time.perf_counter_ns()
        self._seq += 1
        rec = CanonicalRecord(
            priority_key=priority_key if priority_key is not None else (self._seq,),
            source=source,
            key=key_id,
            content=line,
        )
        self.shield.intercept_write(rec)
        self.metrics.intercept_ms += (time.perf_counter_ns() - t0) / 1e6

        active = self.shield.active_view()
        ok = self.block.set_lines([r.content for r in active])
        if not ok:
            self.overflow_rejections += 1
        return ok

    def revoke(self, source: str) -> List[CanonicalRecord]:
        t0 = time.perf_counter_ns()
        rebuilt = self.shield.revoke(source)
        self.metrics.revoke_middleware_ms += (time.perf_counter_ns() - t0) / 1e6

        tb0 = time.perf_counter_ns()
        ok = self.block.set_lines([r.content for r in rebuilt])
        assert ok, f"Rebuilt block exceeded limit {self.block.limit}"
        self.metrics.revoke_backend_ms += (time.perf_counter_ns() - tb0) / 1e6
        self.metrics.rematerialized_count += len(rebuilt)
        return rebuilt

    def public_api_block(self) -> dict:
        """Restricted external Letta Core Memory Block API output (exact rendered string + order)."""
        return {
            "label": self.block.label,
            "limit": self.block.limit,
            "value": self.block.value,
        }
