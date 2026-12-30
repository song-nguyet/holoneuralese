"""Episodic-memory role recall: target-only ranking and bounded text cache.

Two linked measurements on fixed-seed synthetic text-feature episodes:

1. ``rank_roles_subset``: decoder microbenchmark on a memory-like codebook
   (Bochner-encoded 160-concept pool, K stored + 10 candidates, d=1024) for
   K in {32, 96}, comparing full ``decode_all_residual_ranked`` with
   ``rank_roles=[target_role]`` at refine_passes={0, 8}.  Verifies the target
   ranking is identical.

2. ``memory_text_cache_recall``: end-to-end repeated ``recall_semantic`` with
   ``role_to_unbind`` and candidate concepts, comparing:
     - ``legacy_full_no_cache``: pre-round path (full ranked output, no
       persistent text cache; local per-call dedup), via a benchmark-local
       subclass that overrides only ``_rank_role_in_capsule`` with the old
       implementation.
     - ``subset_no_cache``: new target-only ranking, text cache disabled
       (``text_cache_size=0``).
     - ``subset_text_cache``: new target-only ranking + bounded per-store
       text-feature cache (``text_cache_size=1024``).
   ``first_ms`` is the first role-recall after warming the SQLite index with a
   plain recall; ``warm_ms`` is the median of 3 subsequent identical recalls.
   Results must be identical across all three variants.

All numbers are owner-run synthetic timings on one Android/Termux VM and vary
with host load; not independent replication.

Output: benchmarks/memory_recall_cache_results.jsonl
Run:    PYTHONPATH=src python benchmarks/memory_recall_cache.py
"""
import json
import math
import os
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    BochnerUnitaryEncoder,
    EpisodicMemoryStore,
    HolographicThoughtCapsule,
    cosine_similarity,
    sample_unitary_codebook,
)

OUT = os.path.join(os.path.dirname(__file__), "memory_recall_cache_results.jsonl")
SEED = 20261230
DIM = 1024
POOL = [f"root cause hypothesis {i} latency timeout sku {i % 7} phase {i % 11}" for i in range(160)]


class LegacyMemoryStore(EpisodicMemoryStore):
    """Old per-capsule ranking path (full ranked output), for comparison only."""

    def _rank_role_in_capsule(self, cap, role, pool, role_dict, encode_cached,
                              refine_passes=None):
        pool_set = set(pool)
        manifest_roles = list(dict.fromkeys(cap.manifest_roles))
        roles_for_decode = [r for r in manifest_roles if r in role_dict or r == role]
        if (
            role in roles_for_decode
            and len(roles_for_decode) > 1
            and len(manifest_roles) > 1
            and len(set(role_dict.values()) | pool_set) >= 1
        ):
            try:
                all_names = list(dict.fromkeys(list(role_dict.values()) + list(pool)))
                if refine_passes is None:
                    ratio = len(roles_for_decode) * math.log2(max(2, len(all_names))) / cap.dim
                    rp = 8 if ratio > 0.5 else 0
                else:
                    rp = int(refine_passes)
                cb = np.vstack([encode_cached(c) for c in all_names])
                ranked_map = cap.decode_all_residual_ranked(
                    roles_for_decode, all_names, cb, refine_passes=rp
                )
                target = ranked_map.get(role)
                if target is not None:
                    filtered = [(name, round(cos, 4)) for name, cos in target if name in pool_set]
                    filtered.sort(key=lambda z: z[1], reverse=True)
                    if filtered:
                        return filtered
            except (ValueError, TypeError, np.linalg.LinAlgError):
                pass
        unbound = cap.read_branch(role)
        ranked = [(c, round(cosine_similarity(unbound, encode_cached(c)), 4)) for c in pool]
        ranked.sort(key=lambda z: z[1], reverse=True)
        return ranked


def _cleanup(db):
    for ext in ("", "-wal", "-shm"):
        if os.path.exists(db + ext):
            os.remove(db + ext)


def run_rank_roles_block():
    rows = []
    for k, rp in ((32, 0), (96, 8)):
        names = POOL[:k + 10]
        roles = [f"role_{j}" for j in range(k)]
        times_full = []
        times_subset = []
        same_rank = True
        target_hits = 0
        for trial in range(2):
            rng = np.random.default_rng(SEED + 7919 * trial + k)
            enc = BochnerUnitaryEncoder(dim=DIM)
            cb = np.vstack([enc.encode_text(c) for c in names])
            cap = HolographicThoughtCapsule(dim=DIM)
            stored = rng.choice(len(names), k, replace=False)
            for j in range(k):
                cap.write_branch(roles[j], cb[int(stored[j])])
            target = roles[0]
            full = cap.decode_all_residual_ranked(
                roles, names, cb, refine_passes=rp
            )
            subset = cap.decode_all_residual_ranked(
                roles, names, cb, refine_passes=rp, rank_roles=[target]
            )
            same_rank = same_rank and (full[target] == subset[target])
            target_hits += int(subset[target][0][0] == names[int(stored[0])])
            for _ in range(3):
                t0 = time.perf_counter()
                cap.decode_all_residual_ranked(roles, names, cb, refine_passes=rp)
                times_full.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                cap.decode_all_residual_ranked(
                    roles, names, cb, refine_passes=rp, rank_roles=[target]
                )
                times_subset.append((time.perf_counter() - t0) * 1000.0)
        row = {
            "experiment": "rank_roles_subset", "dim": DIM, "codebook": len(names),
            "K": k, "refine_passes": rp, "trials": 2, "repeats": 3,
            "full_ranked_ms": round(statistics.median(times_full), 2),
            "subset_ranked_ms": round(statistics.median(times_subset), 2),
            "speedup": round(statistics.median(times_full)
                             / statistics.median(times_subset), 2),
            "same_target_ranking": bool(same_rank),
            "target_top1_hits": target_hits,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def run_memory_block():
    rows = []
    tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
    scenarios = ((32, 10, 1), (96, 10, 1), (96, 10, 3))
    for k, cand_n, top_k in scenarios:
        variant_first = {v: [] for v in ("legacy_full_no_cache", "subset_no_cache", "subset_text_cache")}
        variant_warm = {v: [] for v in ("legacy_full_no_cache", "subset_no_cache", "subset_text_cache")}
        same_results = True
        for trial in range(2):
            db = os.path.join(tmp, f"bench_mem_cache_{os.getpid()}_{k}_{top_k}_{trial}.sqlite")
            _cleanup(db)
            writer = EpisodicMemoryStore(db_path=db, dim=DIM)
            rng = np.random.default_rng(SEED + 1013 * trial + k * 31)
            roles = [f"role_{j}" for j in range(k)]
            first_ep_id = None
            for ep in range(top_k):
                idx = rng.choice(len(POOL), k, replace=False)
                committed = writer.commit_episode(
                    "s", f"incident analysis {ep}",
                    [{"role": roles[j], "concept": POOL[int(idx[j])]} for j in range(k)],
                )
                if first_ep_id is None:
                    first_ep_id = committed["episode_id"]
            writer.close()
            true_idx = rng.choice(len(POOL), k, replace=False)
            other = rng.choice(
                np.setdiff1d(np.arange(len(POOL)), [true_idx[0]]),
                cand_n - 1, replace=False,
            )
            cand = [POOL[i] for i in [int(true_idx[0]), *other]]
            base_results = None
            for vname, cls, cache_size in (
                ("legacy_full_no_cache", LegacyMemoryStore, 0),
                ("subset_no_cache", EpisodicMemoryStore, 0),
                ("subset_text_cache", EpisodicMemoryStore, 1024),
            ):
                store = cls(db_path=db, dim=DIM, index_cache=True, text_cache_size=cache_size)
                try:
                    # Warm the SQLite vector index without encoding stored branch texts.
                    store.recall_semantic("incident analysis", top_k=top_k)
                    t0 = time.perf_counter()
                    first = store.recall_semantic(
                        "incident analysis", role_to_unbind=roles[0],
                        candidate_concepts=cand, top_k=top_k,
                    )
                    variant_first[vname].append((time.perf_counter() - t0) * 1000.0)
                    if base_results is None:
                        base_results = first
                    else:
                        same_results = same_results and (first == base_results)
                    warm = []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        again = store.recall_semantic(
                            "incident analysis", role_to_unbind=roles[0],
                            candidate_concepts=cand, top_k=top_k,
                        )
                        warm.append((time.perf_counter() - t0) * 1000.0)
                    variant_warm[vname].append(statistics.median(warm))
                    same_results = same_results and (again == base_results)
                finally:
                    store.close()
            _cleanup(db)
        first_ms = {v: round(statistics.mean(vals), 2) for v, vals in variant_first.items()}
        warm_ms = {v: round(statistics.mean(vals), 2) for v, vals in variant_warm.items()}
        row = {
            "experiment": "memory_text_cache_recall", "dim": DIM,
            "K": k, "candidate_count": cand_n, "top_k": top_k,
            "trials": 2, "warm_repeats": 3,
            "first_ms": first_ms, "warm_ms": warm_ms,
            "warm_speedup_vs_legacy": round(
                warm_ms["legacy_full_no_cache"] / warm_ms["subset_text_cache"], 2
            ),
            "warm_speedup_vs_subset_no_cache": round(
                warm_ms["subset_no_cache"] / warm_ms["subset_text_cache"], 2
            ),
            "same_results_across_variants": bool(same_results),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main():
    rows = run_rank_roles_block()
    rows += run_memory_block()
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    if not all(row.get("same_target_ranking", True) for row in rows):
        raise SystemExit("target ranking mismatch")
    if not all(row.get("same_results_across_variants", True) for row in rows):
        raise SystemExit("recall result mismatch")


if __name__ == "__main__":
    main()
