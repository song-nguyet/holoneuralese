"""Episodic recall role decoding: plain unbind vs joint cross-talk cancellation.

Commits synthetic multi-branch episodes (K roles, Bochner-encoded concept
texts) through EpisodicMemoryStore.commit_episode and asks
recall_semantic(..., role_to_unbind='role_0', candidate_concepts=pool10) for
the top concept.  Compares:

  plain_unbind_top1 : read_branch(role_0) cosine ranking on the stored capsule
                      (the previous behavior of recall_semantic)
  joint_recall_top1 : the shipped recall_semantic joint path (union codebook
                      + decode_all_residual_ranked)

K in {8,16,32}, 15 seeded trials per K.  Output:
memory_joint_role_decode_results.jsonl

Run:  PYTHONPATH=src python benchmarks/memory_joint_role_decode.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore, decode_ntp_uri

OUT = os.path.join(os.path.dirname(__file__), "memory_joint_role_decode_results.jsonl")
POOL = [f"root cause hypothesis {i} latency timeout sku {i % 7}" for i in range(60)]
TRIALS = 15
SEED = 20261231


def main():
    rows = []
    tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
    for k in (8, 16, 32):
        db = os.path.join(tmp, f"bench_mem_joint_{os.getpid()}_{k}.sqlite")
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(db + ext):
                os.remove(db + ext)
        store = EpisodicMemoryStore(db_path=db)
        try:
            rng = np.random.default_rng(SEED + k)
            roles = [f"role_{j}" for j in range(k)]
            plain_ok = joint_ok = 0
            for t in range(TRIALS):
                true_idx = rng.choice(len(POOL), k, replace=False)
                other = rng.choice(
                    np.setdiff1d(np.arange(len(POOL)), [true_idx[0]]), 9, replace=False
                )
                cand = [POOL[i] for i in [int(true_idx[0]), *other]]
                branches = [{"role": roles[j], "concept": POOL[true_idx[j]]} for j in range(k)]
                topic = f"zq{k}x{t} incident analysis"
                ep = store.commit_episode(f"s{k}", topic, branches)
                hits = store.recall_semantic(
                    topic, role_to_unbind="role_0",
                    candidate_concepts=cand, top_k=TRIALS,
                )
                hit = next((h for h in hits if h["episode_id"] == ep["episode_id"]), None)
                joint_ok += int(
                    hit is not None
                    and hit.get("top_decoded_concept") == POOL[int(true_idx[0])]
                )
                cap, _ = decode_ntp_uri(ep["ntp_uri"])
                cb = np.vstack([store.encoder.encode_text(c) for c in cand])
                plain = cand[int(np.argmax(cb @ cap.read_branch("role_0")))]
                plain_ok += int(plain == POOL[int(true_idx[0])])
            row = {
                "K": k, "trials": TRIALS,
                "plain_unbind_top1": round(plain_ok / TRIALS, 4),
                "joint_recall_top1": round(joint_ok / TRIALS, 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
        finally:
            store.close()
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(db + ext):
                    os.remove(db + ext)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
