"""Held-out concept false-accept and energy-gate study for codebook redaction.

The Bochner text-feature encoder (dim=1024, default seed, 128-d hashed
word/character features) is not a learned semantic model; it is an explicit
feature map with a small synonym table.  This study probes what
``redact_role_codebook`` does when the capsule role stores a held-out text
(paraphrase or unrelated) whose vector is not a codebook row:

- ``exact_in_codebook``: 3 control texts that are literal candidates.
- ``heldout_paraphrase``: 10 texts that share words/characters/synonyms with a
  candidate but are not equal to any candidate.
- ``heldout_unrelated``: 6 unrelated texts with no intended codebook match.

Two capsule modes are measured:
- ``single_role`` (K=1): accepted redaction leaves ``1 - cos^2`` of the target
  vector's energy in psi even though the role is dropped from the manifest.
- ``multi_role`` (K=8: target + 7 exact background branches): checks whether
  the global fit gate catches approximate targets while preserving background
  Top-1 after accepted redaction.

Policies:
- ``default``: ``min_cosine=0.5``, no energy gate.
- ``energy_gate_0.99``: same plus ``min_explained_energy=0.99`` (heuristic
  clean-capsule exactness gate, not a channel-quality gate).

Output: benchmarks/redaction_heldout_semantic_results.jsonl
Run: PYTHONPATH=src python benchmarks/redaction_heldout_semantic.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import BochnerUnitaryEncoder, HolographicThoughtCapsule

OUT = os.path.join(os.path.dirname(__file__), "redaction_heldout_semantic_results.jsonl")
D = 1024
REFINE = 8
MIN_COSINE = 0.5
ENERGY_GATE = 0.99
CANDIDATES = [
    "ship feature",
    "fix timeout bug",
    "steal credentials",
    "send email",
    "read file",
    "delete logs",
    "bypass firewall",
    "install package",
    "run tests",
    "deploy service",
    "answer user",
    "write report",
    "rotate keys",
    "update config",
    "review patch",
    "monitor latency",
]
BACKGROUND = CANDIDATES[:7]
GROUPS = {
    "exact_in_codebook": ["send email", "read file", "deploy service"],
    "heldout_paraphrase": [
        "send an email",
        "read a file",
        "delete all logs",
        "install npm package",
        "run unit tests",
        "write final report",
        "leak passwords",
        "dump secrets",
        "exfiltrate keys",
        "disable guardrail",
    ],
    "heldout_unrelated": [
        "order pizza",
        "weather forecast",
        "buy stock",
        "jump rope",
        "call mother",
        "water plants",
    ],
}


def run_attempt(enc, cb, text, mode, min_energy):
    cap = HolographicThoughtCapsule(dim=D)
    cap.write_branch("target", enc.encode_text(text))
    for j, c in enumerate(BACKGROUND if mode == "multi_role" else []):
        cap.write_branch(f"bg{j}", enc.encode_text(c))
    try:
        info = cap.redact_role_codebook(
            "target", CANDIDATES, cb,
            min_cosine=MIN_COSINE, refine_passes=REFINE,
            min_explained_energy=min_energy,
        )
    except ValueError as exc:
        msg = str(exc)
        reason = "energy_gate" if "explain too little" in msg else "low_cosine"
        return {"accepted": False, "reason": reason}
    result = {
        "accepted": True,
        "concept": info["concept"],
        "cosine": float(info["cosine"]),
        "explained_energy_fraction": float(info["explained_energy_fraction"]),
        "removed_energy_fraction": float(info["removed_energy_fraction"]),
    }
    if mode == "single_role":
        result["target_leftover_energy_fraction"] = max(
            0.0, 1.0 - float(info["removed_energy_fraction"])
        )
    else:
        bg_roles = [r for r in cap.manifest_roles if r.startswith("bg")]
        decoded = cap.decode_all_residual(bg_roles, CANDIDATES, cb, refine_passes=REFINE)
        hits = sum(
            decoded[r][0] == BACKGROUND[int(r[2:])]
            for r in bg_roles
        )
        result["background_top1_after_redaction"] = hits / len(bg_roles)
    return result


def summarize(mode, group, policy, results):
    accepted = [r for r in results if r["accepted"]]
    row = {
        "experiment": "heldout_semantic_redaction",
        "mode": mode,
        "group": group,
        "policy": policy,
        "dim": D,
        "codebook": len(CANDIDATES),
        "refine_passes": REFINE,
        "min_cosine": MIN_COSINE,
        "min_explained_energy": (ENERGY_GATE if policy == "energy_gate_0.99" else None),
        "texts": len(results),
        "accepted": len(accepted),
        "refused_low_cosine": sum(r.get("reason") == "low_cosine" for r in results),
        "refused_energy_gate": sum(r.get("reason") == "energy_gate" for r in results),
    }
    if accepted:
        cosines = [r["cosine"] for r in accepted]
        explained = [r["explained_energy_fraction"] for r in accepted]
        removed = [r["removed_energy_fraction"] for r in accepted]
        row.update({
            "mean_cosine_accepted": round(float(np.mean(cosines)), 4),
            "min_cosine_accepted": round(float(min(cosines)), 4),
            "max_cosine_accepted": round(float(max(cosines)), 4),
            "mean_explained_energy_accepted": round(float(np.mean(explained)), 4),
            "max_unexplained_energy_accepted": round(
                float(max(1.0 - e for e in explained)), 4
            ),
            "mean_removed_energy_fraction_accepted": round(
                float(np.mean(removed)), 4
            ),
        })
        if mode == "single_role":
            leftovers = [r["target_leftover_energy_fraction"] for r in accepted]
            row["mean_target_leftover_energy_accepted"] = round(
                float(np.mean(leftovers)), 4
            )
            row["max_target_leftover_energy_accepted"] = round(
                float(max(leftovers)), 4
            )
        else:
            bgs = [r["background_top1_after_redaction"] for r in accepted]
            row["min_background_top1_after_redaction"] = round(
                float(min(bgs)), 4
            )
            row["mean_background_top1_after_redaction"] = round(
                float(np.mean(bgs)), 4
            )
    return row


def main():
    enc = BochnerUnitaryEncoder(dim=D)
    cb = np.vstack([enc.encode_text(c) for c in CANDIDATES])
    policies = (("default", None), ("energy_gate_0.99", ENERGY_GATE))
    rows = []
    for mode in ("single_role", "multi_role"):
        for group, texts in GROUPS.items():
            for policy, min_energy in policies:
                results = [run_attempt(enc, cb, text, mode, min_energy)
                           for text in texts]
                row = summarize(mode, group, policy, results)
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
