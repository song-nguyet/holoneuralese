"""
HoloNeuralese v0.2.0 MCP Server (Model Context Protocol JSON-RPC 2.0 over stdio).

Exposes 8 tools to Claude Code, OpenCode, Gemini CLI, Cursor, and Antigravity:
  1. holo_compose_capsule     (Exact or Bochner-Semantic unitary superposition -> ntp1://)
  2. holo_query_branch        (Exact or fuzzy semantic mind-reader unbinding)
  3. holo_surgical_redact     (Exact or fuzzy paraphrase surgical thought erasure)
  4. holo_firewall_audit      (Wiener Spectral Flatness & PAPR phase-preserving firewall)
  5. holo_resonator_demo      (Hierarchical ISTA Resonator 3-way factorization)
  6. holo_memory_commit       (Persist zero-token holographic episode to local SQLite WAL)
  7. holo_memory_recall       (Fuzzy Bochner semantic recall & branch unbinding across sessions)
  8. holo_memory_merge        (Algebraically merge multiple past agent episodes into 1 URI)
"""

import json
import sys
from typing import Any, Dict, List
import numpy as np

from .unitary_hrr import (
    HolographicThoughtCapsule,
    deterministic_role_vector,
    sample_unitary_codebook,
    bind,
    resonator_factorize_3way,
)
from .semantic_rff import BochnerUnitaryEncoder
from .episodic_memory import EpisodicMemoryStore
from .stego_firewall import HolographicStegoFirewall
from .capsule import encode_ntp_uri, decode_ntp_uri

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "holo_compose_capsule",
        "description": "Superimpose multiple role->concept reasoning branches into a single Holographic Neuralese URI (`ntp1://...`). Set `semantic_rff=true` for similarity-preserving Bochner encoding.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "branches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "concept": {"type": "string"},
                            "weight": {"type": "number", "default": 1.0},
                        },
                        "required": ["role", "concept"],
                    },
                },
                "dim": {"type": "integer", "default": 1024},
                "semantic_rff": {"type": "boolean", "default": False},
            },
            "required": ["branches"],
        },
    },
    {
        "name": "holo_query_branch",
        "description": "Algebraically unbind `role` from an `ntp1://` capsule and rank candidate concepts (supports fuzzy semantic_rff matching).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "role": {"type": "string"},
                "candidate_concepts": {"type": "array", "items": {"type": "string"}},
                "semantic_rff": {"type": "boolean", "default": False},
            },
            "required": ["ntp_uri", "role", "candidate_concepts"],
        },
    },
    {
        "name": "holo_surgical_redact",
        "description": "Surgically erase a role or forbidden concept (exact or fuzzy Bochner paraphrase when `semantic_rff=true`) inside a continuous `ntp1://` capsule.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "role": {"type": "string"},
                "specific_concept": {"type": "string"},
                "semantic_rff": {"type": "boolean", "default": False},
            },
            "required": ["ntp_uri", "role"],
        },
    },
    {
        "name": "holo_firewall_audit",
        "description": "Audit an `ntp1://` capsule for covert Fourier steganography via Wiener Spectral Flatness & PAPR, returning a sanitized capsule.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "sanitize": {"type": "boolean", "default": True},
            },
            "required": ["ntp_uri"],
        },
    },
    {
        "name": "holo_resonator_demo",
        "description": "Factorize a 3-way composed Neuralese thought `Actor (*) Action (*) Target` over M^3 states using an ISTA Resonator Network.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actors": {"type": "array", "items": {"type": "string"}},
                "actions": {"type": "array", "items": {"type": "string"}},
                "targets": {"type": "array", "items": {"type": "string"}},
                "true_triple_indices": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                "dim": {"type": "integer", "default": 1024},
            },
            "required": ["actors", "actions", "targets", "true_triple_indices"],
        },
    },
    {
        "name": "holo_memory_commit",
        "description": "Persist a multi-branch Holographic Neuralese episode to the local SQLite WAL Episodic Memory Bus (`~/.holoneuralese/episodic_memory.sqlite`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "topic": {"type": "string"},
                "branches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "concept": {"type": "string"},
                            "weight": {"type": "number", "default": 1.0},
                        },
                        "required": ["role", "concept"],
                    },
                },
                "db_path": {"type": "string"},
            },
            "required": ["session_id", "topic", "branches"],
        },
    },
    {
        "name": "holo_memory_recall",
        "description": "Semantically search past agent episodes via Bochner-Unitary resonance and optionally unbind a specific role without loading full chat transcripts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_text": {"type": "string"},
                "role_to_unbind": {"type": "string"},
                "candidate_concepts": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer", "default": 3},
                "db_path": {"type": "string"},
            },
            "required": ["query_text"],
        },
    },
    {
        "name": "holo_memory_merge",
        "description": "Algebraically merge multiple past episode IDs into one consolidated working-memory `ntp1://` capsule.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_ids": {"type": "array", "items": {"type": "integer"}},
                "db_path": {"type": "string"},
            },
            "required": ["episode_ids"],
        },
    },
]


def _encode_concept_vec(concept: str, dim: int, seed: int, semantic_rff: bool) -> np.ndarray:
    if semantic_rff:
        return BochnerUnitaryEncoder(dim=dim).encode_text(concept)
    return deterministic_role_vector(f"concept::{concept}", dim, seed)


def dispatch_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "holo_compose_capsule":
        dim = int(args.get("dim", 1024))
        sem = bool(args.get("semantic_rff", False))
        cap = HolographicThoughtCapsule(dim=dim)
        for item in args["branches"]:
            c_vec = _encode_concept_vec(item["concept"], dim, cap.namespace_seed, sem)
            cap.write_branch(item["role"], c_vec, float(item.get("weight", 1.0)))
        uri = encode_ntp_uri(cap, quantize_fp16=True)
        return {
            "ntp_uri": uri,
            "byte_length": len(uri),
            "dim": dim,
            "semantic_rff": sem,
            "superimposed_branches": len(args["branches"]),
            "roles": cap.manifest_roles,
        }

    if name == "holo_query_branch":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        cands = list(args["candidate_concepts"])
        sem = bool(args.get("semantic_rff", False))
        if sem:
            enc = BochnerUnitaryEncoder(dim=cap.dim)
            cb = np.vstack([enc.encode_text(c) for c in cands])
        else:
            _, cb = sample_unitary_codebook([f"concept::{c}" for c in cands], cap.dim, cap.namespace_seed)
        ranked = cap.decode_against_codebook(args["role"], cands, cb)
        return {
            "role": args["role"],
            "semantic_rff": sem,
            "top_match": ranked[0][0] if ranked else None,
            "top_cosine": round(ranked[0][1], 4) if ranked else 0.0,
            "rankings": [{"concept": k, "cosine": round(v, 4)} for k, v in ranked[:8]],
        }

    if name == "holo_surgical_redact":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        sem = bool(args.get("semantic_rff", False))
        concept_str = args.get("specific_concept", "")
        if not concept_str:
            raise ValueError("`specific_concept` is required for unitary surgical redaction")
        if sem:
            q_tan = BochnerUnitaryEncoder(dim=cap.dim).tangent_cone_basis(concept_str)
            removed_frac = cap.surgical_redact(args["role"], subspace_basis=q_tan)
        else:
            kv = _encode_concept_vec(concept_str, cap.dim, cap.namespace_seed, False)
            removed_frac = cap.surgical_redact(args["role"], known_value=kv)
        return {
            "redacted_ntp_uri": encode_ntp_uri(cap, quantize_fp16=True),
            "removed_energy_fraction": round(removed_frac, 4),
            "remaining_roles": cap.manifest_roles,
        }

    if name == "holo_firewall_audit":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        res = HolographicStegoFirewall().audit_and_sanitize(cap.psi, sanitize=bool(args.get("sanitize", True)))
        cap.psi = res.sanitized_psi
        return {
            "wiener_flatness": res.wiener_flatness,
            "papr_db": res.papr_db,
            "anomaly_detected": res.anomaly_detected,
            "clamped_frequency_bins": res.clamped_bins,
            "sanitized_ntp_uri": encode_ntp_uri(cap, quantize_fp16=True),
        }

    if name == "holo_resonator_demo":
        dim = int(args.get("dim", 1024))
        actors, cb_a = sample_unitary_codebook([f"A::{x}" for x in args["actors"]], dim)
        actions, cb_b = sample_unitary_codebook([f"B::{x}" for x in args["actions"]], dim)
        targets, cb_c = sample_unitary_codebook([f"C::{x}" for x in args["targets"]], dim)
        ia, ib, ic = [int(x) for x in args["true_triple_indices"]]
        psi = bind(bind(cb_a[ia], cb_b[ib]), cb_c[ic])
        (pa, pb, pc), iters, sim = resonator_factorize_3way(psi, cb_a, cb_b, cb_c)
        comb_space = len(actors) * len(actions) * len(targets)
        return {
            "combinatorial_search_space": comb_space,
            "resonator_iterations": iters,
            "speedup_vs_bruteforce_x": round(comb_space / max(1, iters), 1),
            "recovered_triple": [args["actors"][pa], args["actions"][pb], args["targets"][pc]],
            "exact_match": (pa, pb, pc) == (ia, ib, ic),
            "match_cosine": round(sim, 4),
        }

    if name == "holo_memory_commit":
        store = EpisodicMemoryStore(db_path=args.get("db_path"))
        return store.commit_episode(args["session_id"], args["topic"], args["branches"])

    if name == "holo_memory_recall":
        store = EpisodicMemoryStore(db_path=args.get("db_path"))
        matches = store.recall_semantic(
            query_text=args["query_text"],
            role_to_unbind=args.get("role_to_unbind"),
            candidate_concepts=args.get("candidate_concepts"),
            top_k=int(args.get("top_k", 3)),
        )
        return {"query": args["query_text"], "matches": matches}

    if name == "holo_memory_merge":
        store = EpisodicMemoryStore(db_path=args.get("db_path"))
        return store.merge_episodes([int(x) for x in args["episode_ids"]])

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_request(req: Dict[str, Any]) -> Dict[str, Any]:
    method = req.get("method", "")
    req_id = req.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "holoneuralese-mcp", "version": "0.2.0"},
            },
        }
    if method.startswith("notifications/"):
        return {}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
    if method == "tools/call":
        params = req.get("params", {})
        try:
            payload = dispatch_tool(params.get("name", ""), params.get("arguments", {}))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
            }

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            resp = handle_jsonrpc_request(json.loads(line))
            if resp:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
