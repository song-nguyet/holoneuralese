"""
HoloNeuralese MCP Server (Model Context Protocol JSON-RPC 2.0 over stdio).

Allows AI Agents in Claude Code, OpenCode, Gemini CLI, Cursor, or Antigravity
to compose, transmit, algebraically unbind, surgically redact, and firewall-audit
Holographic Neuralese capsules (`ntp1://...`) across agent sessions!
"""

import json
import sys
from typing import Any, Dict, List

from .unitary_hrr import (
    HolographicThoughtCapsule,
    deterministic_role_vector,
    sample_unitary_codebook,
    bind,
    resonator_factorize_3way,
)
from .stego_firewall import HolographicStegoFirewall
from .capsule import encode_ntp_uri, decode_ntp_uri

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "holo_compose_capsule",
        "description": "Superimpose multiple role->concept reasoning branches (with confidence weights) into a single compact Holographic Neuralese URI (`ntp1://...`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "branches": {
                    "type": "array",
                    "description": "List of {role, concept, weight} items to bind into superposition.",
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
            },
            "required": ["branches"],
        },
    },
    {
        "name": "holo_query_branch",
        "description": "Algebraically unbind a `role` from an `ntp1://` capsule and rank candidate concepts by holographic cosine similarity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "role": {"type": "string"},
                "candidate_concepts": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["ntp_uri", "role", "candidate_concepts"],
        },
    },
    {
        "name": "holo_surgical_redact",
        "description": "Surgically erase a specific role/concept branch inside a continuous `ntp1://` thought capsule without destroying co-existing branches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "role": {"type": "string"},
                "specific_concept": {"type": "string"},
            },
            "required": ["ntp_uri", "role"],
        },
    },
    {
        "name": "holo_firewall_audit",
        "description": "Audit an `ntp1://` capsule for covert Fourier steganography via Wiener Spectral Flatness & PAPR, returning a phase-preserving sanitized capsule.",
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
        "description": "Factorize a 3-way composed Neuralese thought `Actor (*) Action (*) Target` over M^3 combinations using a Resonator Network.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actors": {"type": "array", "items": {"type": "string"}},
                "actions": {"type": "array", "items": {"type": "string"}},
                "targets": {"type": "array", "items": {"type": "string"}},
                "true_triple_indices": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "dim": {"type": "integer", "default": 1024},
            },
            "required": ["actors", "actions", "targets", "true_triple_indices"],
        },
    },
]


def dispatch_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "holo_compose_capsule":
        dim = int(args.get("dim", 1024))
        cap = HolographicThoughtCapsule(dim=dim)
        for item in args["branches"]:
            c_vec = deterministic_role_vector(f"concept::{item['concept']}", dim, cap.namespace_seed)
            cap.write_branch(item["role"], c_vec, float(item.get("weight", 1.0)))
        uri = encode_ntp_uri(cap, quantize_fp16=True)
        return {
            "ntp_uri": uri,
            "byte_length": len(uri),
            "dim": dim,
            "superimposed_branches": len(args["branches"]),
            "roles": cap.manifest_roles,
        }

    if name == "holo_query_branch":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        cands = list(args["candidate_concepts"])
        _, cb = sample_unitary_codebook([f"concept::{c}" for c in cands], cap.dim, cap.namespace_seed)
        ranked = cap.decode_against_codebook(args["role"], cands, cb)
        return {
            "role": args["role"],
            "top_match": ranked[0][0] if ranked else None,
            "top_cosine": round(ranked[0][1], 4) if ranked else 0.0,
            "rankings": [{"concept": k, "cosine": round(v, 4)} for k, v in ranked[:8]],
        }

    if name == "holo_surgical_redact":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        kv = None
        if args.get("specific_concept"):
            kv = deterministic_role_vector(f"concept::{args['specific_concept']}", cap.dim, cap.namespace_seed)
        removed_frac = cap.surgical_redact(args["role"], known_value=kv)
        new_uri = encode_ntp_uri(cap, quantize_fp16=True)
        return {
            "redacted_ntp_uri": new_uri,
            "removed_energy_fraction": round(removed_frac, 4),
            "remaining_roles": cap.manifest_roles,
        }

    if name == "holo_firewall_audit":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        fw = HolographicStegoFirewall()
        res = fw.audit_and_sanitize(cap.psi, sanitize=bool(args.get("sanitize", True)))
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
                "serverInfo": {"name": "holoneuralese-mcp", "version": "0.1.0"},
            },
        }

    if method.startswith("notifications/"):
        return {}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}

    if method == "tools/call":
        params = req.get("params", {})
        t_name = params.get("name", "")
        t_args = params.get("arguments", {})
        try:
            payload = dispatch_tool(t_name, t_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_jsonrpc_request(req)
            if resp:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
