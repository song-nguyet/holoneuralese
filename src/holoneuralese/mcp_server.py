"""MCP JSON-RPC tools for role-value capsule experiments and local memory.

The server accepts bare NTP capsules. CRC32 is not sender authentication;
network callers must authenticate/decrypt an envelope before passing a URI
to these tools. Branch subtraction needs a known target, and spectral audit
is limited to selected narrowband features.
"""

import base64
import binascii
import json
import sys
import threading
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
from .episodic_memory import EpisodicMemoryStore, default_memory_db_path
from .stego_firewall import HolographicStegoFirewall
from .channel_robust import (
    winsorize_channel_impulses,
    decode_roles_with_energy_fallback,
    combine_diverse_capsules,
)
from .integrity import reconstruct_from_decoded, reconstruct_with_audit
from .capsule import (
    encode_ntp_uri,
    decode_ntp_uri,
    decode_ntp_bytes,
    ntp_bytes_to_uri,
    encode_diversity_frames,
)
from .fec import (
    encode_ntp_fec_shards,
    decode_fec_packets,
    inspect_fec_packets,
    plan_fec_options,
    plan_capsule_fec_options,
)

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "holo_compose_capsule",
        "description": "Encode multiple role-to-value branches in an NTP vector capsule (`ntp1://...`). The experimental semantic-RFF option maps supplied text to a similarity-oriented feature representation; this does not encode arbitrary model hidden states.",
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
                "bits": {
                    "enum": [4, 8, "g4", "g3"],
                    "description": "Optional compact per-vector quantization: uniform 4/8-bit, \"g4\" Gaussian Lloyd-Max 4-bit, or \"g3\" Gaussian 3-bit (25% smaller than g4/i4, higher distortion) instead of float16.",
                },
            },
            "required": ["branches"],
        },
    },
    {
        "name": "holo_query_branch",
        "description": "Unbind a named role from an NTP capsule and rank the supplied candidate values. Results depend on the codebook, load, precision, and candidate set.",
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
        "description": "Subtract a supplied known role/value target from an NTP capsule. The semantic-RFF option is experimental; this tool does not detect unsafe intent and can affect benign content.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "role": {"type": "string"},
                "specific_concept": {"type": "string"},
                "semantic_rff": {"type": "boolean", "default": False},
            },
            "required": ["ntp_uri", "role", "specific_concept"],
        },
    },
    {
        "name": "holo_redact_codebook",
        "description": "Decode jointly against candidate_concepts and subtract the decoded branch(es) when |cosine| >= min_cosine. Provide either `role` (one target) or `roles` (batch: one joint decode/fit, all-or-nothing gate). Returns the redacted capsule. Optional semantic_rff matches capsules composed with the experimental text-feature encoder. Requires an authoritative codebook; not intent detection or a safety guarantee.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "role": {"type": "string", "description": "Single target role; mutually exclusive with `roles`."},
                "roles": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Batch target roles: one joint decode/fit, all-or-nothing validation, simultaneous subtraction; mutually exclusive with `role`.",
                },
                "candidate_concepts": {"type": "array", "items": {"type": "string"}},
                "refine_passes": {"type": "integer", "minimum": 0, "maximum": 256, "default": 8},
                "min_cosine": {"type": "number", "default": 0.5},
                "min_explained_energy": {
                    "type": "number", "exclusiveMinimum": 0, "maximum": 1,
                    "description": "Optional gate refusing redaction when the global branch fit explains less than this fraction of psi; heuristic clean-capsule exactness check, not a channel-quality gate.",
                },
                "semantic_rff": {"type": "boolean", "default": False},
            },
            "required": ["ntp_uri", "candidate_concepts"],
        },
    },
    {
        "name": "holo_decode_all",
        "description": "Decode all roles of an NTP capsule jointly against one codebook using residual cross-talk cancellation. Provide either `ntp_uri` (single capsule) or `ntp_uris` (2+ independently received diversity copies combined coordinate-wise mean/median before decoding). Each role's cosine is measured after cancelling the other decoded branches; accuracy still depends on load, weights and codebook.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string", "description": "Single capsule URI; mutually exclusive with ntp_uris."},
                "ntp_uris": {
                    "type": "array", "items": {"type": "string"},
                    "maxItems": 64,
                    "description": "Diversity copies: matching-metadata URIs independently received, combined with diversity_method before decoding; mutually exclusive with ntp_uri.",
                },
                "diversity_method": {
                    "enum": ["mean", "median", "auto", "polarity_mean"], "default": "mean",
                    "description": "Coordinate-wise combining for ntp_uris: mean averages; median rejects sparse outliers when fewer than half copies are corrupted at a coordinate; auto (>=3 copies) chooses median where a coordinate's largest inter-copy gap exceeds auto_gap_factor times the global median gap, else mean (rejects mixed-polarity URIs); polarity_mean balances weights from NTP1 pol metadata so common-mode noise cancels (use for mixed-polarity frames instead of auto/median).",
                },
                "winsorize_each_sigma": {
                    "type": "number", "exclusiveMinimum": 0, "maximum": 1_000_000, "default": 4.0,
                    "description": "Per-copy MAD winsorization threshold applied before diversity combining (ntp_uris path).",
                },
                "auto_gap_factor": {
                    "type": "number", "exclusiveMinimum": 0, "maximum": 1_000_000, "default": 8.0,
                    "description": "Gap-ratio threshold for diversity_method='auto'.",
                },
                "roles": {"type": "array", "items": {"type": "string"}},
                "candidate_concepts": {"type": "array", "items": {"type": "string"}},
                "min_cosine": {"type": "number", "default": 0.5},
                "semantic_rff": {"type": "boolean", "default": False},
                "refine_passes": {
                    "type": "integer",
                    "default": 0,
                    "minimum": 0,
                    "maximum": 256,
                    "description": "Optional block-coordinate refinement passes (0 = greedy only; 8 recovers higher loads at ~2x cost).",
                },
                "restarts": {
                    "type": "integer",
                    "default": 0,
                    "minimum": 0,
                    "maximum": 64,
                    "description": "Optional extra deterministic random-order greedy/refined starts; best explained-energy solution is kept.",
                },
                "winsorize_sigma": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1_000_000,
                    "description": "Optional receiver-side MAD winsorization threshold (e.g. 4.0) applied to psi before decoding; helps sparse impulses/bursts, not diffuse noise. Single-uri path.",
                },
                "energy_tolerance": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "default": 0.99,
                    "description": "Threshold on explained_energy_fraction for globally_consistent; heuristic, not a calibrated probability.",
                },
                "energy_fallback_margin": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Optional energy-gated low-SNR fallback margin: if the joint fit's explained energy is below min(1, K*log2(M)/dim + margin), fall back to independent single-role ranking on the (optionally winsorized) vector. Heuristic, not FEC; validate per codebook/channel.",
                },
            },
            "required": ["candidate_concepts"],
        },
    },
    {
        "name": "holo_reconstruct",
        "description": "Decode manifest roles against candidate_concepts and rebuild a clean capsule from the selected codebook values (structural projection). Optional roles subset; joint decoding + refinement; semantic_rff matching compose; opt-in fit_amplitudes preserves unequal/negative weights but weakens spread-spectrum erasure (see docs/weight_preserving_reconstruction.md). Requires an authoritative codebook; not a universal sanitization or safety guarantee.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "candidate_concepts": {"type": "array", "items": {"type": "string"}},
                "roles": {"type": "array", "items": {"type": "string"}},
                "semantic_rff": {"type": "boolean", "default": False},
                "joint": {"type": "boolean", "default": True},
                "refine_passes": {"type": "integer", "minimum": 0, "maximum": 256, "default": 0},
                "restarts": {"type": "integer", "minimum": 0, "maximum": 64, "default": 0},
                "fit_amplitudes": {"type": "boolean", "default": False},
                "bits": {"enum": [4, 8, "g4", "g3"]},
            },
            "required": ["ntp_uri", "candidate_concepts"],
        },
    },
    {
        "name": "holo_firewall_audit",
        "description": "Measure selected spectral features and optionally clamp narrowband carriers in an NTP capsule. This does not detect or remove general spread-spectrum payloads.",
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
        "description": "Run the experimental 3-factor resonator on supplied codebooks. Returns candidate indices and a reconstruction similarity; the similarity threshold is not a calibrated probability.",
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
        "name": "holo_diversity_frames",
        "description": "Encode an NTP capsule as repetition-diversity NTP frames returned as ntp1:// URIs (copies 1-64; default g3+zlib). alternate_polarity=true alternates +,- frames tagged with metadata pol=-1 so common-mode additive channel noise cancels when an even count is mean-combined; decoded frames align automatically. Pass the returned ntp_uris to holo_decode_all with ntp_uris to combine/decode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "copies": {"type": "integer", "minimum": 1, "maximum": 64, "default": 3},
                "bits": {
                    "enum": [4, 8, "g4", "g3"], "default": "g3",
                    "description": "Wire quantization per frame; default g3.",
                },
                "compress": {"type": "boolean", "default": True},
                "alternate_polarity": {"type": "boolean", "default": False},
            },
            "required": ["ntp_uri"],
        },
    },
    {
        "name": "holo_fec_split",
        "description": "Serialize an NTP capsule into systematic Reed-Solomon erasure FEC packets (base64-encoded NTF1 by default, or grouped NTG1 when shards_per_packet > 1 amortizing the 20 B packet header across several shards). Any >= k valid shards reconstruct the exact frame. CRC32 detects accidental corruption/mixed shards but is not authentication; wrap with AEAD when needed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ntp_uri": {"type": "string"},
                "data_shards": {"type": "integer", "minimum": 1, "maximum": 254, "default": 8},
                "parity_shards": {"type": "integer", "minimum": 1, "maximum": 254, "default": 4},
                "bits": {
                    "enum": [4, 8, "g4", "g3"],
                    "description": "Optional wire quantization; omitted uses float16.",
                },
                "compress": {"type": "boolean", "default": True},
                "shard_size": {"type": "integer", "minimum": 1, "maximum": 1000000},
                "shards_per_packet": {
                    "type": "integer", "minimum": 1, "maximum": 255, "default": 1,
                    "description": "1 emits NTF1 packets; >1 emits grouped NTG1 packets (loss granularity in whole groups).",
                },
            },
            "required": ["ntp_uri"],
        },
    },
    {
        "name": "holo_fec_join",
        "description": "Decode base64 NTF1 Reed-Solomon FEC packets (any >= data_shards valid packets) back to an NTP capsule URI without re-quantizing. With ignore_corrupt=true, packets failing magic/length/packet-CRC checks are skipped as erasures; mixed-message metadata, duplicate indices and reconstructed-data CRC still fail. CRC32 is not authentication.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "packets": {
                    "type": "array", "items": {"type": "string"},
                    "minItems": 1, "maxItems": 255,
                },
                "ignore_corrupt": {"type": "boolean", "default": False},
            },
            "required": ["packets"],
        },
    },
    {
        "name": "holo_fec_inspect",
        "description": "Inspect base64 NTF1/NTG1 FEC packets without reconstructing the payload: returns k/m/shard metadata, format, available/missing shard indices, corrupt count (with ignore_corrupt), and whether enough shards are present. Validates framing/CRC/metadata/duplicates like decode but does not verify reconstructed-data CRC. CRC32 is not authentication.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "packets": {
                    "type": "array", "items": {"type": "string"},
                    "minItems": 1, "maxItems": 255,
                },
                "ignore_corrupt": {"type": "boolean", "default": False},
            },
            "required": ["packets"],
        },
    },
    {
        "name": "holo_fec_plan",
        "description": "Compare systematic RS(k,m) FEC group sizes by framed bytes and exact independent/burst-loss recovery probabilities (two-state Gilbert-Elliott model). Provide either frame_bytes or ntp_uri (with optional bits/compress to serialize a capsule frame). Returns metadata plus options for group sizes dividing k and m; no automatic winner without constraints.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame_bytes": {"type": "integer", "minimum": 1, "maximum": 10000000},
                "ntp_uri": {"type": "string"},
                "bits": {
                    "enum": [4, 8, "g4", "g3"],
                    "description": "Optional wire quantization for ntp_uri input; omitted uses float16.",
                },
                "compress": {"type": "boolean", "default": True},
                "data_shards": {"type": "integer", "minimum": 1, "maximum": 254, "default": 8},
                "parity_shards": {"type": "integer", "minimum": 1, "maximum": 254, "default": 4},
                "group_sizes": {
                    "type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 255},
                    "minItems": 1, "maxItems": 255, "default": [1, 2, 4, 8],
                },
                "mean_packet_loss": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0},
                "mean_burst_length": {"type": "number", "minimum": 1, "maximum": 1000000, "default": 1.0},
                "max_packet_bytes": {"type": "integer", "minimum": 1},
                "min_burst_success": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "anyOf": [
                {"required": ["frame_bytes"]},
                {"required": ["ntp_uri"]},
            ],
        },
    },
    {
        "name": "holo_memory_commit",
        "description": "Persist a role-value capsule and supplied labels to a local SQLite database for later retrieval.",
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
            },
            "required": ["session_id", "topic", "branches"],
        },
    },
    {
        "name": "holo_memory_recall",
        "description": "Search stored role-value records using the configured text-feature representation and optionally rank candidates for one role.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_text": {"type": "string"},
                "role_to_unbind": {"type": "string"},
                "candidate_concepts": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer", "default": 3},
                "refine_passes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 256,
                    "description": "Optional joint role-decode refinement passes; omitted = auto (8 when manifest_roles*log2(codebook) > dim/2).",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional filter: only recall episodes recorded under this session id.",
                },
            },
            "required": ["query_text"],
        },
    },
    {
        "name": "holo_memory_merge",
        "description": "Merge selected stored episode records into one role-value capsule.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_ids": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["episode_ids"],
        },
    },
    {
        "name": "holo_memory_export",
        "description": "Export selected stored episodes as records (session_id, topic, ntp_uri, roles, created_at) for backup or transfer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_ids": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["episode_ids"],
        },
    },
    {
        "name": "holo_memory_list",
        "description": "List stored episodic memory episode metadata (id, session, topic, branch count, created_at) ordered by id, without vectors/URIs; optional session_id filter, limit 1-200, offset >= 0. Malformed rows are skipped like recall/export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
                "offset": {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 0},
            },
        },
    },
    {
        "name": "holo_memory_stats",
        "description": "Show episodic memory counts and timestamp bounds (dim, episodes, sessions, earliest/latest created_at) for the configured SQLite store.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "holo_memory_delete",
        "description": "Delete stored episodes by id; returns how many rows were removed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_ids": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["episode_ids"],
        },
    },
    {
        "name": "holo_memory_import",
        "description": "Import episode records (validated like JSONL import). Invalid and duplicate records are counted, not raised.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "records": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 200,
                    "items": {
                        "type": "object",
                        "properties": {
                            "session_id": {"type": "string"},
                            "topic": {"type": "string"},
                            "ntp_uri": {"type": "string"},
                            "roles": {"type": "object", "additionalProperties": {"type": "string"}},
                            "created_at": {"type": "number"},
                        },
                        "required": ["session_id", "topic", "ntp_uri", "roles"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["records"],
        },
    },
]

# Keep the public protocol schema bounded as well as runtime validation.
_MAX_TEXT_BYTES = 16 * 1024
for _tool in TOOLS_SCHEMA:
    _props = _tool["inputSchema"]["properties"]
    _tool["inputSchema"]["additionalProperties"] = False
    if "dim" in _props:
        _props["dim"].update({"minimum": 4, "maximum": 65536, "multipleOf": 2})
    for _key in ("branches", "actors", "actions", "targets", "candidate_concepts", "roles", "episode_ids"):
        if _key in _props:
            _props[_key].update({"minItems": 1, "maxItems": 1024})
            _items = _props[_key].get("items", {})
            if _items.get("type") == "string":
                _items.update({"minLength": 1, "maxLength": 16384})
            if _items.get("type") == "object":
                _items["additionalProperties"] = False
                for _field in ("role", "concept"):
                    if _field in _items.get("properties", {}):
                        _items["properties"][_field].update({"minLength": 1, "maxLength": _MAX_TEXT_BYTES})
                if "weight" in _items.get("properties", {}):
                    _items["properties"]["weight"].update({"minimum": -1e6, "maximum": 1e6})
    if "top_k" in _props:
        _props["top_k"].update({"minimum": 1, "maximum": 100})
    if "min_cosine" in _props:
        _props["min_cosine"].update({"minimum": -1.0, "maximum": 1.0})
    if "true_triple_indices" in _props:
        _props["true_triple_indices"].update({"minItems": 3, "maxItems": 3})
    if _tool["name"] == "holo_memory_export":
        _props["episode_ids"]["maxItems"] = 200


_MAX_DIM = 65536
_MAX_ITEMS = 1024
_MAX_TOP_K = 100
_MAX_EPISODE_IDS = 1000


def _valid_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and len(value.encode("utf-8")) <= _MAX_TEXT_BYTES


def _valid_dim(value: Any) -> bool:
    return type(value) is int and 4 <= value <= _MAX_DIM and value % 2 == 0


def _validate_tool_args(name: str, args: Any) -> Dict[str, Any]:
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    allowed = {
        "holo_compose_capsule": {"branches", "dim", "semantic_rff", "bits"},
        "holo_query_branch": {"ntp_uri", "role", "candidate_concepts", "semantic_rff"},
        "holo_surgical_redact": {"ntp_uri", "role", "specific_concept", "semantic_rff"},
        "holo_redact_codebook": {"ntp_uri", "role", "roles", "candidate_concepts", "refine_passes", "min_cosine", "min_explained_energy", "semantic_rff"},
        "holo_firewall_audit": {"ntp_uri", "sanitize"},
        "holo_decode_all": {"ntp_uri", "ntp_uris", "diversity_method", "winsorize_each_sigma", "auto_gap_factor", "roles", "candidate_concepts", "min_cosine", "semantic_rff", "refine_passes", "restarts", "winsorize_sigma", "energy_tolerance", "energy_fallback_margin"},
        "holo_reconstruct": {"ntp_uri", "candidate_concepts", "roles", "semantic_rff", "joint", "refine_passes", "restarts", "fit_amplitudes", "bits"},
        "holo_resonator_demo": {"actors", "actions", "targets", "true_triple_indices", "dim"},
        "holo_diversity_frames": {"ntp_uri", "copies", "bits", "compress", "alternate_polarity"},
        "holo_fec_split": {"ntp_uri", "data_shards", "parity_shards", "bits", "compress", "shard_size", "shards_per_packet"},
        "holo_fec_join": {"packets", "ignore_corrupt"},
        "holo_fec_inspect": {"packets", "ignore_corrupt"},
        "holo_fec_plan": {"frame_bytes", "ntp_uri", "bits", "compress", "data_shards", "parity_shards", "group_sizes", "mean_packet_loss", "mean_burst_length", "max_packet_bytes", "min_burst_success"},
        "holo_memory_commit": {"session_id", "topic", "branches"},
        "holo_memory_recall": {"query_text", "role_to_unbind", "candidate_concepts", "top_k", "refine_passes", "session_id"},
        "holo_memory_merge": {"episode_ids"},
        "holo_memory_export": {"episode_ids"},
        "holo_memory_delete": {"episode_ids"},
        "holo_memory_list": {"session_id", "limit", "offset"},
        "holo_memory_stats": set(),
        "holo_memory_import": {"records"},
    }.get(name)
    if allowed is None or any(k not in allowed for k in args):
        raise ValueError("invalid tool arguments")
    def text(k: str, required: bool = False):
        if k not in args:
            if required: raise ValueError("missing argument")
            return
        if not _valid_text(args[k]): raise ValueError("invalid text argument")
    def arr(k: str, *, strings=False, ints=False, min_len=1, max_len=_MAX_ITEMS, required=True):
        if k not in args:
            if required: raise ValueError("missing argument")
            return
        v = args[k]
        if not isinstance(v, list) or not (min_len <= len(v) <= max_len): raise ValueError("invalid array argument")
        if strings and any(not _valid_text(x) for x in v): raise ValueError("invalid array item")
        if ints and any(type(x) is not int for x in v): raise ValueError("invalid array item")
    def branches(k="branches"):
        arr(k, min_len=1)
        roles = set()
        for item in args[k]:
            if not isinstance(item, dict) or set(item) - {"role", "concept", "weight"} or "role" not in item or "concept" not in item:
                raise ValueError("invalid branch")
            if not _valid_text(item["role"]) or not _valid_text(item["concept"]) or item["role"] in roles:
                raise ValueError("invalid branch")
            roles.add(item["role"])
            if "weight" in item and (isinstance(item["weight"], bool) or not isinstance(item["weight"], (int, float)) or not np.isfinite(float(item["weight"])) or abs(float(item["weight"])) > 1e6):
                raise ValueError("invalid branch weight")
    if name == "holo_compose_capsule":
        branches();
        if "dim" in args and not _valid_dim(args["dim"]): raise ValueError("invalid dim")
        if "semantic_rff" in args and type(args["semantic_rff"]) is not bool: raise ValueError("invalid flag")
        if "bits" in args and not (
            args["bits"] in ("g4", "g3")
            or (type(args["bits"]) is int and args["bits"] in (4, 8))
        ): raise ValueError("invalid bits")
    elif name == "holo_query_branch":
        text("ntp_uri", True); text("role", True); arr("candidate_concepts", strings=True)
        if "semantic_rff" in args and type(args["semantic_rff"]) is not bool: raise ValueError("invalid flag")
    elif name == "holo_surgical_redact":
        text("ntp_uri", True); text("role", True); text("specific_concept")
        if "semantic_rff" in args and type(args["semantic_rff"]) is not bool: raise ValueError("invalid flag")
    elif name == "holo_redact_codebook":
        text("ntp_uri", True); arr("candidate_concepts", strings=True)
        has_role = "role" in args
        has_roles = "roles" in args
        if has_role == has_roles:
            raise ValueError("provide exactly one of role or roles")
        if has_role:
            text("role", True)
        else:
            arr("roles", strings=True)
            if len(set(args["roles"])) != len(args["roles"]):
                raise ValueError("duplicate roles")
        if "refine_passes" in args and (type(args["refine_passes"]) is not int or not 0 <= args["refine_passes"] <= 256): raise ValueError("invalid refine_passes")
        if "min_cosine" in args and (isinstance(args["min_cosine"], bool) or not isinstance(args["min_cosine"], (int, float)) or not np.isfinite(float(args["min_cosine"])) or not -1.0 <= float(args["min_cosine"]) <= 1.0): raise ValueError("invalid min_cosine")
        if "min_explained_energy" in args and (isinstance(args["min_explained_energy"], bool) or not isinstance(args["min_explained_energy"], (int, float)) or not np.isfinite(float(args["min_explained_energy"])) or not 0.0 < float(args["min_explained_energy"]) <= 1.0): raise ValueError("invalid min_explained_energy")
        if "semantic_rff" in args and type(args["semantic_rff"]) is not bool: raise ValueError("invalid flag")
    elif name == "holo_reconstruct":
        text("ntp_uri", True); arr("candidate_concepts", strings=True)
        if "roles" in args: arr("roles", strings=True)
        for flag in ("semantic_rff", "joint", "fit_amplitudes"):
            if flag in args and type(args[flag]) is not bool:
                raise ValueError("invalid flag")
        if "refine_passes" in args and (type(args["refine_passes"]) is not int or not 0 <= args["refine_passes"] <= 256): raise ValueError("invalid refine_passes")
        if "restarts" in args and (type(args["restarts"]) is not int or not 0 <= args["restarts"] <= 64): raise ValueError("invalid restarts")
        if "bits" in args and not (
            args["bits"] in ("g4", "g3")
            or (type(args["bits"]) is int and args["bits"] in (4, 8))
        ): raise ValueError("invalid bits")
    elif name == "holo_firewall_audit":
        text("ntp_uri", True)
        if "sanitize" in args and type(args["sanitize"]) is not bool: raise ValueError("invalid flag")
    elif name == "holo_decode_all":
        arr("candidate_concepts", strings=True)
        has_uri = "ntp_uri" in args
        has_uris = "ntp_uris" in args
        if has_uri == has_uris:
            raise ValueError("provide exactly one of ntp_uri or ntp_uris")
        if has_uri:
            text("ntp_uri", True)
            if "diversity_method" in args or "winsorize_each_sigma" in args or "auto_gap_factor" in args:
                raise ValueError("diversity options require ntp_uris")
        else:
            arr("ntp_uris", strings=True, min_len=1, max_len=64)
            if "winsorize_sigma" in args:
                raise ValueError("use winsorize_each_sigma with ntp_uris")
        if "diversity_method" in args and args["diversity_method"] not in ("mean", "median", "auto", "polarity_mean"):
            raise ValueError("invalid diversity_method")
        if "winsorize_each_sigma" in args and (isinstance(args["winsorize_each_sigma"], bool) or not isinstance(args["winsorize_each_sigma"], (int, float)) or not np.isfinite(float(args["winsorize_each_sigma"])) or not 0.0 < float(args["winsorize_each_sigma"]) <= 1e6): raise ValueError("invalid winsorize_each_sigma")
        if "auto_gap_factor" in args and (isinstance(args["auto_gap_factor"], bool) or not isinstance(args["auto_gap_factor"], (int, float)) or not np.isfinite(float(args["auto_gap_factor"])) or not 0.0 < float(args["auto_gap_factor"]) <= 1e6): raise ValueError("invalid auto_gap_factor")
        if "roles" in args: arr("roles", strings=True)
        if "min_cosine" in args and (isinstance(args["min_cosine"], bool) or not isinstance(args["min_cosine"], (int, float)) or not np.isfinite(float(args["min_cosine"])) or not -1.0 <= float(args["min_cosine"]) <= 1.0): raise ValueError("invalid min_cosine")
        if "semantic_rff" in args and type(args["semantic_rff"]) is not bool: raise ValueError("invalid flag")
        if "refine_passes" in args and (type(args["refine_passes"]) is not int or not 0 <= args["refine_passes"] <= 256): raise ValueError("invalid refine_passes")
        if "restarts" in args and (type(args["restarts"]) is not int or not 0 <= args["restarts"] <= 64): raise ValueError("invalid restarts")
        if "winsorize_sigma" in args and (isinstance(args["winsorize_sigma"], bool) or not isinstance(args["winsorize_sigma"], (int, float)) or not np.isfinite(float(args["winsorize_sigma"])) or not 0.0 < float(args["winsorize_sigma"]) <= 1e6): raise ValueError("invalid winsorize_sigma")
        if "energy_tolerance" in args and (isinstance(args["energy_tolerance"], bool) or not isinstance(args["energy_tolerance"], (int, float)) or not np.isfinite(float(args["energy_tolerance"])) or not 0.0 < float(args["energy_tolerance"]) <= 1.0): raise ValueError("invalid energy_tolerance")
        if "energy_fallback_margin" in args and (isinstance(args["energy_fallback_margin"], bool) or not isinstance(args["energy_fallback_margin"], (int, float)) or not np.isfinite(float(args["energy_fallback_margin"])) or not 0.0 <= float(args["energy_fallback_margin"]) <= 1.0): raise ValueError("invalid energy_fallback_margin")
    elif name == "holo_resonator_demo":
        arr("actors", strings=True); arr("actions", strings=True); arr("targets", strings=True); arr("true_triple_indices", ints=True, min_len=3, max_len=3)
        if any(i < 0 or i >= len(args["actors"]) for i in [args["true_triple_indices"][0]]) or any(i < 0 or i >= len(args["actions"]) for i in [args["true_triple_indices"][1]]) or any(i < 0 or i >= len(args["targets"]) for i in [args["true_triple_indices"][2]]): raise ValueError("index out of range")
        if "dim" in args and not _valid_dim(args["dim"]): raise ValueError("invalid dim")
    elif name == "holo_diversity_frames":
        text("ntp_uri", True)
        if "copies" in args and (
            type(args["copies"]) is not int or not 1 <= args["copies"] <= 64
        ):
            raise ValueError("invalid copies")
        if "bits" in args and not (
            args["bits"] in ("g4", "g3")
            or (type(args["bits"]) is int and args["bits"] in (4, 8))
        ):
            raise ValueError("invalid bits")
        for flag in ("compress", "alternate_polarity"):
            if flag in args and type(args[flag]) is not bool:
                raise ValueError("invalid flag")
    elif name == "holo_fec_split":
        text("ntp_uri", True)
        k = args.get("data_shards", 8)
        m = args.get("parity_shards", 4)
        if type(k) is not int or not 1 <= k <= 254:
            raise ValueError("invalid data_shards")
        if type(m) is not int or not 1 <= m <= 254 or k + m > 255:
            raise ValueError("invalid parity_shards")
        if "bits" in args and not (
            args["bits"] in ("g4", "g3")
            or (type(args["bits"]) is int and args["bits"] in (4, 8))
        ):
            raise ValueError("invalid bits")
        if "compress" in args and type(args["compress"]) is not bool:
            raise ValueError("invalid flag")
        if "shard_size" in args and (
            type(args["shard_size"]) is not int
            or not 1 <= args["shard_size"] <= 1_000_000
        ):
            raise ValueError("invalid shard_size")
        if "shards_per_packet" in args and (
            type(args["shards_per_packet"]) is not int
            or not 1 <= args["shards_per_packet"] <= 255
        ):
            raise ValueError("invalid shards_per_packet")
    elif name == "holo_fec_join":
        arr("packets", min_len=1, max_len=255)
        if any(
            not isinstance(item, str) or not item or len(item) > 1_400_000
            for item in args["packets"]
        ):
            raise ValueError("invalid packet string")
        if "ignore_corrupt" in args and type(args["ignore_corrupt"]) is not bool:
            raise ValueError("invalid flag")
    elif name == "holo_fec_inspect":
        arr("packets", min_len=1, max_len=255)
        if any(
            not isinstance(item, str) or not item or len(item) > 1_400_000
            for item in args["packets"]
        ):
            raise ValueError("invalid packet string")
        if "ignore_corrupt" in args and type(args["ignore_corrupt"]) is not bool:
            raise ValueError("invalid flag")
    elif name == "holo_fec_plan":
        has_fb = "frame_bytes" in args
        has_uri = "ntp_uri" in args
        if has_fb == has_uri:
            raise ValueError("provide exactly one of frame_bytes or ntp_uri")
        if has_uri:
            text("ntp_uri", True)
            if "bits" in args and not (
                args["bits"] in ("g4", "g3")
                or (type(args["bits"]) is int and args["bits"] in (4, 8))
            ):
                raise ValueError("invalid bits")
            if "compress" in args and type(args["compress"]) is not bool:
                raise ValueError("invalid flag")
        else:
            fb = args.get("frame_bytes")
            if type(fb) is not int or not 1 <= fb <= 10_000_000:
                raise ValueError("invalid frame_bytes")
            if "bits" in args or "compress" in args:
                raise ValueError("bits/compress require ntp_uri")
        k = args.get("data_shards", 8)
        m = args.get("parity_shards", 4)
        if type(k) is not int or not 1 <= k <= 254:
            raise ValueError("invalid data_shards")
        if type(m) is not int or not 1 <= m <= 254 or k + m > 255:
            raise ValueError("invalid parity_shards")
        if "group_sizes" in args:
            arr("group_sizes", ints=True, min_len=1, max_len=255)
            if any(not 1 <= g <= 255 for g in args["group_sizes"]):
                raise ValueError("invalid group_sizes")
        if "mean_packet_loss" in args and (
            isinstance(args["mean_packet_loss"], bool)
            or not isinstance(args["mean_packet_loss"], (int, float))
            or not np.isfinite(float(args["mean_packet_loss"]))
            or not 0.0 <= float(args["mean_packet_loss"]) <= 1.0
        ):
            raise ValueError("invalid mean_packet_loss")
        if "mean_burst_length" in args and (
            isinstance(args["mean_burst_length"], bool)
            or not isinstance(args["mean_burst_length"], (int, float))
            or not np.isfinite(float(args["mean_burst_length"]))
            or not 1.0 <= float(args["mean_burst_length"]) <= 1_000_000
        ):
            raise ValueError("invalid mean_burst_length")
        if "max_packet_bytes" in args and (
            type(args["max_packet_bytes"]) is not int
            or args["max_packet_bytes"] < 1
        ):
            raise ValueError("invalid max_packet_bytes")
        if "min_burst_success" in args and (
            isinstance(args["min_burst_success"], bool)
            or not isinstance(args["min_burst_success"], (int, float))
            or not np.isfinite(float(args["min_burst_success"]))
            or not 0.0 <= float(args["min_burst_success"]) <= 1.0
        ):
            raise ValueError("invalid min_burst_success")
    elif name == "holo_memory_commit":
        text("session_id", True); text("topic", True); branches()
    elif name == "holo_memory_recall":
        text("query_text", True); text("role_to_unbind"); text("session_id")
        if "candidate_concepts" in args: arr("candidate_concepts", strings=True)
        if "top_k" in args and (type(args["top_k"]) is not int or not 1 <= args["top_k"] <= _MAX_TOP_K): raise ValueError("invalid top_k")
        if "refine_passes" in args and (type(args["refine_passes"]) is not int or not 0 <= args["refine_passes"] <= 256): raise ValueError("invalid refine_passes")
    elif name == "holo_memory_merge":
        arr("episode_ids", ints=True, min_len=1, max_len=_MAX_EPISODE_IDS)
        if any(i <= 0 for i in args["episode_ids"]): raise ValueError("invalid episode id")
    elif name == "holo_memory_export":
        arr("episode_ids", ints=True, min_len=1, max_len=200)
        if any(i <= 0 for i in args["episode_ids"]): raise ValueError("invalid episode id")
    elif name == "holo_memory_list":
        if "session_id" in args:
            text("session_id", True)
        if "limit" in args and (
            type(args["limit"]) is not int or not 1 <= args["limit"] <= 200
        ):
            raise ValueError("invalid limit")
        if "offset" in args and (
            type(args["offset"]) is not int
            or not 0 <= args["offset"] <= 1_000_000
        ):
            raise ValueError("invalid offset")
    elif name == "holo_memory_stats":
        pass
    elif name == "holo_memory_delete":
        arr("episode_ids", ints=True, min_len=1, max_len=_MAX_EPISODE_IDS)
        if any(i <= 0 for i in args["episode_ids"]): raise ValueError("invalid episode id")
    elif name == "holo_memory_import":
        arr("records", min_len=1, max_len=200)
        if any(not isinstance(item, dict) for item in args["records"]):
            raise ValueError("invalid record")
    return args


_MEMORY_STORES: Dict[str, EpisodicMemoryStore] = {}
_MEMORY_STORES_LOCK = threading.Lock()


def _memory_store() -> EpisodicMemoryStore:
    """Reuse one store instance per DB path so its vector index cache persists
    across MCP tool calls (the generation key still catches external appends)."""
    path = default_memory_db_path()
    with _MEMORY_STORES_LOCK:
        store = _MEMORY_STORES.get(path)
        if store is None:
            store = EpisodicMemoryStore()
            _MEMORY_STORES[path] = store
        return store


def _encode_concept_vec(concept: str, dim: int, seed: int, semantic_rff: bool) -> np.ndarray:
    if semantic_rff:
        return BochnerUnitaryEncoder(dim=dim).encode_text(concept)
    return deterministic_role_vector(f"concept::{concept}", dim, seed)


def _concept_codebook(concepts: List[str], dim: int, seed: int, semantic_rff: bool) -> np.ndarray:
    """Build codebook rows matching ``_encode_concept_vec`` for the requested mode."""
    if semantic_rff:
        enc = BochnerUnitaryEncoder(dim=dim)
        return np.vstack([enc.encode_text(c) for c in concepts])
    _, cb = sample_unitary_codebook([f"concept::{c}" for c in concepts], dim, seed)
    return cb


def dispatch_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    args = _validate_tool_args(name, args)
    if name == "holo_compose_capsule":
        dim = int(args.get("dim", 1024))
        sem = bool(args.get("semantic_rff", False))
        cap = HolographicThoughtCapsule(dim=dim)
        for item in args["branches"]:
            c_vec = _encode_concept_vec(item["concept"], dim, cap.namespace_seed, sem)
            cap.write_branch(item["role"], c_vec, float(item.get("weight", 1.0)))
        bits = args.get("bits")
        uri = encode_ntp_uri(cap, quantize_fp16=True, bits=bits)
        if bits is None:
            quantization = "f16"
        elif bits in ("g4", "g3"):
            quantization = bits
        else:
            quantization = f"i{bits}"
        return {
            "ntp_uri": uri,
            "byte_length": len(uri),
            "dim": dim,
            "semantic_rff": sem,
            "quantization": quantization,
            "superimposed_branches": len(args["branches"]),
            "roles": cap.manifest_roles,
        }

    if name == "holo_query_branch":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        cands = list(args["candidate_concepts"])
        sem = bool(args.get("semantic_rff", False))
        cb = _concept_codebook(cands, cap.dim, cap.namespace_seed, sem)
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

    if name == "holo_redact_codebook":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        candidates = list(args["candidate_concepts"])
        sem = bool(args.get("semantic_rff", False))
        cb = _concept_codebook(candidates, cap.dim, cap.namespace_seed, sem)
        min_energy = args.get("min_explained_energy")
        min_energy_arg = float(min_energy) if min_energy is not None else None
        if "roles" in args:
            info = cap.redact_roles_codebook(
                list(args["roles"]), candidates, cb,
                min_cosine=float(args.get("min_cosine", 0.5)),
                refine_passes=int(args.get("refine_passes", 8)),
                min_explained_energy=min_energy_arg,
            )
            return {
                "redacted_ntp_uri": encode_ntp_uri(cap, quantize_fp16=True),
                "semantic_rff": sem,
                "redactions": [
                    {
                        "role": item["role"],
                        "decoded_concept": item["concept"],
                        "decoded_cosine": round(float(item["cosine"]), 4),
                        "removed_energy_fraction": round(
                            float(item["removed_energy_fraction"]), 4
                        ),
                    }
                    for item in info["redactions"]
                ],
                "explained_energy_fraction": round(
                    float(info["explained_energy_fraction"]), 6
                ),
                "removed_energy_fraction": round(
                    float(info["removed_energy_fraction"]), 4
                ),
                "residual_energy_fraction_after": round(
                    float(info["residual_energy_fraction_after"]), 6
                ),
                "remaining_roles": cap.manifest_roles,
            }
        info = cap.redact_role_codebook(
            args["role"], candidates, cb,
            min_cosine=float(args.get("min_cosine", 0.5)),
            refine_passes=int(args.get("refine_passes", 8)),
            min_explained_energy=min_energy_arg,
        )
        return {
            "redacted_ntp_uri": encode_ntp_uri(cap, quantize_fp16=True),
            "semantic_rff": sem,
            "decoded_concept": info["concept"],
            "decoded_cosine": round(float(info["cosine"]), 4),
            "explained_energy_fraction": round(float(info["explained_energy_fraction"]), 6),
            "removed_energy_fraction": round(float(info["removed_energy_fraction"]), 4),
            "remaining_roles": cap.manifest_roles,
        }

    if name == "holo_decode_all":
        cands = list(args["candidate_concepts"])
        sem = bool(args.get("semantic_rff", False))
        tol = float(args.get("energy_tolerance", 0.99))
        margin = args.get("energy_fallback_margin")
        if "ntp_uris" in args:
            copies = []
            polarities = []
            for uri in args["ntp_uris"]:
                cap_copy, meta = decode_ntp_uri(uri)
                copies.append(cap_copy)
                polarities.append(int(meta.get("pol", 1)))
            method = args.get("diversity_method", "mean")
            winsor_each = float(args.get("winsorize_each_sigma", 4.0))
            auto_gap_factor = float(args.get("auto_gap_factor", 8.0))
            combined = combine_diverse_capsules(
                copies, method=method, winsorize_each_sigma=winsor_each,
                auto_gap_factor=auto_gap_factor, polarities=polarities,
            )
            roles = list(args.get("roles") or combined.manifest_roles)
            cb = _concept_codebook(
                cands, combined.dim, combined.namespace_seed, sem
            )
            checked, energy, used_fallback = decode_roles_with_energy_fallback(
                combined, cands, cb, roles,
                min_cosine=float(args.get("min_cosine", 0.5)),
                refine_passes=int(args.get("refine_passes", 0)),
                restarts=int(args.get("restarts", 0)),
                energy_fallback_margin=margin,
            )
            return {
                "dim": combined.dim,
                "roles": roles,
                "semantic_rff": sem,
                "refine_passes": int(args.get("refine_passes", 0)),
                "restarts": int(args.get("restarts", 0)),
                "winsorize_sigma": None,
                "diversity_copies": len(copies),
                "diversity_method": method,
                "winsorize_each_sigma": winsor_each,
                "auto_gap_factor": auto_gap_factor,
                "diversity_polarities": polarities,
                "energy_tolerance": tol,
                "energy_fallback_margin": float(margin) if margin is not None else None,
                "used_single_role_fallback": bool(used_fallback),
                "explained_energy_fraction": round(float(energy), 6),
                "globally_consistent": bool(energy >= tol),
                "decoded": checked,
                "accepted_roles": [r for r in roles if checked[r]["accepted"]],
            }
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        if "winsorize_sigma" in args:
            cap.psi = winsorize_channel_impulses(cap.psi, float(args["winsorize_sigma"]))
        roles = list(args.get("roles") or cap.manifest_roles)
        cb = _concept_codebook(cands, cap.dim, cap.namespace_seed, sem)
        checked, energy, used_fallback = decode_roles_with_energy_fallback(
            cap, cands, cb, roles,
            min_cosine=float(args.get("min_cosine", 0.5)),
            refine_passes=int(args.get("refine_passes", 0)),
            restarts=int(args.get("restarts", 0)),
            energy_fallback_margin=margin,
        )
        return {
            "dim": cap.dim,
            "roles": roles,
            "semantic_rff": sem,
            "refine_passes": int(args.get("refine_passes", 0)),
            "restarts": int(args.get("restarts", 0)),
            "winsorize_sigma": float(args["winsorize_sigma"]) if "winsorize_sigma" in args else None,
            "energy_tolerance": tol,
            "energy_fallback_margin": float(margin) if margin is not None else None,
            "used_single_role_fallback": bool(used_fallback),
            "explained_energy_fraction": round(float(energy), 6),
            "globally_consistent": bool(energy >= tol),
            "decoded": checked,
            "accepted_roles": [r for r in roles if checked[r]["accepted"]],
        }

    if name == "holo_reconstruct":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        candidates = list(args["candidate_concepts"])
        sem = bool(args.get("semantic_rff", False))
        cb = _concept_codebook(candidates, cap.dim, cap.namespace_seed, sem)
        if "roles" in args:
            roles = list(args["roles"])
            if any(role not in cap.manifest_roles for role in roles):
                raise ValueError("roles must be a subset of capsule manifest_roles")
            if len(set(roles)) != len(roles):
                raise ValueError("roles must not contain duplicates")
            work = HolographicThoughtCapsule(
                dim=cap.dim, namespace_seed=cap.namespace_seed
            )
            work.psi = cap.psi.copy()
            work.manifest_roles = roles
        else:
            work = cap
        joint = bool(args.get("joint", True))
        fit = bool(args.get("fit_amplitudes", False))
        rebuilt, decoded, audit = reconstruct_with_audit(
            work, candidates, cb,
            joint=joint,
            refine_passes=int(args.get("refine_passes", 0)),
            restarts=int(args.get("restarts", 0)),
            fit_amplitudes=fit,
        )
        bits = args.get("bits")
        rebuilt_uri = encode_ntp_uri(rebuilt, quantize_fp16=True, bits=bits)
        if bits is None:
            quantization = "f16"
        elif bits in ("g4", "g3"):
            quantization = bits
        else:
            quantization = f"i{bits}"
        return {
            "rebuilt_ntp_uri": rebuilt_uri,
            "byte_length": len(rebuilt_uri),
            "dim": rebuilt.dim,
            "semantic_rff": sem,
            "joint": joint,
            "fit_amplitudes": fit,
            "refine_passes": int(args.get("refine_passes", 0)),
            "restarts": int(args.get("restarts", 0)),
            "residual_energy_fraction": round(
                float(audit["residual_energy_fraction"]), 6
            ),
            "rebuilt_energy_fraction": round(
                float(audit["rebuilt_energy_fraction"]), 6
            ),
            "cosine_with_rebuilt": round(
                float(audit["cosine_with_rebuilt"]), 6
            ),
            "max_abs_residual": round(float(audit["max_abs_residual"]), 6),
            "quantization": quantization,
            "decoded": {
                role: {
                    "concept": name,
                    "cosine": round(float(cos), 4),
                }
                for role, (name, cos) in decoded.items()
            },
            "remaining_roles": rebuilt.manifest_roles,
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

    if name == "holo_diversity_frames":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        copies = args.get("copies", 3)
        bits = args.get("bits", "g3")
        compress = args.get("compress", True)
        alt = args.get("alternate_polarity", False)
        frames = encode_diversity_frames(
            cap, copies=copies, bits=bits, compress=compress,
            alternate_polarity=alt,
        )
        uris = [ntp_bytes_to_uri(frame) for frame in frames]
        if bits in ("g4", "g3"):
            quantization = bits
        else:
            quantization = f"i{bits}"
        return {
            "ntp_uris": uris,
            "copies": copies,
            "dim": cap.dim,
            "roles": list(cap.manifest_roles),
            "quantization": quantization,
            "compress": bool(compress),
            "alternate_polarity": bool(alt),
            "polarity_pattern": [
                -1 if alt and idx % 2 else 1 for idx in range(copies)
            ],
            "frame_bytes": [len(frame) for frame in frames],
            "total_frame_bytes": sum(len(frame) for frame in frames),
            "uri_chars": [len(uri) for uri in uris],
        }

    if name == "holo_fec_split":
        cap, _ = decode_ntp_uri(args["ntp_uri"])
        bits = args.get("bits")
        compress = args.get("compress", True)
        shards_per_packet = args.get("shards_per_packet", 1)
        shards = encode_ntp_fec_shards(
            cap,
            args.get("data_shards", 8),
            args.get("parity_shards", 4),
            bits=bits,
            compress=compress,
            shard_size=args.get("shard_size"),
        )
        if shards_per_packet == 1:
            packets = shards.packetize()
            packet_format = "NTF1"
        else:
            packets = shards.packetize_grouped(shards_per_packet)
            packet_format = "NTG1"
        if bits is None:
            quantization = "f16"
        elif bits in ("g4", "g3"):
            quantization = bits
        else:
            quantization = f"i{bits}"
        return {
            "packets": [
                base64.b64encode(packet).decode("ascii")
                for packet in packets
            ],
            "packet_count": len(packets),
            "packet_bytes": sum(len(packet) for packet in packets),
            "shard_size": shards.shard_size,
            "original_length": shards.original_length,
            "data_shards": shards.data_shards,
            "parity_shards": shards.parity_shards,
            "packet_format": packet_format,
            "shards_per_packet": shards_per_packet,
            "dim": cap.dim,
            "roles": list(cap.manifest_roles),
            "quantization": quantization,
            "compress": bool(compress),
        }

    if name == "holo_fec_plan":
        common = {
            "group_sizes": args.get("group_sizes", [1, 2, 4, 8]),
            "mean_packet_loss": args.get("mean_packet_loss", 0.0),
            "mean_burst_length": args.get("mean_burst_length", 1.0),
            "max_packet_bytes": args.get("max_packet_bytes"),
            "min_burst_success": args.get("min_burst_success"),
        }
        if "ntp_uri" in args:
            cap, _ = decode_ntp_uri(args["ntp_uri"])
            return plan_capsule_fec_options(
                cap,
                args.get("data_shards", 8),
                args.get("parity_shards", 4),
                bits=args.get("bits"),
                compress=args.get("compress", True),
                **common,
            )
        return plan_fec_options(
            args["frame_bytes"],
            args.get("data_shards", 8),
            args.get("parity_shards", 4),
            **common,
        )

    if name == "holo_fec_inspect":
        raw_packets = args["packets"]
        if not isinstance(raw_packets, list):
            raise ValueError("packets must be a list")
        packets = []
        for item in raw_packets:
            if not isinstance(item, str) or not item:
                raise ValueError("packet must be a nonempty base64 string")
            try:
                packets.append(base64.b64decode(item, validate=True))
            except (binascii.Error, ValueError) as exc:
                raise ValueError("packet must be valid base64") from exc
        return inspect_fec_packets(
            packets, ignore_corrupt=args.get("ignore_corrupt", False)
        )

    if name == "holo_fec_join":
        raw_packets = args["packets"]
        if not isinstance(raw_packets, list):
            raise ValueError("packets must be a list")
        packets = []
        for item in raw_packets:
            if not isinstance(item, str) or not item:
                raise ValueError("packet must be a nonempty base64 string")
            try:
                packets.append(base64.b64decode(item, validate=True))
            except (binascii.Error, ValueError) as exc:
                raise ValueError("packet must be valid base64") from exc
        ignore_corrupt = args.get("ignore_corrupt", False)
        frame = decode_fec_packets(packets, ignore_corrupt=ignore_corrupt)
        cap, meta = decode_ntp_bytes(frame)
        return {
            "ntp_uri": ntp_bytes_to_uri(frame),
            "dim": cap.dim,
            "roles": list(cap.manifest_roles),
            "quantization": meta["q"],
            "packet_count": len(packets),
            "ignore_corrupt": bool(ignore_corrupt),
            "frame_bytes": len(frame),
        }

    if name == "holo_memory_commit":
        store = _memory_store()
        return store.commit_episode(args["session_id"], args["topic"], args["branches"])

    if name == "holo_memory_recall":
        store = _memory_store()
        matches = store.recall_semantic(
            query_text=args["query_text"],
            role_to_unbind=args.get("role_to_unbind"),
            candidate_concepts=args.get("candidate_concepts"),
            top_k=int(args.get("top_k", 3)),
            refine_passes=args.get("refine_passes"),
            session_id=args.get("session_id"),
        )
        return {"query": args["query_text"], "matches": matches}

    if name == "holo_memory_merge":
        store = _memory_store()
        return store.merge_episodes([int(x) for x in args["episode_ids"]])

    if name == "holo_memory_export":
        store = _memory_store()
        records = store.export_records([int(x) for x in args["episode_ids"]])
        return {"count": len(records), "records": records}

    if name == "holo_memory_delete":
        store = _memory_store()
        return store.delete_episodes([int(x) for x in args["episode_ids"]])

    if name == "holo_memory_list":
        store = _memory_store()
        episodes = store.list_episodes(
            session_id=args.get("session_id"),
            limit=int(args.get("limit", 50)),
            offset=int(args.get("offset", 0)),
        )
        return {
            "session_id": args.get("session_id"),
            "limit": int(args.get("limit", 50)),
            "offset": int(args.get("offset", 0)),
            "count": len(episodes),
            "episodes": episodes,
        }

    if name == "holo_memory_stats":
        store = _memory_store()
        return store.stats()

    if name == "holo_memory_import":
        store = _memory_store()
        return store.import_records(records=args["records"])

    raise ValueError("Unknown MCP tool")


def handle_jsonrpc_request(req: Dict[str, Any]) -> Dict[str, Any]:
    # JSON-RPC 2.0 request envelope validation; never expose internal exceptions.
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
        return {"jsonrpc": "2.0", "id": req.get("id") if isinstance(req, dict) else None, "error": {"code": -32600, "message": "Invalid Request"}}
    method = req["method"]
    req_id = req.get("id")
    if "id" in req and isinstance(req_id, (dict, list, bool)):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}

    if method == "initialize":
        if "params" in req and not isinstance(req["params"], dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params"}}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "holoneuralese-mcp", "version": "2.1.0"},
            },
        }
    if method.startswith("notifications/"):
        return {}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        if "params" in req and not isinstance(req["params"], dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params"}}
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
    if method == "tools/call":
        params = req.get("params")
        if not isinstance(params, dict) or not isinstance(params.get("name"), str) or not isinstance(params.get("arguments", {}), dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params"}}
        try:
            payload = dispatch_tool(params["name"], params.get("arguments", {}))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}], "isError": False},
            }
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params"}}
        except Exception:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": "Internal error"}}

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
        except Exception:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
