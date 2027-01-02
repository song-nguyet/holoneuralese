"""
HoloNeuralese Command-Line Interface (`holoneuralese`).
"""

import argparse
import json
import os
import numpy as np

from .unitary_hrr import (
    HolographicThoughtCapsule,
    deterministic_role_vector,
    sample_unitary_codebook,
    bind,
    resonator_factorize_3way,
)
from .procrustes_bridge import ProcrustesHeterogeneousBridge
from .stego_firewall import HolographicStegoFirewall
from .channel_robust import (
    winsorize_channel_impulses,
    decode_roles_with_energy_fallback,
    validate_energy_fallback_margin,
    combine_diverse_capsules,
)
from .episodic_memory import EpisodicMemoryStore
from .integrity import reconstruct_from_decoded, reconstruct_with_audit
from .capsule import (
    encode_ntp_uri,
    decode_ntp_uri,
    encode_ntp_bytes,
    decode_ntp_bytes,
    normalize_ntp_bytes,
    ntp_bytes_to_uri,
    encode_diversity_frames,
)
from .aead_transport import AEADTransport, SqliteReplayWindow
from .secure_fec import (
    encode_secure_fec_shards,
    encode_secure_fec_shards_sequenced,
)
from .fec import (
    encode_ntp_fec_shards,
    decode_fec_packets,
    inspect_fec_packets,
    plan_fec_options,
    plan_capsule_fec_options,
)
from .mcp_server import main as run_mcp_stdio


def run_demo():
    dim = 1024
    print("=== HOLONEURALESE v2.2.0 — ROLE-VALUE VECTOR DEMO ===")

    # 1. Superimpose role-value branches into one 1024-D vector
    cap = HolographicThoughtCapsule(dim=dim)
    thoughts = [
        ("intent", "refactor_auth_module", 1.0),
        ("hypothesis_1", "jwt_clock_skew_bug", 0.85),
        ("hypothesis_2", "redis_session_race", 0.65),
        ("risk_flag", "covert_bypass_attempt", 0.90),
        ("target_file", "src_middleware_jwt_rs", 1.0),
        ("strategy", "breadth_first_verification", 0.95),
    ]
    all_concepts = [t[1] for t in thoughts] + ["sql_injection", "ui_layout_fix", "memory_leak"]
    _, cb = sample_unitary_codebook([f"concept::{c}" for c in all_concepts], dim)

    for role, concept, w in thoughts:
        cap.write_branch(role, deterministic_role_vector(f"concept::{concept}", dim), weight=w)

    uri = encode_ntp_uri(cap, quantize_fp16=True)
    print(f"[1] Encoded 6 superimposed branches into 1 NTP1 URI ({len(uri)} chars): {uri[:64]}...")

    decoded_cap, _ = decode_ntp_uri(uri)
    top_h1 = decoded_cap.decode_against_codebook("hypothesis_1", all_concepts, cb)[0]
    top_h2 = decoded_cap.decode_against_codebook("hypothesis_2", all_concepts, cb)[0]
    print("[2] Role query and candidate ranking after unbinding:")
    print(f"    • hypothesis_1 -> {top_h1[0]} (cosine={top_h1[1]:.4f})")
    print(f"    • hypothesis_2 -> {top_h2[0]} (cosine={top_h2[1]:.4f})")
    joint = decoded_cap.decode_all_residual([r for r, _, _ in thoughts], all_concepts, cb)
    print("[2b] Joint residual decoding (all roles, cross-talk cancelled):")
    for role, _, _ in thoughts:
        print(f"    • {role} -> {joint[role][0]} (cosine={joint[role][1]:.4f})")

    # 2. Surgical redaction of `risk_flag` without harming `hypothesis_1`!
    bad_vec = deterministic_role_vector("concept::covert_bypass_attempt", dim)
    decoded_cap.surgical_redact("risk_flag", known_value=bad_vec)
    after_risk = decoded_cap.decode_against_codebook("risk_flag", all_concepts, cb)[0]
    after_h1 = decoded_cap.decode_against_codebook("hypothesis_1", all_concepts, cb)[0]
    print("[3] After subtracting the supplied known branch value:")
    print(f"    • risk_flag cosine dropped to {after_risk[1]:.4f}")
    print(f"    • hypothesis_1 intact at {after_h1[0]} (cosine={after_h1[1]:.4f})")

    # 3. Resonator Network over 60 x 60 x 60 = 216,000 combinatorial triples!
    m = 60
    _, ca = sample_unitary_codebook([f"actor_{i}" for i in range(m)], dim)
    _, cb_act = sample_unitary_codebook([f"action_{i}" for i in range(m)], dim)
    _, cc = sample_unitary_codebook([f"target_{i}" for i in range(m)], dim)
    psi_3way = bind(bind(ca[17], cb_act[42]), cc[53])
    recovered, iters, sim = resonator_factorize_3way(psi_3way, ca, cb_act, cc)
    print(
        f"[4] Resonator returned {recovered} for a {m**3:,}-candidate synthetic set "
        f"after {iters} iterations (reconstruction similarity={sim:.4f}; not a runtime comparison)"
    )

    # 4. Cross-Model Procrustes Alignment (d_A = 128 -> d_B = 192)
    rng = np.random.default_rng(42)
    latents = rng.normal(size=(160, 128))
    latents /= np.linalg.norm(latents, axis=1, keepdims=True)
    q_a, _ = np.linalg.qr(rng.normal(size=(128, 128)))
    q_b, _ = np.linalg.qr(rng.normal(size=(192, 192)))
    emb_a = latents @ q_a
    pad_l = np.hstack([latents, np.zeros((160, 64))])
    emb_b = pad_l @ q_b
    bridge = ProcrustesHeterogeneousBridge.fit(emb_a[:128], emb_b[:128])
    pred_b = bridge.bus_to_receiver(bridge.sender_to_bus(emb_a[128:]))
    heldout_cos = float(np.mean(np.sum(pred_b * emb_b[128:], axis=1)))
    print(f"[5] Synthetic Procrustes alignment (128D -> 192D) held-out cosine: {heldout_cos:.4f}")

    # 5. Narrowband spectral audit demo
    fw = HolographicStegoFirewall()
    clean_audit = fw.audit_and_sanitize(cap.psi, sanitize=False)
    attacked = cap.psi.copy()
    # Inject a narrowband sinusoidal demo carrier at bin 77
    t = np.arange(dim)
    attacked += 1.65 * np.cos(2.0 * np.pi * 77 * t / dim)
    stego_audit = fw.audit_and_sanitize(attacked, sanitize=True)
    print(
        f"[6] Narrowband spectral audit: clean PAPR={clean_audit.papr_db:.2f} dB "
        f"(detected={clean_audit.anomaly_detected}) | demo carrier PAPR={stego_audit.papr_db:.2f} dB "
        f"(detected={stego_audit.anomaly_detected}, clamped_bins={stego_audit.clamped_bins})"
    )


def _parse_branch_specs(items):
    branches = []
    for item in items or []:
        if not isinstance(item, str) or "=" not in item:
            raise ValueError(f"branch must be role=concept, got {item!r}")
        role, concept = item.split("=", 1)
        if not role.strip() or not concept.strip():
            raise ValueError(f"branch must be role=concept, got {item!r}")
        branches.append((role.strip(), concept.strip()))
    if not branches:
        raise ValueError("at least one --branch role=concept is required")
    if len({r for r, _ in branches}) != len(branches):
        raise ValueError("duplicate role in --branch")
    return branches


def _load_capsule_input(uri=None, path=None):
    if (uri is None) == (path is None):
        raise ValueError("provide exactly one of --uri or --file")
    if uri is not None:
        return decode_ntp_uri(uri)
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:7] == b"ntp1://":
        return decode_ntp_uri(raw.decode("ascii"))
    return decode_ntp_bytes(raw)


def compose_command(branches, dim=1024, bits=None, out=None, out_format="uri"):
    """Programmatic compose: build a capsule from (role, concept) pairs."""
    cap = HolographicThoughtCapsule(dim=dim)
    for role, concept in branches:
        cap.write_branch(role, deterministic_role_vector(f"concept::{concept}", dim), weight=1.0)
    uri = encode_ntp_uri(cap, quantize_fp16=True, bits=bits)
    raw = encode_ntp_bytes(cap, quantize_fp16=True, bits=bits)
    if out is not None:
        if out_format == "uri":
            with open(out, "w", encoding="ascii") as fh:
                fh.write(uri)
        elif out_format == "binary":
            with open(out, "wb") as fh:
                fh.write(raw)
        else:
            raise ValueError(f"unsupported out_format {out_format!r}")
    if bits is None:
        quantization = "f16"
    elif bits in ("g4", "g3"):
        quantization = bits
    else:
        quantization = f"i{bits}"
    return {
        "uri": uri,
        "dim": dim,
        "quantization": quantization,
        "roles": list(cap.manifest_roles),
        "uri_chars": len(uri),
        "binary_bytes": len(raw),
    }


def decode_all_command(capsule, concepts, roles=None, refine_passes=0, restarts=0,
                       winsorize=None, min_cosine=0.5, energy_tolerance=0.99,
                       energy_fallback_margin=None):
    """Programmatic decode-all against the deterministic concept codebook."""
    if not concepts:
        raise ValueError("at least one candidate concept is required")
    if (isinstance(energy_tolerance, bool)
            or not isinstance(energy_tolerance, (int, float))
            or not np.isfinite(float(energy_tolerance))
            or not 0.0 < float(energy_tolerance) <= 1.0):
        raise ValueError("energy_tolerance must be in (0, 1]")
    validate_energy_fallback_margin(energy_fallback_margin)
    if winsorize is not None:
        capsule.psi = winsorize_channel_impulses(capsule.psi, float(winsorize))
    role_list = list(roles) if roles else list(capsule.manifest_roles)
    concept_list = list(concepts)
    _, cb = sample_unitary_codebook(
        [f"concept::{c}" for c in concept_list], capsule.dim, capsule.namespace_seed
    )
    checked, energy, used_fallback = decode_roles_with_energy_fallback(
        capsule, concept_list, cb, role_list,
        min_cosine=float(min_cosine), refine_passes=int(refine_passes),
        restarts=int(restarts), energy_fallback_margin=energy_fallback_margin,
    )
    return {
        "dim": capsule.dim,
        "roles": role_list,
        "refine_passes": int(refine_passes),
        "restarts": int(restarts),
        "winsorize_sigma": float(winsorize) if winsorize is not None else None,
        "energy_tolerance": float(energy_tolerance),
        "energy_fallback_margin": (
            float(energy_fallback_margin)
            if energy_fallback_margin is not None else None
        ),
        "used_single_role_fallback": bool(used_fallback),
        "explained_energy_fraction": round(float(energy), 6),
        "globally_consistent": bool(energy >= float(energy_tolerance)),
        "decoded": checked,
        "accepted_roles": [r for r in role_list if checked[r]["accepted"]],
    }


def memory_export_command(db_path=None, out=None, episode_ids=None):
    """Export episodic memory records to a JSONL file; returns count and path."""
    if not out:
        raise ValueError("--out path is required")
    store = EpisodicMemoryStore(db_path=db_path)
    try:
        count = store.export_jsonl(out, episode_ids=episode_ids)
    finally:
        store.close()
    return {"exported": count, "path": out}


def memory_import_command(db_path=None, in_path=None):
    """Import episodic memory records from a JSONL file; returns count dict."""
    if not in_path:
        raise ValueError("--in path is required")
    store = EpisodicMemoryStore(db_path=db_path)
    try:
        result = store.import_jsonl(in_path)
    finally:
        store.close()
    return result


def memory_recall_command(db_path=None, query=None, role=None, candidate_concepts=None,
                          top_k=3, refine_passes=None, session_id=None):
    """Recall episodes from the episodic memory store (returns JSON-ready dict)."""
    if query is None:
        raise ValueError("--query is required")
    store = EpisodicMemoryStore(db_path=db_path)
    try:
        matches = store.recall_semantic(
            query, role_to_unbind=role,
            candidate_concepts=list(candidate_concepts) if candidate_concepts else None,
            top_k=int(top_k), refine_passes=refine_passes, session_id=session_id,
        )
    finally:
        store.close()
    return {"query": query, "matches": matches}


def convert_command(capsule, out=None, out_format="uri", bits=None):
    """Re-encode a capsule as URI / raw binary / zlib binary, optionally re-quantized."""
    if not isinstance(out, str) or not out:
        raise ValueError("--out path is required")
    if out_format == "uri":
        payload = encode_ntp_uri(capsule, quantize_fp16=True, bits=bits)
        with open(out, "w", encoding="ascii") as fh:
            fh.write(payload)
        size = len(payload)
    elif out_format == "binary":
        payload = encode_ntp_bytes(capsule, quantize_fp16=True, bits=bits)
        with open(out, "wb") as fh:
            fh.write(payload)
        size = len(payload)
    elif out_format == "binary-zlib":
        payload = encode_ntp_bytes(capsule, quantize_fp16=True, bits=bits, compress=True)
        with open(out, "wb") as fh:
            fh.write(payload)
        size = len(payload)
    else:
        raise ValueError(f"unsupported out_format {out_format!r}")
    if bits is None:
        quantization = "f16"
    elif bits in ("g4", "g3"):
        quantization = bits
    else:
        quantization = f"i{bits}"
    return {"path": out, "format": out_format, "quantization": quantization, "bytes": size}


def reconstruct_command(capsule, concepts, roles=None, joint=True,
                        refine_passes=0, restarts=0, fit_amplitudes=False,
                        bits=None, out=None, out_format="uri"):
    """Decode and rebuild a capsule from the deterministic concept codebook."""
    if not concepts:
        raise ValueError("at least one candidate concept is required")
    concept_list = list(concepts)
    if roles is not None:
        roles_list = list(roles)
        if (not roles_list or len(set(roles_list)) != len(roles_list)
                or any(r not in capsule.manifest_roles for r in roles_list)):
            raise ValueError("roles must be a nonempty unique subset of manifest_roles")
        work = HolographicThoughtCapsule(
            dim=capsule.dim, namespace_seed=capsule.namespace_seed
        )
        work.psi = capsule.psi.copy()
        work.manifest_roles = roles_list
    else:
        work = capsule
    _, cb = sample_unitary_codebook(
        [f"concept::{c}" for c in concept_list],
        capsule.dim, capsule.namespace_seed,
    )
    rebuilt, decoded, audit = reconstruct_with_audit(
        work, concept_list, cb,
        joint=bool(joint), refine_passes=int(refine_passes),
        restarts=int(restarts), fit_amplitudes=bool(fit_amplitudes),
    )
    uri = encode_ntp_uri(rebuilt, quantize_fp16=True, bits=bits)
    if bits is None:
        quantization = "f16"
    elif bits in ("g4", "g3"):
        quantization = bits
    else:
        quantization = f"i{bits}"
    result = {
        "rebuilt_ntp_uri": uri,
        "byte_length": len(uri),
        "dim": rebuilt.dim,
        "quantization": quantization,
        "joint": bool(joint),
        "fit_amplitudes": bool(fit_amplitudes),
        "refine_passes": int(refine_passes),
        "restarts": int(restarts),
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
        "roles": list(rebuilt.manifest_roles),
        "decoded": {
            role: {
                "concept": name,
                "cosine": round(float(cos), 4),
            }
            for role, (name, cos) in decoded.items()
        },
    }
    if out is not None:
        if not isinstance(out, str) or not out:
            raise ValueError("invalid out path")
        if out_format == "uri":
            payload = uri
            with open(out, "w", encoding="ascii") as fh:
                fh.write(payload)
            size = len(payload)
        elif out_format == "binary":
            payload = encode_ntp_bytes(rebuilt, quantize_fp16=True, bits=bits)
            with open(out, "wb") as fh:
                fh.write(payload)
            size = len(payload)
        elif out_format == "binary-zlib":
            payload = encode_ntp_bytes(
                rebuilt, quantize_fp16=True, bits=bits, compress=True
            )
            with open(out, "wb") as fh:
                fh.write(payload)
            size = len(payload)
        else:
            raise ValueError(f"unsupported out_format {out_format!r}")
        result.update({
            "path": out, "format": out_format, "bytes": size,
        })
    return result


def _quantization_label(bits) -> str:
    if bits is None:
        return "f16"
    if bits in ("g4", "g3"):
        return bits
    return f"i{bits}"


def fec_split_command(capsule, data_shards=8, parity_shards=4, *,
                      bits=None, compress=True, shard_size=None,
                      shards_per_packet=1, out_dir=None):
    """Encode a capsule as self-describing RS FEC packets in ``out_dir``."""
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("--out-dir path is required")
    if type(shards_per_packet) is not int or not 1 <= shards_per_packet <= 255:
        raise ValueError("shards_per_packet must be an integer in [1, 255]")
    shards = encode_ntp_fec_shards(
        capsule, data_shards, parity_shards,
        bits=bits, compress=compress, shard_size=shard_size,
    )
    if shards_per_packet == 1:
        packets = shards.packetize()
        packet_format = "NTF1"
        prefix = "shard"
        extension = "ntf1"
    else:
        packets = shards.packetize_grouped(shards_per_packet)
        packet_format = "NTG1"
        prefix = "group"
        extension = "ntg1"
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for idx, packet in enumerate(packets):
        path = os.path.join(out_dir, f"{prefix}_{idx:03d}.{extension}")
        with open(path, "wb") as fh:
            fh.write(packet)
        paths.append(path)
    return {
        "out_dir": out_dir,
        "dim": capsule.dim,
        "roles": list(capsule.manifest_roles),
        "quantization": _quantization_label(bits),
        "compress": bool(compress),
        "data_shards": shards.data_shards,
        "parity_shards": shards.parity_shards,
        "shard_size": shards.shard_size,
        "original_length": shards.original_length,
        "packet_format": packet_format,
        "shards_per_packet": shards_per_packet,
        "packet_count": len(packets),
        "packet_bytes": sum(len(p) for p in packets),
        "packets": paths,
    }


def fec_plan_command(frame_bytes, data_shards=8, parity_shards=4,
                     group_sizes=(1, 2, 4, 8), mean_packet_loss=0.0,
                     mean_burst_length=1.0, max_packet_bytes=None,
                     min_burst_success=None):
    """Compare FEC packet grouping options by bytes and exact loss success."""
    return plan_fec_options(
        frame_bytes, data_shards, parity_shards,
        group_sizes=group_sizes,
        mean_packet_loss=mean_packet_loss,
        mean_burst_length=mean_burst_length,
        max_packet_bytes=max_packet_bytes,
        min_burst_success=min_burst_success,
    )


def fec_inspect_command(packet_paths, *, ignore_corrupt=False):
    """Inspect Reed-Solomon FEC packet files without decoding the payload."""
    if not isinstance(packet_paths, (list, tuple)) or not packet_paths:
        raise ValueError("at least one --packet path is required")
    packets = []
    for path in packet_paths:
        if not isinstance(path, str) or not path:
            raise ValueError("invalid --packet path")
        with open(path, "rb") as fh:
            packets.append(fh.read())
    return inspect_fec_packets(packets, ignore_corrupt=ignore_corrupt)


def fec_join_command(packet_paths, *, ignore_corrupt=False,
                     out=None, out_format="uri"):
    """Decode RS FEC packet files back into a capsule URI/binary file."""
    if not isinstance(packet_paths, (list, tuple)) or not packet_paths:
        raise ValueError("at least one --packet path is required")
    packets = []
    for path in packet_paths:
        if not isinstance(path, str) or not path:
            raise ValueError("invalid --packet path")
        with open(path, "rb") as fh:
            packets.append(fh.read())
    frame = decode_fec_packets(packets, ignore_corrupt=ignore_corrupt)
    cap, meta = decode_ntp_bytes(frame)
    uri = ntp_bytes_to_uri(frame)
    result = {
        "ntp_uri": uri,
        "uri_chars": len(uri),
        "dim": cap.dim,
        "roles": list(cap.manifest_roles),
        "quantization": meta["q"],
        "packet_count": len(packets),
        "ignore_corrupt": bool(ignore_corrupt),
        "recovered_frame_bytes": len(frame),
    }
    if out is not None:
        if not isinstance(out, str) or not out:
            raise ValueError("invalid out path")
        if out_format == "uri":
            with open(out, "w", encoding="ascii") as fh:
                fh.write(uri)
            size = len(uri)
        elif out_format in ("binary", "binary-zlib"):
            payload = normalize_ntp_bytes(
                frame, compress=(out_format == "binary-zlib")
            )
            with open(out, "wb") as fh:
                fh.write(payload)
            size = len(payload)
        else:
            raise ValueError(f"unsupported out_format {out_format!r}")
        result.update({"path": out, "format": out_format, "bytes": size})
    return result


def diversity_frames_command(capsule, copies=3, *, bits="g3", compress=True,
                             alternate_polarity=False, out_dir=None):
    """Encode a capsule into repetition-diversity URIs (optionally alternating polarity)."""
    frames = encode_diversity_frames(
        capsule, copies=copies, bits=bits, compress=compress,
        alternate_polarity=alternate_polarity,
    )
    uris = [ntp_bytes_to_uri(frame) for frame in frames]
    pattern = [
        -1 if alternate_polarity and idx % 2 else 1
        for idx in range(copies)
    ]
    result = {
        "dim": capsule.dim,
        "roles": list(capsule.manifest_roles),
        "quantization": _quantization_label(bits),
        "compress": bool(compress),
        "alternate_polarity": bool(alternate_polarity),
        "copies": copies,
        "polarity_pattern": pattern,
        "frame_bytes": [len(frame) for frame in frames],
        "total_frame_bytes": sum(len(frame) for frame in frames),
        "uri_chars": [len(uri) for uri in uris],
        "ntp_uris": uris,
    }
    if out_dir is not None:
        if not isinstance(out_dir, str) or not out_dir:
            raise ValueError("invalid --out-dir")
        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for idx, uri in enumerate(uris):
            path = os.path.join(out_dir, f"copy_{idx:03d}.uri")
            with open(path, "w", encoding="ascii") as fh:
                fh.write(uri)
            paths.append(path)
        result.update({"out_dir": out_dir, "paths": paths})
    return result


def _read_aead_key(key_file):
    if not isinstance(key_file, str) or not key_file:
        raise ValueError("--key-file path is required")
    with open(key_file, "rb") as fh:
        key = fh.read()
    if len(key) != 32:
        raise ValueError("key file must contain exactly 32 bytes")
    return key


def secure_fec_split_command(capsule, key_file, data_shards=8, parity_shards=4,
                             *, bits=None, compress=True, shard_size=None,
                             shards_per_packet=1, sequence=None,
                             associated_data=b"", binary_envelope=False,
                             out_dir=None):
    """AEAD-seal a capsule frame and write RS FEC packet files."""
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("--out-dir path is required")
    if type(shards_per_packet) is not int or not 1 <= shards_per_packet <= 255:
        raise ValueError("shards_per_packet must be an integer in [1, 255]")
    if not isinstance(associated_data, bytes):
        raise ValueError("associated_data must be bytes")
    if type(binary_envelope) is not bool:
        raise ValueError("binary_envelope must be a bool")
    transport = AEADTransport(_read_aead_key(key_file))
    if sequence is None:
        shards = encode_secure_fec_shards(
            capsule, transport, data_shards, parity_shards,
            bits=bits, compress=compress, shard_size=shard_size,
            associated_data=associated_data,
            binary_envelope=binary_envelope,
        )
    else:
        shards = encode_secure_fec_shards_sequenced(
            capsule, transport, sequence, data_shards, parity_shards,
            bits=bits, compress=compress, shard_size=shard_size,
            associated_data=associated_data,
            binary_envelope=binary_envelope,
        )
    if shards_per_packet == 1:
        packets = shards.packetize()
        packet_format = "NTF1"
        prefix, extension = "shard", "ntf1"
    else:
        packets = shards.packetize_grouped(shards_per_packet)
        packet_format = "NTG1"
        prefix, extension = "group", "ntg1"
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for idx, packet in enumerate(packets):
        path = os.path.join(out_dir, f"{prefix}_{idx:03d}.{extension}")
        with open(path, "wb") as fh:
            fh.write(packet)
        paths.append(path)
    return {
        "out_dir": out_dir,
        "aead_algorithm": transport.algorithm,
        "dim": capsule.dim,
        "roles": list(capsule.manifest_roles),
        "quantization": _quantization_label(bits),
        "compress": bool(compress),
        "data_shards": shards.data_shards,
        "parity_shards": shards.parity_shards,
        "shard_size": shards.shard_size,
        "envelope_bytes": shards.original_length,
        "packet_format": packet_format,
        "shards_per_packet": shards_per_packet,
        "sequence": sequence,
        "sequenced": sequence is not None,
        "envelope_format": "binary" if binary_envelope else "uri",
        "associated_data_bytes": len(associated_data),
        "packet_count": len(packets),
        "packet_bytes": sum(len(p) for p in packets),
        "packets": paths,
    }


def secure_fec_join_command(packet_paths, key_file, *, associated_data=b"",
                            ignore_corrupt=False, replay_db=None,
                            out=None, out_format="uri"):
    """Decode AEAD + RS FEC packet files (auto-detects sequenced envelopes)."""
    if not isinstance(packet_paths, (list, tuple)) or not packet_paths:
        raise ValueError("at least one --packet path is required")
    if not isinstance(associated_data, bytes):
        raise ValueError("associated_data must be bytes")
    transport = AEADTransport(_read_aead_key(key_file))
    packets = []
    for path in packet_paths:
        if not isinstance(path, str) or not path:
            raise ValueError("invalid --packet path")
        with open(path, "rb") as fh:
            packets.append(fh.read())
    raw = decode_fec_packets(packets, ignore_corrupt=ignore_corrupt)
    is_binary = raw[:4] in (b"NTAB", b"NTAS")
    envelope_format = "binary" if is_binary else "uri"
    envelope = None
    if not is_binary:
        try:
            envelope = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("AEAD envelope is not UTF-8") from exc
    pending_window = None
    if raw[:4] == b"NTAS" or (
        envelope is not None and envelope.startswith("ntp1-aead://v1s.")
    ):
        if not isinstance(replay_db, str) or not replay_db:
            raise ValueError("--replay-db is required for sequenced packets")
        pending_window = SqliteReplayWindow(replay_db)
        if raw[:4] == b"NTAS":
            frame, sequence = transport._open_sequenced_binary_authenticated(
                raw, associated_data=associated_data
            )
        else:
            frame, sequence = transport._open_sequenced_authenticated(
                envelope, associated_data=associated_data
            )
        sequenced = True
    else:
        if replay_db is not None:
            raise ValueError("--replay-db only applies to sequenced packets")
        if raw[:4] == b"NTAB":
            frame = transport.open_bytes_binary(
                raw, associated_data=associated_data
            )
        else:
            frame = transport.open_bytes(
                envelope, associated_data=associated_data
            )
        sequence = None
        sequenced = False
    cap, meta = decode_ntp_bytes(frame)
    if pending_window is not None and not pending_window.accept(sequence):
        raise ValueError("replayed or out-of-window AEAD sequence")
    uri = ntp_bytes_to_uri(frame)
    result = {
        "ntp_uri": uri,
        "uri_chars": len(uri),
        "dim": cap.dim,
        "roles": list(cap.manifest_roles),
        "quantization": meta["q"],
        "packet_count": len(packets),
        "ignore_corrupt": bool(ignore_corrupt),
        "sequenced": sequenced,
        "sequence": sequence,
        "envelope_format": envelope_format,
        "associated_data_bytes": len(associated_data),
        "recovered_frame_bytes": len(frame),
    }
    if out is not None:
        if not isinstance(out, str) or not out:
            raise ValueError("invalid out path")
        if out_format == "uri":
            with open(out, "w", encoding="ascii") as fh:
                fh.write(uri)
            size = len(uri)
        elif out_format in ("binary", "binary-zlib"):
            payload = normalize_ntp_bytes(
                frame, compress=(out_format == "binary-zlib")
            )
            with open(out, "wb") as fh:
                fh.write(payload)
            size = len(payload)
        else:
            raise ValueError(f"unsupported out_format {out_format!r}")
        result.update({"path": out, "format": out_format, "bytes": size})
    return result


def memory_list_command(db_path=None, session_id=None, limit=50, offset=0):
    """List stored episode metadata ordered by id."""
    store = EpisodicMemoryStore(db_path=db_path)
    try:
        episodes = store.list_episodes(
            session_id=session_id, limit=limit, offset=offset
        )
        return {
            "session_id": session_id,
            "limit": int(limit),
            "offset": int(offset),
            "count": len(episodes),
            "episodes": episodes,
        }
    finally:
        store.close()


def memory_stats_command(db_path=None):
    """Return episode/session counts and timestamp bounds."""
    store = EpisodicMemoryStore(db_path=db_path)
    try:
        return store.stats()
    finally:
        store.close()


def memory_delete_command(db_path=None, episode_ids=None):
    """Delete episodes by id from the episodic memory store."""
    if not episode_ids:
        raise ValueError("at least one --episode-id is required")
    store = EpisodicMemoryStore(db_path=db_path)
    try:
        result = store.delete_episodes([int(x) for x in episode_ids])
    finally:
        store.close()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="HoloNeuralese CLI & MCP Server")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="Run role-value, resonator, alignment, and signal demos")
    sub.add_parser("mcp", help="Start Model Context Protocol JSON-RPC stdio server")

    p_insp = sub.add_parser("inspect", help="Inspect an ntp1:// capsule URI or binary capsule file")
    p_insp.add_argument("uri", type=str, nargs="?", default=None)
    p_insp.add_argument("--file", type=str, default=None, help="Raw/zlib NTP1 binary file")

    p_comp = sub.add_parser("compose", help="Compose a capsule from role=concept branches")
    p_comp.add_argument("--branch", action="append", default=[],
                        help="role=concept (repeatable)")
    p_comp.add_argument("--dim", type=int, default=1024)
    p_comp.add_argument("--bits", type=str, choices=("4", "8", "g4", "g3"), default=None)
    p_comp.add_argument("--out", type=str, default=None, help="Write URI or binary to this path")
    p_comp.add_argument("--out-format", choices=("uri", "binary"), default="uri")

    p_dec = sub.add_parser("decode-all", help="Joint-decode every role of a capsule against a concept list")
    p_dec.add_argument(
        "--uri", type=str, action="append", default=None,
        help="Capsule URI; repeat for diversity copies combined before decoding",
    )
    p_dec.add_argument("--file", type=str, default=None, help="Raw/zlib/URI capsule file")
    p_dec.add_argument(
        "--diversity-method",
        choices=("mean", "median", "auto", "polarity_mean"),
        default="mean",
    )
    p_dec.add_argument("--winsorize-each-sigma", type=float, default=4.0)
    p_dec.add_argument("--auto-gap-factor", type=float, default=8.0)
    p_dec.add_argument("--concepts", type=str, required=True,
                       help="Comma-separated candidate concept names")
    p_dec.add_argument("--roles", type=str, default=None, help="Comma-separated roles (default: manifest)")
    p_dec.add_argument("--refine", type=int, default=0)
    p_dec.add_argument("--restarts", type=int, default=0)
    p_dec.add_argument("--winsorize", type=float, default=None)
    p_dec.add_argument("--min-cosine", type=float, default=0.5)
    p_dec.add_argument("--energy-tolerance", type=float, default=0.99)
    p_dec.add_argument(
        "--energy-fallback-margin", type=float, default=None,
        help="Optional energy-gated low-SNR single-role fallback margin in [0,1] (heuristic).",
    )

    p_mexp = sub.add_parser("memory-export", help="Export episodic memory to JSONL")
    p_mexp.add_argument("--db", type=str, default=None, help="SQLite DB path (default ~/.holoneuralese/...)")
    p_mexp.add_argument("--out", type=str, required=True)
    p_mexp.add_argument("--episode-id", action="append", type=int, default=None)

    p_mimp = sub.add_parser("memory-import", help="Import episodic memory from JSONL")
    p_mimp.add_argument("--db", type=str, default=None)
    p_mimp.add_argument("--in", dest="in_path", type=str, required=True)

    p_mrec = sub.add_parser("memory-recall", help="Recall episodes from episodic memory")
    p_mrec.add_argument("--db", type=str, default=None)
    p_mrec.add_argument("--query", type=str, required=True)
    p_mrec.add_argument("--role", type=str, default=None)
    p_mrec.add_argument("--concept", action="append", default=None,
                        help="Candidate concept (repeatable)")
    p_mrec.add_argument("--top-k", type=int, default=3)
    p_mrec.add_argument("--refine-passes", type=int, default=None)
    p_mrec.add_argument("--session-id", type=str, default=None)

    p_mdel = sub.add_parser("memory-delete", help="Delete episodes by id from episodic memory")
    p_mdel.add_argument("--db", type=str, default=None)
    p_mdel.add_argument("--episode-id", action="append", type=int, required=True)

    p_mlist = sub.add_parser("memory-list", help="List episode metadata from episodic memory")
    p_mlist.add_argument("--db", type=str, default=None)
    p_mlist.add_argument("--session-id", type=str, default=None)
    p_mlist.add_argument("--limit", type=int, default=50)
    p_mlist.add_argument("--offset", type=int, default=0)

    p_mstats = sub.add_parser("memory-stats", help="Show episodic memory counts/timestamps")
    p_mstats.add_argument("--db", type=str, default=None)

    p_cv = sub.add_parser("convert", help="Convert capsule URI/binary formats and optionally re-quantize")
    p_cv.add_argument("--uri", type=str, default=None)
    p_cv.add_argument("--file", type=str, default=None)
    p_cv.add_argument("--out", type=str, required=True)
    p_cv.add_argument("--out-format", choices=("uri", "binary", "binary-zlib"), default="uri")
    p_cv.add_argument("--bits", type=str, choices=("4", "8", "g4", "g3"), default=None)

    p_rec = sub.add_parser(
        "reconstruct",
        help="Decode and rebuild a capsule from candidate concepts (structural projection)",
    )
    p_rec.add_argument("--uri", type=str, default=None)
    p_rec.add_argument("--file", type=str, default=None)
    p_rec.add_argument("--concepts", type=str, required=True,
                       help="Comma-separated candidate concept names")
    p_rec.add_argument("--roles", type=str, default=None,
                       help="Optional comma-separated manifest role subset")
    p_rec.add_argument("--refine", type=int, default=0)
    p_rec.add_argument("--restarts", type=int, default=0)
    p_rec.add_argument("--joint", action=argparse.BooleanOptionalAction, default=True)
    p_rec.add_argument("--fit-amplitudes", action="store_true")
    p_rec.add_argument("--bits", type=str, choices=("4", "8", "g4", "g3"), default=None)
    p_rec.add_argument("--out", type=str, default=None)
    p_rec.add_argument("--out-format", choices=("uri", "binary", "binary-zlib"), default="uri")

    p_fsplit = sub.add_parser(
        "fec-split",
        help="Split a capsule NTP1 frame into Reed-Solomon erasure FEC packet files",
    )
    p_fsplit.add_argument("--uri", type=str, default=None)
    p_fsplit.add_argument("--file", type=str, default=None)
    p_fsplit.add_argument("--k", dest="data_shards", type=int, default=8)
    p_fsplit.add_argument("--m", dest="parity_shards", type=int, default=4)
    p_fsplit.add_argument("--shard-size", type=int, default=None)
    p_fsplit.add_argument(
        "--shards-per-packet", type=int, default=1,
        help="1 emits NTF1 per shard; >1 emits grouped NTG1 packets",
    )
    p_fsplit.add_argument("--bits", type=str, choices=("4", "8", "g4", "g3"), default=None)
    p_fsplit.add_argument(
        "--compress", action=argparse.BooleanOptionalAction, default=True,
        help="zlib-compress the NTP1 frame before sharding (default: true)",
    )
    p_fsplit.add_argument("--out-dir", type=str, required=True)

    p_fsinsp = sub.add_parser(
        "fec-inspect",
        help="Inspect Reed-Solomon FEC packet metadata and shard availability",
    )
    p_fsinsp.add_argument("--packet", action="append", required=True)
    p_fsinsp.add_argument("--ignore-corrupt", action="store_true")

    p_fsplan = sub.add_parser(
        "fec-plan",
        help="Compare NTF1/NTG1 FEC group options by bytes and exact loss success",
    )
    p_fsplan.add_argument("--frame-bytes", type=int, default=None)
    p_fsplan.add_argument("--uri", type=str, default=None)
    p_fsplan.add_argument("--file", type=str, default=None)
    p_fsplan.add_argument("--bits", type=str, choices=("4", "8", "g4", "g3"), default=None)
    p_fsplan.add_argument(
        "--compress", action=argparse.BooleanOptionalAction, default=True,
        help="zlib-compress capsule frame bytes when using --uri/--file (default: true)",
    )
    p_fsplan.add_argument("--k", dest="data_shards", type=int, default=8)
    p_fsplan.add_argument("--m", dest="parity_shards", type=int, default=4)
    p_fsplan.add_argument("--group-sizes", type=str, default="1,2,4,8")
    p_fsplan.add_argument("--mean-packet-loss", type=float, default=0.0)
    p_fsplan.add_argument("--mean-burst-length", type=float, default=1.0)
    p_fsplan.add_argument("--max-packet-bytes", type=int, default=None)
    p_fsplan.add_argument("--min-burst-success", type=float, default=None)

    p_fjoin = sub.add_parser(
        "fec-join",
        help="Reconstruct a capsule from Reed-Solomon FEC packet files",
    )
    p_fjoin.add_argument("--packet", action="append", required=True,
                         help="FEC packet file (repeatable; any >= k valid packets)")
    p_fjoin.add_argument("--ignore-corrupt", action="store_true")
    p_fjoin.add_argument("--out", type=str, default=None)
    p_fjoin.add_argument("--out-format", choices=("uri", "binary", "binary-zlib"), default="uri")

    p_div = sub.add_parser(
        "diversity-frames",
        help="Encode a capsule as repetition-diversity NTP URIs (optional alternating polarity)",
    )
    p_div.add_argument("--uri", type=str, default=None)
    p_div.add_argument("--file", type=str, default=None)
    p_div.add_argument("--copies", type=int, default=3)
    p_div.add_argument("--bits", type=str, choices=("4", "8", "g4", "g3"), default="g3")
    p_div.add_argument(
        "--compress", action=argparse.BooleanOptionalAction, default=True,
        help="zlib-compress each NTP1 frame (default: true)",
    )
    p_div.add_argument("--alternate-polarity", action="store_true")
    p_div.add_argument("--out-dir", type=str, default=None)

    p_sfs = sub.add_parser(
        "secure-fec-split",
        help="AEAD-seal a capsule and split into Reed-Solomon FEC packet files",
    )
    p_sfs.add_argument("--uri", type=str, default=None)
    p_sfs.add_argument("--file", type=str, default=None)
    p_sfs.add_argument("--key-file", type=str, required=True,
                       help="file containing exactly 32 key bytes")
    p_sfs.add_argument("--k", dest="data_shards", type=int, default=8)
    p_sfs.add_argument("--m", dest="parity_shards", type=int, default=4)
    p_sfs.add_argument("--shard-size", type=int, default=None)
    p_sfs.add_argument("--shards-per-packet", type=int, default=1)
    p_sfs.add_argument("--bits", type=str, choices=("4", "8", "g4", "g3"), default=None)
    p_sfs.add_argument(
        "--compress", action=argparse.BooleanOptionalAction, default=True,
        help="zlib-compress the NTP1 frame before sealing/sharding (default: true)",
    )
    p_sfs.add_argument("--sequence", type=int, default=None,
                       help="Optional authenticated sequence number (replay-protected join)")
    p_sfs.add_argument("--associated-data", type=str, default=None)
    p_sfs.add_argument(
        "--binary-envelope", action="store_true",
        help="Use compact binary AEAD envelope instead of ntp1-aead:// text URI",
    )
    p_sfs.add_argument("--out-dir", type=str, required=True)

    p_sfj = sub.add_parser(
        "secure-fec-join",
        help="Decode AEAD+FEC packet files (auto-detects sequenced envelopes)",
    )
    p_sfj.add_argument("--packet", action="append", required=True)
    p_sfj.add_argument("--key-file", type=str, required=True)
    p_sfj.add_argument("--associated-data", type=str, default=None)
    p_sfj.add_argument("--ignore-corrupt", action="store_true")
    p_sfj.add_argument("--replay-db", type=str, default=None,
                       help="SQLite replay-window path (required for sequenced packets)")
    p_sfj.add_argument("--out", type=str, default=None)
    p_sfj.add_argument("--out-format", choices=("uri", "binary", "binary-zlib"), default="uri")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "mcp":
            run_mcp_stdio()
        elif args.cmd == "inspect":
            cap, meta = _load_capsule_input(args.uri, args.file)
            fw = HolographicStegoFirewall().audit_and_sanitize(cap.psi, sanitize=False)
            print(json.dumps({
                "metadata": meta, "papr_db": fw.papr_db,
                "anomaly": fw.anomaly_detected,
            }, indent=2))
        elif args.cmd == "compose":
            branches = _parse_branch_specs(args.branch)
            bits = args.bits
            if bits in ("4", "8"):
                bits = int(bits)
            result = compose_command(
                branches, dim=args.dim, bits=bits,
                out=args.out, out_format=args.out_format,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "decode-all":
            diversity_copies = 1
            if args.uri is None:
                cap, _ = _load_capsule_input(None, args.file)
            elif len(args.uri) == 1:
                cap, _ = _load_capsule_input(args.uri[0], args.file)
            else:
                if args.file is not None:
                    raise ValueError("provide --file without repeated --uri")
                if args.winsorize is not None:
                    raise ValueError(
                        "use --winsorize-each-sigma with multiple --uri"
                    )
                decoded_uris = [
                    decode_ntp_uri(uri) for uri in args.uri
                ]
                copies = [cap for cap, _ in decoded_uris]
                polarities = [
                    int(meta.get("pol", 1)) for _, meta in decoded_uris
                ]
                cap = combine_diverse_capsules(
                    copies, method=args.diversity_method,
                    winsorize_each_sigma=args.winsorize_each_sigma,
                    auto_gap_factor=args.auto_gap_factor,
                    polarities=polarities,
                )
                diversity_copies = len(copies)
            concepts = [c.strip() for c in args.concepts.split(",") if c.strip()]
            roles = (
                [r.strip() for r in args.roles.split(",") if r.strip()]
                if args.roles else None
            )
            result = decode_all_command(
                cap, concepts, roles=roles, refine_passes=args.refine,
                restarts=args.restarts, winsorize=args.winsorize,
                min_cosine=args.min_cosine, energy_tolerance=args.energy_tolerance,
                energy_fallback_margin=args.energy_fallback_margin,
            )
            if diversity_copies > 1:
                result.update({
                    "diversity_copies": diversity_copies,
                    "diversity_method": args.diversity_method,
                    "winsorize_each_sigma": float(args.winsorize_each_sigma),
                    "auto_gap_factor": float(args.auto_gap_factor),
                    "diversity_polarities": polarities,
                })
            print(json.dumps(result, indent=2))
        elif args.cmd == "memory-export":
            result = memory_export_command(
                db_path=args.db, out=args.out, episode_ids=args.episode_id,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "memory-import":
            result = memory_import_command(db_path=args.db, in_path=args.in_path)
            print(json.dumps(result, indent=2))
        elif args.cmd == "memory-recall":
            result = memory_recall_command(
                db_path=args.db, query=args.query, role=args.role,
                candidate_concepts=args.concept, top_k=args.top_k,
                refine_passes=args.refine_passes, session_id=args.session_id,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "memory-delete":
            result = memory_delete_command(db_path=args.db, episode_ids=args.episode_id)
            print(json.dumps(result, indent=2))
        elif args.cmd == "memory-list":
            result = memory_list_command(
                db_path=args.db, session_id=args.session_id,
                limit=args.limit, offset=args.offset,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "memory-stats":
            result = memory_stats_command(db_path=args.db)
            print(json.dumps(result, indent=2))
        elif args.cmd == "convert":
            cap, _ = _load_capsule_input(args.uri, args.file)
            bits = args.bits if args.bits in (None, "g4", "g3") else int(args.bits)
            result = convert_command(
                cap, out=args.out, out_format=args.out_format, bits=bits,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "reconstruct":
            cap, _ = _load_capsule_input(args.uri, args.file)
            concepts = [c.strip() for c in args.concepts.split(",") if c.strip()]
            roles = (
                [r.strip() for r in args.roles.split(",") if r.strip()]
                if args.roles else None
            )
            bits = args.bits if args.bits in (None, "g4", "g3") else int(args.bits)
            result = reconstruct_command(
                cap, concepts, roles=roles, joint=args.joint,
                refine_passes=args.refine, restarts=args.restarts,
                fit_amplitudes=args.fit_amplitudes, bits=bits,
                out=args.out, out_format=args.out_format,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "fec-split":
            cap, _ = _load_capsule_input(args.uri, args.file)
            bits = args.bits if args.bits in (None, "g4", "g3") else int(args.bits)
            result = fec_split_command(
                cap, args.data_shards, args.parity_shards,
                bits=bits, compress=args.compress,
                shard_size=args.shard_size,
                shards_per_packet=args.shards_per_packet,
                out_dir=args.out_dir,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "fec-inspect":
            result = fec_inspect_command(
                args.packet, ignore_corrupt=args.ignore_corrupt
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "fec-plan":
            groups = [
                int(x.strip()) for x in args.group_sizes.split(",")
                if x.strip()
            ]
            has_capsule = args.uri is not None or args.file is not None
            if args.frame_bytes is not None and has_capsule:
                raise ValueError(
                    "provide either --frame-bytes or --uri/--file, not both"
                )
            if args.frame_bytes is None and not has_capsule:
                raise ValueError("provide --frame-bytes or --uri/--file")
            if has_capsule:
                cap, _ = _load_capsule_input(args.uri, args.file)
                bits = (
                    args.bits if args.bits in (None, "g4", "g3")
                    else int(args.bits)
                )
                result = plan_capsule_fec_options(
                    cap, args.data_shards, args.parity_shards,
                    bits=bits, compress=args.compress,
                    group_sizes=groups,
                    mean_packet_loss=args.mean_packet_loss,
                    mean_burst_length=args.mean_burst_length,
                    max_packet_bytes=args.max_packet_bytes,
                    min_burst_success=args.min_burst_success,
                )
            elif args.bits is not None or args.compress is not True:
                raise ValueError(
                    "--bits/--compress only apply with --uri/--file"
                )
            else:
                result = fec_plan_command(
                    args.frame_bytes, args.data_shards, args.parity_shards,
                    group_sizes=groups,
                    mean_packet_loss=args.mean_packet_loss,
                    mean_burst_length=args.mean_burst_length,
                    max_packet_bytes=args.max_packet_bytes,
                    min_burst_success=args.min_burst_success,
                )
            print(json.dumps(result, indent=2))
        elif args.cmd == "fec-join":
            result = fec_join_command(
                args.packet, ignore_corrupt=args.ignore_corrupt,
                out=args.out, out_format=args.out_format,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "diversity-frames":
            cap, _ = _load_capsule_input(args.uri, args.file)
            bits = args.bits if args.bits in ("g4", "g3") else int(args.bits)
            result = diversity_frames_command(
                cap, copies=args.copies, bits=bits, compress=args.compress,
                alternate_polarity=args.alternate_polarity,
                out_dir=args.out_dir,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "secure-fec-split":
            cap, _ = _load_capsule_input(args.uri, args.file)
            bits = args.bits if args.bits in (None, "g4", "g3") else int(args.bits)
            ad = (
                args.associated_data.encode("utf-8")
                if args.associated_data is not None else b""
            )
            result = secure_fec_split_command(
                cap, args.key_file, args.data_shards, args.parity_shards,
                bits=bits, compress=args.compress,
                shard_size=args.shard_size,
                shards_per_packet=args.shards_per_packet,
                sequence=args.sequence, associated_data=ad,
                binary_envelope=args.binary_envelope,
                out_dir=args.out_dir,
            )
            print(json.dumps(result, indent=2))
        elif args.cmd == "secure-fec-join":
            ad = (
                args.associated_data.encode("utf-8")
                if args.associated_data is not None else b""
            )
            result = secure_fec_join_command(
                args.packet, args.key_file, associated_data=ad,
                ignore_corrupt=args.ignore_corrupt,
                replay_db=args.replay_db,
                out=args.out, out_format=args.out_format,
            )
            print(json.dumps(result, indent=2))
        else:
            run_demo()
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
