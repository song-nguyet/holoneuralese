"""
NTP/1.0 (Neuralese Telepathy Protocol) Wire Capsule Codec.

Serializes a high-dimensional HolographicThoughtCapsule into a compact, CRC32-verified,
zlib-compressed float16 Base64URL URI (`ntp1://<payload>`) suitable for A2A headers,
MCP tool payloads, WebSockets, or QR/clipboard transfer.
"""

import base64
import json
import struct
import zlib
from typing import Tuple
import numpy as np

from .unitary_hrr import HolographicThoughtCapsule

NTP_MAGIC = b"NTP1"


def encode_ntp_uri(capsule: HolographicThoughtCapsule, quantize_fp16: bool = True) -> str:
    """Encodes a HolographicThoughtCapsule into a compact `ntp1://...` string."""
    meta = {
        "d": capsule.dim,
        "s": capsule.namespace_seed,
        "r": capsule.manifest_roles,
        "q": "f16" if quantize_fp16 else "f32",
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    arr = capsule.psi.astype(np.float16 if quantize_fp16 else np.float32)
    vec_bytes = arr.tobytes()

    body = NTP_MAGIC + struct.pack("<H", len(meta_bytes)) + meta_bytes + vec_bytes
    crc = zlib.crc32(body) & 0xFFFFFFFF
    framed = body + struct.pack("<I", crc)
    compressed = zlib.compress(framed, level=6)
    b64 = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
    return f"ntp1://{b64}"


def decode_ntp_uri(uri: str) -> Tuple[HolographicThoughtCapsule, dict]:
    """Decodes and verifies an `ntp1://...` URI back into a HolographicThoughtCapsule."""
    if not uri.startswith("ntp1://"):
        raise ValueError("Invalid NTP URI scheme (expected 'ntp1://')")
    b64 = uri[len("ntp1://") :]
    pad = "=" * ((4 - len(b64) % 4) % 4)
    framed = zlib.decompress(base64.urlsafe_b64decode(b64 + pad))

    if len(framed) < 10:
        raise ValueError("Truncated NTP1 frame")
    body, crc_bytes = framed[:-4], framed[-4:]
    expected_crc = struct.unpack("<I", crc_bytes)[0]
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if expected_crc != actual_crc:
        raise ValueError(f"NTP1 CRC32 integrity check failed ({expected_crc:#x} != {actual_crc:#x})")

    if body[:4] != NTP_MAGIC:
        raise ValueError("Invalid NTP1 magic bytes")
    meta_len = struct.unpack("<H", body[4:6])[0]
    meta = json.loads(body[6 : 6 + meta_len].decode("utf-8"))
    vec_bytes = body[6 + meta_len :]

    dtype = np.float16 if meta.get("q") == "f16" else np.float32
    vec = np.frombuffer(vec_bytes, dtype=dtype).astype(np.float64)
    if vec.shape[0] != int(meta["d"]):
        raise ValueError("Vector dimension mismatch in NTP1 frame")

    cap = HolographicThoughtCapsule(dim=int(meta["d"]), namespace_seed=int(meta["s"]))
    cap.psi = vec
    cap.manifest_roles = list(meta.get("r", []))
    return cap, meta
