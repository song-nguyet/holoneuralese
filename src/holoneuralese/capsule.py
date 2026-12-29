"""NTP/1.0 vector capsule codec: Base64URL, zlib, and little-endian floats.

The CRC32 detects accidental corruption; it does not authenticate the sender.
"""

import base64
import json
import struct
import zlib
from typing import Tuple

import numpy as np

from ._wire import MAX_VECTOR_DIM, decode_base64url, decompress_frame, validate_dimension
from .unitary_hrr import HolographicThoughtCapsule

NTP_MAGIC = b"NTP1"
MAX_METADATA_BYTES = 65535
MAX_ROLES = 1024
MAX_ROLE_BYTES = 1024
_MAX_FRAME_BYTES = 10 + MAX_METADATA_BYTES + 4 * MAX_VECTOR_DIM
_MAX_COMPRESSED_BYTES = _MAX_FRAME_BYTES + 1024
_DTYPES = {"f16": np.dtype("<f2"), "f32": np.dtype("<f4")}


def _validate_metadata(meta: dict) -> Tuple[int, np.dtype]:
    if not isinstance(meta, dict) or not {"d", "s", "q"} <= meta.keys():
        raise ValueError("Invalid NTP1 metadata")
    dim = validate_dimension(meta["d"])
    if type(meta["s"]) is not int or not 0 <= meta["s"] < 2**64:
        raise ValueError("Invalid NTP1 namespace seed")
    q = meta["q"]
    if not isinstance(q, str) or q not in _DTYPES:
        raise ValueError("Unsupported NTP1 precision")
    roles = meta.get("r", [])
    if not isinstance(roles, list) or len(roles) > MAX_ROLES:
        raise ValueError("Invalid NTP1 role list")
    if any(not isinstance(r, str) or len(r.encode("utf-8")) > MAX_ROLE_BYTES for r in roles):
        raise ValueError("Invalid NTP1 role name")
    return dim, _DTYPES[q]


def encode_ntp_uri(capsule: HolographicThoughtCapsule, quantize_fp16: bool = True) -> str:
    """Encode a valid capsule into a bounded `ntp1://...` frame."""
    meta = {
        "d": capsule.dim,
        "s": capsule.namespace_seed,
        "r": capsule.manifest_roles,
        "q": "f16" if quantize_fp16 else "f32",
    }
    dim, dtype = _validate_metadata(meta)
    meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(meta_bytes) > MAX_METADATA_BYTES:
        raise ValueError("NTP1 metadata exceeds size limit")
    vec = np.asarray(capsule.psi)
    if vec.shape != (dim,) or vec.dtype.kind not in "fiub" or not np.all(np.isfinite(vec)):
        raise ValueError("Invalid NTP1 vector shape or values")
    with np.errstate(over="ignore"):
        arr = vec.astype(dtype)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector exceeds NTP1 precision range")
    body = NTP_MAGIC + struct.pack("<H", len(meta_bytes)) + meta_bytes + arr.tobytes()
    framed = body + struct.pack("<I", zlib.crc32(body))
    b64 = base64.urlsafe_b64encode(zlib.compress(framed, level=6)).decode("ascii").rstrip("=")
    return f"ntp1://{b64}"


def decode_ntp_uri(uri: str) -> Tuple[HolographicThoughtCapsule, dict]:
    """Decode a bounded NTP1 frame and check its CRC and structure."""
    if not isinstance(uri, str) or not uri.startswith("ntp1://"):
        raise ValueError("Invalid NTP URI scheme (expected 'ntp1://')")
    if len(uri) > 7 + 4 * ((_MAX_COMPRESSED_BYTES + 2) // 3):
        raise ValueError("Encoded NTP1 payload exceeds size limit")
    data = decode_base64url(uri[7:], max_bytes=_MAX_COMPRESSED_BYTES)
    framed = decompress_frame(data, max_bytes=_MAX_FRAME_BYTES)
    if len(framed) < 10:
        raise ValueError("Truncated NTP1 frame")
    body, crc_bytes = framed[:-4], framed[-4:]
    if struct.unpack("<I", crc_bytes)[0] != zlib.crc32(body):
        raise ValueError("NTP1 CRC32 check failed")
    if body[:4] != NTP_MAGIC:
        raise ValueError("Invalid NTP1 magic bytes")
    meta_len = struct.unpack("<H", body[4:6])[0]
    vector_offset = 6 + meta_len
    if not meta_len or vector_offset >= len(body):
        raise ValueError("Invalid NTP1 metadata length")
    try:
        meta = json.loads(body[6:vector_offset].decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid NTP1 metadata JSON") from exc
    dim, dtype = _validate_metadata(meta)
    if len(body) - vector_offset != dim * dtype.itemsize:
        raise ValueError("Vector dimension mismatch in NTP1 frame")
    vec = np.frombuffer(body, dtype=dtype, offset=vector_offset).astype(np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError("NTP1 vector must contain finite values")
    cap = HolographicThoughtCapsule(dim=dim, namespace_seed=meta["s"])
    cap.psi = vec
    cap.manifest_roles = list(meta.get("r", []))
    return cap, meta
