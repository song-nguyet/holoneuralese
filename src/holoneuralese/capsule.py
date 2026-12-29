"""NTP/1.0 vector capsule codec: Base64URL/zlib URI, raw binary bytes, quantizers.

Two envelopes over the same framed payload (magic, metadata, vector, CRC32):

- ``encode_ntp_uri`` / ``decode_ntp_uri``: ``ntp1://`` + Base64URL(zlib(frame))
- ``encode_ntp_bytes`` / ``decode_ntp_bytes``: raw frame bytes (or zlib bytes
  with ``compress=True``) for binary transports and compact storage

The CRC32 detects accidental corruption; it does not authenticate the sender.

Supported vector encodings (``meta["q"]``):

- ``f16`` / ``f32``: little-endian float16 / float32 (default, lossy only by
  float rounding).
- ``i8``: symmetric per-vector int8 with a recorded float scale (1 byte/coord).
- ``i4``: symmetric per-vector signed 4-bit, two's-complement nibbles packed
  low-nibble-first, with a recorded float scale (0.5 byte/coord).  The scale
  lives in ``meta["sc"]`` so reconstruction is ``q * sc``.
- ``g4``: 16-level Lloyd-Max Gaussian quantizer (unsigned 4-bit nibbles),
  ``meta["sc"]`` = std of the vector; same 0.5 byte/coord payload with about
  half the MSE of uniform i4 on capsule vectors (``bits="g4"``).
"""

import base64
import json
import math
import struct
import zlib
from typing import Optional, Tuple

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
_QUANT_MAX = {4: 7, 8: 127}
# 16-level Lloyd-Max quantizer for a standard normal (unnormalized entries of
# a capsule are approximately Gaussian); scale = std of the vector, packed as
# unsigned 4-bit indices. Lower MSE than uniform i4 at the same payload size.
_GAUSS4_LEVELS = np.array([
    -2.732590, -2.069017, -1.618046, -1.256231, -0.942340, -0.656759,
    -0.388048, -0.128395, 0.128395, 0.388048, 0.656759, 0.942340,
    1.256231, 1.618046, 2.069017, 2.732590,
], dtype=np.float64)
_QUANT_FLAVORS = ("i4", "i8", "g4")


def _validate_metadata(meta: dict) -> Tuple[int, str]:
    if not isinstance(meta, dict) or not {"d", "s", "q"} <= meta.keys():
        raise ValueError("Invalid NTP1 metadata")
    dim = validate_dimension(meta["d"])
    if type(meta["s"]) is not int or not 0 <= meta["s"] < 2**64:
        raise ValueError("Invalid NTP1 namespace seed")
    q = meta["q"]
    if not isinstance(q, str) or (q not in _DTYPES and q not in _QUANT_FLAVORS):
        raise ValueError("Unsupported NTP1 precision")
    if q in _QUANT_FLAVORS:
        sc = meta.get("sc")
        if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not math.isfinite(float(sc)) or float(sc) < 0.0:
            raise ValueError("Invalid NTP1 quantization scale")
    roles = meta.get("r", [])
    if not isinstance(roles, list) or len(roles) > MAX_ROLES:
        raise ValueError("Invalid NTP1 role list")
    if any(not isinstance(r, str) or len(r.encode("utf-8")) > MAX_ROLE_BYTES for r in roles):
        raise ValueError("Invalid NTP1 role name")
    return dim, q


def _expected_vector_bytes(dim: int, q: str) -> int:
    if q in _DTYPES:
        return dim * _DTYPES[q].itemsize
    if q == "i8":
        return dim
    return dim // 2  # i4 / g4: two nibbles per byte


def _quantize(vec: np.ndarray, bits: int) -> Tuple[np.ndarray, float]:
    """Symmetric per-vector quantization to ``bits`` bits with an explicit scale."""
    max_val = _QUANT_MAX[bits]
    peak = float(np.max(np.abs(vec))) if vec.size else 0.0
    scale = peak / max_val if peak > 0.0 else 0.0
    if scale <= 0.0:
        q = np.zeros(vec.shape[0], dtype=np.int8)
        return q, 0.0
    q = np.clip(np.round(vec / scale), -max_val, max_val).astype(np.int8)
    return q, float(scale)


def _pack_i4(q: np.ndarray) -> bytes:
    """Pack signed 4-bit values two per byte, low nibble first."""
    if q.size % 2:
        raise ValueError("i4 requires an even vector dimension")
    nib = (q.astype(np.int16) & 0x0F).astype(np.uint8)
    packed = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)
    return packed.tobytes()


def _unpack_nibbles(raw: bytes, dim: int) -> np.ndarray:
    buf = np.frombuffer(raw, dtype=np.uint8)
    vals = np.empty(dim, dtype=np.int16)
    vals[0::2] = (buf & 0x0F).astype(np.int16)
    vals[1::2] = (buf >> 4).astype(np.int16)
    return vals


def _quantize_gauss4(vec: np.ndarray):
    """Lloyd-Max 16-level Gaussian quantization with scale = std(vec)."""
    std = float(np.std(vec)) if vec.size else 0.0
    if std <= 0.0:
        return np.zeros(vec.shape[0], dtype=np.uint8), 0.0
    idx = np.argmin(np.abs(vec[:, None] / std - _GAUSS4_LEVELS[None, :]), axis=1)
    return idx.astype(np.uint8), std


def _pack_u4(q: np.ndarray) -> bytes:
    if q.size % 2:
        raise ValueError("packed 4-bit payload requires an even vector dimension")
    nib = q.astype(np.uint8) & 0x0F
    return (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes()


def _unpack_i4(raw: bytes, dim: int) -> np.ndarray:
    vals = _unpack_nibbles(raw, dim)
    vals = np.where(vals >= 8, vals - 16, vals)
    return vals.astype(np.float64)


def _encode_frame(
    capsule: HolographicThoughtCapsule,
    quantize_fp16: bool = True,
    *,
    bits: Optional[int] = None,
) -> bytes:
    """Build the uncompressed NTP1 frame bytes (magic, metadata, vector, CRC32)."""
    if bits is not None:
        if bits == "g4":
            q_name = "g4"
            vec = np.asarray(capsule.psi)
            dim = validate_dimension(capsule.dim)
            if vec.shape != (dim,) or vec.dtype.kind not in "fiub" or not np.all(np.isfinite(vec)):
                raise ValueError("Invalid NTP1 vector shape or values")
            vec_f = vec.astype(np.float64)
            q, scale = _quantize_gauss4(vec_f)
            payload = _pack_u4(q)
        elif type(bits) is int and bits in _QUANT_MAX:
            q_name = f"i{bits}"
            vec = np.asarray(capsule.psi)
            dim = validate_dimension(capsule.dim)
            if vec.shape != (dim,) or vec.dtype.kind not in "fiub" or not np.all(np.isfinite(vec)):
                raise ValueError("Invalid NTP1 vector shape or values")
            vec_f = vec.astype(np.float64)
            q, scale = _quantize(vec_f, bits)
            payload = q.tobytes() if bits == 8 else _pack_i4(q)
        else:
            raise ValueError("bits must be 4, 8, or 'g4'")
        meta = {
            "d": dim,
            "s": capsule.namespace_seed,
            "r": capsule.manifest_roles,
            "q": q_name,
            "sc": scale,
        }
        _validate_metadata(meta)
        meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(meta_bytes) > MAX_METADATA_BYTES:
            raise ValueError("NTP1 metadata exceeds size limit")
    else:
        meta = {
            "d": capsule.dim,
            "s": capsule.namespace_seed,
            "r": capsule.manifest_roles,
            "q": "f16" if quantize_fp16 else "f32",
        }
        dim, q_name = _validate_metadata(meta)
        meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(meta_bytes) > MAX_METADATA_BYTES:
            raise ValueError("NTP1 metadata exceeds size limit")
        vec = np.asarray(capsule.psi)
        if vec.shape != (dim,) or vec.dtype.kind not in "fiub" or not np.all(np.isfinite(vec)):
            raise ValueError("Invalid NTP1 vector shape or values")
        with np.errstate(over="ignore"):
            arr = vec.astype(_DTYPES[q_name])
        if not np.all(np.isfinite(arr)):
            raise ValueError("Vector exceeds NTP1 precision range")
        payload = arr.tobytes()
    body = NTP_MAGIC + struct.pack("<H", len(meta_bytes)) + meta_bytes + payload
    return body + struct.pack("<I", zlib.crc32(body))


def _decode_frame(framed: bytes) -> Tuple[HolographicThoughtCapsule, dict]:
    """Parse one uncompressed NTP1 frame (already size-bounded by caller)."""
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
    dim, q_name = _validate_metadata(meta)
    raw = body[vector_offset:]
    if len(raw) != _expected_vector_bytes(dim, q_name):
        raise ValueError("Vector dimension mismatch in NTP1 frame")
    if q_name in _DTYPES:
        vec = np.frombuffer(raw, dtype=_DTYPES[q_name]).astype(np.float64)
    elif q_name == "i8":
        vec = np.frombuffer(raw, dtype=np.int8).astype(np.float64) * float(meta["sc"])
    elif q_name == "g4":
        idx = _unpack_nibbles(raw, dim)
        vec = _GAUSS4_LEVELS[idx] * float(meta["sc"])
    else:  # i4
        vec = _unpack_i4(raw, dim) * float(meta["sc"])
    if not np.all(np.isfinite(vec)):
        raise ValueError("NTP1 vector must contain finite values")
    cap = HolographicThoughtCapsule(dim=dim, namespace_seed=meta["s"])
    cap.psi = vec
    cap.manifest_roles = list(meta.get("r", []))
    return cap, meta


def encode_ntp_uri(
    capsule: HolographicThoughtCapsule,
    quantize_fp16: bool = True,
    *,
    bits: Optional[int] = None,
) -> str:
    """Encode a valid capsule into a bounded `ntp1://...` frame.

    ``bits=4``, ``bits=8`` or ``bits="g4"`` selects a compact quantized wire
    format instead of float16/float32: uniform symmetric i4/i8 (0.5/1 byte per
    coordinate, decoded as ``q * meta["sc"]``) or the 16-level Lloyd-Max
    Gaussian g4 (0.5 byte per coordinate, ``meta["sc"]`` = vector std, ~2x
    lower MSE than uniform i4 on capsule vectors).
    """
    framed = _encode_frame(capsule, quantize_fp16, bits=bits)
    b64 = base64.urlsafe_b64encode(zlib.compress(framed, level=6)).decode("ascii").rstrip("=")
    return f"ntp1://{b64}"


def encode_ntp_bytes(
    capsule: HolographicThoughtCapsule,
    quantize_fp16: bool = True,
    *,
    bits: Optional[int] = None,
    compress: bool = False,
) -> bytes:
    """Encode a capsule as raw NTP1 wire bytes (no Base64URL envelope).

    This is the compact binary form referenced in the README bandwidth notes:
    for i4 at d=1024 it removes the Base64 expansion of ``ntp1://``. With
    ``compress=True`` the zlib-compressed frame is returned; ``decode_ntp_bytes``
    accepts both raw and zlib-compressed frames (auto-detected by the NTP1
    magic bytes, which cannot start a zlib stream).
    """
    if not isinstance(compress, bool):
        raise ValueError("compress must be a bool")
    framed = _encode_frame(capsule, quantize_fp16, bits=bits)
    if compress:
        return zlib.compress(framed, level=6)
    return framed


def decode_ntp_bytes(data) -> Tuple[HolographicThoughtCapsule, dict]:
    """Decode raw or zlib-compressed NTP1 wire bytes and verify their CRC."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("NTP1 payload must be bytes-like")
    data = bytes(data)
    if len(data) > _MAX_COMPRESSED_BYTES:
        raise ValueError("NTP1 payload exceeds size limit")
    if data[:4] == NTP_MAGIC:
        if len(data) > _MAX_FRAME_BYTES:
            raise ValueError("NTP1 frame exceeds size limit")
        framed = data
    else:
        framed = decompress_frame(data, max_bytes=_MAX_FRAME_BYTES)
    return _decode_frame(framed)


def decode_ntp_uri(uri: str) -> Tuple[HolographicThoughtCapsule, dict]:
    """Decode a bounded NTP1 frame and check its CRC and structure."""
    if not isinstance(uri, str) or not uri.startswith("ntp1://"):
        raise ValueError("Invalid NTP URI scheme (expected 'ntp1://')")
    if len(uri) > 7 + 4 * ((_MAX_COMPRESSED_BYTES + 2) // 3):
        raise ValueError("Encoded NTP1 payload exceeds size limit")
    data = decode_base64url(uri[7:], max_bytes=_MAX_COMPRESSED_BYTES)
    framed = decompress_frame(data, max_bytes=_MAX_FRAME_BYTES)
    return _decode_frame(framed)
