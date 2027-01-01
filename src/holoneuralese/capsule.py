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
- ``g3``: 8-level Lloyd-Max Gaussian quantizer (unsigned 3-bit indices packed
  little-endian, 8 symbols -> 3 bytes), ``meta["sc"]`` = std of the vector;
  0.375 byte/coord payload (25% smaller than g4/i4) with higher distortion
  (``bits="g3"``).
"""

import base64
import json
import math
import struct
import zlib
from typing import List, Optional, Tuple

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
# 8-level Lloyd-Max quantizer for a standard normal (fixed-point solution of
# the Gaussian centroid/decision-boundary equations). Higher distortion than
# g4, but 3 bits/coord reduces the vector payload by another 25%.
_GAUSS3_LEVELS = np.array([
    -2.151946, -1.343909, -0.756005, -0.245094,
    0.245094, 0.756005, 1.343909, 2.151946,
], dtype=np.float64)
_QUANT_FLAVORS = ("i4", "i8", "g4", "g3")
_ALLOWED_METADATA_KEYS = frozenset({"d", "s", "r", "q", "sc", "pol"})


def _validate_polarity(polarity) -> int:
    if type(polarity) is not int or polarity not in (-1, 1):
        raise ValueError("polarity must be 1 or -1")
    return polarity


def _validate_metadata(meta: dict) -> Tuple[int, str]:
    if not isinstance(meta, dict) or not {"d", "s", "q"} <= meta.keys():
        raise ValueError("Invalid NTP1 metadata")
    if not set(meta).issubset(_ALLOWED_METADATA_KEYS):
        raise ValueError("Unknown NTP1 metadata keys")
    dim = validate_dimension(meta["d"])
    if type(meta["s"]) is not int or not 0 <= meta["s"] < 2**64:
        raise ValueError("Invalid NTP1 namespace seed")
    q = meta["q"]
    if not isinstance(q, str) or (q not in _DTYPES and q not in _QUANT_FLAVORS):
        raise ValueError("Unsupported NTP1 precision")
    pol = meta.get("pol", 1)
    if type(pol) is not int or pol not in (-1, 1):
        raise ValueError("Invalid NTP1 polarity")
    if q in _QUANT_FLAVORS:
        sc = meta.get("sc")
        if isinstance(sc, bool) or not isinstance(sc, (int, float)):
            raise ValueError("Invalid NTP1 quantization scale")
        try:
            scale = float(sc)
        except (OverflowError, TypeError, ValueError):
            raise ValueError("Invalid NTP1 quantization scale") from None
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError("Invalid NTP1 quantization scale")
    elif "sc" in meta:
        raise ValueError("Invalid NTP1 metadata scale for float precision")
    roles = meta.get("r", [])
    if not isinstance(roles, list) or len(roles) > MAX_ROLES:
        raise ValueError("Invalid NTP1 role list")
    if any(not isinstance(r, str) or len(r.encode("utf-8")) > MAX_ROLE_BYTES for r in roles):
        raise ValueError("Invalid NTP1 role name")
    return dim, q


def _reject_duplicate_metadata_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate NTP1 metadata key")
        result[key] = value
    return result


def _reject_metadata_constant(value):
    raise ValueError(f"Invalid NTP1 metadata constant: {value}")


def _load_metadata_json(text: str) -> dict:
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_metadata_keys,
        parse_constant=_reject_metadata_constant,
    )


def _expected_vector_bytes(dim: int, q: str) -> int:
    if q in _DTYPES:
        return dim * _DTYPES[q].itemsize
    if q == "i8":
        return dim
    if q == "g3":
        return (3 * dim + 7) // 8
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


def _quantize_gauss3(vec: np.ndarray):
    """Lloyd-Max 8-level Gaussian quantization with scale = std(vec)."""
    std = float(np.std(vec)) if vec.size else 0.0
    if std <= 0.0:
        return np.zeros(vec.shape[0], dtype=np.uint8), 0.0
    idx = np.argmin(np.abs(vec[:, None] / std - _GAUSS3_LEVELS[None, :]), axis=1)
    return idx.astype(np.uint8), std


def _pack_u3(q: np.ndarray) -> bytes:
    """Pack unsigned 3-bit indices little-endian; pad the final group with 0."""
    n = q.size
    vals = (np.asarray(q, dtype=np.uint8) & 0x07).astype(np.uint32)
    pad = (-n) % 8
    if pad:
        vals = np.concatenate([vals, np.zeros(pad, dtype=np.uint32)])
    groups = vals.reshape(-1, 8)
    bits = (
        groups[:, 0]
        | (groups[:, 1] << 3)
        | (groups[:, 2] << 6)
        | (groups[:, 3] << 9)
        | (groups[:, 4] << 12)
        | (groups[:, 5] << 15)
        | (groups[:, 6] << 18)
        | (groups[:, 7] << 21)
    )
    packed = np.stack([
        (bits & 0xFF).astype(np.uint8),
        ((bits >> 8) & 0xFF).astype(np.uint8),
        ((bits >> 16) & 0xFF).astype(np.uint8),
    ], axis=1).reshape(-1)
    return packed[: (3 * n + 7) // 8].tobytes()


def _unpack_u3(raw: bytes, dim: int) -> np.ndarray:
    """Unpack unsigned 3-bit indices; trailing padding bits in the last byte
    are ignored (encoding writes zero padding)."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    n_groups = (dim + 7) // 8
    need = 3 * n_groups - arr.size
    if need > 0:
        arr = np.concatenate([arr, np.zeros(need, dtype=np.uint8)])
    b = arr.reshape(n_groups, 3).astype(np.uint32)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    vals = np.empty((n_groups, 8), dtype=np.uint8)
    for j in range(8):
        vals[:, j] = ((bits >> (3 * j)) & 0x07).astype(np.uint8)
    return vals.reshape(-1)[:dim].astype(np.float64)


def _unpack_i4(raw: bytes, dim: int) -> np.ndarray:
    vals = _unpack_nibbles(raw, dim)
    vals = np.where(vals >= 8, vals - 16, vals)
    return vals.astype(np.float64)


def _encode_frame(
    capsule: HolographicThoughtCapsule,
    quantize_fp16: bool = True,
    *,
    bits: Optional[int] = None,
    polarity: int = 1,
) -> bytes:
    """Build the uncompressed NTP1 frame bytes (magic, metadata, vector, CRC32)."""
    polarity = _validate_polarity(polarity)
    if bits is not None:
        if bits in ("g4", "g3"):
            q_name = bits
            vec = np.asarray(capsule.psi)
            dim = validate_dimension(capsule.dim)
            if vec.shape != (dim,) or vec.dtype.kind not in "fiub" or not np.all(np.isfinite(vec)):
                raise ValueError("Invalid NTP1 vector shape or values")
            vec_f = vec.astype(np.float64) * polarity
            if bits == "g4":
                q, scale = _quantize_gauss4(vec_f)
                payload = _pack_u4(q)
            else:
                q, scale = _quantize_gauss3(vec_f)
                payload = _pack_u3(q)
        elif type(bits) is int and bits in _QUANT_MAX:
            q_name = f"i{bits}"
            vec = np.asarray(capsule.psi)
            dim = validate_dimension(capsule.dim)
            if vec.shape != (dim,) or vec.dtype.kind not in "fiub" or not np.all(np.isfinite(vec)):
                raise ValueError("Invalid NTP1 vector shape or values")
            vec_f = vec.astype(np.float64) * polarity
            q, scale = _quantize(vec_f, bits)
            payload = q.tobytes() if bits == 8 else _pack_i4(q)
        else:
            raise ValueError("bits must be 4, 8, 'g4', or 'g3'")
        meta = {
            "d": dim,
            "s": capsule.namespace_seed,
            "r": capsule.manifest_roles,
            "q": q_name,
            "sc": scale,
        }
        if polarity == -1:
            meta["pol"] = -1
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
        if polarity == -1:
            meta["pol"] = -1
        dim, q_name = _validate_metadata(meta)
        meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(meta_bytes) > MAX_METADATA_BYTES:
            raise ValueError("NTP1 metadata exceeds size limit")
        vec = np.asarray(capsule.psi)
        if vec.shape != (dim,) or vec.dtype.kind not in "fiub" or not np.all(np.isfinite(vec)):
            raise ValueError("Invalid NTP1 vector shape or values")
        if polarity == -1:
            vec = -vec.astype(np.float64)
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
        meta = _load_metadata_json(
            body[6:vector_offset].decode("utf-8")
        )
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
    elif q_name == "g3":
        idx = _unpack_u3(raw, dim).astype(np.intp)
        vec = _GAUSS3_LEVELS[idx] * float(meta["sc"])
    else:  # i4
        vec = _unpack_i4(raw, dim) * float(meta["sc"])
    if not np.all(np.isfinite(vec)):
        raise ValueError("NTP1 vector must contain finite values")
    if meta.get("pol", 1) == -1:
        vec = -vec
    cap = HolographicThoughtCapsule(dim=dim, namespace_seed=meta["s"])
    cap.psi = vec
    cap.manifest_roles = list(meta.get("r", []))
    return cap, meta


def encode_ntp_uri(
    capsule: HolographicThoughtCapsule,
    quantize_fp16: bool = True,
    *,
    bits: Optional[int] = None,
    polarity: int = 1,
) -> str:
    """Encode a valid capsule into a bounded `ntp1://...` frame.

    ``bits=4``, ``bits=8``, ``bits="g4"`` or ``bits="g3"`` selects a compact
    quantized wire format instead of float16/float32: uniform symmetric i4/i8
    (0.5/1 byte per coordinate, decoded as ``q * meta["sc"]``), the 16-level
    Lloyd-Max Gaussian g4 (0.5 byte per coordinate, ``meta["sc"]`` = vector
    std), or the 8-level Gaussian g3 (0.375 byte per coordinate, 25% smaller
    payload than g4/i4 at higher distortion). ``polarity=-1`` encodes the
    negated vector with metadata ``"pol": -1``; decoders apply the sign back
    so decoded capsules remain aligned to the original vector.
    """
    framed = _encode_frame(capsule, quantize_fp16, bits=bits, polarity=polarity)
    b64 = base64.urlsafe_b64encode(zlib.compress(framed, level=6)).decode("ascii").rstrip("=")
    return f"ntp1://{b64}"


def encode_ntp_bytes(
    capsule: HolographicThoughtCapsule,
    quantize_fp16: bool = True,
    *,
    bits: Optional[int] = None,
    compress: bool = False,
    polarity: int = 1,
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
    framed = _encode_frame(capsule, quantize_fp16, bits=bits, polarity=polarity)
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


def normalize_ntp_bytes(
    data, *, compress: bool = False
) -> bytes:
    """Validate raw/zlib NTP1 bytes and return a raw or zlib frame.

    The quantization metadata and payload bytes are preserved exactly (no
    re-quantization); only the raw-vs-zlib container is normalized. ``data``
    may be raw NTP1 frame bytes or zlib-compressed frame bytes (auto-detected).
    """
    if type(compress) is not bool:
        raise ValueError("compress must be a bool")
    # decode_ntp_bytes validates magic, metadata, vector length, and CRC.
    decode_ntp_bytes(data)
    raw = bytes(data)
    if raw[:4] != NTP_MAGIC:
        raw = decompress_frame(raw, max_bytes=_MAX_FRAME_BYTES)
    return zlib.compress(raw, level=6) if compress else raw


def ntp_bytes_to_uri(data) -> str:
    """Convert raw or zlib NTP1 bytes to an ``ntp1://`` URI without re-encoding.

    Validates the frame and preserves quantization metadata/vector payload
    exactly; a raw frame is zlib-compressed into the URI container, while an
    already zlib-compressed frame is used as-is.
    """
    decode_ntp_bytes(data)
    raw = bytes(data)
    compressed = raw if raw[:4] != NTP_MAGIC else zlib.compress(raw, level=6)
    return "ntp1://" + base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")


def encode_diversity_frames(
    capsule: HolographicThoughtCapsule,
    copies: int = 3,
    *,
    bits: object = "g3",
    compress: bool = True,
    alternate_polarity: bool = False,
) -> List[bytes]:
    """Encode ``copies`` independent NTP1 frames for diversity.

    Each returned frame is a complete, independently decodable NTP1 (or
    zlib-compressed NTP1) frame; transmit each copy over a separate channel
    use. ``bits="g3"`` with ``compress=True`` is the flagship compact
    repetition-diversity setting (lossless zlib compression of each frame, no
    shared-header assumption). With ``alternate_polarity=True`` odd-indexed
    copies encode the negated capsule vector with metadata ``"pol": -1``;
    ``decode_ntp_bytes`` / ``decode_diversity_frames`` apply the recorded sign
    back so decoded capsules align to the original vector, while common-mode
    additive channel noise cancels when alternating copies are averaged (for
    even copy counts; odd counts leave 1/copies residual). ``copies`` must be
    an integer in [1, 64].
    """
    if type(copies) is not int or not 1 <= copies <= 64:
        raise ValueError("copies must be an integer in [1, 64]")
    if type(compress) is not bool:
        raise ValueError("compress must be a bool")
    if type(alternate_polarity) is not bool:
        raise ValueError("alternate_polarity must be a bool")
    if not alternate_polarity or copies == 1:
        frame = encode_ntp_bytes(capsule, bits=bits, compress=compress)
        return [frame for _ in range(copies)]
    positive = encode_ntp_bytes(capsule, bits=bits, compress=compress)
    negative = encode_ntp_bytes(
        capsule, bits=bits, compress=compress, polarity=-1
    )
    return [negative if idx % 2 else positive for idx in range(copies)]


def decode_diversity_frames(
    frames,
) -> List[Tuple[HolographicThoughtCapsule, dict]]:
    """Decode a nonempty list/tuple of 1-64 NTP1/compressed frames.

    Returns ``[(capsule, metadata), ...]`` in input order; CRC/format/zlib
    checks apply per frame via ``decode_ntp_bytes``.
    """
    if not isinstance(frames, (list, tuple)) or not 1 <= len(frames) <= 64:
        raise ValueError("frames must be a list or tuple of 1-64 frames")
    return [decode_ntp_bytes(frame) for frame in frames]
