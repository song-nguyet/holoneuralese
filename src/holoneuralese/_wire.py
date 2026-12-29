"""Shared size limits and framing helpers for local capsule codecs."""

import base64
import binascii
import re
import zlib

MAX_VECTOR_DIM = 65536

_BASE64URL = re.compile(r"[A-Za-z0-9_-]+={0,2}", re.ASCII)


def validate_dimension(dim: int) -> int:
    if type(dim) is not int or not 4 <= dim <= MAX_VECTOR_DIM or dim % 2:
        raise ValueError(f"Vector dimension must be even and in [4, {MAX_VECTOR_DIM}]")
    return dim


def decode_base64url(text: str, *, max_bytes: int) -> bytes:
    if len(text) > 4 * ((max_bytes + 2) // 3):
        raise ValueError("Encoded payload exceeds size limit")
    if not _BASE64URL.fullmatch(text):
        raise ValueError("Invalid Base64URL payload")
    if text.endswith("=") and len(text) % 4:
        raise ValueError("Invalid Base64URL padding")
    try:
        data = base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid Base64URL payload") from exc
    if len(data) > max_bytes:
        raise ValueError("Decoded payload exceeds size limit")
    return data


def decompress_frame(data: bytes, *, max_bytes: int) -> bytes:
    """Decode exactly one complete zlib stream within an explicit output budget."""
    stream = zlib.decompressobj()
    try:
        result = stream.decompress(data, max_bytes + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed payload") from exc
    if len(result) > max_bytes or stream.unconsumed_tail:
        raise ValueError("Decompressed payload exceeds size limit")
    if not stream.eof or stream.unused_data:
        raise ValueError("Expected exactly one complete compressed frame")
    return result
