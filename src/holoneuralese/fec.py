"""Systematic Reed-Solomon erasure coding over GF(256) for NTP1 frames.

Packet erasure is a different channel from additive vector noise: if a whole
NTP1 frame is lost, repetition and adaptive decoding cannot recover it. This
module splits arbitrary bytes (for example ``encode_ntp_bytes`` output) into
``k`` data shards plus ``m`` parity shards over GF(256) with primitive
polynomial 0x11D. Any ``k`` of the ``k + m`` shards reconstruct the original
bytes exactly; fewer than ``k`` shards raise ``ValueError``.

The API is deliberately self-contained and dependency-light:

- ``encode_fec_shards(data, data_shards=8, parity_shards=4,
  shard_size=None) -> FecShardSet``
- ``FecShardSet.decode(available)`` where ``available`` is a sequence of
  ``k+m`` bytes/None slots or a ``{index: bytes}`` mapping.
- ``encode_ntp_fec_shards(capsule, ...)`` and
  ``decode_ntp_fec_shards(shard_set, available)`` wrap raw NTP1 frames and
  keep their CRC32 check.

``FecShardSet.packetize()`` adds self-describing ``NTF1`` packet framing
(magic, k/m/index, original length, original-data CRC32, shard, packet CRC32;
19 B overhead per shard) and ``packetize_grouped(G)`` adds ``NTG1`` packets
carrying G contiguous shards (20 B per packet); ``decode_fec_packets`` /
``decode_ntp_fec_packets`` recover from any ``>= k`` shards in either format
with optional ``ignore_corrupt=True`` to discard CRC-failed packets as
erasures. CRC32 detects accidental corruption (including shard mixing) but is
not authentication; use AEAD transport if confidentiality/authenticity is
needed.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
import struct
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union
import zlib

import numpy as np

_PACKET_MAGIC = b"NTF1"
# magic(4) + k(1) + m(1) + index(1) + original_len(4) + data_crc32(4)
_PACKET_HEADER_BYTES = 15
_GROUP_MAGIC = b"NTG1"
# magic(4) + k(1) + m(1) + start_index(1) + count(1) + original_len(4) + data_crc32(4)
_GROUP_HEADER_BYTES = 16
_PACKET_CRC_BYTES = 4


def _build_gf_tables():
    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    mul = np.zeros((256, 256), dtype=np.uint8)
    for a in range(1, 256):
        la = log[a]
        row = mul[a]
        for b in range(1, 256):
            row[b] = exp[la + log[b]]
    return exp, log, mul


_EXP, _LOG, _MUL = _build_gf_tables()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("zero has no inverse in GF(256)")
    return _EXP[255 - _LOG[a]]


def _gf_pow(a: int, power: int) -> int:
    if power == 0:
        return 1
    if a == 0:
        return 0
    return _EXP[(_LOG[a] * power) % 255]


def _gf_mat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication over GF(256) for byte arrays.

    Loops over the inner dimension ``t`` and broadcasts each coefficient
    column/row product across the whole output matrix, reducing Python loop
    overhead from ``rows * inner`` to ``inner`` iterations versus a
    row/t-inner reference implementation.
    """
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("GF matrix shapes are incompatible")
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.uint8)
    for t in range(a.shape[1]):
        col = a[:, t]
        row = b[t]
        if not col.any() or not row.any():
            continue
        out ^= _MUL[col[:, None], row[None, :]]
    return out


def _gf_invert_matrix(matrix: np.ndarray) -> np.ndarray:
    """Invert a nonsingular square GF(256) matrix."""
    a = np.asarray(matrix, dtype=np.uint8)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError("matrix must be nonempty square")
    n = a.shape[0]
    aug = np.zeros((n, 2 * n), dtype=np.uint8)
    aug[:, :n] = a
    aug[:, n:] = np.eye(n, dtype=np.uint8)
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if aug[row, col] != 0:
                pivot = row
                break
        if pivot is None:
            raise ValueError("matrix is singular over GF(256)")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        inv = _gf_inv(int(aug[col, col]))
        aug[col] = _MUL[inv][aug[col]]
        for row in range(n):
            if row != col:
                factor = int(aug[row, col])
                if factor:
                    aug[row] ^= _MUL[factor][aug[col]]
    return aug[:, n:].copy()


_GEN_CACHE_MAX = 128


class _GeneratorCacheProxy(dict):
    def __len__(self):
        return _cached_generator_matrix.cache_info().currsize

    def clear(self):
        _cached_generator_matrix.cache_clear()


_GEN_CACHE = _GeneratorCacheProxy()


@lru_cache(maxsize=_GEN_CACHE_MAX)
def _cached_generator_matrix(data_shards: int, parity_shards: int) -> np.ndarray:
    n = data_shards + parity_shards
    if n > 255:
        raise ValueError("data_shards + parity_shards must be <= 255")
    # Vandermonde evaluation at x = 1..n, systematic-normalized so the first
    # k rows are the identity (data shards are transmitted unchanged).
    x = np.arange(1, n + 1, dtype=np.int64)
    v = np.empty((n, data_shards), dtype=np.uint8)
    for i in range(n):
        for j in range(data_shards):
            v[i, j] = _gf_pow(int(x[i]), j)
    top = v[:data_shards]
    top_inv = _gf_invert_matrix(top)
    gen = _gf_mat_mul(v, top_inv)
    gen.flags.writeable = False
    return gen


def _generator_matrix(data_shards: int, parity_shards: int) -> np.ndarray:
    return _cached_generator_matrix(data_shards, parity_shards).copy()


@lru_cache(maxsize=128)
def _selected_inverse(
    data_shards: int, parity_shards: int, indices: Tuple[int, ...]
) -> np.ndarray:
    """Return a cached, read-only inverse of the selected generator rows."""
    gen = _generator_matrix(data_shards, parity_shards)
    inv = _gf_invert_matrix(gen[list(indices)])
    inv.flags.writeable = False
    return inv


def _reconstruct_bytes(
    data_shards: int,
    parity_shards: int,
    original_length: int,
    shard_size: int,
    entries: Dict[int, bytes],
) -> bytes:
    """Reconstruct bytes from validated ``{index: shard}`` entries."""
    if len(entries) < data_shards:
        raise ValueError(
            f"need at least {data_shards} shards, got {len(entries)}"
        )
    indices = tuple(sorted(entries)[:data_shards])
    if indices == tuple(range(data_shards)):
        # Systematic code: the first k shards are the original data shards.
        raw = b"".join(entries[idx] for idx in indices)
        return raw[:original_length]
    inv = _selected_inverse(data_shards, parity_shards, indices)
    vectors = np.vstack([
        np.frombuffer(entries[idx], dtype=np.uint8)
        for idx in indices
    ])
    data_vectors = _gf_mat_mul(inv, vectors)
    raw = data_vectors.reshape(-1).tobytes()
    return raw[:original_length]


@dataclass(frozen=True)
class FecShardSet:
    """Encoded systematic Reed-Solomon shard set (data then parity shards)."""

    data_shards: int
    parity_shards: int
    original_length: int
    shard_size: int
    shards: Tuple[bytes, ...]
    data_crc32: Optional[int] = None

    def __post_init__(self):
        k = self.data_shards
        m = self.parity_shards
        if type(k) is not int or type(m) is not int or not 1 <= k <= 254 or not 1 <= m <= 254:
            raise ValueError("data_shards and parity_shards must be integers in [1, 254]")
        if k + m > 255:
            raise ValueError("data_shards + parity_shards must be <= 255")
        if type(self.original_length) is not int or not 0 <= self.original_length <= 0xFFFFFFFF:
            raise ValueError("invalid original_length")
        if type(self.shard_size) is not int or not 1 <= self.shard_size <= 1_000_000:
            raise ValueError("invalid shard_size")
        if self.original_length > k * self.shard_size:
            raise ValueError("original_length exceeds capacity of data shards")
        if not isinstance(self.shards, tuple) or len(self.shards) != k + m:
            raise ValueError("shards must be a tuple of k + m entries")
        if any(not isinstance(s, (bytes, bytearray, memoryview)) for s in self.shards):
            raise ValueError("shards must be bytes-like")
        if any(len(s) != self.shard_size for s in self.shards):
            raise ValueError("shard length mismatch")
        if self.data_crc32 is not None and (
            type(self.data_crc32) is not int
            or not 0 <= self.data_crc32 <= 0xFFFFFFFF
        ):
            raise ValueError("invalid data_crc32")

    @property
    def total_shards(self) -> int:
        return self.data_shards + self.parity_shards

    @property
    def erasure_tolerance(self) -> int:
        return self.parity_shards

    def decode(self, available: Union[Sequence[Optional[bytes]], Mapping[int, bytes]]) -> bytes:
        """Reconstruct original bytes from any >= data_shards available shards.

        ``available`` may be a sequence of exactly ``k + m`` entries
        (``bytes``/``None``) or a mapping ``{shard_index: bytes}``. Extra
        available shards are ignored after selecting the first ``k`` valid
        sorted indices. The recovered bytes are trimmed to
        ``original_length``.
        """
        k = self.data_shards
        n = self.total_shards
        if isinstance(available, Mapping):
            entries: Dict[int, bytes] = {}
            for raw_idx, raw_shard in available.items():
                if type(raw_idx) is not int or not 0 <= raw_idx < n:
                    raise ValueError("invalid shard index")
                if not isinstance(raw_shard, (bytes, bytearray, memoryview)):
                    raise ValueError("shard must be bytes-like")
                shard = bytes(raw_shard)
                if len(shard) != self.shard_size:
                    raise ValueError("shard length mismatch")
                entries[raw_idx] = shard
        elif isinstance(available, (list, tuple)):
            if len(available) != n:
                raise ValueError("available sequence must have k+m entries")
            entries = {}
            for idx, raw_shard in enumerate(available):
                if raw_shard is None:
                    continue
                if not isinstance(raw_shard, (bytes, bytearray, memoryview)):
                    raise ValueError("shard must be bytes-like or None")
                shard = bytes(raw_shard)
                if len(shard) != self.shard_size:
                    raise ValueError("shard length mismatch")
                entries[idx] = shard
        else:
            raise ValueError("available must be a sequence or mapping")
        result = _reconstruct_bytes(
            k, self.parity_shards, self.original_length,
            self.shard_size, entries,
        )
        if self.data_crc32 is not None and zlib.crc32(result) != self.data_crc32:
            raise ValueError("FEC reconstructed data CRC32 check failed")
        return result

    def packetize(self) -> List[bytes]:
        """Return self-describing packets (header + shard + CRC32 each).

        Packet layout: magic ``NTF1`` (4 B), k (1 B), m (1 B), shard index
        (1 B), original length (uint32 little-endian), original-data CRC32
        (uint32 little-endian), shard payload, packet CRC32 of all preceding
        bytes (4 B). Overhead is 19 bytes per packet. The original-data CRC
        detects cross-message shard mixing even when k/m/length/shard-size
        metadata match.
        """
        if self.original_length > 0xFFFFFFFF:
            raise ValueError("original_length exceeds uint32")
        if not (self.data_shards <= 255 and self.parity_shards <= 255):
            raise ValueError("k and m must fit one byte")
        if self.data_crc32 is None:
            data_crc = zlib.crc32(self.decode(self.shards))
        else:
            data_crc = int(self.data_crc32)
        packets = []
        for idx, shard in enumerate(self.shards):
            header = (
                _PACKET_MAGIC
                + bytes([self.data_shards, self.parity_shards, idx])
                + struct.pack("<II", self.original_length, data_crc)
            )
            body = header + shard
            packets.append(body + struct.pack("<I", zlib.crc32(body)))
        return packets

    def packetize_grouped(self, shards_per_packet: int = 2) -> List[bytes]:
        """Return ``NTG1`` packets carrying ``shards_per_packet`` shards each.

        Header layout: magic ``NTG1`` (4 B), k (1 B), m (1 B), start index
        (1 B), shard count (1 B), original length (uint32 LE), original-data
        CRC32 (uint32 LE), then ``count`` contiguous shards, then packet CRC32
        (4 B). Overhead is 20 bytes per packet (amortized ``20/count`` per
        shard versus 19 B per shard for individual ``NTF1`` packets). Losing a
        grouped packet erases all of its shards, so erasure tolerance is in
        whole packets (``floor(m / shards_per_packet)`` when groups are full);
        ``decode_fec_packets`` accepts ``NTF1`` and ``NTG1`` packets (not mixed
        metadata across messages).
        """
        if self.original_length > 0xFFFFFFFF:
            raise ValueError("original_length exceeds uint32")
        if not (self.data_shards <= 255 and self.parity_shards <= 255):
            raise ValueError("k and m must fit one byte")
        if type(shards_per_packet) is not int or not 1 <= shards_per_packet <= 255:
            raise ValueError("shards_per_packet must be an integer in [1, 255]")
        if self.data_crc32 is None:
            data_crc = zlib.crc32(self.decode(self.shards))
        else:
            data_crc = int(self.data_crc32)
        packets = []
        for start in range(0, self.total_shards, shards_per_packet):
            batch = self.shards[start:start + shards_per_packet]
            header = (
                _GROUP_MAGIC
                + bytes([self.data_shards, self.parity_shards, start, len(batch)])
                + struct.pack("<II", self.original_length, data_crc)
            )
            body = header + b"".join(batch)
            packets.append(body + struct.pack("<I", zlib.crc32(body)))
        return packets


def _parse_fec_packet(raw):
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError("packet must be bytes-like")
    packet = bytes(raw)
    if len(packet) < _PACKET_HEADER_BYTES + _PACKET_CRC_BYTES + 1:
        raise ValueError("truncated FEC packet")
    body, crc_bytes = packet[:-_PACKET_CRC_BYTES], packet[-_PACKET_CRC_BYTES:]
    if struct.unpack("<I", crc_bytes)[0] != zlib.crc32(body):
        raise ValueError("FEC packet CRC32 check failed")
    magic = body[:4]
    if magic == _PACKET_MAGIC:
        k = int(body[4])
        m = int(body[5])
        idx = int(body[6])
        original_length, data_crc = struct.unpack("<II", body[7:15])
        shard = body[15:]
        if k < 1 or m < 1 or k + m > 255 or idx >= k + m:
            raise ValueError("invalid FEC packet header")
        if len(shard) > 1_000_000 or original_length > k * len(shard):
            raise ValueError("invalid FEC packet bounds")
        return k, m, [(idx, shard)], original_length, data_crc
    if magic != _GROUP_MAGIC:
        raise ValueError("invalid FEC packet magic")
    if len(body) < _GROUP_HEADER_BYTES + 1:
        raise ValueError("truncated FEC group packet")
    k = int(body[4])
    m = int(body[5])
    start = int(body[6])
    count = int(body[7])
    original_length, data_crc = struct.unpack("<II", body[8:16])
    if (k < 1 or m < 1 or k + m > 255 or count < 1
            or start + count > k + m):
        raise ValueError("invalid FEC group packet header")
    payload = body[16:]
    if len(payload) % count:
        raise ValueError("invalid FEC group payload length")
    shard_size = len(payload) // count
    if shard_size < 1 or shard_size > 1_000_000 or original_length > k * shard_size:
        raise ValueError("invalid FEC group shard size")
    items = [
        (start + j, payload[j * shard_size:(j + 1) * shard_size])
        for j in range(count)
    ]
    return k, m, items, original_length, data_crc


def decode_fec_packets(packets, *, ignore_corrupt: bool = False) -> bytes:
    """Decode self-describing FEC packets (any >= data_shards shards).

    Accepts individual ``NTF1`` packets and/or grouped ``NTG1`` packets (one
    group carries several contiguous shards and 20 B framing per packet).
    Validates per-packet magic, length, CRC32, shard index, and consistent
    k/m/original-length/shard-size/original-data-CRC metadata across packets,
    then verifies the CRC32 of reconstructed bytes. Duplicate indices,
    malformed packets, inconsistent/mixed messages, and CRC failures raise
    ``ValueError``.

    With ``ignore_corrupt=True``, packets that fail basic packet parsing/CRC/
    magic/header checks are treated as erased and skipped (as a receiver
    would discard a CRC-failed packet); all shards of a skipped grouped packet
    are lost. Metadata consistency and duplicate index checks still raise, and
    at least ``k`` valid shards are required. This is accidental-corruption
    erasure handling, not authentication: attackers who can forge valid CRCs
    are not prevented by it.
    """
    if type(ignore_corrupt) is not bool:
        raise ValueError("ignore_corrupt must be a bool")
    if not isinstance(packets, (list, tuple)) or not 1 <= len(packets) <= 255:
        raise ValueError("packets must be a list or tuple of 1-255 packets")
    entries: Dict[int, bytes] = {}
    meta = None
    for raw in packets:
        try:
            k, m, items, original_length, data_crc = _parse_fec_packet(raw)
        except ValueError:
            if ignore_corrupt:
                continue
            raise
        for idx, shard in items:
            current = (k, m, original_length, len(shard), data_crc)
            if meta is not None and current != meta:
                raise ValueError("inconsistent FEC packet metadata")
            meta = current
            if idx in entries:
                raise ValueError("duplicate FEC shard index")
            entries[idx] = shard
    if meta is None:
        raise ValueError("no valid FEC packets")
    k, m, original_length, shard_size, data_crc = meta
    indices = sorted(entries)
    if len(indices) == k:
        subsets = [tuple(indices)]
    elif len(indices) > k:
        # Try the first k sorted shards, then bounded alternatives when a
        # spare shard exists (e.g. one forged CRC-valid shard poisoned the
        # default subset, or a stale/corrupt shard slipped through).
        first = tuple(indices[:k])
        subsets = [first]
        if len(indices) > k:
            subsets.extend(
                tuple(indices[:i] + indices[i + 1:k + 1])
                for i in range(k - 1, -1, -1)
            )
        subsets = subsets[:min(len(subsets), 64)]
    else:
        raise ValueError(f"need at least {k} shards, got {len(indices)}")
    last_error = None
    for subset in subsets:
        subset_entries = {idx: entries[idx] for idx in subset}
        try:
            result = _reconstruct_bytes(
                k, m, original_length, shard_size, subset_entries
            )
        except ValueError as exc:
            last_error = exc
            continue
        if zlib.crc32(result) != data_crc:
            last_error = ValueError("FEC reconstructed data CRC32 check failed")
            continue
        return result
    if last_error is not None:
        raise last_error
    raise ValueError("FEC reconstructed data CRC32 check failed")


def inspect_fec_packets(packets, *, ignore_corrupt: bool = False) -> dict:
    """Inspect self-describing FEC packets without reconstructing the payload.

    Validates per-packet framing/CRC/header and metadata consistency exactly
    like ``decode_fec_packets``, but does not run Reed-Solomon reconstruction
    or verify the reconstructed-data CRC. Returns metadata, format
    (``NTF1``/``NTG1``/``mixed``), available/missing shard indices, corrupt
    packet count when ``ignore_corrupt=True``, and whether enough shards are
    present (``recoverable``). Metadata mismatch and duplicate indices still
    raise even with ``ignore_corrupt=True``.
    """
    if type(ignore_corrupt) is not bool:
        raise ValueError("ignore_corrupt must be a bool")
    if not isinstance(packets, (list, tuple)) or not 1 <= len(packets) <= 255:
        raise ValueError("packets must be a list or tuple of 1-255 packets")
    entries: Dict[int, bytes] = {}
    meta = None
    formats = set()
    corrupt = 0
    valid_packets = 0
    for raw in packets:
        try:
            k, m, items, original_length, data_crc = _parse_fec_packet(raw)
        except ValueError:
            if ignore_corrupt:
                corrupt += 1
                continue
            raise
        magic = bytes(raw)[:4]
        formats.add("NTF1" if magic == _PACKET_MAGIC else "NTG1")
        valid_packets += 1
        for idx, shard in items:
            current = (k, m, original_length, len(shard), data_crc)
            if meta is not None and current != meta:
                raise ValueError("inconsistent FEC packet metadata")
            meta = current
            if idx in entries:
                raise ValueError("duplicate FEC shard index")
            entries[idx] = shard
    if meta is None:
        raise ValueError("no valid FEC packets")
    k, m, original_length, shard_size, data_crc = meta
    available = sorted(entries)
    missing = [idx for idx in range(k + m) if idx not in entries]
    packet_format = (
        next(iter(formats)) if len(formats) == 1 else "mixed"
    )
    return {
        "data_shards": k,
        "parity_shards": m,
        "total_shards": k + m,
        "original_length": original_length,
        "shard_size": shard_size,
        "data_crc32": data_crc,
        "packet_format": packet_format,
        "input_packets": len(packets),
        "valid_packets": valid_packets,
        "corrupt_packets": corrupt,
        "available_shards": available,
        "missing_shards": missing,
        "available_shard_count": len(available),
        "recoverable": len(available) >= k,
        "minimum_more_shards": max(0, k - len(available)),
        "erasure_tolerance_shards": m,
    }


def erasure_recovery_probability(
    data_shards: int,
    parity_shards: int,
    erasure_probability: float,
) -> float:
    """Exact probability that any >= data_shards of k+m survive independent erasures.

    Models independent packet/shard erasures: each of ``k + m`` units is
    erased with probability ``erasure_probability``; recovery succeeds when
    at least ``k`` units survive. Validates ``k,m >= 1``, ``k+m <= 255`` and
    finite probability in ``[0, 1]``.
    """
    if type(data_shards) is not int or not 1 <= data_shards <= 254:
        raise ValueError("data_shards must be an integer in [1, 254]")
    if type(parity_shards) is not int or not 1 <= parity_shards <= 254:
        raise ValueError("parity_shards must be an integer in [1, 254]")
    if data_shards + parity_shards > 255:
        raise ValueError("data_shards + parity_shards must be <= 255")
    if (
        isinstance(erasure_probability, bool)
        or not isinstance(erasure_probability, (int, float))
    ):
        raise ValueError("erasure_probability must be finite and in [0, 1]")
    try:
        p = float(erasure_probability)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("erasure_probability must be finite and in [0, 1]") from None
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("erasure_probability must be finite and in [0, 1]")
    k = data_shards
    n = data_shards + parity_shards
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0
    return float(
        sum(
            math.comb(n, j) * ((1.0 - p) ** j) * (p ** (n - j))
            for j in range(k, n + 1)
        )
    )


def plan_fec_options(
    frame_bytes: int,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    group_sizes=(1, 2, 4, 8),
    mean_packet_loss: float = 0.0,
    mean_burst_length: float = 1.0,
    max_packet_bytes: Optional[int] = None,
    min_burst_success: Optional[float] = None,
) -> dict:
    """Compare FEC packetization options by bytes and erasure/burst success.

    Computes exact NTF1/NTG1 framed bytes, packet counts, erasure tolerance,
    independent binomial recovery probability and exact two-state burst-loss
    recovery probability for each group size that divides both ``data_shards``
    and ``parity_shards``. Optional ``max_packet_bytes``/``min_burst_success``
    mark per-option fit/meet fields and, when any constraint is given, choose
    ``recommended_group_size`` as the eligible option with smallest total bytes
    (ties: higher burst success, smaller group). Without constraints it returns
    candidates without declaring a winner.
    """
    if type(frame_bytes) is not int or not 1 <= frame_bytes <= 10_000_000:
        raise ValueError("frame_bytes must be an integer in [1, 10,000,000]")
    if type(data_shards) is not int or not 1 <= data_shards <= 254:
        raise ValueError("data_shards must be an integer in [1, 254]")
    if type(parity_shards) is not int or not 1 <= parity_shards <= 254:
        raise ValueError("parity_shards must be an integer in [1, 254]")
    if data_shards + parity_shards > 255:
        raise ValueError("data_shards + parity_shards must be <= 255")
    if not isinstance(group_sizes, (list, tuple)) or not group_sizes:
        raise ValueError("group_sizes must be a nonempty list or tuple")
    if len(group_sizes) > 255:
        raise ValueError("group_sizes has too many entries")
    for g in group_sizes:
        if type(g) is not int or not 1 <= g <= 255:
            raise ValueError("group_sizes entries must be integers in [1, 255]")
    if max_packet_bytes is not None and (
        type(max_packet_bytes) is not int or max_packet_bytes < 1
    ):
        raise ValueError("max_packet_bytes must be a positive integer or None")
    min_burst_value = None
    if min_burst_success is not None:
        if (
            isinstance(min_burst_success, bool)
            or not isinstance(min_burst_success, (int, float))
        ):
            raise ValueError("min_burst_success must be finite in [0, 1] or None")
        try:
            min_burst_value = float(min_burst_success)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                "min_burst_success must be finite in [0, 1] or None"
            ) from None
        if not math.isfinite(min_burst_value) or not 0.0 <= min_burst_value <= 1.0:
            raise ValueError("min_burst_success must be finite in [0, 1] or None")
    # Validate loss/burst parameters through the exact helper.
    burst_loss_success_probability(
        1, 0, mean_packet_loss, mean_burst_length
    )
    p = float(mean_packet_loss)
    burst_len = float(mean_burst_length)
    k, m = data_shards, parity_shards
    shard_size = (frame_bytes + k - 1) // k
    if shard_size > 1_000_000:
        raise ValueError("shard_size exceeds 1,000,000 bytes")
    options = []
    for g in sorted(set(group_sizes)):
        if k % g or m % g:
            continue
        packets = (k + m) // g
        tolerance = m // g
        if g == 1:
            packet_format = "NTF1"
            packet_bytes = shard_size + 19
            total_bytes = (k + m) * packet_bytes
        else:
            packet_format = "NTG1"
            packet_bytes = 20 + g * shard_size
            total_bytes = packets * packet_bytes
        independent = erasure_recovery_probability(k // g, m // g, p)
        burst = burst_loss_success_probability(
            packets, tolerance, p, burst_len
        )
        fits_packet = (
            None if max_packet_bytes is None
            else packet_bytes <= max_packet_bytes
        )
        meets_burst = (
            None if min_burst_value is None
            else burst >= min_burst_value - 1e-15
        )
        options.append(
            {
                "group_size": g,
                "packet_format": packet_format,
                "packet_count": packets,
                "packet_bytes": packet_bytes,
                "shard_size": shard_size,
                "total_bytes": total_bytes,
                "erasure_tolerance_packets": tolerance,
                "erasure_tolerance_shards": m,
                "independent_success_probability": round(independent, 5),
                "burst_success_probability": round(burst, 5),
                "burst_vs_independent_pp": round(
                    100.0 * (burst - independent), 2
                ),
                "fits_max_packet_bytes": fits_packet,
                "meets_min_burst_success": meets_burst,
            }
        )
    if not options:
        raise ValueError(
            "no group_size divides both data_shards and parity_shards"
        )
    constrained = max_packet_bytes is not None or min_burst_success is not None
    eligible = [
        option for option in options
        if (option["fits_max_packet_bytes"] is not False)
        and (option["meets_min_burst_success"] is not False)
    ]
    recommended = None
    if constrained and eligible:
        chosen = min(
            eligible,
            key=lambda item: (
                item["total_bytes"],
                -item["burst_success_probability"],
                item["group_size"],
            ),
        )
        recommended = chosen["group_size"]
    return {
        "frame_bytes": frame_bytes,
        "data_shards": k,
        "parity_shards": m,
        "total_shards": k + m,
        "shard_size": shard_size,
        "mean_packet_loss": p,
        "mean_burst_length": burst_len,
        "max_packet_bytes": max_packet_bytes,
        "min_burst_success": min_burst_value,
        "eligible_option_count": len(eligible),
        "recommended_group_size": recommended,
        "options": options,
    }


def plan_capsule_fec_options(
    capsule,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    bits=None,
    compress: bool = False,
    group_sizes=(1, 2, 4, 8),
    mean_packet_loss: float = 0.0,
    mean_burst_length: float = 1.0,
    max_packet_bytes: Optional[int] = None,
    min_burst_success: Optional[float] = None,
) -> dict:
    """Serialize a capsule and run ``plan_fec_options`` on its frame bytes."""
    from .capsule import encode_ntp_bytes

    frame = encode_ntp_bytes(capsule, bits=bits, compress=compress)
    plan = plan_fec_options(
        len(frame), data_shards, parity_shards,
        group_sizes=group_sizes,
        mean_packet_loss=mean_packet_loss,
        mean_burst_length=mean_burst_length,
        max_packet_bytes=max_packet_bytes,
        min_burst_success=min_burst_success,
    )
    if bits is None:
        quantization = "f16"
    elif bits in ("g4", "g3"):
        quantization = bits
    else:
        quantization = f"i{bits}"
    plan.update({
        "dim": capsule.dim,
        "roles": list(capsule.manifest_roles),
        "quantization": quantization,
        "compress": bool(compress),
    })
    return plan


def burst_loss_success_probability(
    packets: int,
    tolerance: int,
    mean_loss: float,
    mean_burst_length: float,
) -> float:
    """Exact two-state Gilbert-Elliott burst-loss recovery probability.

    Packets form a two-state Markov chain: good state loses nothing, bad state
    loses the packet; stationary bad fraction is ``mean_loss`` and mean
    consecutive bad-state length is ``mean_burst_length`` packets
    (bad->good = 1/L, good->bad = mean_loss*(1/L)/(1-mean_loss)). Recovery
    succeeds when at most ``tolerance`` packets are lost (for grouped shards,
    pass ``floor(m/G)`` tolerance and ``(k+m)/G`` packets). Computed by exact
    dynamic programming, not Monte Carlo.
    """
    if type(packets) is not int or packets < 1:
        raise ValueError("packets must be a positive integer")
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError("tolerance must be a nonnegative integer")
    numeric = {}
    for name, value in (
        ("mean_loss", mean_loss),
        ("mean_burst_length", mean_burst_length),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise ValueError(f"{name} must be finite")
        try:
            numeric[name] = float(value)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(f"{name} must be finite") from None
        if not math.isfinite(numeric[name]):
            raise ValueError(f"{name} must be finite")
    p = numeric["mean_loss"]
    burst_len = numeric["mean_burst_length"]
    if not 0.0 <= p <= 1.0:
        raise ValueError("mean_loss must be in [0, 1]")
    if burst_len < 1.0:
        raise ValueError("mean_burst_length must be >= 1")
    if tolerance >= packets:
        return 1.0
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0
    b = 1.0 / burst_len
    a = (p * b) / (1.0 - p)
    # After the first packet: good with 0 losses, bad with 1 loss.
    good = [0.0] * (tolerance + 1)
    bad = [0.0] * (tolerance + 1)
    good[0] = 1.0 - p
    if tolerance >= 1:
        bad[1] = p
    for _ in range(1, packets):
        new_good = [0.0] * (tolerance + 1)
        new_bad = [0.0] * (tolerance + 1)
        for losses in range(tolerance + 1):
            g = good[losses]
            bprob = bad[losses]
            if g:
                new_good[losses] += g * (1.0 - a)
                if losses + 1 <= tolerance:
                    new_bad[losses + 1] += g * a
            if bprob:
                new_good[losses] += bprob * b
                if losses + 1 <= tolerance:
                    new_bad[losses + 1] += bprob * (1.0 - b)
        good, bad = new_good, new_bad
    return float(min(1.0, max(0.0, sum(good) + sum(bad))))


def encode_fec_shards(
    data: Union[bytes, bytearray, memoryview],
    data_shards: int = 8,
    parity_shards: int = 4,
    shard_size: Optional[int] = None,
) -> FecShardSet:
    """Encode bytes into systematic Reed-Solomon shards.

    ``data_shards`` >= 2? Any k>=1 and m>=1 with k+m<=255 are accepted; k
    and m must be ints. If ``shard_size`` is omitted it is
    ``max(1, ceil(len(data)/k))``. Data is zero-padded to k*shard_size before
    parity generation; ``original_length`` trims it on decode.
    """
    if type(data_shards) is not int or not 1 <= data_shards <= 254:
        raise ValueError("data_shards must be an integer in [1, 254]")
    if type(parity_shards) is not int or not 1 <= parity_shards <= 254:
        raise ValueError("parity_shards must be an integer in [1, 254]")
    if data_shards + parity_shards > 255:
        raise ValueError("data_shards + parity_shards must be <= 255")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("data must be bytes-like")
    raw = bytes(data)
    if shard_size is None:
        shard_size = max(1, (len(raw) + data_shards - 1) // data_shards)
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("shard_size must be a positive integer")
    if shard_size > 1_000_000:
        raise ValueError("shard_size exceeds 1,000,000 bytes")
    if data_shards * shard_size < len(raw):
        raise ValueError("shard_size too small for data at data_shards")
    padded = raw + b"\x00" * (data_shards * shard_size - len(raw))
    data_vecs = np.frombuffer(padded, dtype=np.uint8).reshape(
        data_shards, shard_size
    ).copy()
    gen = _generator_matrix(data_shards, parity_shards)
    parity_coeff = gen[data_shards:]
    parity_vecs = _gf_mat_mul(parity_coeff, data_vecs)
    shards = tuple(
        [data_vecs[i].tobytes() for i in range(data_shards)]
        + [parity_vecs[i].tobytes() for i in range(parity_shards)]
    )
    return FecShardSet(
        data_shards=data_shards,
        parity_shards=parity_shards,
        original_length=len(raw),
        shard_size=shard_size,
        shards=shards,
        data_crc32=int(zlib.crc32(raw)),
    )


def encode_ntp_fec_shards(
    capsule,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    bits: Optional[object] = None,
    compress: bool = False,
    shard_size: Optional[int] = None,
) -> FecShardSet:
    """Serialize a capsule to NTP1 frame bytes and encode FEC shards."""
    from .capsule import encode_ntp_bytes

    frame = encode_ntp_bytes(capsule, bits=bits, compress=compress)
    return encode_fec_shards(
        frame, data_shards, parity_shards, shard_size=shard_size
    )


def decode_ntp_fec_shards(shard_set: FecShardSet, available):
    """Decode available FEC shards back into ``(capsule, metadata)`` via NTP1."""
    from .capsule import decode_ntp_bytes

    if not isinstance(shard_set, FecShardSet):
        raise ValueError("shard_set must be a FecShardSet")
    frame = shard_set.decode(available)
    return decode_ntp_bytes(frame)


def encode_ntp_fec_packets(
    capsule,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    bits: Optional[object] = None,
    compress: bool = False,
    shard_size: Optional[int] = None,
    shards_per_packet: int = 1,
) -> List[bytes]:
    """Serialize a capsule and return self-describing FEC shard packets."""
    if type(shards_per_packet) is not int or not 1 <= shards_per_packet <= 255:
        raise ValueError("shards_per_packet must be an integer in [1, 255]")
    shards = encode_ntp_fec_shards(
        capsule, data_shards, parity_shards,
        bits=bits, compress=compress, shard_size=shard_size,
    )
    if shards_per_packet == 1:
        return shards.packetize()
    return shards.packetize_grouped(shards_per_packet)


def decode_ntp_fec_packets(packets, *, ignore_corrupt: bool = False):
    """Decode self-describing FEC packets into ``(capsule, metadata)``."""
    from .capsule import decode_ntp_bytes

    return decode_ntp_bytes(
        decode_fec_packets(packets, ignore_corrupt=ignore_corrupt)
    )
