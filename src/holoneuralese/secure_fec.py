"""Authenticated AES-GCM + Reed-Solomon erasure FEC composition.

The AEAD envelope (``AEADTransport``) authenticates/encrypts the complete NTP1
frame bytes before FEC sharding; after any ``>= k`` shards reconstruct the
envelope bytes, AEAD verification happens **before** NTP decoding. Per-shard
CRC32/framing remains accidental-corruption detection for erasure handling and
is not a substitute for AEAD authentication. Replay protection is not added
here: use caller-managed sequence numbers/associated data and a replay window
when needed, and never reuse a nonce with the same key.
"""

from .aead_transport import AEADTransport, ReplayWindow, SqliteReplayWindow
from .capsule import decode_ntp_bytes, encode_ntp_bytes
from .fec import (
    FecShardSet,
    decode_fec_packets,
    encode_fec_shards,
)


def _validate_transport(transport):
    if not isinstance(transport, AEADTransport):
        raise ValueError("transport must be an AEADTransport")
    return transport


def _open_envelope_bytes(raw: bytes, transport, associated_data: bytes) -> bytes:
    try:
        envelope = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("AEAD envelope is not UTF-8") from exc
    return transport.open_bytes(envelope, associated_data=associated_data)


def encode_secure_fec_shards(
    capsule,
    transport,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    bits=None,
    compress: bool = True,
    shard_size=None,
    associated_data: bytes = b"",
    nonce=None,
) -> FecShardSet:
    """AEAD-seal an NTP1 frame, then encode it as systematic RS FEC shards."""
    transport = _validate_transport(transport)
    frame = encode_ntp_bytes(capsule, bits=bits, compress=compress)
    envelope = transport.seal_bytes(
        frame, associated_data=associated_data, nonce=nonce
    )
    return encode_fec_shards(
        envelope.encode("utf-8"),
        data_shards,
        parity_shards,
        shard_size=shard_size,
    )


def decode_secure_fec_shards(
    shard_set: FecShardSet,
    transport,
    available,
    *,
    associated_data: bytes = b"",
):
    """Reconstruct shards, authenticate/decrypt AEAD envelope, then decode NTP1."""
    transport = _validate_transport(transport)
    if not isinstance(shard_set, FecShardSet):
        raise ValueError("shard_set must be a FecShardSet")
    raw = shard_set.decode(available)
    frame = _open_envelope_bytes(raw, transport, associated_data)
    return decode_ntp_bytes(frame)


def _open_sequenced_envelope_bytes(
    raw: bytes, transport, associated_data: bytes
):
    try:
        envelope = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("AEAD envelope is not UTF-8") from exc
    return transport.open_sequenced(
        envelope, _AuthProbeReplayWindow(),
        associated_data=associated_data,
    )


class _AuthProbeReplayWindow(ReplayWindow):
    """Non-mutating replay-window probe used only to authenticate a sequence."""

    def __init__(self):
        super().__init__(window_size=1)

    def accept(self, sequence: int) -> bool:
        return True


def encode_secure_fec_shards_sequenced(
    capsule,
    transport,
    sequence,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    bits=None,
    compress: bool = True,
    shard_size=None,
    associated_data: bytes = b"",
    nonce=None,
) -> FecShardSet:
    """Seal frame with an authenticated sequence number, then RS-shard it."""
    transport = _validate_transport(transport)
    frame = encode_ntp_bytes(capsule, bits=bits, compress=compress)
    envelope = transport.seal_sequenced(
        frame, sequence, associated_data=associated_data, nonce=nonce
    )
    return encode_fec_shards(
        envelope.encode("utf-8"),
        data_shards,
        parity_shards,
        shard_size=shard_size,
    )


def decode_secure_fec_shards_sequenced(
    shard_set: FecShardSet,
    transport,
    replay_window,
    available,
    *,
    associated_data: bytes = b"",
):
    """Reconstruct, authenticate/check replay, decode; returns (cap, meta, sequence)."""
    transport = _validate_transport(transport)
    if not isinstance(shard_set, FecShardSet):
        raise ValueError("shard_set must be a FecShardSet")
    if not isinstance(replay_window, (ReplayWindow, SqliteReplayWindow)):
        raise ValueError("replay_window must be a ReplayWindow or SqliteReplayWindow")
    raw = shard_set.decode(available)
    frame, sequence = _open_sequenced_envelope_bytes(
        raw, transport, associated_data
    )
    cap, meta = decode_ntp_bytes(frame)
    if not replay_window.accept(sequence):
        raise ValueError("replayed or out-of-window AEAD sequence")
    return cap, meta, sequence


def encode_secure_ntp_fec_packets_sequenced(
    capsule,
    transport,
    sequence,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    bits=None,
    compress: bool = True,
    shard_size=None,
    associated_data: bytes = b"",
    nonce=None,
):
    """Return NTF1 packets wrapping a sequence-authenticated AEAD frame."""
    return encode_secure_fec_shards_sequenced(
        capsule, transport, sequence, data_shards, parity_shards,
        bits=bits, compress=compress, shard_size=shard_size,
        associated_data=associated_data, nonce=nonce,
    ).packetize()


def decode_secure_ntp_fec_packets_sequenced(
    packets,
    transport,
    replay_window,
    *,
    ignore_corrupt: bool = False,
    associated_data: bytes = b"",
):
    """Reconstruct packets, verify sequence/replay, decode; returns (cap, meta, seq)."""
    transport = _validate_transport(transport)
    if not isinstance(replay_window, (ReplayWindow, SqliteReplayWindow)):
        raise ValueError("replay_window must be a ReplayWindow or SqliteReplayWindow")
    raw = decode_fec_packets(packets, ignore_corrupt=ignore_corrupt)
    frame, sequence = _open_sequenced_envelope_bytes(
        raw, transport, associated_data
    )
    cap, meta = decode_ntp_bytes(frame)
    if not replay_window.accept(sequence):
        raise ValueError("replayed or out-of-window AEAD sequence")
    return cap, meta, sequence


def encode_secure_ntp_fec_packets(
    capsule,
    transport,
    data_shards: int = 8,
    parity_shards: int = 4,
    *,
    bits=None,
    compress: bool = True,
    shard_size=None,
    associated_data: bytes = b"",
    nonce=None,
):
    """Return self-describing ``NTF1`` packets wrapping an AEAD-sealed frame."""
    return encode_secure_fec_shards(
        capsule, transport, data_shards, parity_shards,
        bits=bits, compress=compress, shard_size=shard_size,
        associated_data=associated_data, nonce=nonce,
    ).packetize()


def decode_secure_ntp_fec_packets(
    packets,
    transport,
    *,
    ignore_corrupt: bool = False,
    associated_data: bytes = b"",
):
    """Reconstruct packets, verify/open AEAD envelope, then decode NTP1."""
    transport = _validate_transport(transport)
    raw = decode_fec_packets(packets, ignore_corrupt=ignore_corrupt)
    frame = _open_envelope_bytes(raw, transport, associated_data)
    return decode_ntp_bytes(frame)
