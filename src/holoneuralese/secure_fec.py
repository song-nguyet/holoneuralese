"""Authenticated AES-GCM + Reed-Solomon erasure FEC composition.

The AEAD envelope (``AEADTransport``) authenticates/encrypts the complete NTP1
frame bytes before FEC sharding; after any ``>= k`` shards reconstruct the
envelope bytes, AEAD verification happens **before** NTP decoding. Per-shard
CRC32/framing remains accidental-corruption detection for erasure handling and
is not a substitute for AEAD authentication. Replay protection is not added
here: use caller-managed sequence numbers/associated data and a replay window
when needed, and never reuse a nonce with the same key.
"""

from .aead_transport import (
    AEADTransport,
    ReplayWindow,
    SqliteReplayWindow,
    _BINARY_MAGIC,
    _BINARY_SEQ_MAGIC,
)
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
    if raw[:4] == _BINARY_MAGIC:
        return transport.open_bytes_binary(
            raw, associated_data=associated_data
        )
    if raw[:4] == _BINARY_SEQ_MAGIC:
        raise ValueError("unexpected sequenced AEAD envelope")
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
    binary_envelope: bool = False,
) -> FecShardSet:
    """AEAD-seal an NTP1 frame, then encode it as systematic RS FEC shards."""
    transport = _validate_transport(transport)
    if type(binary_envelope) is not bool:
        raise ValueError("binary_envelope must be a bool")
    frame = encode_ntp_bytes(capsule, bits=bits, compress=compress)
    if binary_envelope:
        blob = transport.seal_bytes_binary(
            frame, associated_data=associated_data, nonce=nonce
        )
    else:
        blob = transport.seal_bytes(
            frame, associated_data=associated_data, nonce=nonce
        ).encode("utf-8")
    return encode_fec_shards(
        blob,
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
    if raw[:4] == _BINARY_SEQ_MAGIC:
        return transport._open_sequenced_binary_authenticated(
            raw, associated_data=associated_data
        )
    if raw[:4] == _BINARY_MAGIC:
        raise ValueError("expected sequenced AEAD envelope")
    try:
        envelope = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("AEAD envelope is not UTF-8") from exc
    return transport._open_sequenced_authenticated(
        envelope, associated_data=associated_data
    )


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
    binary_envelope: bool = False,
) -> FecShardSet:
    """Seal frame with an authenticated sequence number, then RS-shard it."""
    transport = _validate_transport(transport)
    if type(binary_envelope) is not bool:
        raise ValueError("binary_envelope must be a bool")
    frame = encode_ntp_bytes(capsule, bits=bits, compress=compress)
    if binary_envelope:
        blob = transport.seal_sequenced_binary(
            frame, sequence, associated_data=associated_data, nonce=nonce
        )
    else:
        blob = transport.seal_sequenced(
            frame, sequence, associated_data=associated_data, nonce=nonce
        ).encode("utf-8")
    return encode_fec_shards(
        blob,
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
    binary_envelope: bool = False,
    shards_per_packet: int = 1,
):
    """Return NTF1/NTG1 packets wrapping a sequence-authenticated AEAD frame."""
    if type(shards_per_packet) is not int or not 1 <= shards_per_packet <= 255:
        raise ValueError("shards_per_packet must be an integer in [1, 255]")
    shards = encode_secure_fec_shards_sequenced(
        capsule, transport, sequence, data_shards, parity_shards,
        bits=bits, compress=compress, shard_size=shard_size,
        associated_data=associated_data, nonce=nonce,
        binary_envelope=binary_envelope,
    )
    if shards_per_packet == 1:
        return shards.packetize()
    return shards.packetize_grouped(shards_per_packet)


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
    binary_envelope: bool = False,
    shards_per_packet: int = 1,
):
    """Return self-describing ``NTF1``/``NTG1`` packets wrapping an AEAD-sealed frame."""
    if type(shards_per_packet) is not int or not 1 <= shards_per_packet <= 255:
        raise ValueError("shards_per_packet must be an integer in [1, 255]")
    shards = encode_secure_fec_shards(
        capsule, transport, data_shards, parity_shards,
        bits=bits, compress=compress, shard_size=shard_size,
        associated_data=associated_data, nonce=nonce,
        binary_envelope=binary_envelope,
    )
    if shards_per_packet == 1:
        return shards.packetize()
    return shards.packetize_grouped(shards_per_packet)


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
