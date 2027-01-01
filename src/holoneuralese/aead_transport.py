"""Optional AES-GCM transport for authenticated capsule bytes.

Install ``holoneuralese[aead]`` to use this module. AES-GCM authenticates and
encrypts a payload; it does not by itself prevent replay. Callers must use a
unique 96-bit nonce per key and enforce any message-sequence policy they need.
"""

from __future__ import annotations

import base64
import math
import os
import re
import sqlite3
import threading
from typing import Optional

from ._wire import decode_base64url

URI_SCHEME = "ntp1-aead://"
_URI_VERSION = "v1"
_SEQUENCED_VERSION = "v1s"
_AAD_PREFIX = b"holoneuralese:ntp1-aead:v1\x00"
_BINARY_MAGIC = b"NTAB"
_BINARY_SEQ_MAGIC = b"NTAS"
_BINARY_VERSION = 1
_BINARY_HEADER_BYTES = 4 + 1 + 12  # magic + version + nonce
_BINARY_SEQ_HEADER_BYTES = 4 + 1 + 8 + 12  # magic + version + sequence + nonce
_BINARY_AAD_PREFIX = b"holoneuralese:ntp1-aead-binary:v1\x00"
_BINARY_SEQ_AAD_PREFIX = b"holoneuralese:ntp1-aead-binary-seq:v1\x00"
_NONCE_BYTES = 12
_TAG_BYTES = 16
_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
_MAX_CIPHERTEXT_BYTES = _MAX_PAYLOAD_BYTES + _TAG_BYTES


def _load_aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.exceptions import InvalidTag
    except ImportError as exc:  # pragma: no cover - depends on install extra
        raise RuntimeError("Install holoneuralese[aead] to use AES-GCM transport") from exc
    return AESGCM, InvalidTag


def _context_aad(context: bytes) -> bytes:
    if not isinstance(context, bytes):
        raise ValueError("associated_data must be bytes")
    if len(context) > 65535:
        raise ValueError("associated_data exceeds 65535 bytes")
    return _AAD_PREFIX + len(context).to_bytes(2, "little") + context


def _sequence_context(sequence: int, context: bytes) -> bytes:
    if type(sequence) is not int or not 0 <= sequence < 2**64:
        raise ValueError("sequence must be an integer in [0, 2**64)")
    if not isinstance(context, bytes) or len(context) > 65518:
        raise ValueError("sequenced associated_data must be bytes of at most 65518 bytes")
    return b"sequence\x00" + sequence.to_bytes(8, "little") + context


def _binary_aad(context: bytes) -> bytes:
    if not isinstance(context, bytes):
        raise ValueError("associated_data must be bytes")
    if len(context) > 65535:
        raise ValueError("associated_data exceeds 65535 bytes")
    return _BINARY_AAD_PREFIX + len(context).to_bytes(2, "little") + context


def _binary_sequence_aad(sequence: int, context: bytes) -> bytes:
    if type(sequence) is not int or not 0 <= sequence < 2**64:
        raise ValueError("sequence must be an integer in [0, 2**64)")
    if not isinstance(context, bytes) or len(context) > 65535:
        raise ValueError("associated_data must be bytes of at most 65535 bytes")
    return (
        _BINARY_SEQ_AAD_PREFIX
        + sequence.to_bytes(8, "little")
        + len(context).to_bytes(2, "little")
        + context
    )


def _advance_replay_state(
    highest: int, bitmap: int, window_size: int, sequence: int
):
    """Pure replay-window transition returning (accepted, highest, bitmap)."""
    if highest < 0:
        return True, sequence, 1
    if sequence > highest:
        shift = sequence - highest
        mask = (1 << window_size) - 1
        new_bitmap = 1 if shift >= window_size else ((bitmap << shift) | 1) & mask
        return True, sequence, new_bitmap
    distance = highest - sequence
    if distance >= window_size or (bitmap >> distance) & 1:
        return False, highest, bitmap
    return True, highest, bitmap | (1 << distance)


class ReplayWindow:
    """Thread-safe in-process replay window for authenticated sequence numbers.

    State is not persisted. Applications needing replay defense across process
    restarts or multiple receivers must store and coordinate this state (for
    example with ``SqliteReplayWindow`` on a shared local database).
    """

    def __init__(self, window_size: int = 64):
        if type(window_size) is not int or not 1 <= window_size <= 4096:
            raise ValueError("window_size must be an integer in [1, 4096]")
        self.window_size = window_size
        self._highest = -1
        self._bitmap = 0
        self._mask = (1 << window_size) - 1
        self._lock = threading.Lock()

    def accept(self, sequence: int) -> bool:
        """Mark an unseen sequence; allow bounded reordering, reject replay/old."""
        if type(sequence) is not int or not 0 <= sequence < 2**64:
            raise ValueError("sequence must be an integer in [0, 2**64)")
        with self._lock:
            accepted, highest, bitmap = _advance_replay_state(
                self._highest, self._bitmap, self.window_size, sequence
            )
            if accepted:
                self._highest = highest
                self._bitmap = bitmap
            return accepted


class SqliteReplayWindow:
    """SQLite-backed replay window that persists across process restarts.

    Each ``accept`` runs a ``BEGIN IMMEDIATE`` SQLite transaction over a
    single-row state table, so multiple threads/processes using the same
    database file see a serialized replay decision. The database file itself
    is trusted local state: protect its permissions and do not place it on a
    filesystem with unsafe locking semantics. This class does not provide
    cross-machine/distributed consensus or tamper-evident storage.
    """

    def __init__(self, db_path: str, window_size: int = 64, *, timeout: float = 30.0):
        if not isinstance(db_path, str) or not db_path or db_path == ":memory:":
            raise ValueError("db_path must be a nonempty file path")
        if type(window_size) is not int or not 1 <= window_size <= 4096:
            raise ValueError("window_size must be an integer in [1, 4096]")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout must be finite and positive")
        try:
            timeout_value = float(timeout)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("timeout must be finite and positive") from exc
        if not math.isfinite(timeout_value) or timeout_value <= 0:
            raise ValueError("timeout must be finite and positive")
        self.db_path = db_path
        self.window_size = window_size
        self._timeout = timeout_value
        self._lock = threading.Lock()
        try:
            conn = sqlite3.connect(
                self.db_path, timeout=self._timeout, isolation_level=None
            )
        except sqlite3.Error as exc:
            raise ValueError("replay window database unavailable") from exc
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS replay_window_state ("
                "id INTEGER PRIMARY KEY CHECK (id = 1), "
                "highest TEXT NOT NULL, bitmap TEXT NOT NULL, "
                "window_size INTEGER NOT NULL)"
            )
            info = conn.execute(
                "PRAGMA table_info(replay_window_state)"
            ).fetchall()
            column_types = {row[1]: str(row[2]).upper() for row in info}
            if "window_size" not in column_types:
                conn.execute(
                    "ALTER TABLE replay_window_state "
                    f"ADD COLUMN window_size INTEGER NOT NULL DEFAULT {int(self.window_size)}"
                )
                column_types["window_size"] = "INTEGER"
            if column_types.get("highest") != "TEXT":
                conn.execute(
                    "CREATE TABLE replay_window_state_new ("
                    "id INTEGER PRIMARY KEY CHECK (id = 1), "
                    "highest TEXT NOT NULL, bitmap TEXT NOT NULL, "
                    "window_size INTEGER NOT NULL)"
                )
                conn.execute(
                    "INSERT INTO replay_window_state_new"
                    "(id, highest, bitmap, window_size) "
                    "SELECT id, CAST(highest AS TEXT), bitmap, window_size "
                    "FROM replay_window_state"
                )
                conn.execute("DROP TABLE replay_window_state")
                conn.execute(
                    "ALTER TABLE replay_window_state_new "
                    "RENAME TO replay_window_state"
                )
            conn.execute(
                "INSERT OR IGNORE INTO replay_window_state"
                "(id, highest, bitmap, window_size) VALUES(1, '-1', '0', ?)",
                (self.window_size,),
            )
            row = conn.execute(
                "SELECT window_size FROM replay_window_state WHERE id = 1"
            ).fetchone()
            try:
                stored_window_size = int(row[0]) if row is not None else None
            except (TypeError, ValueError) as exc:
                raise ValueError("replay window state corrupted") from exc
            if stored_window_size != self.window_size:
                raise ValueError(
                    "replay window size does not match existing database state"
                )
            conn.execute("COMMIT")
        except ValueError:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        except sqlite3.Error as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise ValueError("replay window database unavailable") from exc
        finally:
            conn.close()

    def accept(self, sequence: int) -> bool:
        """Atomically accept an unseen sequence; persist state only if accepted."""
        if type(sequence) is not int or not 0 <= sequence < 2**64:
            raise ValueError("sequence must be an integer in [0, 2**64)")
        with self._lock:
            conn = sqlite3.connect(
                self.db_path, timeout=self._timeout, isolation_level=None
            )
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT highest, bitmap, window_size "
                    "FROM replay_window_state WHERE id = 1"
                ).fetchone()
                if row is None:
                    raise ValueError("replay window state missing")
                try:
                    stored_window_size = int(row[2])
                    highest = int(row[0])
                    bitmap = int(row[1])
                except (TypeError, ValueError) as exc:
                    raise ValueError("replay window state corrupted") from exc
                if stored_window_size != self.window_size:
                    raise ValueError(
                        "replay window size does not match existing database state"
                    )
                if (
                    highest < -1
                    or highest >= 2**64
                    or bitmap < 0
                    or bitmap >= (1 << self.window_size)
                ):
                    raise ValueError("replay window state corrupted")
                accepted, new_highest, new_bitmap = _advance_replay_state(
                    highest, bitmap, self.window_size, sequence
                )
                if accepted:
                    conn.execute(
                        "UPDATE replay_window_state SET highest = ?, bitmap = ? WHERE id = 1",
                        (str(new_highest), str(new_bitmap)),
                    )
                conn.execute("COMMIT")
                return accepted
            except sqlite3.Error as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise ValueError("replay window database unavailable") from exc
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()


class AEADTransport:
    """AES-256-GCM envelope for a serialized capsule or other bounded bytes.

    ``key`` must be a 32-byte high-entropy AES key. The transport does not
    derive keys from passwords or shared phrases. When ``nonce`` is omitted,
    a random 96-bit nonce is generated. If a nonce is supplied, the caller is
    responsible for ensuring it has never been used with this key.

    The envelope format is ``ntp1-aead://v1.<nonce-hex>.<ciphertext-base64url>``.
    Associated data is authenticated but remains visible. Replay prevention is
    an application concern: include a sequence identifier in associated data
    and have the receiver enforce a replay window when that is required.
    """

    algorithm = "AES-256-GCM"
    nonce_bytes = _NONCE_BYTES
    tag_bytes = _TAG_BYTES

    def __init__(self, key: bytes):
        if not isinstance(key, bytes) or len(key) != 32:
            raise ValueError("AES-256-GCM key must be exactly 32 bytes")
        aesgcm, self._invalid_tag = _load_aesgcm()
        self._aead = aesgcm(key)

    @classmethod
    def security_metadata(cls) -> dict:
        return {
            "algorithm": cls.algorithm,
            "uri_scheme": URI_SCHEME,
            "nonce_bytes": cls.nonce_bytes,
            "tag_bytes": cls.tag_bytes,
            "authenticated_encryption": True,
            "replay_protection": {
                "base_envelope": False,
                "sequenced_mode_with_window": True,
                "window_persistent": False,
                "optional_sqlite_backend": "SqliteReplayWindow (local persistence, not distributed)",
            },
            "nonce_reuse_warning": "never reuse a nonce with the same key",
        }

    def seal_bytes(
        self,
        payload: bytes,
        *,
        associated_data: bytes = b"",
        nonce: Optional[bytes] = None,
    ) -> str:
        """Encrypt and authenticate bytes, returning a versioned URI envelope."""
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        if len(payload) > _MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds 4 MiB limit")
        nonce_bytes = os.urandom(_NONCE_BYTES) if nonce is None else nonce
        if not isinstance(nonce_bytes, bytes) or len(nonce_bytes) != _NONCE_BYTES:
            raise ValueError("AES-GCM nonce must be exactly 12 bytes")
        ciphertext = self._aead.encrypt(
            nonce_bytes, payload, _context_aad(associated_data)
        )
        encoded = base64.urlsafe_b64encode(ciphertext).decode("ascii").rstrip("=")
        return f"{URI_SCHEME}{_URI_VERSION}.{nonce_bytes.hex()}.{encoded}"

    def open_bytes(self, envelope: str, *, associated_data: bytes = b"") -> bytes:
        """Authenticate and decrypt one envelope; reject malformed or altered data."""
        if not isinstance(envelope, str) or not envelope.startswith(URI_SCHEME):
            raise ValueError("invalid AEAD URI scheme")
        if len(envelope) > 4 * ((_MAX_CIPHERTEXT_BYTES + 2) // 3) + 80:
            raise ValueError("encoded AEAD payload exceeds size limit")
        parts = envelope[len(URI_SCHEME):].split(".")
        if len(parts) != 3 or parts[0] != _URI_VERSION:
            raise ValueError("malformed AEAD envelope version or fields")
        nonce_hex, payload_text = parts[1], parts[2]
        if not re.fullmatch(r"[0-9a-f]{24}", nonce_hex):
            raise ValueError("malformed AEAD nonce")
        nonce_bytes = bytes.fromhex(nonce_hex)
        ciphertext = decode_base64url(payload_text, max_bytes=_MAX_CIPHERTEXT_BYTES)
        if len(ciphertext) < _TAG_BYTES:
            raise ValueError("truncated AEAD ciphertext")
        aad = _context_aad(associated_data)
        try:
            return self._aead.decrypt(nonce_bytes, ciphertext, aad)
        except self._invalid_tag:
            raise ValueError("AEAD authentication failed") from None

    def seal_sequenced(
        self,
        payload: bytes,
        sequence: int,
        *,
        associated_data: bytes = b"",
        nonce: Optional[bytes] = None,
    ) -> str:
        """Seal a payload with an authenticated 64-bit message sequence."""
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        if len(payload) > _MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds 4 MiB limit")
        seq_context = _sequence_context(sequence, associated_data)
        nonce_bytes = os.urandom(_NONCE_BYTES) if nonce is None else nonce
        if not isinstance(nonce_bytes, bytes) or len(nonce_bytes) != _NONCE_BYTES:
            raise ValueError("AES-GCM nonce must be exactly 12 bytes")
        ciphertext = self._aead.encrypt(
            nonce_bytes, payload, _context_aad(seq_context)
        )
        encoded = base64.urlsafe_b64encode(ciphertext).decode("ascii").rstrip("=")
        return f"{URI_SCHEME}{_SEQUENCED_VERSION}.{sequence}.{nonce_bytes.hex()}.{encoded}"

    def _open_sequenced_authenticated(
        self,
        envelope: str,
        *,
        associated_data: bytes = b"",
    ) -> tuple[bytes, int]:
        """Authenticate a sequenced envelope without mutating replay state."""
        if not isinstance(envelope, str) or not envelope.startswith(URI_SCHEME):
            raise ValueError("invalid AEAD URI scheme")
        if len(envelope) > 4 * ((_MAX_CIPHERTEXT_BYTES + 2) // 3) + 100:
            raise ValueError("encoded AEAD payload exceeds size limit")
        parts = envelope[len(URI_SCHEME):].split(".")
        if len(parts) != 4 or parts[0] != _SEQUENCED_VERSION:
            raise ValueError("malformed sequenced AEAD envelope")
        if not re.fullmatch(r"(?:0|[1-9][0-9]{0,19})", parts[1]):
            raise ValueError("malformed AEAD sequence")
        sequence = int(parts[1])
        seq_context = _sequence_context(sequence, associated_data)
        nonce_hex, payload_text = parts[2], parts[3]
        if not re.fullmatch(r"[0-9a-f]{24}", nonce_hex):
            raise ValueError("malformed AEAD nonce")
        nonce_bytes = bytes.fromhex(nonce_hex)
        ciphertext = decode_base64url(payload_text, max_bytes=_MAX_CIPHERTEXT_BYTES)
        if len(ciphertext) < _TAG_BYTES:
            raise ValueError("truncated AEAD ciphertext")
        try:
            payload = self._aead.decrypt(
                nonce_bytes, ciphertext, _context_aad(seq_context)
            )
        except self._invalid_tag:
            raise ValueError("AEAD authentication failed") from None
        return payload, sequence

    def seal_bytes_binary(
        self,
        payload: bytes,
        *,
        associated_data: bytes = b"",
        nonce: Optional[bytes] = None,
    ) -> bytes:
        """Encrypt and authenticate bytes, returning a binary AEAD envelope.

        Format: magic ``NTAB`` (4 B), version (1 B), 12 B nonce, ciphertext+tag.
        Uses a domain-separated associated-data prefix from the URI envelope.
        """
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        if len(payload) > _MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds 4 MiB limit")
        nonce_bytes = os.urandom(_NONCE_BYTES) if nonce is None else nonce
        if not isinstance(nonce_bytes, bytes) or len(nonce_bytes) != _NONCE_BYTES:
            raise ValueError("AES-GCM nonce must be exactly 12 bytes")
        ciphertext = self._aead.encrypt(
            nonce_bytes, payload, _binary_aad(associated_data)
        )
        return (
            _BINARY_MAGIC
            + bytes([_BINARY_VERSION])
            + nonce_bytes
            + ciphertext
        )

    def open_bytes_binary(
        self, envelope, *, associated_data: bytes = b""
    ) -> bytes:
        """Authenticate and decrypt one binary AEAD envelope."""
        if not isinstance(envelope, (bytes, bytearray, memoryview)):
            raise ValueError("binary AEAD envelope must be bytes-like")
        blob = bytes(envelope)
        if len(blob) > _BINARY_HEADER_BYTES + _MAX_CIPHERTEXT_BYTES:
            raise ValueError("binary AEAD payload exceeds size limit")
        if len(blob) < _BINARY_HEADER_BYTES + _TAG_BYTES:
            raise ValueError("truncated binary AEAD envelope")
        if blob[:4] != _BINARY_MAGIC:
            raise ValueError("invalid binary AEAD magic")
        if blob[4] != _BINARY_VERSION:
            raise ValueError("malformed binary AEAD envelope version")
        nonce_bytes = blob[5:17]
        ciphertext = blob[17:]
        try:
            return self._aead.decrypt(
                nonce_bytes, ciphertext, _binary_aad(associated_data)
            )
        except self._invalid_tag:
            raise ValueError("AEAD authentication failed") from None

    def _open_sequenced_binary_authenticated(
        self, envelope, *, associated_data: bytes = b""
    ) -> tuple[bytes, int]:
        if not isinstance(envelope, (bytes, bytearray, memoryview)):
            raise ValueError("binary AEAD envelope must be bytes-like")
        blob = bytes(envelope)
        if len(blob) > _BINARY_SEQ_HEADER_BYTES + _MAX_CIPHERTEXT_BYTES:
            raise ValueError("binary AEAD payload exceeds size limit")
        if len(blob) < _BINARY_SEQ_HEADER_BYTES + _TAG_BYTES:
            raise ValueError("truncated binary AEAD envelope")
        if blob[:4] != _BINARY_SEQ_MAGIC:
            raise ValueError("invalid sequenced binary AEAD magic")
        if blob[4] != _BINARY_VERSION:
            raise ValueError("malformed binary AEAD envelope version")
        sequence = int.from_bytes(blob[5:13], "little")
        nonce_bytes = blob[13:25]
        ciphertext = blob[25:]
        try:
            payload = self._aead.decrypt(
                nonce_bytes,
                ciphertext,
                _binary_sequence_aad(sequence, associated_data),
            )
        except self._invalid_tag:
            raise ValueError("AEAD authentication failed") from None
        return payload, sequence

    def seal_sequenced_binary(
        self,
        payload: bytes,
        sequence: int,
        *,
        associated_data: bytes = b"",
        nonce: Optional[bytes] = None,
    ) -> bytes:
        """Seal a payload with sequence authentication, returning binary bytes."""
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        if len(payload) > _MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds 4 MiB limit")
        aad = _binary_sequence_aad(sequence, associated_data)
        nonce_bytes = os.urandom(_NONCE_BYTES) if nonce is None else nonce
        if not isinstance(nonce_bytes, bytes) or len(nonce_bytes) != _NONCE_BYTES:
            raise ValueError("AES-GCM nonce must be exactly 12 bytes")
        ciphertext = self._aead.encrypt(nonce_bytes, payload, aad)
        return (
            _BINARY_SEQ_MAGIC
            + bytes([_BINARY_VERSION])
            + sequence.to_bytes(8, "little")
            + nonce_bytes
            + ciphertext
        )

    def open_sequenced_binary(
        self,
        envelope,
        replay_window,
        *,
        associated_data: bytes = b"",
    ) -> tuple[bytes, int]:
        """Authenticate binary sequenced envelope then enforce replay window."""
        if not isinstance(replay_window, (ReplayWindow, SqliteReplayWindow)):
            raise ValueError("replay_window must be a ReplayWindow or SqliteReplayWindow")
        payload, sequence = self._open_sequenced_binary_authenticated(
            envelope, associated_data=associated_data
        )
        if not replay_window.accept(sequence):
            raise ValueError("replayed or out-of-window AEAD sequence")
        return payload, sequence

    def open_sequenced(
        self,
        envelope: str,
        replay_window: ReplayWindow | SqliteReplayWindow,
        *,
        associated_data: bytes = b"",
    ) -> tuple[bytes, int]:
        """Authenticate then enforce a caller-owned replay window.

        Sequence numbers are part of the authenticated data. The replay state
        changes only after successful AEAD verification.
        """
        if not isinstance(replay_window, (ReplayWindow, SqliteReplayWindow)):
            raise ValueError("replay_window must be a ReplayWindow or SqliteReplayWindow")
        payload, sequence = self._open_sequenced_authenticated(
            envelope, associated_data=associated_data
        )
        if not replay_window.accept(sequence):
            raise ValueError("replayed or out-of-window AEAD sequence")
        return payload, sequence

    def seal_ntp_uri(
        self,
        ntp_uri: str,
        *,
        associated_data: bytes = b"",
        nonce: Optional[bytes] = None,
    ) -> str:
        """Seal a bare NTP URI without decoding or changing its contents."""
        if not isinstance(ntp_uri, str) or not ntp_uri.startswith("ntp1://"):
            raise ValueError("ntp_uri must use the ntp1:// scheme")
        return self.seal_bytes(
            ntp_uri.encode("utf-8"), associated_data=associated_data, nonce=nonce
        )

    def open_ntp_uri(self, envelope: str, *, associated_data: bytes = b"") -> str:
        """Open an AEAD envelope and return its original NTP URI string."""
        try:
            ntp_uri = self.open_bytes(envelope, associated_data=associated_data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("decrypted payload is not UTF-8") from exc
        if not ntp_uri.startswith("ntp1://"):
            raise ValueError("decrypted payload is not an NTP URI")
        return ntp_uri
