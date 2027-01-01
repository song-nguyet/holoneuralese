"""Persistent replay window with a cached SQLite connection.

``PersistentSqliteReplayWindow`` implements the same ``accept(sequence)``
interface as ``ReplayWindow`` (it is a subclass, so the sequenced AEAD/FEC APIs
accept it) but stores state in a SQLite table and keeps one connection open per
instance. It uses WAL journal mode and one ``BEGIN IMMEDIATE`` transaction per
accept, so multiple instances/processes sharing a local database still serialize
decisions while avoiding a connection open/close per packet.

The database is trusted local state, not distributed consensus or
tamper-evident storage. This class shares the ``replay_window_state`` table
schema with ``SqliteReplayWindow`` so instances can switch between the
per-call-connection and cached-connection classes on the same database without
losing replay state (the cached class sets WAL mode by default).
"""

from __future__ import annotations

import math
import sqlite3
import threading

from .aead_transport import ReplayWindow, _advance_replay_state

_INIT_LOCK = threading.Lock()
# Same state table/schema as SqliteReplayWindow so operators can switch between
# the per-call-connection and cached-connection classes without losing replay state.
_TABLE = "replay_window_state"


class PersistentSqliteReplayWindow(ReplayWindow):
    """SQLite replay window with a cached connection for higher throughput.

    ``journal_mode`` is ``"WAL"`` by default (faster commits than DELETE on the
    tested host; a ``-wal``/``-shm`` sidecar accompanies the database file).
    ``close()`` releases the connection; ``__del__`` closes best-effort. State
    survives process restarts and is shared by instances opening the same file
    (with matching ``window_size``).
    """

    def __init__(
        self,
        db_path: str,
        window_size: int = 64,
        *,
        timeout: float = 30.0,
        journal_mode: str = "WAL",
    ):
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
        if journal_mode not in ("WAL", "DELETE"):
            raise ValueError("journal_mode must be 'WAL' or 'DELETE'")
        super().__init__(window_size)
        self.db_path = db_path
        self.window_size = window_size
        self._timeout = timeout_value
        self.journal_mode = journal_mode
        self._conn = None
        with _INIT_LOCK:
            try:
                conn = sqlite3.connect(
                    self.db_path, timeout=self._timeout,
                    isolation_level=None, check_same_thread=False,
                )
            except sqlite3.Error as exc:
                raise ValueError("replay window database unavailable") from exc
            try:
                current = conn.execute("PRAGMA journal_mode").fetchone()
                if current is None or str(current[0]).upper() != journal_mode:
                    applied = conn.execute(
                        f"PRAGMA journal_mode={journal_mode}"
                    ).fetchone()
                    if applied is None or str(applied[0]).upper() != journal_mode:
                        raise ValueError(
                            "replay window journal_mode could not be applied"
                        )
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {_TABLE} ("
                    "id INTEGER PRIMARY KEY CHECK (id = 1), "
                    "highest TEXT NOT NULL, bitmap TEXT NOT NULL, "
                    "window_size INTEGER NOT NULL)"
                )
                info = conn.execute(f"PRAGMA table_info({_TABLE})").fetchall()
                column_types = {row[1]: str(row[2]).upper() for row in info}
                if "window_size" not in column_types:
                    conn.execute(
                        f"ALTER TABLE {_TABLE} "
                        f"ADD COLUMN window_size INTEGER NOT NULL DEFAULT {int(self.window_size)}"
                    )
                    column_types["window_size"] = "INTEGER"
                if column_types.get("highest") != "TEXT":
                    conn.execute(
                        f"CREATE TABLE {_TABLE}_new ("
                        "id INTEGER PRIMARY KEY CHECK (id = 1), "
                        "highest TEXT NOT NULL, bitmap TEXT NOT NULL, "
                        "window_size INTEGER NOT NULL)"
                    )
                    conn.execute(
                        f"INSERT INTO {_TABLE}_new"
                        "(id, highest, bitmap, window_size) "
                        f"SELECT id, CAST(highest AS TEXT), bitmap, window_size FROM {_TABLE}"
                    )
                    conn.execute(f"DROP TABLE {_TABLE}")
                    conn.execute(f"ALTER TABLE {_TABLE}_new RENAME TO {_TABLE}")
                conn.execute(
                    f"INSERT OR IGNORE INTO {_TABLE}"
                    "(id, highest, bitmap, window_size) VALUES(1, '-1', '0', ?)",
                    (self.window_size,),
                )
                row = conn.execute(
                    f"SELECT window_size FROM {_TABLE} WHERE id = 1"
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
                self._rollback(conn)
                conn.close()
                raise
            except sqlite3.Error as exc:
                self._rollback(conn)
                conn.close()
                raise ValueError("replay window database unavailable") from exc
            self._conn = conn

    @staticmethod
    def _rollback(conn):
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def accept(self, sequence: int) -> bool:
        """Atomically accept an unseen sequence; persist state only if accepted."""
        if type(sequence) is not int or not 0 <= sequence < 2**64:
            raise ValueError("sequence must be an integer in [0, 2**64)")
        with self._lock:
            if self._conn is None:
                raise ValueError("replay window is closed")
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    f"SELECT highest, bitmap, window_size FROM {_TABLE} WHERE id = 1"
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
                        f"UPDATE {_TABLE} SET highest = ?, bitmap = ? WHERE id = 1",
                        (str(new_highest), str(new_bitmap)),
                    )
                conn.execute("COMMIT")
                return accepted
            except sqlite3.Error as exc:
                self._rollback(conn)
                raise ValueError("replay window database unavailable") from exc
            except Exception:
                self._rollback(conn)
                raise

    def close(self) -> None:
        """Close the cached connection (state is already committed)."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass
