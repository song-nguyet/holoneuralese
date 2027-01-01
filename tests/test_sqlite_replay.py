"""Tests for the SQLite-backed persistent replay window."""
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import (
    AEADTransport,
    HolographicThoughtCapsule,
    PersistentSqliteReplayWindow,
    ReplayWindow,
    SqliteReplayWindow,
    decode_secure_ntp_fec_packets_sequenced,
    encode_secure_ntp_fec_packets_sequenced,
    sample_unitary_codebook,
)


class TestSqliteReplayWindow(unittest.TestCase):

    def _path(self, suffix):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        return os.path.join(
            tmp, f"replay_{suffix}_{os.getpid()}_{id(self)}.sqlite"
        )

    def _cleanup(self, path):
        for ext in ("", "-wal", "-shm", "-journal"):
            if os.path.exists(path + ext):
                os.remove(path + ext)

    def test_persistence_window_bounds_and_validation(self):
        path = self._path("persist")
        self._cleanup(path)
        try:
            window = SqliteReplayWindow(path, window_size=8)
            self.assertTrue(window.accept(10))
            self.assertFalse(window.accept(10))
            self.assertTrue(window.accept(14))
            self.assertTrue(window.accept(12))
            self.assertTrue(window.accept(11))
            self.assertFalse(window.accept(12))
            self.assertTrue(window.accept(8))
            self.assertFalse(window.accept(10))

            # Reopen a new instance/connection on the same DB: state persists.
            del window
            reopened = SqliteReplayWindow(path, window_size=8)
            self.assertFalse(reopened.accept(10))
            self.assertFalse(reopened.accept(12))
            self.assertTrue(reopened.accept(15))
            self.assertFalse(reopened.accept(14))
            # Highest=15, window_size=8 -> distance 8 for seq 7 is out of window.
            self.assertFalse(reopened.accept(7))

            # In-memory and SQLite windows agree on a mixed sequence trace.
            memory = ReplayWindow(window_size=8)
            sqlite_path = self._path("trace")
            self._cleanup(sqlite_path)
            try:
                sqlite_window = SqliteReplayWindow(sqlite_path, window_size=8)
                for seq in (3, 5, 4, 5, 11, 6, 3, 12, 11, 20, 13):
                    self.assertEqual(
                        sqlite_window.accept(seq),
                        memory.accept(seq),
                        f"sequence {seq}",
                    )
            finally:
                self._cleanup(sqlite_path)

            # A second instance must not silently reinterpret persisted state
            # under a different replay-window policy.
            with self.assertRaises(ValueError):
                SqliteReplayWindow(path, window_size=4)
            with self.assertRaises(ValueError):
                SqliteReplayWindow(":memory:")

            for bad in (-1, 2**64, True, 1.0, "1"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    reopened.accept(bad)
            for kwargs in (
                {"db_path": ""},
                {"db_path": 123},
                {"window_size": 0},
                {"window_size": 4097},
                {"window_size": True},
                {"timeout": 0},
                {"timeout": True},
            ):
                args = {"db_path": self._path("bad")}
                args.update(kwargs)
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    SqliteReplayWindow(**args)

            # Cached-connection persistent variant: same bounds, reopen
            # persistence, cross-instance sharing, and close semantics.
            ppath = self._path("persistent")
            self._cleanup(ppath)
            try:
                persistent = PersistentSqliteReplayWindow(ppath, window_size=8)
                self.assertIsInstance(persistent, ReplayWindow)
                self.assertEqual(persistent.journal_mode, "WAL")
                self.assertTrue(persistent.accept(10))
                self.assertFalse(persistent.accept(10))
                self.assertTrue(persistent.accept(14))
                persistent.close()
                with self.assertRaises(ValueError):
                    persistent.accept(15)
                reopened_p = PersistentSqliteReplayWindow(ppath, window_size=8)
                self.assertFalse(reopened_p.accept(10))
                self.assertTrue(reopened_p.accept(15))
                self.assertFalse(reopened_p.accept(14))
                other_instance = PersistentSqliteReplayWindow(ppath, window_size=8)
                self.assertFalse(other_instance.accept(15))
                self.assertTrue(other_instance.accept(16))
                self.assertTrue(reopened_p.accept(17))
                self.assertFalse(other_instance.accept(17))
                reopened_p.close()
                other_instance.close()
                for bad_mode in ("OFF", "MEMORY", "wal", "", None):
                    with self.subTest(bad_mode=bad_mode), self.assertRaises(ValueError):
                        PersistentSqliteReplayWindow(
                            ppath, window_size=8, journal_mode=bad_mode
                        )
            finally:
                self._cleanup(ppath)

            # Both window classes share the same state table/schema, so
            # switching implementations on the same database preserves replay
            # decisions in both directions.
            spath = self._path("shared")
            self._cleanup(spath)
            try:
                slow = SqliteReplayWindow(spath, window_size=8)
                self.assertTrue(slow.accept(30))
                del slow
                fast = PersistentSqliteReplayWindow(spath, window_size=8)
                self.assertFalse(fast.accept(30))
                self.assertTrue(fast.accept(31))
                fast.close()
                slow2 = SqliteReplayWindow(spath, window_size=8)
                self.assertFalse(slow2.accept(30))
                self.assertFalse(slow2.accept(31))
                self.assertTrue(slow2.accept(32))
                fast2 = PersistentSqliteReplayWindow(spath, window_size=8)
                self.assertFalse(fast2.accept(32))
                self.assertTrue(fast2.accept(33))
                fast2.close()
            finally:
                self._cleanup(spath)
        finally:
            self._cleanup(path)

    def test_high_sequences_and_database_errors_use_value_error(self):
        path = self._path("highseq")
        self._cleanup(path)
        try:
            window = SqliteReplayWindow(path, window_size=8)
            self.assertTrue(window.accept(2**63 - 1))
            self.assertTrue(window.accept(2**63))
            self.assertTrue(window.accept(2**64 - 1))
            self.assertFalse(window.accept(2**63))
            with self.assertRaises(ValueError):
                SqliteReplayWindow(os.path.join(os.path.dirname(path), "missing-dir", "r.sqlite"))
            with self.assertRaises(ValueError):
                SqliteReplayWindow(self._path("timeout"), timeout=10**400)
            # Corrupt persisted state is reported as ValueError, not sqlite errors.
            import sqlite3
            conn = sqlite3.connect(path)
            try:
                conn.execute("UPDATE replay_window_state SET highest = 'abc' WHERE id = 1")
                conn.commit()
            finally:
                conn.close()
            with self.assertRaises(ValueError):
                window.accept(2**64 - 2)
        finally:
            self._cleanup(path)

    def test_persistent_window_rejects_unapplied_journal_mode(self):
        import sqlite3
        from unittest import mock
        import holoneuralese.persistent_replay as pr

        path = self._path("journal_mode")
        self._cleanup(path)
        real_connect = sqlite3.connect

        class _Cursor:
            def __init__(self, row):
                self._row = row

            def fetchone(self):
                return self._row

        class _RefusingConnection:
            def __init__(self, conn):
                self._conn = conn

            def execute(self, sql, params=()):
                upper = sql.strip().upper()
                if upper == "PRAGMA JOURNAL_MODE" or upper.startswith(
                    "PRAGMA JOURNAL_MODE="
                ):
                    return _Cursor(("delete",))
                return self._conn.execute(sql, params)

            def close(self):
                self._conn.close()

            def __getattr__(self, name):
                return getattr(self._conn, name)

        def fake_connect(*args, **kwargs):
            return _RefusingConnection(real_connect(*args, **kwargs))

        try:
            with mock.patch.object(pr.sqlite3, "connect", fake_connect):
                with self.assertRaises(ValueError):
                    PersistentSqliteReplayWindow(
                        path, window_size=8, journal_mode="WAL"
                    )
        finally:
            self._cleanup(path)

    def test_concurrent_instances_and_sequenced_aead_integration(self):
        path = self._path("concurrent")
        self._cleanup(path)
        try:
            # Multiple instances (separate connections) contend on the same
            # sequence; BEGIN IMMEDIATE must let exactly one accept it.
            barrier = threading.Barrier(6)
            results = []
            errors = []
            lock = threading.Lock()

            def worker(seq):
                try:
                    win = SqliteReplayWindow(path, window_size=8, timeout=30.0)
                    barrier.wait()
                    accepted = win.accept(seq)
                    with lock:
                        results.append((seq, accepted))
                except Exception as exc:  # pragma: no cover - failure path
                    with lock:
                        errors.append(exc)

            threads = [
                threading.Thread(target=worker, args=(5,)) for _ in range(6)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(sum(1 for _, ok in results if ok), 1)

            # Sequenced AEAD + secure FEC with the persistent window.
            key = bytes(range(32))
            transport = AEADTransport(key)
            d, seed = 64, 41
            _, cb = sample_unitary_codebook(["a", "b"], d, seed)
            cap = HolographicThoughtCapsule(dim=d, namespace_seed=seed)
            cap.write_branch("r1", cb[0])
            cap.write_branch("r2", cb[1])
            packets = encode_secure_ntp_fec_packets_sequenced(
                cap, transport, 42, 4, 3,
                bits="g3", compress=True, associated_data=b"peer-A",
                nonce=bytes([42]) * 12,
            )
            window = SqliteReplayWindow(path, window_size=8)
            decoded, _meta, sequence = decode_secure_ntp_fec_packets_sequenced(
                packets[:4], transport, window, associated_data=b"peer-A"
            )
            self.assertEqual(sequence, 42)
            self.assertEqual(decoded.manifest_roles, ["r1", "r2"])
            with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
                decode_secure_ntp_fec_packets_sequenced(
                    packets[:4], transport, window, associated_data=b"peer-A"
                )
            # Restart/new instance still rejects the replay.
            reopened = SqliteReplayWindow(path, window_size=8)
            with self.assertRaisesRegex(ValueError, "replayed or out-of-window"):
                decode_secure_ntp_fec_packets_sequenced(
                    packets[:4], transport, reopened, associated_data=b"peer-A"
                )
            # Failed AEAD authentication does not consume sequence 43.
            p43 = encode_secure_ntp_fec_packets_sequenced(
                cap, transport, 43, 4, 3,
                bits="g3", compress=True, associated_data=b"peer-A",
                nonce=bytes([43]) * 12,
            )
            with self.assertRaisesRegex(ValueError, "authentication failed"):
                decode_secure_ntp_fec_packets_sequenced(
                    p43[:4], AEADTransport(b"z" * 32), reopened,
                    associated_data=b"peer-A",
                )
            _, _, seq43 = decode_secure_ntp_fec_packets_sequenced(
                p43[:4], transport, reopened, associated_data=b"peer-A"
            )
            self.assertEqual(seq43, 43)
        finally:
            self._cleanup(path)


if __name__ == "__main__":
    unittest.main()
