"""SQLite-backed local store for vector-symbolic episode capsules.

Episodes are encoded as ``ntp1://`` capsules and retrieved by cosine similarity
between Bochner-RFF text features. The default text features use a lightweight
hashed word/character map with a small explicit synonym table; this is not a
general semantic model. Multiple tools can share a database file when they
have access to the same host and path. This module does not synchronize remote
stores or replace the source conversation context.
"""

from collections import OrderedDict
from contextlib import contextmanager
import json
import math
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional
import numpy as np

from .unitary_hrr import HolographicThoughtCapsule, cosine_similarity
from .semantic_rff import BochnerUnitaryEncoder
from .capsule import encode_ntp_uri, decode_ntp_uri
from ._wire import MAX_VECTOR_DIM, validate_dimension

_MAX_TEXT_BYTES = 16 * 1024
_MAX_BRANCHES = 1024
_MAX_TOP_K = 100
_MAX_EPISODE_IDS = 1000
_MAX_WEIGHT = 1e6


def default_memory_db_path() -> str:
    env_p = os.environ.get("HOLONEURALESE_MEMORY_DB")
    if env_p:
        return env_p
    base = os.path.join(os.path.expanduser("~"), ".holoneuralese")
    os.makedirs(base, mode=0o700, exist_ok=True)
    # Tighten an existing directory too; this is the default, local-only store.
    try:
        os.chmod(base, 0o700)
    except OSError:
        pass
    return os.path.join(base, "episodic_memory.sqlite")


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > _MAX_TEXT_BYTES:
        raise ValueError(f"invalid {name}")
    return value


def _validate_branches(branches: Any) -> List[Dict[str, Any]]:
    if not isinstance(branches, list) or not branches or len(branches) > _MAX_BRANCHES:
        raise ValueError("invalid branches")
    result: List[Dict[str, Any]] = []
    roles = set()
    for item in branches:
        if not isinstance(item, dict):
            raise ValueError("invalid branch")
        role = _text(item.get("role"), "role")
        concept = _text(item.get("concept"), "concept")
        if role in roles:
            raise ValueError("duplicate roles")
        roles.add(role)
        weight = item.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("invalid weight")
        try:
            weight_value = float(weight)
        except (OverflowError, TypeError, ValueError):
            raise ValueError("invalid weight") from None
        if not math.isfinite(weight_value) or abs(weight_value) > _MAX_WEIGHT:
            raise ValueError("invalid weight")
        result.append({"role": role, "concept": concept, "weight": weight_value})
    return result


class EpisodicMemoryStore:
    def __init__(self, db_path: Optional[str] = None, dim: int = 1024,
                 index_cache: bool = True, text_cache_size: int = 1024):
        try:
            self.dim = validate_dimension(dim)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid dim") from exc
        if not isinstance(index_cache, bool):
            raise ValueError("index_cache must be a bool")
        if type(text_cache_size) is not int or text_cache_size < 0:
            raise ValueError("text_cache_size must be a non-negative integer")
        self._using_default_db = db_path is None
        if db_path is None:
            self.db_path = default_memory_db_path()
        else:
            if not isinstance(db_path, str) or not db_path:
                raise ValueError("invalid db_path")
            self.db_path = db_path
        self.encoder = BochnerUnitaryEncoder(dim=self.dim)
        self._use_index_cache = index_cache
        self._index_lock = threading.Lock()
        self._index = None
        self.text_cache_size = text_cache_size
        self._text_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._text_cache_lock = threading.Lock()
        self._read_lock = threading.RLock()
        self._read_conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _encode_text(self, text: str) -> np.ndarray:
        """Return Bochner text features, reusing a bounded per-store LRU cache.

        Each cached feature vector is read-only because callers share the
        array across threads/recalls.  ``text_cache_size=0`` disables the
        persistent store cache; local per-call dedup still exists in recall.
        """
        if self.text_cache_size == 0:
            return self.encoder.encode_text(text)
        with self._text_cache_lock:
            vec = self._text_cache.get(text)
            if vec is not None:
                self._text_cache.move_to_end(text)
                return vec
        vec = self.encoder.encode_text(text)
        vec.setflags(write=False)
        with self._text_cache_lock:
            existing = self._text_cache.get(text)
            if existing is not None:
                self._text_cache.move_to_end(text)
                return existing
            self._text_cache[text] = vec
            if len(self._text_cache) > self.text_cache_size:
                self._text_cache.popitem(last=False)
        return vec

    def clear_text_cache(self) -> None:
        """Drop cached text-feature vectors (index cache is unaffected)."""
        with self._text_cache_lock:
            self._text_cache.clear()

    def _get_read_conn(self) -> sqlite3.Connection:
        """Lazily-open persistent read connection (reused across recalls).

        Opening a fresh SQLite connection and running its first query costs
        several milliseconds on Android; the persistent connection plus
        ``PRAGMA data_version`` makes cache invalidation O(1).
        """
        conn = self._read_conn
        if conn is None:
            try:
                conn = sqlite3.connect(self.db_path, check_same_thread=False)
                conn.execute("PRAGMA synchronous=NORMAL;")
            except sqlite3.Error as exc:
                if conn is not None:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                raise ValueError(
                    "episodic memory database unavailable"
                ) from exc
            self._read_conn = conn
        return conn

    def close(self) -> None:
        """Close the persistent read connection (safe to call repeatedly)."""
        with self._read_lock:
            conn, self._read_conn = self._read_conn, None
            with self._index_lock:
                self._index = None
        with self._text_cache_lock:
            self._text_cache.clear()
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _connect(self) -> sqlite3.Connection:
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            # journal_mode=WAL is persistent in the database file and is set once
            # in _init_db; repeating it on every read connection costs a lock
            # check (measured 1-3 ms per call on Android).  synchronous is
            # per-connection and cheap.
            conn.execute("PRAGMA synchronous=NORMAL;")
        except sqlite3.Error as exc:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            raise ValueError("episodic memory database unavailable") from exc
        if self._using_default_db:
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass
        return conn

    @contextmanager
    def _managed_connection(self):
        """Commit or roll back a transaction, then always close its connection."""
        conn = self._connect()
        try:
            try:
                with conn:
                    yield conn
            except sqlite3.Error as exc:
                raise ValueError("episodic memory database error") from exc
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._managed_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    ntp_uri TEXT NOT NULL,
                    roles_json TEXT NOT NULL,
                    topic_vec_f16 BLOB NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
        if self._using_default_db:
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    @staticmethod
    def _index_key(conn: sqlite3.Connection) -> tuple:
        """O(1) generation check via SQLite's per-connection data_version.

        The persistent read connection never writes, so every commit made by
        another connection (this store's writer connections or another store
        instance) increments ``PRAGMA data_version``.  If the value changes,
        the cached matrix/metadata is rebuilt on the next recall.
        """
        row = conn.execute("PRAGMA data_version").fetchone()
        return (int(row[0]),)

    def _cached_index(self, key: tuple) -> Optional[dict]:
        if not self._use_index_cache:
            return None
        with self._index_lock:
            index = self._index
        if index is not None and index["key"] == key:
            return index
        return None

    def _build_index(self, conn: sqlite3.Connection, key: tuple) -> dict:
        """Load valid episodes once into a float32 matrix + metadata cache.

        Rows with malformed roles_json, wrong blob length, or non-finite
        vectors are skipped exactly like the uncached per-row path.  The
        matrix is cached in memory until the generation key changes (append
        by this or another store instance) or ``commit_episode`` runs here.
        Cache memory is about 4*dim bytes per valid episode.
        """
        rows = conn.execute(
            "SELECT id, session_id, topic, roles_json, topic_vec_f16, created_at FROM episodes"
        ).fetchall()
        meta = []
        vecs = []
        for ep_id, sess, topic, roles_js, blob, ts in rows:
            try:
                if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != self.dim * np.dtype(np.float16).itemsize:
                    continue
                role_dict = json.loads(roles_js)
                if not isinstance(role_dict, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in role_dict.items()):
                    continue
                t = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                if t.shape != (self.dim,) or not np.all(np.isfinite(t)):
                    continue
            except (ValueError, TypeError, json.JSONDecodeError, UnicodeError,
                    OverflowError, RecursionError):
                continue
            meta.append((ep_id, sess, topic, role_dict, ts))
            vecs.append(t)
        if vecs:
            matrix = np.vstack(vecs).astype(np.float32, copy=False)
            norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
        else:
            matrix = np.zeros((0, self.dim), dtype=np.float32)
            norms = np.zeros(0, dtype=np.float64)
        index = {"key": key, "matrix": matrix, "meta": meta, "norms": norms}
        if self._use_index_cache:
            with self._index_lock:
                self._index = index
        return index

    def commit_episode(
        self,
        session_id: str,
        topic: str,
        branches: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Encodes text-feature branches into one capsule and persists it to SQLite."""
        session_id = _text(session_id, "session_id")
        topic = _text(topic, "topic")
        branches = _validate_branches(branches)
        cap = HolographicThoughtCapsule(dim=self.dim)
        branch_map = {}
        for item in branches:
            role = item["role"]
            concept_text = item["concept"]
            cap.write_branch(role, self._encode_text(concept_text), weight=item["weight"])
            branch_map[role] = concept_text

        uri = encode_ntp_uri(cap, quantize_fp16=True)
        summary_text = f"{topic} " + " ".join(branch_map.values())
        topic_vec = self._encode_text(summary_text).astype(np.float16).tobytes()
        now = time.time()

        with self._managed_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodes (session_id, topic, ntp_uri, roles_json, topic_vec_f16, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, topic, uri, json.dumps(branch_map), topic_vec, now),
            )
            ep_id = int(cur.lastrowid)
        if self._use_index_cache:
            with self._index_lock:
                self._index = None

        return {
            "episode_id": ep_id,
            "session_id": session_id,
            "topic": topic,
            "ntp_uri": uri,
            "stored_branches": len(branches),
        }

    def recall_semantic(
        self,
        query_text: str,
        role_to_unbind: Optional[str] = None,
        candidate_concepts: Optional[List[str]] = None,
        top_k: int = 3,
        refine_passes: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Ranks episodes by cosine similarity of configured text-feature vectors.

        ``refine_passes`` optionally controls refinement of the joint role
        decode when ``role_to_unbind`` is used; None (default) selects 8 passes
        automatically when ``manifest_roles * log2(codebook_size) > dim / 2``
        (the near-capacity regime), otherwise 0.  ``session_id`` optionally
        restricts results to episodes from that session before taking top_k.
        """
        query_text = _text(query_text, "query_text")
        if session_id is not None:
            session_id = _text(session_id, "session_id")
        if role_to_unbind is not None:
            role_to_unbind = _text(role_to_unbind, "role_to_unbind")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= _MAX_TOP_K:
            raise ValueError("invalid top_k")
        if refine_passes is not None and (
            type(refine_passes) is not int or not 0 <= refine_passes <= 256
        ):
            raise ValueError("invalid refine_passes")
        if candidate_concepts is not None:
            if not isinstance(candidate_concepts, list) or len(candidate_concepts) > _MAX_BRANCHES:
                raise ValueError("invalid candidate_concepts")
            candidate_concepts = [_text(c, "candidate_concept") for c in candidate_concepts]
        q_vec = self._encode_text(query_text)
        # The scoring query deliberately omits the (large) ntp_uri column: the
        # capsule URI is only needed for the top-k winners.  Valid rows are
        # loaded once into an in-memory float32 matrix + metadata cache keyed
        # by a cheap append-only generation tuple (count, max id, max ts), so
        # repeated recalls skip SQLite fetchall and per-row JSON validation.
        # Scoring and the URI fetch share one connection to avoid a second
        # connect/PRAGMA round trip.
        uris: Dict[int, str] = {}
        scored = []
        with self._read_lock:
            try:
                conn = self._get_read_conn()
                key = self._index_key(conn)
                index = self._cached_index(key)
                if index is None:
                    index = self._build_index(conn, key)

                meta = index["meta"]
                if meta:
                    q32 = q_vec.astype(np.float32)
                    q_norm = float(np.linalg.norm(q_vec))
                    sims = np.zeros(len(meta), dtype=np.float64)
                    if q_norm >= 1e-15:
                        denom = index["norms"] * q_norm
                        good = denom >= 1e-15
                        dots = (index["matrix"] @ q32).astype(np.float64)
                        sims[good] = dots[good] / denom[good]
                    if session_id is not None:
                        mask = np.fromiter(
                            (m[1] == session_id for m in meta), dtype=bool, count=len(meta)
                        )
                        if mask.any():
                            subset = np.flatnonzero(mask)
                            order = subset[np.argsort(-sims[subset], kind="stable")]
                        else:
                            order = np.zeros(0, dtype=np.int64)
                    else:
                        order = np.argsort(-sims, kind="stable")
                    scored = [(float(sims[i]), *meta[i]) for i in order[:top_k]]
                if scored:
                    ids = [entry[1] for entry in scored]
                    placeholders = ",".join("?" for _ in ids)
                    for ep_id, uri in conn.execute(
                        f"SELECT id, ntp_uri FROM episodes WHERE id IN ({placeholders})", tuple(ids)
                    ).fetchall():
                        uris[int(ep_id)] = uri
            except sqlite3.Error as exc:
                raise ValueError("episodic memory database error") from exc

        results = []
        if self.text_cache_size > 0:
            encode_cached = self._encode_text
        else:
            encode_cache: Dict[str, np.ndarray] = {}

            def encode_cached(text: str) -> np.ndarray:
                vec = encode_cache.get(text)
                if vec is None:
                    vec = self.encoder.encode_text(text)
                    encode_cache[text] = vec
                return vec

        for sim, ep_id, sess, topic, role_dict, ts in scored:
            uri = uris.get(int(ep_id))
            if uri is None:
                continue
            entry: Dict[str, Any] = {
                "episode_id": ep_id,
                "session_id": sess,
                "topic": topic,
                "semantic_resonance": round(sim, 4),
                "ntp_uri": uri,
                "roles": list(role_dict.keys()),
            }
            if role_to_unbind:
                try:
                    cap, _ = decode_ntp_uri(uri)
                    if cap.dim != self.dim:
                        continue
                    pool = candidate_concepts if candidate_concepts else list(set(role_dict.values()))
                    if pool:
                        ranked = self._rank_role_in_capsule(
                            cap, role_to_unbind, pool, role_dict, encode_cached,
                            refine_passes=refine_passes,
                        )
                        if ranked:
                            entry["unbound_role"] = role_to_unbind
                            entry["top_decoded_concept"] = ranked[0][0]
                            entry["top_decoded_cosine"] = ranked[0][1]
                except (ValueError, TypeError, json.JSONDecodeError, UnicodeError, OverflowError):
                    continue
            results.append(entry)
        return results

    def _rank_role_in_capsule(self, cap, role, pool, role_dict, encode_cached,
                              refine_passes: Optional[int] = None):
        """Rank candidate concepts for one role using joint cross-talk cancellation.

        Stored branch values are Bochner-encoded texts from the same encoder,
        so the union of stored concepts (role_dict values) and the candidate
        pool is a valid codebook for ``decode_all_residual_ranked``.  This
        cancels the other manifest branches before ranking; a plain
        ``read_branch`` comparison falls back when the role is not in the
        manifest.  Measured on synthetic 32-branch episodes: role Top-1
        0.80 (plain unbind) -> 1.00 (joint) for 15 trials.  At high load
        (manifest_roles * log2(codebook) > dim/2) refinement is enabled
        automatically unless ``refine_passes`` is given explicitly.
        """
        pool_set = set(pool)
        manifest_roles = list(dict.fromkeys(cap.manifest_roles))
        roles_for_decode = [r for r in manifest_roles if r in role_dict or r == role]
        if (
            role in roles_for_decode
            and len(roles_for_decode) > 1
            and len(manifest_roles) > 1
            and len(set(role_dict.values()) | pool_set) >= 1
        ):
            try:
                all_names = list(dict.fromkeys(list(role_dict.values()) + list(pool)))
                if refine_passes is None:
                    ratio = len(roles_for_decode) * math.log2(max(2, len(all_names))) / cap.dim
                    rp = 8 if ratio > 0.5 else 0
                else:
                    rp = int(refine_passes)
                cb = np.vstack([encode_cached(c) for c in all_names])
                ranked_map = cap.decode_all_residual_ranked(
                    roles_for_decode, all_names, cb, refine_passes=rp,
                    rank_roles=[role],
                )
                target = ranked_map.get(role)
                if target is not None:
                    filtered = [(name, round(cos, 4)) for name, cos in target if name in pool_set]
                    filtered.sort(key=lambda z: abs(z[1]), reverse=True)
                    if filtered:
                        return filtered
            except (ValueError, TypeError, np.linalg.LinAlgError):
                pass
        unbound = cap.read_branch(role)
        ranked = [(c, round(cosine_similarity(unbound, encode_cached(c)), 4)) for c in pool]
        ranked.sort(key=lambda z: abs(z[1]), reverse=True)
        return ranked

    def merge_episodes(self, episode_ids: List[int]) -> Dict[str, Any]:
        """Algebraically superimposes compatible past episodes into one URI."""
        if not isinstance(episode_ids, list) or not episode_ids or len(episode_ids) > _MAX_EPISODE_IDS:
            raise ValueError("invalid episode_ids")
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in episode_ids):
            raise ValueError("invalid episode_ids")
        placeholders = ",".join("?" for _ in episode_ids)
        with self._managed_connection() as conn:
            rows = conn.execute(
                f"SELECT id, ntp_uri FROM episodes WHERE id IN ({placeholders})", tuple(episode_ids)
            ).fetchall()
        if not rows:
            raise ValueError("No matching episodes found")

        compatible = []
        namespace_seed: Optional[int] = None
        for ep_id, uri in rows:
            try:
                cap, _ = decode_ntp_uri(uri)
            except (ValueError, TypeError, UnicodeError, OverflowError):
                continue
            if cap.dim != self.dim:
                continue
            if namespace_seed is None:
                namespace_seed = cap.namespace_seed
            if cap.namespace_seed != namespace_seed:
                continue
            compatible.append((ep_id, cap))
        if not compatible:
            raise ValueError("No compatible episodes found")

        merged = HolographicThoughtCapsule(dim=self.dim, namespace_seed=namespace_seed)
        roles_union = []
        for _, cap in compatible:
            merged.psi += cap.psi
            for r in cap.manifest_roles:
                if r not in roles_union:
                    roles_union.append(r)
        # Divide by compatible rows only (not malformed or incompatible records).
        merged.psi /= len(compatible)
        merged.manifest_roles = roles_union
        return {
            "merged_episode_count": len(compatible),
            "roles": roles_union,
            "consolidated_ntp_uri": encode_ntp_uri(merged, quantize_fp16=True),
        }

    def list_episodes(
        self,
        session_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List stored episode metadata ordered by id (no vectors returned).

        ``session_id`` optionally filters; ``limit`` is 1-200 and ``offset`` >= 0.
        Malformed roles_json rows are skipped like recall/export.
        """
        if session_id is not None:
            session_id = _text(session_id, "session_id")
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("limit must be an integer in [1, 200]")
        if type(offset) is not int or not 0 <= offset <= 1_000_000:
            raise ValueError("offset must be an integer in [0, 1000000]")
        with self._managed_connection() as conn:
            if session_id is None:
                rows = conn.execute(
                    "SELECT id, session_id, topic, roles_json, created_at "
                    "FROM episodes ORDER BY id LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, session_id, topic, roles_json, created_at "
                    "FROM episodes WHERE session_id = ? ORDER BY id "
                    "LIMIT ? OFFSET ?",
                    (session_id, limit, offset),
                ).fetchall()
        episodes = []
        for ep_id, sess, topic, roles_js, ts in rows:
            try:
                roles = json.loads(roles_js)
            except (ValueError, TypeError, RecursionError):
                continue
            if not isinstance(roles, dict) or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in roles.items()
            ):
                continue
            if isinstance(ts, bool) or not isinstance(ts, (int, float)):
                continue
            try:
                created_at = float(ts)
            except (OverflowError, TypeError, ValueError):
                continue
            if not math.isfinite(created_at):
                continue
            episodes.append({
                "episode_id": int(ep_id),
                "session_id": sess,
                "topic": topic,
                "stored_branches": len(roles),
                "created_at": created_at,
            })
        return episodes

    def stats(self) -> Dict[str, Any]:
        """Return episode/session counts and timestamp range for this store."""
        with self._managed_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT session_id), "
                "MIN(CASE WHEN typeof(created_at) IN ('integer','real') "
                "THEN created_at END), "
                "MAX(CASE WHEN typeof(created_at) IN ('integer','real') "
                "THEN created_at END) FROM episodes"
            ).fetchone()
        count, sessions, earliest, latest = row

        def _timestamp(value):
            if value is None:
                return None
            try:
                numeric = float(value)
            except (OverflowError, TypeError, ValueError):
                return None
            return numeric if math.isfinite(numeric) else None

        return {
            "dim": self.dim,
            "episodes": int(count or 0),
            "sessions": int(sessions or 0),
            "earliest_created_at": _timestamp(earliest),
            "latest_created_at": _timestamp(latest),
        }

    def delete_episodes(self, episode_ids: List[int]) -> Dict[str, int]:
        """Delete episodes by id; returns {'deleted': n, 'requested': m}.

        Missing ids are ignored. Invalidates the in-memory index cache; queries
        on other store instances see the deletion through SQLite's
        data_version generation check.
        """
        if (not isinstance(episode_ids, list) or not episode_ids
                or len(episode_ids) > _MAX_EPISODE_IDS):
            raise ValueError("invalid episode_ids")
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0
               for x in episode_ids):
            raise ValueError("invalid episode_ids")
        unique = list(dict.fromkeys(episode_ids))
        placeholders = ",".join("?" for _ in unique)
        with self._managed_connection() as conn:
            cur = conn.execute(
                f"DELETE FROM episodes WHERE id IN ({placeholders})", tuple(unique)
            )
            deleted = int(cur.rowcount) if cur.rowcount is not None and cur.rowcount > 0 else 0
        if self._use_index_cache:
            with self._index_lock:
                self._index = None
        return {"deleted": deleted, "requested": len(unique)}

    def export_records(self, episode_ids: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """Return episode records as Python dicts for backup/transfer.

        Each record has session_id, topic, ntp_uri, roles (role -> concept
        text), created_at.  With episode_ids only those rows are exported.
        """
        with self._managed_connection() as conn:
            if episode_ids is None:
                rows = conn.execute(
                    "SELECT session_id, topic, ntp_uri, roles_json, created_at FROM episodes ORDER BY id"
                ).fetchall()
            else:
                if (not isinstance(episode_ids, list) or not episode_ids
                        or len(episode_ids) > _MAX_EPISODE_IDS):
                    raise ValueError("invalid episode_ids")
                if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0
                       for x in episode_ids):
                    raise ValueError("invalid episode_ids")
                placeholders = ",".join("?" for _ in episode_ids)
                rows = conn.execute(
                    "SELECT session_id, topic, ntp_uri, roles_json, created_at FROM episodes "
                    f"WHERE id IN ({placeholders}) ORDER BY id",
                    tuple(episode_ids),
                ).fetchall()
        records = []
        for sess, topic, uri, roles_js, ts in rows:
            try:
                roles = json.loads(roles_js)
            except (ValueError, TypeError, RecursionError):
                continue
            if not isinstance(roles, dict):
                continue
            records.append({
                "session_id": sess,
                "topic": topic,
                "ntp_uri": uri,
                "roles": roles,
                "created_at": ts,
            })
        return records

    def export_jsonl(self, path: str, episode_ids: Optional[List[int]] = None) -> int:
        """Write episodes as JSON Lines for backup/transfer; returns exported count.

        Each record has session_id, topic, ntp_uri, roles (role -> concept
        text), created_at.  With episode_ids only those rows are exported.
        """
        if not isinstance(path, str) or not path:
            raise ValueError("invalid path")
        records = self.export_records(episode_ids)
        with open(path, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
        return len(records)

    def _prepare_import_record(self, rec: Any):
        if not isinstance(rec, dict):
            raise ValueError
        if set(rec) - {"session_id", "topic", "ntp_uri", "roles", "created_at"}:
            raise ValueError
        session_id = _text(rec.get("session_id"), "session_id")
        topic = _text(rec.get("topic"), "topic")
        uri = rec.get("ntp_uri")
        if not isinstance(uri, str) or not uri.startswith("ntp1://"):
            raise ValueError
        roles = rec.get("roles")
        if not isinstance(roles, dict) or not roles or len(roles) > _MAX_BRANCHES:
            raise ValueError
        for role_name, concept in roles.items():
            _text(role_name, "role")
            _text(concept, "concept")
        ts = rec.get("created_at", time.time())
        if (isinstance(ts, bool) or not isinstance(ts, (int, float))
                or not math.isfinite(float(ts))):
            raise ValueError
        cap, _ = decode_ntp_uri(uri)
        if cap.dim != self.dim:
            raise ValueError
        if set(roles) != set(cap.manifest_roles):
            raise ValueError
        summary = f"{topic} " + " ".join(roles.values())
        topic_vec = self._encode_text(summary).astype(np.float16).tobytes()
        return (session_id, topic, uri, json.dumps(roles), topic_vec, float(ts))

    def _insert_prepared_records(self, prepared) -> tuple:
        imported = skipped_duplicate = 0
        if prepared:
            with self._managed_connection() as conn:
                for session_id, topic, uri, roles_js, topic_vec, ts in prepared:
                    existing = conn.execute(
                        "SELECT 1 FROM episodes WHERE session_id=? AND topic=? AND ntp_uri=? LIMIT 1",
                        (session_id, topic, uri),
                    ).fetchone()
                    if existing is not None:
                        skipped_duplicate += 1
                        continue
                    conn.execute(
                        """
                        INSERT INTO episodes (session_id, topic, ntp_uri, roles_json, topic_vec_f16, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (session_id, topic, uri, roles_js, topic_vec, ts),
                    )
                    imported += 1
        if imported and self._use_index_cache:
            with self._index_lock:
                self._index = None
        return imported, skipped_duplicate

    def import_records(self, records: List[Dict[str, Any]]) -> Dict[str, int]:
        """Import episode records (same shape as export_records output).

        Records are validated like import_jsonl; invalid records are counted in
        skipped_invalid, existing (session_id, topic, ntp_uri) rows are counted
        in skipped_duplicate.  Returns the same count dict as import_jsonl.
        """
        if (not isinstance(records, list) or not records
                or len(records) > _MAX_EPISODE_IDS):
            raise ValueError("invalid records")
        prepared = []
        skipped_invalid = 0
        for rec in records:
            try:
                prepared.append(self._prepare_import_record(rec))
            except (ValueError, TypeError, KeyError, json.JSONDecodeError,
                    UnicodeError, OverflowError, RecursionError):
                skipped_invalid += 1
        imported, skipped_duplicate = self._insert_prepared_records(prepared)
        return {
            "imported": imported,
            "skipped_invalid": skipped_invalid,
            "skipped_duplicate": skipped_duplicate,
        }

    def import_jsonl(self, path: str) -> Dict[str, int]:
        """Import episodes from a JSON Lines file written by export_jsonl().

        Every line is validated (types/size limits, decodable `ntp1://`
        capsule matching this store's dim, role map, matching manifest); invalid
        lines are skipped.  Rows whose (session_id, topic, ntp_uri) already
        exist are skipped as duplicates, so re-import is idempotent.  The topic
        vector is recomputed with the store's encoder (same as commit_episode)
        and created_at is preserved when present.  Returns count dict.
        """
        if not isinstance(path, str) or not path:
            raise ValueError("invalid path")
        prepared = []
        skipped_invalid = 0
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    prepared.append(self._prepare_import_record(rec))
                except (ValueError, TypeError, KeyError, json.JSONDecodeError,
                        UnicodeError, OverflowError, RecursionError):
                    skipped_invalid += 1
        imported, skipped_duplicate = self._insert_prepared_records(prepared)
        return {
            "imported": imported,
            "skipped_invalid": skipped_invalid,
            "skipped_duplicate": skipped_duplicate,
        }
