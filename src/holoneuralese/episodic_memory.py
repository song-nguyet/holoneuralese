"""SQLite-backed local store for vector-symbolic episode capsules.

Episodes are encoded as ``ntp1://`` capsules and retrieved by cosine similarity
between Bochner-RFF text features. The default text features use a lightweight
hashed word/character map with a small explicit synonym table; this is not a
general semantic model. Multiple tools can share a database file when they
have access to the same host and path. This module does not synchronize remote
stores or replace the source conversation context.
"""

from contextlib import contextmanager
import json
import math
import os
import sqlite3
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
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or abs(float(weight)) > _MAX_WEIGHT:
            raise ValueError("invalid weight")
        result.append({"role": role, "concept": concept, "weight": float(weight)})
    return result


class EpisodicMemoryStore:
    def __init__(self, db_path: Optional[str] = None, dim: int = 1024):
        try:
            self.dim = validate_dimension(dim)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid dim") from exc
        self._using_default_db = db_path is None
        self.db_path = db_path or default_memory_db_path()
        if not isinstance(self.db_path, str) or not self.db_path:
            raise ValueError("invalid db_path")
        self.encoder = BochnerUnitaryEncoder(dim=self.dim)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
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
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._managed_connection() as conn:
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
            cap.write_branch(role, self.encoder.encode_text(concept_text), weight=item["weight"])
            branch_map[role] = concept_text

        uri = encode_ntp_uri(cap, quantize_fp16=True)
        summary_text = f"{topic} " + " ".join(branch_map.values())
        topic_vec = self.encoder.encode_text(summary_text).astype(np.float16).tobytes()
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
    ) -> List[Dict[str, Any]]:
        """Ranks episodes by cosine similarity of configured text-feature vectors."""
        query_text = _text(query_text, "query_text")
        if role_to_unbind is not None:
            role_to_unbind = _text(role_to_unbind, "role_to_unbind")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= _MAX_TOP_K:
            raise ValueError("invalid top_k")
        if candidate_concepts is not None:
            if not isinstance(candidate_concepts, list) or len(candidate_concepts) > _MAX_BRANCHES:
                raise ValueError("invalid candidate_concepts")
            candidate_concepts = [_text(c, "candidate_concept") for c in candidate_concepts]
        q_vec = self.encoder.encode_text(query_text)
        # The scoring query deliberately omits the (large) ntp_uri column: the
        # capsule URI is only needed for the top-k winners.  Skipping it cuts
        # the bytes fetched per recall dramatically for large stores.
        with self._managed_connection() as conn:
            rows = conn.execute(
                "SELECT id, session_id, topic, roles_json, topic_vec_f16, created_at FROM episodes"
            ).fetchall()

        valid_rows = []
        for ep_id, sess, topic, roles_js, blob, ts in rows:
            try:
                if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != self.dim * np.dtype(np.float16).itemsize:
                    continue
                role_dict = json.loads(roles_js)
                if not isinstance(role_dict, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in role_dict.items()):
                    continue
            except (ValueError, TypeError, json.JSONDecodeError, UnicodeError, OverflowError):
                continue
            valid_rows.append((ep_id, sess, topic, role_dict, ts, bytes(blob)))

        # Score every stored vector in one matrix-vector product instead of a
        # Python loop over rows; invalid/NaN rows are still skipped exactly as
        # in the per-row path.
        scored = []
        if valid_rows:
            mat = np.frombuffer(
                b"".join(row[5] for row in valid_rows), dtype=np.float16
            ).reshape(len(valid_rows), self.dim).astype(np.float64)
            finite = np.all(np.isfinite(mat), axis=1)
            norms = np.linalg.norm(mat, axis=1)
            q_norm = float(np.linalg.norm(q_vec))
            sims = np.zeros(len(valid_rows), dtype=np.float64)
            good = finite & (norms >= 1e-15) & (q_norm >= 1e-15)
            sims[good] = (mat[good] @ q_vec) / (norms[good] * q_norm)
            keep = np.flatnonzero(finite)
            order = keep[np.argsort(-sims[keep], kind="stable")]
            scored = [
                (float(sims[i]), *valid_rows[i][:5]) for i in order[:top_k]
            ]

        uris: Dict[int, str] = {}
        if scored:
            ids = [entry[1] for entry in scored]
            placeholders = ",".join("?" for _ in ids)
            with self._managed_connection() as conn:
                for ep_id, uri in conn.execute(
                    f"SELECT id, ntp_uri FROM episodes WHERE id IN ({placeholders})", tuple(ids)
                ).fetchall():
                    uris[int(ep_id)] = uri

        results = []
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
                    unbound = cap.read_branch(role_to_unbind)
                    pool = candidate_concepts if candidate_concepts else list(set(role_dict.values()))
                    if pool:
                        ranked = sorted(
                            [(c, round(cosine_similarity(unbound, self.encoder.encode_text(c)), 4)) for c in pool],
                            key=lambda z: z[1], reverse=True,
                        )
                        entry["unbound_role"] = role_to_unbind
                        entry["top_decoded_concept"] = ranked[0][0]
                        entry["top_decoded_cosine"] = ranked[0][1]
                except (ValueError, TypeError, json.JSONDecodeError, UnicodeError, OverflowError):
                    continue
            results.append(entry)
        return results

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
