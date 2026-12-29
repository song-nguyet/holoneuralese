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
import os
import sqlite3
import time
from typing import Any, Dict, Iterator, List, Optional
import numpy as np

from .unitary_hrr import HolographicThoughtCapsule, cosine_similarity
from .semantic_rff import BochnerUnitaryEncoder
from .capsule import encode_ntp_uri, decode_ntp_uri


def default_memory_db_path() -> str:
    env_p = os.environ.get("HOLONEURALESE_MEMORY_DB")
    if env_p:
        return env_p
    base = os.path.join(os.path.expanduser("~"), ".holoneuralese")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "episodic_memory.sqlite")


class EpisodicMemoryStore:
    def __init__(self, db_path: Optional[str] = None, dim: int = 1024):
        self.db_path = db_path or default_memory_db_path()
        self.dim = dim
        self.encoder = BochnerUnitaryEncoder(dim=dim)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @contextmanager
    def _managed_connection(self) -> Iterator[sqlite3.Connection]:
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

    def commit_episode(
        self,
        session_id: str,
        topic: str,
        branches: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Encodes text-feature branches into one capsule and persists it to SQLite."""
        cap = HolographicThoughtCapsule(dim=self.dim)
        branch_map = {}
        for item in branches:
            role = str(item["role"])
            concept_text = str(item["concept"])
            weight = float(item.get("weight", 1.0))
            v = self.encoder.encode_text(concept_text)
            cap.write_branch(role, v, weight=weight)
            branch_map[role] = concept_text

        uri = encode_ntp_uri(cap, quantize_fp16=True)
        # Index vector combines topic + all branch concept texts via Bochner unitary encoding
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
        q_vec = self.encoder.encode_text(query_text)
        with self._managed_connection() as conn:
            rows = conn.execute(
                "SELECT id, session_id, topic, ntp_uri, roles_json, topic_vec_f16, created_at FROM episodes"
            ).fetchall()

        scored = []
        for ep_id, sess, topic, uri, roles_js, blob, ts in rows:
            t_vec = np.frombuffer(blob, dtype=np.float16).astype(np.float64)
            if t_vec.shape[0] != self.dim:
                continue
            sim = cosine_similarity(q_vec, t_vec)
            scored.append((sim, ep_id, sess, topic, uri, json.loads(roles_js), ts))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sim, ep_id, sess, topic, uri, role_dict, ts in scored[:top_k]:
            entry: Dict[str, Any] = {
                "episode_id": ep_id,
                "session_id": sess,
                "topic": topic,
                "semantic_resonance": round(sim, 4),
                "ntp_uri": uri,
                "roles": list(role_dict.keys()),
            }
            if role_to_unbind:
                cap, _ = decode_ntp_uri(uri)
                unbound = cap.read_branch(role_to_unbind)
                pool = candidate_concepts if candidate_concepts else list(set(role_dict.values()))
                if pool:
                    ranked = sorted(
                        [(c, round(cosine_similarity(unbound, self.encoder.encode_text(c)), 4)) for c in pool],
                        key=lambda z: z[1],
                        reverse=True,
                    )
                    entry["unbound_role"] = role_to_unbind
                    entry["top_decoded_concept"] = ranked[0][0]
                    entry["top_decoded_cosine"] = ranked[0][1]
            results.append(entry)
        return results

    def merge_episodes(self, episode_ids: List[int]) -> Dict[str, Any]:
        """Algebraically superimposes multiple past episodes into one consolidated working-memory URI."""
        if not episode_ids:
            raise ValueError("episode_ids cannot be empty")
        placeholders = ",".join("?" for _ in episode_ids)
        with self._managed_connection() as conn:
            rows = conn.execute(
                f"SELECT id, ntp_uri FROM episodes WHERE id IN ({placeholders})",
                tuple(episode_ids),
            ).fetchall()
        if not rows:
            raise ValueError("No matching episodes found")

        merged = HolographicThoughtCapsule(dim=self.dim)
        roles_union = []
        for _, uri in rows:
            cap, _ = decode_ntp_uri(uri)
            if cap.dim == self.dim:
                merged.psi += cap.psi
                for r in cap.manifest_roles:
                    if r not in roles_union:
                        roles_union.append(r)
        merged.psi /= max(1, len(rows))
        merged.manifest_roles = roles_union
        return {
            "merged_episode_count": len(rows),
            "roles": roles_union,
            "consolidated_ntp_uri": encode_ntp_uri(merged, quantize_fp16=True),
        }
