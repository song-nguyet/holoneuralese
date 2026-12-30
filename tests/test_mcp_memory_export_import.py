"""Tests for holo_memory_export / holo_memory_import MCP tools."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import mcp_server


class TestMcpMemoryExportImport(unittest.TestCase):

    def setUp(self):
        self.tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        tag = f"{os.getpid()}_{id(self)}"
        self.db1 = os.path.join(self.tmp, f"mcp_exp1_{tag}.sqlite")
        self.db2 = os.path.join(self.tmp, f"mcp_exp2_{tag}.sqlite")
        self._old = os.environ.get("HOLONEURALESE_MEMORY_DB")
        self._cleanup()

    def tearDown(self):
        self._cleanup()
        if self._old is None:
            os.environ.pop("HOLONEURALESE_MEMORY_DB", None)
        else:
            os.environ["HOLONEURALESE_MEMORY_DB"] = self._old
        for db in (self.db1, self.db2):
            store = mcp_server._MEMORY_STORES.pop(db, None)
            if store is not None:
                store.close()

    def _cleanup(self):
        for db in (self.db1, self.db2):
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(db + ext):
                    os.remove(db + ext)

    def _call(self, name, args, req_id=1):
        return mcp_server.handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
            "params": {"name": name, "arguments": args},
        })

    def _payload(self, resp):
        self.assertFalse(resp["result"]["isError"])
        return json.loads(resp["result"]["content"][0]["text"])

    def test_export_import_roundtrip_via_mcp(self):
        os.environ["HOLONEURALESE_MEMORY_DB"] = self.db1
        c1 = self._payload(self._call("holo_memory_commit", {
            "session_id": "s1", "topic": "jwt timeout",
            "branches": [{"role": "cause", "concept": "expired clock skew"}],
        }, 1))
        c2 = self._payload(self._call("holo_memory_commit", {
            "session_id": "s2", "topic": "rust fft",
            "branches": [{"role": "cause", "concept": "cache line alignment"}],
        }, 2))
        exp = self._payload(self._call("holo_memory_export", {
            "episode_ids": [c1["episode_id"], c2["episode_id"]],
        }, 3))
        self.assertEqual(exp["count"], 2)
        records = exp["records"]
        self.assertEqual(records[0]["topic"], "jwt timeout")
        self.assertEqual(set(records[0]), {"session_id", "topic", "ntp_uri", "roles", "created_at"})

        # import into a second database with one invalid record mixed in
        os.environ["HOLONEURALESE_MEMORY_DB"] = self.db2
        bad = dict(records[0], ntp_uri="ntp1://bad")
        imp = self._payload(self._call("holo_memory_import", {
            "records": records + [bad],
        }, 4))
        self.assertEqual(imp, {"imported": 2, "skipped_invalid": 1, "skipped_duplicate": 0})
        again = self._payload(self._call("holo_memory_import", {"records": records}, 5))
        self.assertEqual(again, {"imported": 0, "skipped_invalid": 0, "skipped_duplicate": 2})
        q = self._payload(self._call("holo_memory_recall", {
            "query_text": "jwt timeout", "role_to_unbind": "cause",
            "candidate_concepts": ["expired clock skew", "cache line alignment"], "top_k": 1,
        }, 6))
        self.assertEqual(q["matches"][0]["topic"], "jwt timeout")
        self.assertEqual(q["matches"][0]["top_decoded_concept"], "expired clock skew")

    def test_memory_delete_via_mcp(self):
        os.environ["HOLONEURALESE_MEMORY_DB"] = self.db1
        c1 = self._payload(self._call("holo_memory_commit", {
            "session_id": "s1", "topic": "jwt timeout",
            "branches": [{"role": "cause", "concept": "expired clock skew"}],
        }, 1))
        c2 = self._payload(self._call("holo_memory_commit", {
            "session_id": "s2", "topic": "rust fft",
            "branches": [{"role": "cause", "concept": "cache line alignment"}],
        }, 2))
        res = self._payload(self._call("holo_memory_delete", {
            "episode_ids": [c1["episode_id"], 999],
        }, 3))
        self.assertEqual(res, {"deleted": 1, "requested": 2})
        rec = self._payload(self._call("holo_memory_recall", {
            "query_text": "rust fft", "top_k": 10,
        }, 4))
        self.assertEqual([h["episode_id"] for h in rec["matches"]], [c2["episode_id"]])
        missing = self._payload(self._call("holo_memory_delete", {
            "episode_ids": [999],
        }, 5))
        self.assertEqual(missing, {"deleted": 0, "requested": 1})

    def test_validation_errors(self):
        os.environ["HOLONEURALESE_MEMORY_DB"] = self.db1
        bad = self._call("holo_memory_export", {"episode_ids": []})
        self.assertIn("error", bad)
        bad = self._call("holo_memory_export", {"episode_ids": [1, 2, "x"]})
        self.assertIn("error", bad)
        bad = self._call("holo_memory_import", {"records": ["not a dict"]})
        self.assertIn("error", bad)
        bad = self._call("holo_memory_import", {"records": []})
        self.assertIn("error", bad)
        tools = mcp_server.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 9, "method": "tools/list"})
        names = {t["name"] for t in tools["result"]["tools"]}
        self.assertIn("holo_memory_export", names)
        self.assertIn("holo_memory_import", names)


if __name__ == "__main__":
    unittest.main()
