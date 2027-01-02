"""Tests for episodic memory listing, stats, CLI and MCP exposure."""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from holoneuralese import EpisodicMemoryStore
from holoneuralese.cli import main as cli_main
from holoneuralese.mcp_server import handle_jsonrpc_request


class TestMemoryListAndStats(unittest.TestCase):

    def test_memory_list_stats_cli_and_mcp(self):
        tmp = tempfile.mkdtemp(
            prefix="mem_list_",
            dir=os.environ.get("TMPDIR", tempfile.gettempdir()),
        )
        db = os.path.join(tmp, "memory.sqlite")
        store = EpisodicMemoryStore(db_path=db, dim=128)
        try:
            e1 = store.commit_episode(
                "s1", "first topic",
                [{"role": "a", "concept": "alpha"},
                 {"role": "b", "concept": "beta"}],
            )
            e2 = store.commit_episode(
                "s2", "second topic",
                [{"role": "a", "concept": "gamma"}],
            )
            e3 = store.commit_episode(
                "s1", "third topic",
                [{"role": "a", "concept": "alpha"}],
            )
            all_eps = store.list_episodes()
            self.assertEqual(
                [e["episode_id"] for e in all_eps],
                [e1["episode_id"], e2["episode_id"], e3["episode_id"]],
            )
            self.assertEqual(all_eps[0]["session_id"], "s1")
            self.assertEqual(all_eps[0]["topic"], "first topic")
            self.assertEqual(all_eps[0]["stored_branches"], 2)
            self.assertEqual(all_eps[1]["stored_branches"], 1)
            self.assertNotIn("ntp_uri", all_eps[0])
            self.assertNotIn("roles", all_eps[0])

            s1 = store.list_episodes(session_id="s1")
            self.assertEqual(
                [e["episode_id"] for e in s1],
                [e1["episode_id"], e3["episode_id"]],
            )
            self.assertEqual(
                [e["episode_id"] for e in store.list_episodes(limit=1)],
                [e1["episode_id"]],
            )
            self.assertEqual(
                [e["episode_id"] for e in store.list_episodes(limit=1, offset=1)],
                [e2["episode_id"]],
            )
            self.assertEqual(store.list_episodes(offset=10), [])
            for bad in (
                {"limit": 0}, {"limit": 201}, {"limit": True},
                {"offset": -1}, {"offset": True}, {"session_id": ""},
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    store.list_episodes(**bad)

            stats = store.stats()
            self.assertEqual(stats["dim"], 128)
            self.assertEqual(stats["episodes"], 3)
            self.assertEqual(stats["sessions"], 2)
            self.assertIsNotNone(stats["earliest_created_at"])
            self.assertLessEqual(
                stats["earliest_created_at"], stats["latest_created_at"]
            )

            # CLI list/stats
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main([
                    "memory-list", "--db", db, "--session-id", "s1",
                    "--limit", "5",
                ])
            cli_list = json.loads(buf.getvalue())
            self.assertEqual(cli_list["count"], 2)
            self.assertEqual(cli_list["session_id"], "s1")
            self.assertEqual(
                [e["episode_id"] for e in cli_list["episodes"]],
                [e1["episode_id"], e3["episode_id"]],
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(["memory-stats", "--db", db])
            cli_stats = json.loads(buf.getvalue())
            self.assertEqual(cli_stats["episodes"], 3)
            self.assertEqual(cli_stats["sessions"], 2)

            # MCP list
            os.environ["HOLONEURALESE_MEMORY_DB"] = db
            try:
                resp = handle_jsonrpc_request({
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "holo_memory_list", "arguments": {
                        "session_id": "s1", "limit": 5, "offset": 0,
                    }},
                })
                payload = json.loads(resp["result"]["content"][0]["text"])
                self.assertEqual(payload["count"], 2)
                self.assertEqual(payload["session_id"], "s1")
                self.assertEqual(
                    [e["episode_id"] for e in payload["episodes"]],
                    [e1["episode_id"], e3["episode_id"]],
                )
                for bad_args in (
                    {"limit": 0}, {"limit": 201}, {"limit": True},
                    {"offset": -1}, {"offset": True}, {"session_id": ""},
                ):
                    bad_resp = handle_jsonrpc_request({
                        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                        "params": {"name": "holo_memory_list",
                                   "arguments": bad_args},
                    })
                    self.assertIn("error", bad_resp)
                stats_resp = handle_jsonrpc_request({
                    "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {"name": "holo_memory_stats", "arguments": {}},
                })
                stats_payload = json.loads(
                    stats_resp["result"]["content"][0]["text"]
                )
                self.assertEqual(stats_payload["dim"], 1024)
                self.assertEqual(stats_payload["episodes"], 3)
                self.assertEqual(stats_payload["sessions"], 2)
                self.assertIsNotNone(stats_payload["earliest_created_at"])
                for bad_args in ({"extra": 1}, {"dim": 128}):
                    bad_resp = handle_jsonrpc_request({
                        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                        "params": {"name": "holo_memory_stats",
                                   "arguments": bad_args},
                    })
                    self.assertIn("error", bad_resp)
                    self.assertEqual(bad_resp["error"]["code"], -32602)
                listing = handle_jsonrpc_request({
                    "jsonrpc": "2.0", "id": 3, "method": "tools/list",
                })
                names = {t["name"] for t in listing["result"]["tools"]}
                self.assertEqual(len(names), 21)
                self.assertIn("holo_memory_list", names)
                self.assertIn("holo_memory_stats", names)
            finally:
                os.environ.pop("HOLONEURALESE_MEMORY_DB", None)
        finally:
            store.close()
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
