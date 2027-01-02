"""End-to-end MCP JSON-RPC stdio smoke test via a real subprocess."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestMcpStdio(unittest.TestCase):

    def test_initialize_compose_decode_memory_over_stdio(self):
        tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
        db = os.path.join(tmp, f"mcp_stdio_{os.getpid()}_{id(self)}.sqlite")
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(db + ext):
                os.remove(db + ext)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(ROOT, "src") + os.pathsep + env.get("PYTHONPATH", "")
        env["HOLONEURALESE_MEMORY_DB"] = db
        proc = subprocess.Popen(
            [sys.executable, "-m", "holoneuralese.mcp_server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env, cwd=ROOT,
        )
        try:
            def send(req):
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()

            def call(req):
                send(req)
                line = proc.stdout.readline()
                self.assertTrue(line, "server closed stdout early")
                return json.loads(line)

            init = call({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
            self.assertEqual(init["result"]["serverInfo"]["name"], "holoneuralese-mcp")
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools = call({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            self.assertEqual(len(tools["result"]["tools"]), 21)
            comp = call({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "holo_compose_capsule", "arguments": {
                    "branches": [{"role": "goal", "concept": "ship_ft"},
                                 {"role": "risk", "concept": "timeout_bug"}],
                    "dim": 128, "bits": "g4",
                }},
            })
            payload = json.loads(comp["result"]["content"][0]["text"])
            self.assertEqual(payload["quantization"], "g4")
            dec = call({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "holo_decode_all", "arguments": {
                    "ntp_uri": payload["ntp_uri"],
                    "candidate_concepts": ["ship_ft", "timeout_bug", "other"],
                    "refine_passes": 8,
                }},
            })
            out = json.loads(dec["result"]["content"][0]["text"])
            self.assertEqual(out["decoded"]["goal"]["concept"], "ship_ft")
            self.assertEqual(out["decoded"]["risk"]["concept"], "timeout_bug")
            commit = call({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "holo_memory_commit", "arguments": {
                    "session_id": "s1", "topic": "jwt timeout",
                    "branches": [{"role": "cause", "concept": "expired clock skew"}],
                }},
            })
            self.assertFalse(commit["result"]["isError"])
            rec = call({
                "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": {"name": "holo_memory_recall", "arguments": {
                    "query_text": "jwt timeout", "session_id": "s1", "top_k": 1,
                }},
            })
            matches = json.loads(rec["result"]["content"][0]["text"])["matches"]
            self.assertEqual(matches[0]["topic"], "jwt timeout")
            proc.stdin.close()
            proc.wait(timeout=10)
            self.assertEqual(proc.returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(db + ext):
                    os.remove(db + ext)


if __name__ == "__main__":
    unittest.main()
