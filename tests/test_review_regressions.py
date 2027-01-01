import gc
import os
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

import holoneuralese
from holoneuralese import EpisodicMemoryStore, fast_bind, fast_unbind
from holoneuralese.mcp_server import handle_jsonrpc_request


ROOT = Path(__file__).resolve().parents[1]


class TestReviewRegressions(unittest.TestCase):
    def test_mcp_server_supports_ping(self):
        response = handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 17, "method": "ping"}
        )
        self.assertEqual(response, {"jsonrpc": "2.0", "id": 17, "result": {}})

    def test_mcp_surgical_redact_schema_requires_specific_concept(self):
        response = handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 18, "method": "tools/list"}
        )
        tool = next(
            item
            for item in response["result"]["tools"]
            if item["name"] == "holo_surgical_redact"
        )
        self.assertIn("specific_concept", tool["inputSchema"]["required"])

    def test_mcp_initialize_reports_current_package_version(self):
        response = handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 19, "method": "initialize"}
        )
        self.assertEqual(
            response["result"]["serverInfo"]["version"], holoneuralese.__version__
        )

    def test_mcp_winsorize_sigma_schema_matches_runtime_limit(self):
        response = handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 20, "method": "tools/list"}
        )
        tool = next(
            item
            for item in response["result"]["tools"]
            if item["name"] == "holo_decode_all"
        )
        schema = tool["inputSchema"]["properties"]["winsorize_sigma"]
        self.assertEqual(schema.get("exclusiveMinimum"), 0)
        self.assertEqual(schema.get("maximum"), 1_000_000)
        fallback_schema = tool["inputSchema"]["properties"][
            "energy_fallback_margin"
        ]
        self.assertEqual(fallback_schema.get("minimum"), 0)
        self.assertEqual(fallback_schema.get("maximum"), 1)
        self.assertIn("ntp_uris", tool["inputSchema"]["properties"])
        self.assertEqual(
            tool["inputSchema"]["properties"]["diversity_method"]["enum"],
            ["mean", "median", "auto", "polarity_mean"],
        )
        auto_schema = tool["inputSchema"]["properties"]["auto_gap_factor"]
        self.assertEqual(auto_schema.get("exclusiveMinimum"), 0)
        self.assertEqual(auto_schema.get("maximum"), 1_000_000)

    def test_pypi_workflow_uses_pinned_trusted_publishing(self):
        workflow = (
            ROOT / ".github" / "workflows" / "publish-pypi.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("contents: read", workflow)
        self.assertIn("id-token: write", workflow)
        self.assertIn("if: github.event_name == 'release'", workflow)
        self.assertIn(
            "pypa/gh-action-pypi-publish@81e9d935c883d0b210363ab89cf05f3894778450",
            workflow,
        )
        self.assertIn("packages-dir: dist/", workflow)

    def test_native_accelerators_reject_invalid_vector_inputs(self):
        with self.assertRaises(ValueError):
            fast_bind(np.ones(8), np.ones(4))
        with self.assertRaises(ValueError):
            fast_unbind(np.ones(8), np.ones(4))
        with self.assertRaises(ValueError):
            fast_bind(np.ones((2, 4)), np.ones((2, 4)))
        with self.assertRaises(ValueError):
            fast_unbind(np.ones((2, 4)), np.ones((2, 4)))

    def test_episodic_memory_closes_connections_without_resource_warning(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_file = os.path.join(tmp_dir, "memory.sqlite")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                store = EpisodicMemoryStore(db_path=db_file, dim=128)
                episode_ids = []
                for index in range(8):
                    episode = store.commit_episode(
                        f"session-{index}",
                        "topic",
                        [{"role": "root_cause", "concept": "database cleanup"}],
                    )
                    episode_ids.append(episode["episode_id"])
                    store.recall_semantic("database cleanup", top_k=1)
                store.merge_episodes(episode_ids[:2])
                store.close()
                del store
                gc.collect()

            self.assertFalse(
                [
                    warning
                    for warning in caught
                    if "unclosed database" in str(warning.message)
                ],
                "EpisodicMemoryStore left SQLite connections open",
            )

    def test_release_metadata_and_readme_are_consistent(self):
        initialize = handle_jsonrpc_request(
            {"jsonrpc": "2.0", "id": 20, "method": "initialize"}
        )
        self.assertEqual(holoneuralese.__version__, "2.1.0")
        self.assertEqual(
            initialize["result"]["serverInfo"]["version"],
            holoneuralese.__version__,
        )

        cli = (ROOT / "src" / "holoneuralese" / "cli.py").read_text(encoding="utf-8")
        cargo = (ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8")
        cargo_lock = (ROOT / "rust" / "Cargo.lock").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("HOLONEURALESE v2.1.0", cli)
        self.assertIn('version = "2.1.0"', cargo)
        self.assertIn(
            'name = "holoneuralese-rs"\nversion = "2.1.0"', cargo_lock
        )
        self.assertIn(
            "Run all 208 mathematical & MCP JSON-RPC unit tests", readme
        )
        self.assertIn("Exposes **20 live MCP tools (`v2.1.0`)**", readme)
        self.assertIn("MCP%20Server-20%20Tools", readme)


if __name__ == "__main__":
    unittest.main()
