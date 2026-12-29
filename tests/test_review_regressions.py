import unittest
from pathlib import Path

import holoneuralese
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


if __name__ == "__main__":
    unittest.main()
