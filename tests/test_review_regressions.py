import unittest

import holoneuralese
from holoneuralese.mcp_server import handle_jsonrpc_request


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


if __name__ == "__main__":
    unittest.main()
