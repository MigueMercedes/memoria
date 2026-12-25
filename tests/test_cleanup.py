"""scripts/apply-cleanup.py against a stub HTTP server: dry run by default, then --apply."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/apply-cleanup.py"


class CleanupTest(unittest.TestCase):
    def test_dry_run_then_apply(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps({"delete": ["a", "a"], "scope": {"a": "shared", "b": "alex", "c": "shared"}}))
            cmd = [sys.executable, str(SCRIPT), "--plan", str(plan), "--url", f"http://127.0.0.1:{server.server_port}"]
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(calls, [])
            subprocess.run([*cmd, "--apply"], check=True, capture_output=True)
        self.assertEqual(calls, [("/v1/forget", {"id": "a"}), ("/v1/update", {"id": "b", "scope": "alex"}),
                                 ("/v1/update", {"id": "c", "scope": "shared"})])


if __name__ == "__main__":
    unittest.main()
