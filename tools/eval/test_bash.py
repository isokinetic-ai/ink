"""Check container-only dispatch without needing a running virtual machine."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripted_server import MockOpenAIServer

INK = Path(__file__).resolve().parents[2] / ".build/release/ink"


@unittest.skipUnless(INK.exists(), "build ink first")
class BashTests(unittest.TestCase):
    def test_no_host_fallback(self):
        proc = subprocess.run([str(INK), "--bash", "--allow-exec", "-p", "demo"], capture_output=True, timeout=5)
        self.assertEqual(proc.returncode, 2)

    def test_command_as_one_argument(self):
        def handler(req):
            count = sum(m["role"] == "tool" for m in req["messages"])
            if count == 2:
                return {"content": "done"}
            if count == 1:
                return {"tool_calls": [{"index": 0, "id": "bad", "function":
                        {"name": "bash", "arguments": json.dumps({"code": "echo invalid"})}}]}
            return {"tool_calls": [{"index": 0, "id": "one", "function":
                    {"name": "bash", "arguments": json.dumps({"command": "echo hello; exit 7"})}}]}

        with tempfile.TemporaryDirectory() as tmp, MockOpenAIServer(handler) as srv:
            fake = Path(tmp) / "container"
            fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\nexit 7\n')
            fake.chmod(0o700)
            trace = Path(tmp) / "trace.json"
            subprocess.run([str(INK), "--server", srv.url, "--dir", tmp, "--trace", str(trace),
                            "--quiet", "--bash", "--container", "vm", "--container-bin", str(fake),
                            "-p", "test"], check=True, timeout=10)
            data = json.loads(trace.read_text())
            self.assertEqual([t["function"]["name"] for t in srv.requests[0]["tools"]], ["bash"])
            result = data["turns"][0]["tool_results"][0]
            self.assertEqual(result["stdout"].splitlines()[-3:], ["/bin/bash", "-c", "echo hello; exit 7"])
            self.assertIn("7", result["error"])
            bad = data["turns"][1]["tool_results"][0]
            self.assertIn("expects one string", bad["error"])
            self.assertEqual(bad["stdout"], "")


if __name__ == "__main__":
    unittest.main()
