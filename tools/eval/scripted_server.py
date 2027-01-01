"""Local scripted SSE transport for offline harness demonstrations and tests."""
from __future__ import annotations

import http.server
import json
import socketserver
import threading
from typing import Any


def _make_sse_chunk(delta: dict[str, Any], finish_reason: str | None = None, usage: dict[str, Any] | None = None) -> bytes:
    payload: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


class MockOpenAIServer:
    """Tiny local OpenAI SSE server scripted per request for real `.build/release/ink` tests."""

    def __init__(self, handler_fn, has_helper=False):
        self.handler_fn = handler_fn
        self.has_helper = has_helper     # what `ink-server --helper` reports
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "helper": outer.has_helper}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/v1/suffix/stats":
                    body = json.dumps({"enabled": True, "tokens": 128, "capacity": 262144}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req_json = json.loads(raw.decode("utf-8")) if raw else {}
                if self.path == "/v1/suffix/seed":
                    body = json.dumps({"files_indexed": 1, "tokens_added": 42, "total_tokens": 170, "capacity": 262144}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                outer.requests.append(req_json)
                turn_resp = outer.handler_fn(req_json)
                if "error" in turn_resp:
                    body = json.dumps({"error": turn_resp["error"]}).encode()
                    self.send_response(400)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                usage = {
                    "prompt_tokens": 120 + 20 * len(req_json.get("messages", [])),
                    "completion_tokens": 35,
                    "prompt_tokens_details": {"cached_tokens": 100},
                }
                usage |= turn_resp.get("usage", {})
                if turn_resp.get("reasoning"):
                    self.wfile.write(_make_sse_chunk({"reasoning_content": turn_resp["reasoning"]}))
                if turn_resp.get("tool_calls"):
                    self.wfile.write(_make_sse_chunk({"tool_calls": turn_resp["tool_calls"]}))
                    self.wfile.write(_make_sse_chunk({}, finish_reason=turn_resp.get("finish_reason", "tool_calls"), usage=usage))
                else:
                    if turn_resp.get("content", "done"):
                        self.wfile.write(_make_sse_chunk({"content": turn_resp.get("content", "done")}))
                    self.wfile.write(_make_sse_chunk({}, finish_reason=turn_resp.get("finish_reason", "stop"), usage=usage))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._httpd.shutdown()
        self._httpd.server_close()
