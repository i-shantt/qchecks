"""A stand-in for llama-server, used to dry-run the Colab notebook without a GPU or a model.

It accepts the llama-server flags the notebook passes and serves the test oracle over HTTP:
  -c / -np                 context per slot = c / np tokens (requests beyond it get HTTP 400)
  --no-jinja               tool calls come back as text (no tool-call parser)
  --chat-template-file F   tool results are lost (a template that does not render them)
Other flags are ignored. GET /health returns 200; GET /props reports the per-slot n_ctx.
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, str(ROOT / "tests"))

from faultproxy import Faults  # noqa: E402
from fake_server import Oracle  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("-c", type=int, default=16384)
    p.add_argument("-np", type=int, default=1)
    p.add_argument("--no-jinja", action="store_true")
    p.add_argument("--chat-template-file")
    a, _ = p.parse_known_args()
    faults = None
    if a.no_jinja:
        faults = Faults(tool_calls_as_text=True)
    elif a.chat_template_file:
        faults = Faults(blank_tool_results=True)
    oracle = Oracle(context_limit=a.c // a.np, faults=faults)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, status, data):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/props"):
                return self._send(200, {"default_generation_settings": {"n_ctx": a.c // a.np}, "total_slots": a.np})
            self._send(200, {"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if oracle.faults:
                body = oracle.faults.request(body)
            status, data = oracle.answer(body)
            if status == 200 and oracle.faults:
                data = oracle.faults.response(data)
            self._send(status, data)

    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
