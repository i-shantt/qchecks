"""Fault-injection proxy for the seeded-fault validation.

It sits between qchecks and an OpenAI-format server and injects exactly one kind of fault,
each modelled on a provider misconfiguration:

  --drop-params a,b        remove request fields (e.g. temperature,top_p,top_k,seed, or
                           stop,max_tokens, or response_format): a gateway or server that
                           silently ignores parameters
  --tool-calls-as-text     move structured tool_calls back into content as raw
                           <tool_call>{...}</tool_call> text: a server without a tool-call parser
  --strip-reasoning        delete reasoning_content from responses: a provider that drops the
                           reasoning channel
  --blank-tool-results     send tool-result messages with empty content: a chat template that
                           loses tool results
  --truncate-chars N       silently cut the longest user message from its start until all message
                           content fits in N characters: silent prompt truncation

Only POST /v1/chat/completions (non-streaming) is modified; everything else passes through.
Standard library only.
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


class Faults:
    def __init__(self, drop_params=(), tool_calls_as_text=False, strip_reasoning=False, blank_tool_results=False,
                 truncate_chars=0):
        self.drop_params = set(drop_params)
        self.tool_calls_as_text = tool_calls_as_text
        self.strip_reasoning = strip_reasoning
        self.blank_tool_results = blank_tool_results
        self.truncate_chars = truncate_chars

    def request(self, body: dict) -> dict:
        for p in self.drop_params:
            body.pop(p, None)
        msgs = body.get("messages") or []
        if self.blank_tool_results:
            for m in msgs:
                if m.get("role") == "tool":
                    m["content"] = ""
        if self.truncate_chars:
            total = sum(len(m.get("content") or "") for m in msgs if isinstance(m.get("content"), str))
            excess = total - self.truncate_chars
            if excess > 0:
                users = [m for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str)]
                if users:
                    big = max(users, key=lambda m: len(m["content"]))
                    big["content"] = big["content"][min(excess, len(big["content"])):]
        return body

    def response(self, data: dict) -> dict:
        for ch in data.get("choices") or []:
            msg = ch.get("message") or {}
            if self.strip_reasoning:
                msg.pop("reasoning_content", None)
                msg.pop("reasoning", None)
            if self.tool_calls_as_text and msg.get("tool_calls"):
                parts = [msg.get("content") or ""]
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = fn.get("arguments")
                    parts.append("<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args}) + "\n</tool_call>")
                msg["content"] = "\n".join(p for p in parts if p)
                msg.pop("tool_calls", None)
                ch["finish_reason"] = "stop"
        return data


def make_handler(upstream: str, faults: Faults):
    u = urlsplit(upstream)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _forward(self, method: str, body: bytes | None):
            conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
            if body is not None:
                headers["content-length"] = str(len(body))
            conn.request(method, self.path, body=body, headers=headers)
            r = conn.getresponse()
            return r.status, r.getheader("content-type", "application/json"), r.read()

        def _reply(self, status: int, ctype: str, payload: bytes):
            self.send_response(status)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self._reply(*self._forward("GET", None))

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.path.rstrip("/").endswith("/chat/completions"):
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError:
                    body = None
                if isinstance(body, dict) and not body.get("stream"):
                    raw = json.dumps(faults.request(body)).encode()
                    status, ctype, out = self._forward("POST", raw)
                    if status == 200:
                        try:
                            out = json.dumps(faults.response(json.loads(out))).encode()
                        except json.JSONDecodeError:
                            pass
                    return self._reply(status, ctype, out)
            self._reply(*self._forward("POST", raw))

    return H


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, help="e.g. http://127.0.0.1:8091")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--drop-params", default="")
    p.add_argument("--tool-calls-as-text", action="store_true")
    p.add_argument("--strip-reasoning", action="store_true")
    p.add_argument("--blank-tool-results", action="store_true")
    p.add_argument("--truncate-chars", type=int, default=0)
    a = p.parse_args(argv)
    f = Faults([x for x in a.drop_params.split(",") if x], a.tool_calls_as_text, a.strip_reasoning,
               a.blank_tool_results, a.truncate_chars)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.upstream, f))
    print(f"faultproxy on :{a.port} -> {a.upstream}", file=sys.stderr, flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
