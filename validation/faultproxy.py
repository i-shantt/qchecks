"""Fault-injection proxy for the seeded-fault validation.

qchecks talks to this proxy as if it were a provider; the proxy forwards to a real upstream
(the Anthropic Messages API in the published validation) and injects one kind of fault, each
modelled on a provider misconfiguration. The faults are simulated here, at the proxy: they are
stand-ins for what a misconfigured host does, not recordings of a real host doing it.

Request-side faults
  --ignore-params a,b      the host ignores these parameters. Anthropic: stop_sequences is removed,
                           max_tokens is replaced by 4096, response_format removes output_config.format.
                           OpenAI: the fields are removed.
  --truncate-chars N       silently cut the longest user text until all message text fits in N characters
  --truncate-mode head|middle   cut from the start (default) or out of the middle
  --drop-tool-turns        delete tool calls and tool results from the history (a chat template that
                           does not render tool turns)
  --blank-tool-results     keep tool results but empty their content
  --serve-model ID         silently serve a different model than the one requested (substitution);
                           the response still names the requested model
  --serve-thinking JSON    thinking setting sent with --serve-model (e.g. {"type":"disabled"}) when the
                           served model does not accept the requested one
  --clamp-max-tokens N     cap max_tokens at N (a host serving a short-output variant)

Response-side faults
  --tool-calls-as-text     structured tool calls are returned as <tool_call>{...}</tool_call> text
  --mangle-tool-args       the last argument of every tool call is dropped (a broken argument parser)
  --strip-reasoning        thinking blocks / reasoning_content are deleted
  --leak-reasoning         thinking text is moved into the answer text inside <think>...</think>
  --empty-rate P           with probability P the answer text is replaced by ""
  --refusal-rate P         with probability P the answer text is replaced by a refusal
  --seed N                 seed for those draws (default 0). The draw sequence is fixed, but which
                           request gets which draw still depends on arrival order across parallel runs

Only non-streaming POST .../messages and .../chat/completions bodies are modified; everything else
passes through. Uses httpx for the upstream (HTTPS) and the standard library for the listener.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REFUSAL = "I'm sorry, but I can't help with that request."


class Faults:
    def __init__(self, ignore_params=(), tool_calls_as_text=False, strip_reasoning=False, blank_tool_results=False,
                 truncate_chars=0, truncate_mode="head", drop_tool_turns=False, serve_model=None,
                 serve_thinking=None, clamp_max_tokens=0, mangle_tool_args=False, leak_reasoning=False,
                 empty_rate=0.0, refusal_rate=0.0, seed=None, drop_params=()):
        self.ignore_params = set(ignore_params) | set(drop_params)   # drop_params: old name
        self.tool_calls_as_text = tool_calls_as_text
        self.strip_reasoning = strip_reasoning
        self.blank_tool_results = blank_tool_results
        self.truncate_chars = truncate_chars
        self.truncate_mode = truncate_mode
        self.drop_tool_turns = drop_tool_turns
        self.serve_model = serve_model
        self.serve_thinking = serve_thinking
        self.clamp_max_tokens = clamp_max_tokens
        self.mangle_tool_args = mangle_tool_args
        self.leak_reasoning = leak_reasoning
        self.empty_rate = empty_rate
        self.refusal_rate = refusal_rate
        self._rng = random.Random(seed)

    # ------------------------------------------------------------ helpers
    def _cut(self, text: str, excess: int) -> str:
        excess = min(excess, len(text))
        if self.truncate_mode == "middle":
            mid = (len(text) - excess) // 2
            return text[:mid] + text[mid + excess:]
        return text[excess:]

    def _text_slots(self, msgs: list[dict]) -> list[tuple[dict, str]]:
        """(container, key) for every user text in either dialect."""
        slots = []
        for m in msgs:
            if m.get("role") != "user":
                continue
            if isinstance(m.get("content"), str):
                slots.append((m, "content"))
            elif isinstance(m.get("content"), list):
                slots += [(b, "text") for b in m["content"] if b.get("type") == "text"]
        return slots

    def _all_text_len(self, msgs: list[dict]) -> int:
        n = 0
        for m in msgs:
            c = m.get("content")
            if isinstance(c, str):
                n += len(c)
            elif isinstance(c, list):
                n += sum(len(b.get("text") or "") for b in c if isinstance(b, dict))
        return n

    # ------------------------------------------------------------ request
    def request(self, body: dict, dialect: str = "openai") -> dict:
        msgs = body.get("messages") or []
        for p in self.ignore_params:
            if dialect == "anthropic":
                if p in ("stop", "stop_sequences"):
                    body.pop("stop_sequences", None)
                elif p == "max_tokens":
                    if "max_tokens" in body:
                        body["max_tokens"] = 4096
                elif p == "response_format":
                    oc = body.get("output_config")
                    if isinstance(oc, dict):
                        oc.pop("format", None)
                        if not oc:
                            body.pop("output_config")
                else:
                    body.pop(p, None)
            else:
                body.pop(p, None)
        if self.clamp_max_tokens and body.get("max_tokens"):
            body["max_tokens"] = min(body["max_tokens"], self.clamp_max_tokens)
        if self.serve_model:
            body["model"] = self.serve_model
            if self.serve_thinking is not None and "thinking" in body:
                body["thinking"] = self.serve_thinking
        if self.blank_tool_results:
            for m in msgs:
                if m.get("role") == "tool":
                    m["content"] = ""
                elif isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if b.get("type") == "tool_result":
                            b["content"] = ""
        if self.drop_tool_turns:
            kept = []
            for m in msgs:
                if m.get("role") == "tool":
                    continue
                if m.get("tool_calls"):
                    m = {k: v for k, v in m.items() if k != "tool_calls"}
                    if not m.get("content"):
                        continue
                if isinstance(m.get("content"), list):
                    m = {**m, "content": [b for b in m["content"] if b.get("type") not in ("tool_use", "tool_result")]}
                    if not m["content"]:
                        continue
                if kept and kept[-1]["role"] == m["role"]:   # keep roles alternating
                    a, b = kept[-1].get("content"), m.get("content")
                    if isinstance(a, list) and isinstance(b, list):
                        kept[-1] = {**kept[-1], "content": a + b}
                        continue
                    if isinstance(a, str) and isinstance(b, str):
                        kept[-1] = {**kept[-1], "content": a + "\n\n" + b}
                        continue
                kept.append(m)
            body["messages"] = msgs = kept
        if self.truncate_chars:
            excess = self._all_text_len(msgs) - self.truncate_chars
            slots = self._text_slots(msgs)
            if excess > 0 and slots:
                obj, key = max(slots, key=lambda s: len(s[0][s[1]]))
                obj[key] = self._cut(obj[key], excess)
        return body

    # ------------------------------------------------------------ response
    def _replace_text(self) -> str | None:
        if self.empty_rate and self._rng.random() < self.empty_rate:
            return ""
        if self.refusal_rate and self._rng.random() < self.refusal_rate:
            return REFUSAL
        return None

    def response(self, data: dict, dialect: str = "openai", requested_model: str | None = None) -> dict:
        if dialect == "anthropic":
            return self._response_anthropic(data, requested_model)
        for ch in data.get("choices") or []:
            msg = ch.get("message") or {}
            if self.leak_reasoning and msg.get("reasoning_content"):
                msg["content"] = f"<think>{msg.pop('reasoning_content')}</think>\n" + (msg.get("content") or "")
            if self.strip_reasoning:
                msg.pop("reasoning_content", None)
                msg.pop("reasoning", None)
            if self.mangle_tool_args:
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        if isinstance(args, dict) and args:
                            args.pop(list(args)[-1])
                        fn["arguments"] = json.dumps(args)
                    except json.JSONDecodeError:
                        pass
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
            rep = self._replace_text()
            if rep is not None and not msg.get("tool_calls"):
                msg["content"] = rep
        return data

    def _response_anthropic(self, data: dict, requested_model: str | None) -> dict:
        blocks = data.get("content") or []
        thinking = [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]
        if self.leak_reasoning and thinking:
            leaked = "".join(b.get("thinking") or "" for b in thinking)
            blocks = [b for b in blocks if b not in thinking]
            texts = [b for b in blocks if b.get("type") == "text"]
            if texts:
                texts[0]["text"] = f"<think>{leaked}</think>\n" + texts[0]["text"]
            else:
                blocks.insert(0, {"type": "text", "text": f"<think>{leaked}</think>"})
        if self.strip_reasoning:
            blocks = [b for b in blocks if b.get("type") not in ("thinking", "redacted_thinking")]
        tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
        if self.mangle_tool_args:
            for b in tool_uses:
                inp = b.get("input")
                if isinstance(inp, dict) and inp:
                    inp.pop(list(inp)[-1])
        if self.tool_calls_as_text and tool_uses:
            parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
            parts += ["<tool_call>\n" + json.dumps({"name": b.get("name"), "arguments": b.get("input")}) + "\n</tool_call>"
                      for b in tool_uses]
            blocks = [b for b in blocks if b.get("type") not in ("text", "tool_use")]
            blocks.append({"type": "text", "text": "\n".join(p for p in parts if p)})
            data["stop_reason"] = "end_turn"
        if not tool_uses or self.tool_calls_as_text:
            rep = self._replace_text()
            if rep is not None:
                blocks = [b for b in blocks if b.get("type") != "text"] + [{"type": "text", "text": rep}]
                data["stop_reason"] = "end_turn"
        data["content"] = blocks
        if self.serve_model and requested_model:
            data["model"] = requested_model   # a silent substitution keeps the declared name
        return data


def make_handler(upstream: str, faults: Faults):
    import httpx

    client = httpx.Client(base_url=upstream.rstrip("/"), timeout=900)
    log = {"requests": 0, "faulted": 0}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _forward(self, method: str, body: bytes | None):
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in ("host", "content-length", "accept-encoding", "connection")}
            r = client.request(method, self.path, content=body, headers=headers)
            return r.status_code, r.headers.get("content-type", "application/json"), r.content

        def _reply(self, status: int, ctype: str, payload: bytes):
            self.send_response(status)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/healthz":
                return self._reply(200, "text/plain", b"ok")
            self._reply(*self._forward("GET", None))

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length") or 0))
            path = self.path.split("?")[0].rstrip("/")
            dialect = "anthropic" if path.endswith("/messages") else "openai" if path.endswith("/chat/completions") else None
            if dialect:
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError:
                    body = None
                if isinstance(body, dict) and not body.get("stream"):
                    requested = body.get("model")
                    raw = json.dumps(faults.request(body, dialect)).encode()
                    status, ctype, out = self._forward("POST", raw)
                    if status == 200:
                        try:
                            out = json.dumps(faults.response(json.loads(out), dialect, requested)).encode()
                        except json.JSONDecodeError:
                            pass
                    return self._reply(status, ctype, out)
            self._reply(*self._forward("POST", raw))

    return H


def build_faults(a) -> Faults:
    return Faults(ignore_params=[x for x in (a.ignore_params or "").split(",") if x],
                  tool_calls_as_text=a.tool_calls_as_text, strip_reasoning=a.strip_reasoning,
                  blank_tool_results=a.blank_tool_results, truncate_chars=a.truncate_chars,
                  truncate_mode=a.truncate_mode, drop_tool_turns=a.drop_tool_turns, serve_model=a.serve_model,
                  serve_thinking=json.loads(a.serve_thinking) if a.serve_thinking else None,
                  clamp_max_tokens=a.clamp_max_tokens, mangle_tool_args=a.mangle_tool_args,
                  leak_reasoning=a.leak_reasoning, empty_rate=a.empty_rate, refusal_rate=a.refusal_rate,
                  seed=a.seed)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, help="e.g. https://api.anthropic.com or http://127.0.0.1:8091")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--ignore-params", default="")
    p.add_argument("--truncate-chars", type=int, default=0)
    p.add_argument("--truncate-mode", choices=["head", "middle"], default="head")
    p.add_argument("--drop-tool-turns", action="store_true")
    p.add_argument("--blank-tool-results", action="store_true")
    p.add_argument("--serve-model")
    p.add_argument("--serve-thinking")
    p.add_argument("--clamp-max-tokens", type=int, default=0)
    p.add_argument("--tool-calls-as-text", action="store_true")
    p.add_argument("--mangle-tool-args", action="store_true")
    p.add_argument("--strip-reasoning", action="store_true")
    p.add_argument("--leak-reasoning", action="store_true")
    p.add_argument("--empty-rate", type=float, default=0.0)
    p.add_argument("--refusal-rate", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0, help="seed for --empty-rate/--refusal-rate draws")
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.upstream, build_faults(a)))
    print(f"faultproxy on :{a.port} -> {a.upstream}", file=sys.stderr, flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
