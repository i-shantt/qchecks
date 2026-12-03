"""A small chat client that speaks OpenAI Chat Completions and Anthropic Messages.

Requests are written once, in OpenAI message shape, and translated for the Anthropic dialect.
Replies are normalised into one `Reply` type so the checks never look at dialect details.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class Endpoint:
    base_url: str                 # up to and including the version segment, e.g. http://host/v1
    dialect: str = "openai"       # "openai" or "anthropic"
    model: str = "model"          # the id the endpoint expects (manifest upstream_id or id)
    api_key: str | None = None
    timeout: float = 600.0
    extra_body: dict = field(default_factory=dict)       # sent on every request
    think_off_extra: dict = field(default_factory=dict)  # merged when a check asks for no thinking
    think_on_extra: dict = field(default_factory=dict)   # merged when a check asks for thinking
    anthropic_version: str = "2023-06-01"
    anthropic_thinking_budget: int = 1024
    drop_sampling: bool = False      # fixed_sampling listing: leave out temperature and top_p (not seed)
    anthropic_thinking: str = "auto"   # auto: adaptive for Claude 5-generation models, budgeted for older ones
    anthropic_json: str = "output_config"   # how json_schema is requested on Anthropic: output_config | tool


@dataclass
class ToolCall:
    name: str
    arguments_raw: str
    arguments: Any = None          # parsed JSON, or None when it does not parse
    parse_error: str | None = None


@dataclass
class Reply:
    ok: bool
    status: int = 0
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""        # normalised: stop, length, tool_calls, other
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    seconds: float = 0.0
    error: str = ""
    raw: Any = None

    def summary(self) -> dict:
        return {
            "ok": self.ok, "status": self.status, "text": self.text[:400],
            "reasoning_chars": len(self.reasoning),
            "tool_calls": [{"name": t.name, "arguments": t.arguments_raw[:300]} for t in self.tool_calls],
            "finish_reason": self.finish_reason, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens, "error": self.error[:300],
        }


def _parse_args(raw: Any) -> ToolCall:
    if isinstance(raw, dict):
        return ToolCall(name="", arguments_raw=json.dumps(raw), arguments=raw)
    raw = raw if isinstance(raw, str) else json.dumps(raw)
    try:
        return ToolCall(name="", arguments_raw=raw, arguments=json.loads(raw))
    except (json.JSONDecodeError, TypeError) as e:
        return ToolCall(name="", arguments_raw=raw, arguments=None, parse_error=str(e))


_OPENAI_FINISH = {"stop": "stop", "length": "length", "tool_calls": "tool_calls", "function_call": "tool_calls"}
_ANTHROPIC_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls",
                     "refusal": "refusal"}
_UNSUPPORTED = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
                "maxLength", "minItems", "maxItems", "uniqueItems")


def strip_unsupported(schema):
    """Remove JSON-schema constraints that Anthropic structured outputs do not accept."""
    if isinstance(schema, dict):
        return {k: strip_unsupported(v) for k, v in schema.items() if k not in _UNSUPPORTED}
    if isinstance(schema, list):
        return [strip_unsupported(x) for x in schema]
    return schema


class ChatClient:
    def __init__(self, endpoint: Endpoint, transport: httpx.BaseTransport | None = None):
        self.ep = endpoint
        headers = {"content-type": "application/json"}
        if endpoint.dialect == "anthropic":
            headers["anthropic-version"] = endpoint.anthropic_version
            if endpoint.api_key:
                headers["x-api-key"] = endpoint.api_key
        elif endpoint.api_key:
            headers["authorization"] = f"Bearer {endpoint.api_key}"
        self._http = httpx.Client(headers=headers, timeout=endpoint.timeout, transport=transport)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.requests = 0

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------------ public
    def chat(self, messages: list[dict], *, tools: list[dict] | None = None, tool_choice: Any = None,
             temperature: float | None = None, top_p: float | None = None, seed: int | None = None,
             stop: list[str] | None = None, max_tokens: int | None = None,
             response_format: dict | None = None, think: bool | None = False,
             extra: dict | None = None) -> Reply:
        """Send one request. `think=False` asks for no reasoning, `True` asks for it, `None` leaves the default."""
        if self.ep.drop_sampling:
            # Schema (fixed_sampling): the provider refuses temperature other than 1, top_p and top_k, and
            # "The gateway leaves them out on every route of the model". So qchecks leaves out temperature
            # (even 1, as the gateway does) and top_p; seed is not on that list and is sent.
            temperature = top_p = None
        if self.ep.dialect == "anthropic":
            url, body = self._anthropic_body(messages, tools, tool_choice, temperature, top_p, stop,
                                             max_tokens, response_format, think)
        else:
            url, body = self._openai_body(messages, tools, tool_choice, temperature, top_p, seed, stop,
                                          max_tokens, response_format, think)
        body.update(self.ep.extra_body)
        if think is False:
            body.update(self.ep.think_off_extra)
        elif think is True:
            body.update(self.ep.think_on_extra)
        if extra:
            body.update(extra)
        return self._send(url, body)

    # ------------------------------------------------------------------ openai
    def _openai_body(self, messages, tools, tool_choice, temperature, top_p, seed, stop, max_tokens,
                     response_format, think):
        body: dict[str, Any] = {"model": self.ep.model, "messages": messages, "stream": False}
        if tools is not None:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        for k, v in (("temperature", temperature), ("top_p", top_p), ("seed", seed), ("stop", stop),
                     ("max_tokens", max_tokens), ("response_format", response_format)):
            if v is not None:
                body[k] = v
        return self.ep.base_url.rstrip("/") + "/chat/completions", body

    def _parse_openai(self, data: dict) -> Reply:
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            call = _parse_args(fn.get("arguments", ""))
            call.name = fn.get("name", "")
            calls.append(call)
        usage = data.get("usage") or {}
        return Reply(ok=True, text=content or "", reasoning=reasoning if isinstance(reasoning, str) else json.dumps(reasoning),
                     tool_calls=calls, finish_reason=_OPENAI_FINISH.get(ch.get("finish_reason") or "", "other"),
                     prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))

    # --------------------------------------------------------------- anthropic
    def _anthropic_body(self, messages, tools, tool_choice, temperature, top_p, stop, max_tokens,
                        response_format, think):
        system_parts: list[str] = []
        out: list[dict] = []

        def push(role: str, blocks: list[dict]) -> None:
            if out and out[-1]["role"] == role:
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": role, "content": blocks})

        for m in messages:
            role = m["role"]
            if role == "system":
                system_parts.append(m["content"])
            elif role == "user":
                push("user", [{"type": "text", "text": m["content"]}])
            elif role == "assistant":
                blocks = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]
                    args = fn["arguments"]
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"],
                                   "input": json.loads(args) if isinstance(args, str) else args})
                push("assistant", blocks)
            elif role == "tool":
                push("user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}])
        body: dict[str, Any] = {"model": self.ep.model, "messages": out, "max_tokens": max_tokens or 1024}
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        atools = [{"name": t["name"], "description": t.get("description", ""), "input_schema": t["parameters"]}
                  for t in (tools or [])]
        self._json_tool = None
        if response_format and response_format.get("type") == "json_schema" and self.ep.anthropic_json == "output_config":
            # Anthropic structured outputs; constraints the API does not take are stripped here and
            # still checked locally by the grader against the full schema.
            body["output_config"] = {"format": {"type": "json_schema",
                                                "schema": strip_unsupported(response_format["json_schema"]["schema"])}}
        elif response_format and response_format.get("type") == "json_schema":
            # Fallback for servers without output_config: one forced tool whose input_schema is the schema.
            js = response_format["json_schema"]
            atools.append({"name": js.get("name", "emit"), "description": "Return the result.",
                           "input_schema": js["schema"]})
            tool_choice = {"type": "function", "function": {"name": js.get("name", "emit")}}
            self._json_tool = js.get("name", "emit")
        if atools:
            body["tools"] = atools
        if tool_choice is not None:
            if tool_choice == "required":
                body["tool_choice"] = {"type": "any"}
            elif tool_choice in ("auto", "none"):
                body["tool_choice"] = {"type": tool_choice}
            elif isinstance(tool_choice, dict):
                body["tool_choice"] = {"type": "tool", "name": tool_choice["function"]["name"]}
        if temperature is not None and think is not True:   # thinking does not take sampling changes
            body["temperature"] = temperature
        if top_p is not None and think is not True:
            body["top_p"] = top_p
        if stop:
            body["stop_sequences"] = stop
        if think is True:
            mode = self.ep.anthropic_thinking
            if mode == "auto":   # budget_tokens returns 400 on Claude 5-generation models
                mode = "enabled" if re.search(r"-(3|4)(-|$)", self.ep.model) else "adaptive"
            if mode == "adaptive":
                body["thinking"] = {"type": "adaptive"}
            else:
                body["thinking"] = {"type": "enabled", "budget_tokens": self.ep.anthropic_thinking_budget}
                body["max_tokens"] = max(body["max_tokens"], self.ep.anthropic_thinking_budget + 256)
        return self.ep.base_url.rstrip("/") + "/messages", body

    def _parse_anthropic(self, data: dict) -> Reply:
        text, reasoning, calls = [], [], []
        for b in data.get("content") or []:
            t = b.get("type")
            if t == "text":
                text.append(b.get("text", ""))
            elif t in ("thinking", "redacted_thinking"):
                reasoning.append(b.get("thinking", "") or "[redacted]")
            elif t == "tool_use":
                if getattr(self, "_json_tool", None) and b.get("name") == self._json_tool:
                    text.append(json.dumps(b.get("input")))
                    continue
                call = _parse_args(b.get("input", {}))
                call.name = b.get("name", "")
                calls.append(call)
        usage = data.get("usage") or {}
        finish = _ANTHROPIC_FINISH.get(data.get("stop_reason") or "", "other")
        if getattr(self, "_json_tool", None) and finish == "tool_calls" and not calls:
            finish = "stop"
        return Reply(ok=True, text="".join(text), reasoning="".join(reasoning), tool_calls=calls,
                     finish_reason=finish, prompt_tokens=usage.get("input_tokens"),
                     completion_tokens=usage.get("output_tokens"))

    # ------------------------------------------------------------------ wire
    def _send(self, url: str, body: dict, retries: int = 2) -> Reply:
        t0 = time.monotonic()
        last_err = ""
        for attempt in range(retries + 1):
            try:
                r = self._http.post(url, json=body)
            except httpx.TransportError as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(1.0 * (attempt + 1))
                continue
            self.requests += 1
            dt = time.monotonic() - t0
            if r.status_code >= 400:
                return Reply(ok=False, status=r.status_code, error=r.text[:2000], seconds=dt)
            try:
                data = r.json()
            except json.JSONDecodeError:
                return Reply(ok=False, status=r.status_code, error="non-JSON body: " + r.text[:300], seconds=dt)
            rep = self._parse_anthropic(data) if self.ep.dialect == "anthropic" else self._parse_openai(data)
            rep.status, rep.seconds, rep.raw = r.status_code, dt, data
            self.prompt_tokens += rep.prompt_tokens or 0
            self.completion_tokens += rep.completion_tokens or 0
            return rep
        return Reply(ok=False, status=0, error=last_err, seconds=time.monotonic() - t0)
