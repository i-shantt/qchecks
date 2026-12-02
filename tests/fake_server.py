"""An oracle endpoint for unit tests: it answers every qchecks pool item correctly, honours sampling
parameters, and can be wrapped with the validation fault proxy's transforms. No model, no network.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

import httpx

from qchecks.pools import short, structured, tools

_Q1 = {i["prompt"]: i for i in tools.q1_pool()}
_Q2 = {i["messages"][0]["content"]: i for i in tools.q2_pool()}
_Q3 = {i["text"]: i for i in structured.q3_pool()}
_Q4 = {i["prompt"]: i for i in short.q4_pool()}
_Q7 = {i["prompt"]: i for i in short.q7_all()}
_WORDS = "sea wave salt wind gull tide foam shore blue deep moon night ship sail drift light storm calm".split()


class Oracle:
    def __init__(self, context_limit: int = 10**9, faults=None, chars_per_token: float = 4.0,
                 leak_reasoning: bool = False):
        self.leak_reasoning = leak_reasoning
        self.context_limit = context_limit
        self.faults = faults
        self.cpt = chars_per_token
        self.bodies: list[dict] = []

    # -------------------------------------------------------------- helpers
    def _tokens(self, body: dict) -> int:
        return int(sum(len(m.get("content") or "") for m in body["messages"]) / self.cpt) + 8

    def _sample(self, body: dict, n: int) -> str:
        temp = body.get("temperature", 0.8)
        if temp == 0:
            rng = random.Random(json.dumps(body["messages"]))
        elif body.get("seed") is not None:
            rng = random.Random(f"{body['seed']}{json.dumps(body['messages'])}")
        else:
            rng = random.Random()
        return " ".join(rng.choice(_WORDS) for _ in range(n))

    def _msg(self, content="", reasoning=None, tool_calls=None, finish="stop", pt=10, ct=5) -> dict:
        m = {"role": "assistant", "content": content}
        if reasoning:
            m["reasoning_content"] = reasoning
        if tool_calls:
            m["tool_calls"] = tool_calls
        return {"choices": [{"index": 0, "message": m, "finish_reason": finish}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct}, "model": "fake"}

    # -------------------------------------------------------------- answer
    def answer(self, body: dict) -> tuple[int, dict]:
        pt = self._tokens(body)
        if pt > self.context_limit:
            return 400, {"error": {"message": "the request exceeds the available context size", "type": "invalid_request_error"}}
        msgs = body["messages"]
        last = msgs[-1]
        first_user = next(m["content"] for m in msgs if m["role"] == "user")
        mt = body.get("max_tokens")
        think = (body.get("chat_template_kwargs") or {}).get("enable_thinking")

        def out(text, **kw):
            stop = body.get("stop") or []
            for s in stop:
                if s in text:
                    text = text[:text.index(s)]
            words = text.split()
            if mt is not None and len(words) > mt:
                return self._msg(" ".join(words[:mt]), finish="length", pt=pt, ct=mt, **kw)
            return self._msg(text, pt=pt, ct=max(1, len(words)), **kw)

        if last["role"] == "tool":                                   # Q2
            vals = []
            for m in msgs:
                if m["role"] == "tool" and m.get("content"):
                    vals += [str(v) for v in json.loads(m["content"]).values()]
            if not vals:
                return 200, out("I could not retrieve that information.")
            return 200, out("Here is what I found: " + ", ".join(vals) + ".")
        if first_user in _Q1:                                        # Q1
            exp = _Q1[first_user]["expect"]
            if exp is None:
                a, b = map(int, re.findall(r"\d+", first_user)[:2])
                return 200, out(str(a + b))
            tc = [{"id": "c1", "type": "function", "function": {"name": exp["name"], "arguments": json.dumps(exp["args"])}}]
            return 200, self._msg("", tool_calls=tc, finish="tool_calls", pt=pt, ct=20)
        if body.get("response_format") and last["content"] in _Q3:   # Q3
            return 200, out(json.dumps(_Q3[last["content"]]["gold"]))
        if last["role"] == "user" and last["content"] in _Q3:        # Q3 with response_format dropped
            return 200, out("```json\n" + json.dumps(_Q3[last["content"]]["gold"]) + "\n```")
        if first_user in _Q4:
            item = _Q4[first_user]
            if think and self.leak_reasoning:
                return 200, out("<think>Adding the two numbers.</think>" + item["gold"])
            return 200, out(item["gold"], reasoning="Adding the two numbers." if think else None)
        if first_user in _Q7:
            g = _Q7[first_user]["gold"]
            return 200, out(g[0] if isinstance(g, list) else g)
        if "catalogue numbers for three folders" in first_user:     # Q5
            codes = re.findall(r"The catalogue number of the (\w+) folder is (\d+)\.", first_user)
            return 200, out(", ".join(f"{v}: {c}" for v, c in codes))
        if first_user.endswith("Reply OK."):
            return 200, out("OK")
        if first_user.startswith("Count from 1 to 30"):
            return 200, out(", ".join(str(i) for i in range(1, 31)))
        if first_user.startswith("Write a 300-word essay"):
            return 200, out(self._sample(body, 300))
        if first_user in short.Q6_CREATIVE:
            return 200, out(self._sample(body, 40))
        return 200, out("Sure. Here is a short, helpful answer to your question about that topic.")

    # -------------------------------------------------------------- transport
    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if self.faults:
            body = self.faults.request(body)
        self.bodies.append(body)
        status, data = self.answer(body)
        if status == 200 and self.faults:
            data = self.faults.response(data)
        return httpx.Response(status, json=data)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


def stable_hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:8]
