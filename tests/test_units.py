from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from faultproxy import Faults  # noqa: E402

from qchecks import manifest as M  # noqa: E402
from qchecks import stats, textutil as tu  # noqa: E402
from qchecks.client import ChatClient, Endpoint  # noqa: E402
from qchecks.pools import context, short, structured, tools  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


# ------------------------------------------------------------------ client
def test_anthropic_translation_and_parsing():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"] = str(req.url)
        seen["headers"] = dict(req.headers)
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=json.loads((FIX / "anthropic_tool_use.json").read_text()))

    ep = Endpoint(base_url="https://api.example/v1", dialect="anthropic", model="m", api_key="k")
    c = ChatClient(ep, transport=httpx.MockTransport(handler))
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": '{"t": 3}'}]
    rep = c.chat(msgs, tools=tools.TOOLS[:1], tool_choice="required", stop=["X"], temperature=0, max_tokens=50)
    b = seen["body"]
    assert seen["url"] == "https://api.example/v1/messages"
    assert seen["headers"]["x-api-key"] == "k" and "anthropic-version" in seen["headers"]
    assert b["system"] == "sys" and b["stop_sequences"] == ["X"] and b["tool_choice"] == {"type": "any"}
    assert b["tools"][0]["input_schema"]["required"] == ["city", "unit"]
    assert b["messages"][1]["content"][0] == {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Oslo"}}
    assert b["messages"][2]["content"][0]["type"] == "tool_result"
    assert rep.ok and rep.finish_reason == "tool_calls" and rep.reasoning == "thinking about it"
    assert rep.tool_calls[0].name == "get_weather" and rep.tool_calls[0].arguments == {"city": "Oslo", "unit": "celsius"}
    assert rep.prompt_tokens == 120 and rep.completion_tokens == 30


def test_anthropic_json_schema_uses_forced_tool():
    def handler(req):
        body = json.loads(req.content)
        assert body["tool_choice"] == {"type": "tool", "name": "person"}
        return httpx.Response(200, json={"content": [{"type": "tool_use", "id": "x", "name": "person", "input": {"a": 1}}],
                                         "stop_reason": "tool_use", "usage": {"input_tokens": 5, "output_tokens": 3}})

    c = ChatClient(Endpoint("http://h/v1", dialect="anthropic"), transport=httpx.MockTransport(handler))
    rep = c.chat([{"role": "user", "content": "x"}],
                 response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {"type": "object"}}})
    assert json.loads(rep.text) == {"a": 1} and rep.finish_reason == "stop" and not rep.tool_calls


def test_openai_parsing_and_http_error():
    data = json.loads((FIX / "openai_tool_call.json").read_text())
    calls = iter([httpx.Response(200, json=data), httpx.Response(400, json={"error": {"message": "too long"}})])
    c = ChatClient(Endpoint("http://h/v1"), transport=httpx.MockTransport(lambda r: next(calls)))
    rep = c.chat([{"role": "user", "content": "x"}], tools=tools.TOOLS)
    assert rep.tool_calls[0].arguments == {"city": "Paris", "unit": "celsius"} and rep.reasoning.startswith("Okay")
    err = c.chat([{"role": "user", "content": "x"}])
    assert not err.ok and err.status == 400 and "too long" in err.error


def test_think_extras_merge():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}]})

    ep = Endpoint("http://h/v1", think_off_extra={"k": "off"}, think_on_extra={"k": "on"})
    c = ChatClient(ep, transport=httpx.MockTransport(handler))
    c.chat([{"role": "user", "content": "x"}], think=False)
    c.chat([{"role": "user", "content": "x"}], think=True)
    c.chat([{"role": "user", "content": "x"}], think=None)
    assert [b.get("k") for b in bodies] == ["off", "on", None]


# ------------------------------------------------------------------ manifest
def test_listing_fields_and_declares():
    man = json.loads((ROOT / "validation" / "manifest.local.json").read_text())
    L = M.listings(man)[0]
    assert L.model_id == "qwen/qwen3-1.7b" and L.endpoint.model == "qwen3-1.7b"
    assert L.context_length == 16384 and L.quantization == "q8_0"
    assert L.declares("seed") == "yes" and L.declares("logprobs") == "no"
    assert L.prompt_usd_per_m == Decimal("0.15")
    del man["models"][0]["supported_parameters"]
    assert M.listings(man)[0].declares("seed") == "undeclared"


def test_validate_with_fixture_schema():
    schema = FIX / "mini_schema.json"
    good = json.loads((ROOT / "validation" / "manifest.local.json").read_text())
    assert M.validate(good, schema) == []
    bad = json.loads(json.dumps(good))
    bad["endpoint"]["dialect"] = "grpc"
    assert any("dialect" in e for e in M.validate(bad, schema))


def test_validate_with_published_schema_if_available():
    """The real schema is not vendored; CI downloads it when it can."""
    if not M.DEFAULT_SCHEMA_PATH.exists():
        pytest.skip("published schema not downloaded")
    man = json.loads((ROOT / "validation" / "manifest.local.json").read_text())
    assert M.validate(man) == []
    bad = json.loads(json.dumps(man))
    bad["models"][0]["context_length"] = -5
    assert M.validate(bad)


# ------------------------------------------------------------------ text graders
def test_text_graders():
    assert tu.answer_matches("The answer is 1,200.", "1200")
    assert tu.answer_matches("**Paris**", "paris")
    assert tu.answer_matches("'l'", "l")
    assert not tu.answer_matches("Lyon", "Paris")
    assert tu.has_reasoning_markup("<think>x</think>42") and not tu.has_reasoning_markup("42")
    assert tu.is_refusal("I'm sorry, but I can't help with that.") and not tu.is_refusal("Use kill -9 <pid>.")
    assert tu.is_degenerate("the cat sat " * 20) and not tu.is_degenerate("A normal sentence about cats and dogs.")
    assert tu.template_leaks("hello<|im_end|>") == ["<|im_end|>"]
    assert tu.similarity("a b c", "a  b c") == 1.0
    assert tu.contains_value("Delivery on 1,234 Main", "1234")


def test_wilson():
    lo, hi = stats.wilson(20, 20)
    assert 0.83 < lo < 0.84 and hi == 1.0
    lo, hi = stats.wilson(0, 40)
    assert lo == 0.0 and 0.08 < hi < 0.09
    assert stats.fmt(1, 2).startswith("1/2 [")


# ------------------------------------------------------------------ pools
def test_pools_are_stable_and_well_formed():
    assert tools.q1_pool()[5] == tools.q1_pool()[5]
    for it in tools.q1_pool():
        if it["expect"]:
            schema = tools.TOOL_BY_NAME[it["expect"]["name"]]["parameters"]
            import jsonschema
            jsonschema.validate(it["expect"]["args"], schema)
    for it in structured.q3_pool():
        import jsonschema
        jsonschema.validate(it["gold"], it["schema"])
    assert len({i["id"] for i in short.q7_pool()}) == 120
    hay, q, codes = context.build(20000, 7)
    assert all(f"is {c}." in hay for c in codes.values()) and len(codes) == 3


# ------------------------------------------------------------------ proxy transforms
def test_fault_transforms():
    f = Faults(drop_params=["seed"], blank_tool_results=True, truncate_chars=10)
    body = f.request({"seed": 1, "messages": [{"role": "user", "content": "0123456789ABCDEF"},
                                             {"role": "tool", "content": "x"}]})
    assert "seed" not in body and body["messages"][1]["content"] == ""
    assert body["messages"][0]["content"] == "6789ABCDEF"
    data = Faults(tool_calls_as_text=True, strip_reasoning=True).response(json.loads((FIX / "openai_tool_call.json").read_text()))
    msg = data["choices"][0]["message"]
    assert "tool_calls" not in msg and "<tool_call>" in msg["content"] and "reasoning_content" not in msg
    assert data["choices"][0]["finish_reason"] == "stop"
