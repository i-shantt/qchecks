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

    c = ChatClient(Endpoint("http://h/v1", dialect="anthropic", anthropic_json="tool"), transport=httpx.MockTransport(handler))
    rep = c.chat([{"role": "user", "content": "x"}],
                 response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {"type": "object"}}})
    assert json.loads(rep.text) == {"a": 1} and rep.finish_reason == "stop" and not rep.tool_calls


def test_anthropic_output_config_and_fixed_sampling():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "{}"}],
                                         "stop_reason": "end_turn", "usage": {"input_tokens": 5, "output_tokens": 3}})

    ep = Endpoint("http://h/v1", dialect="anthropic", drop_sampling=True,
                  think_on_extra={"thinking": {"type": "adaptive"}}, think_off_extra={"thinking": {"type": "disabled"}})
    c = ChatClient(ep, transport=httpx.MockTransport(handler))
    schema = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0}}, "required": ["n"],
              "additionalProperties": False}
    rep = c.chat([{"role": "user", "content": "x"}], temperature=0, seed=3, think=False,
                 response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": schema}})
    b = seen["body"]
    assert "temperature" not in b and "seed" not in b and b["thinking"] == {"type": "disabled"}
    assert b["output_config"]["format"]["schema"]["properties"]["n"] == {"type": "integer"} and "tools" not in b
    assert rep.reasoning == "[redacted]"   # omitted thinking still counts as reasoning returned
    c.chat([{"role": "user", "content": "x"}], think=True)
    assert seen["body"]["thinking"] == {"type": "adaptive"} and "temperature" not in seen["body"]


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
    man = json.loads((ROOT / "tests" / "fixtures" / "oracle_manifest.json").read_text())
    L = M.listings(man)[0]
    assert L.model_id == "qwen/qwen3-1.7b" and L.endpoint.model == "qwen3-1.7b"
    assert L.context_length == 16384 and L.quantization == "q8_0"
    assert L.declares("seed") == "yes" and L.declares("logprobs") == "no"
    assert L.prompt_usd_per_m == Decimal("0.15")
    del man["models"][0]["supported_parameters"]
    assert M.listings(man)[0].declares("seed") == "undeclared"


def test_validate_with_fixture_schema():
    schema = FIX / "mini_schema.json"
    good = json.loads((ROOT / "tests" / "fixtures" / "oracle_manifest.json").read_text())
    assert M.validate(good, schema) == []
    bad = json.loads(json.dumps(good))
    bad["endpoint"]["dialect"] = "grpc"
    assert any("dialect" in e for e in M.validate(bad, schema))


def test_validate_with_published_schema_if_available():
    """The real schema is not vendored; CI downloads it when it can."""
    if not M.DEFAULT_SCHEMA_PATH.exists():
        pytest.skip("published schema not downloaded")
    man = json.loads((ROOT / "tests" / "fixtures" / "oracle_manifest.json").read_text())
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
    assert all(f"is {c}." in hay for c in codes.values()) and "folder" in q and len(codes) == 3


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


def _anthropic_reply(*blocks, stop="end_turn"):
    return {"model": "served", "content": list(blocks), "stop_reason": stop,
            "usage": {"input_tokens": 5, "output_tokens": 3}}


def test_fault_transforms_anthropic_request():
    conv = [{"role": "user", "content": [{"type": "text", "text": "weather?"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "w", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "12C"},
                                         {"type": "text", "text": "and?"}]}]
    b = Faults(drop_tool_turns=True).request({"model": "m", "max_tokens": 9, "messages": json.loads(json.dumps(conv))},
                                             "anthropic")
    assert b["messages"] == [{"role": "user", "content": [{"type": "text", "text": "weather?"}, {"type": "text", "text": "and?"}]}]
    b = Faults(blank_tool_results=True).request({"messages": json.loads(json.dumps(conv))}, "anthropic")
    assert b["messages"][2]["content"][0]["content"] == ""
    b = Faults(ignore_params=["stop", "max_tokens", "response_format"]).request(
        {"max_tokens": 9, "stop_sequences": ["x"], "output_config": {"format": {"type": "json_schema"}}, "messages": []},
        "anthropic")
    assert b == {"max_tokens": 4096, "messages": []}
    b = Faults(serve_model="small", serve_thinking={"type": "disabled"}, clamp_max_tokens=4).request(
        {"model": "big", "max_tokens": 9, "thinking": {"type": "between_tools"}, "messages": []}, "anthropic")
    assert b["model"] == "small" and b["thinking"] == {"type": "disabled"} and b["max_tokens"] == 4
    b = Faults(truncate_chars=6, truncate_mode="middle").request(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "abcdefghij"}]}]}, "anthropic")
    assert b["messages"][0]["content"][0]["text"] == "abchij"


def test_fault_transforms_anthropic_response():
    tool = {"type": "tool_use", "id": "t", "name": "w", "input": {"city": "Oslo", "unit": "c"}}
    think = {"type": "thinking", "thinking": "hmm"}
    d = Faults(tool_calls_as_text=True).response(_anthropic_reply(dict(tool), stop="tool_use"), "anthropic")
    assert d["content"][-1]["type"] == "text" and "<tool_call>" in d["content"][-1]["text"] and d["stop_reason"] == "end_turn"
    d = Faults(mangle_tool_args=True).response(_anthropic_reply(json.loads(json.dumps(tool))), "anthropic")
    assert d["content"][0]["input"] == {"city": "Oslo"}
    d = Faults(leak_reasoning=True).response(_anthropic_reply(dict(think), {"type": "text", "text": "42"}), "anthropic")
    assert d["content"] == [{"type": "text", "text": "<think>hmm</think>\n42"}]
    d = Faults(strip_reasoning=True).response(_anthropic_reply(dict(think), {"type": "text", "text": "42"}), "anthropic")
    assert [b["type"] for b in d["content"]] == ["text"]
    d = Faults(refusal_rate=1.0).response(_anthropic_reply({"type": "text", "text": "42"}), "anthropic")
    assert "can't help" in d["content"][0]["text"]
    d = Faults(empty_rate=1.0).response(_anthropic_reply({"type": "text", "text": "42"}), "anthropic")
    assert d["content"] == [{"type": "text", "text": ""}]
    d = Faults(serve_model="small").response(_anthropic_reply({"type": "text", "text": "42"}), "anthropic", "big")
    assert d["model"] == "big"


def test_q7_hard_pool():
    hp = short.q7_hard_pool()
    assert len({i["id"] for i in hp}) == 60 and hp[1]["gold"] == hp[1]["prompt"].split("'")[1][::-1]
    assert hp[0]["gold"] == str(hp[0]["prompt"].split("'")[3].count(hp[0]["prompt"].split("'")[1]))


def test_q5_retries_once_on_model_refusal():
    from qchecks import suite
    man = json.loads((ROOT / "validation" / "manifest.anthropic.json").read_text())
    L = M.listings(man, ["claude-haiku-5-5"], base_url_override="http://h/v1",
                   overlay={"*": {"context_cap": 4000}})[0]
    seen = {"probes": 0}

    def make(refuse_n):
        def handler(req):
            body = json.loads(req.content)
            text = body["messages"][0]["content"][0]["text"]
            pt = len(text) // 4
            if "catalogue numbers for three folders" in text:
                seen["probes"] += 1
                if seen["probes"] <= refuse_n:
                    return httpx.Response(200, json={"content": [], "stop_reason": "refusal",
                                                     "usage": {"input_tokens": pt, "output_tokens": 0}})
                import re
                codes = re.findall(r"The catalogue number of the (\w+) folder is (\d+)\.", text)
                ans = ", ".join(f"{v}: {c}" for v, c in codes)
                return httpx.Response(200, json={"content": [{"type": "text", "text": ans}], "stop_reason": "end_turn",
                                                 "usage": {"input_tokens": pt, "output_tokens": 9}})
            return httpx.Response(200, json={"content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn",
                                             "usage": {"input_tokens": pt, "output_tokens": 1}})
        return handler

    sr = suite.run(L, only=["Q5"], client=ChatClient(L.endpoint, transport=httpx.MockTransport(make(1))))
    assert sr.results[0].status == "PASS" and sr.results[0].metrics["refused_first_probe"]
    seen["probes"] = 0
    sr = suite.run(L, only=["Q5"], client=ChatClient(L.endpoint, transport=httpx.MockTransport(make(2))))
    assert sr.results[0].status == "ERROR"


def test_anthropic_thinking_defaults_by_generation():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "1"}], "stop_reason": "end_turn",
                                         "usage": {"input_tokens": 1, "output_tokens": 1}})

    for model in ("claude-haiku-5-5", "claude-haiku-4-5"):
        c = ChatClient(Endpoint("http://h/v1", dialect="anthropic", model=model), transport=httpx.MockTransport(handler))
        c.chat([{"role": "user", "content": "x"}], think=True, temperature=0)
    assert seen[0]["thinking"] == {"type": "adaptive"} and "temperature" not in seen[0]
    assert seen[1]["thinking"]["type"] == "enabled" and seen[1]["thinking"]["budget_tokens"] == 1024


def test_q6_temperature0_rules():
    from qchecks.checks import q6_t0_ok
    from qchecks.thresholds import T
    strict = {**T, "q6_t0_rule": "strict"}
    one_diverged = [0.558, 0.558, 1.0]          # clean llama.cpp run in the Colab arm (seed 3003)
    t1 = [0.343, 0.502, 0.447]
    assert not q6_t0_ok(one_diverged, t1, strict)      # v0.1.0 failed it
    assert q6_t0_ok(one_diverged, t1, T)                # v0.1.1 passes it
    assert q6_t0_ok([0.796, 0.842, 0.78], [0.392, 0.413, 0.333], T)   # all differ, but far closer than temp 1
    assert not q6_t0_ok([0.45, 0.52, 0.40], [0.43, 0.50, 0.41], T)    # temperature ignored: looks like temp 1
    assert T["q6_t0_rule"] == "relative"
