"""End-to-end check logic against an oracle endpoint, clean and with each proxy fault applied."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

from faultproxy import Faults  # noqa: E402
from fake_server import Oracle  # noqa: E402

from qchecks import manifest as M  # noqa: E402
from qchecks import suite  # noqa: E402
from qchecks.client import ChatClient  # noqa: E402

MANIFEST = json.loads((ROOT / "tests" / "fixtures" / "oracle_manifest.json").read_text())
OVERLAY = json.loads((ROOT / "tests" / "fixtures" / "oracle_overlay.json").read_text())


def listing(manifest=MANIFEST):
    return M.listings(manifest, base_url_override="http://fake/v1", overlay=OVERLAY)[0]


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    L = listing()
    out = tmp_path_factory.mktemp("ref") / "ref.json"
    return suite.record_reference(L, out, client=ChatClient(L.endpoint, transport=Oracle().transport()))


def run(oracle, ref, seed=3, manifest=MANIFEST):
    L = listing(manifest)
    return suite.run(L, run_seed=seed, ref=ref, client=ChatClient(L.endpoint, transport=oracle.transport()))


def statuses(sr):
    return {r.id: r.status for r in sr.results}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_clean_oracle_passes_everything(ref, seed):
    sr = run(Oracle(), ref, seed)
    assert statuses(sr) == {q: "PASS" for q in suite.ALL}, [r.summary for r in sr.results]
    assert sr.verdict == "PASS"


@pytest.mark.parametrize("faults,expected_fail", [
    (Faults(tool_calls_as_text=True), "Q1"),
    (Faults(drop_params=["temperature", "top_p", "top_k", "seed"]), "Q6"),
    (Faults(drop_params=["stop", "max_tokens"]), "Q6"),
    (Faults(drop_params=["response_format"]), "Q3"),
    (Faults(blank_tool_results=True), "Q2"),
    (Faults(strip_reasoning=True), "Q4"),
    (Faults(truncate_chars=20000), "Q5"),
])
def test_each_proxy_fault_is_caught_by_its_check(ref, faults, expected_fail):
    sr = run(Oracle(faults=faults), ref)
    st = statuses(sr)
    if expected_fail:
        assert st[expected_fail] == "FAIL", sr.results
        assert sr.verdict == "FAIL"


def test_blank_tool_results_reach_the_server_empty(ref):
    o = Oracle(faults=Faults(blank_tool_results=True))
    run(o, ref)
    tool_msgs = [m for b in o.bodies for m in b["messages"] if m["role"] == "tool"]
    assert tool_msgs and all(m["content"] == "" for m in tool_msgs)


def test_hard_context_limit_fails_q5(ref):
    sr = run(Oracle(context_limit=8192), ref)
    q5 = next(r for r in sr.results if r.id == "Q5")
    assert q5.status == "FAIL" and "rejected" in q5.summary


def test_reasoning_leak_fails_q4(ref):
    sr = run(Oracle(leak_reasoning=True), ref)
    assert statuses(sr)["Q4"] == "FAIL"


def test_undeclared_parameters_are_probes_not_failures(ref):
    man = json.loads(json.dumps(MANIFEST))
    del man["models"][0]["supported_parameters"]
    sr = run(Oracle(faults=Faults(drop_params=["response_format", "seed"])), ref, manifest=man)
    st = statuses(sr)
    assert st["Q3"] == "INFO"            # would fail, but json_schema is not declared
    assert st["Q6"] == "PASS"            # seed is only probed
    q6 = next(r for r in sr.results if r.id == "Q6")
    assert "seed" in q6.metrics["probe_failed"]


def test_fixed_sampling_skips_temperature_and_seed(ref):
    man = json.loads(json.dumps(MANIFEST))
    man["models"][0]["fixed_sampling"] = True
    sr = run(Oracle(faults=Faults(drop_params=["temperature", "seed"])), ref, manifest=man)
    q6 = next(r for r in sr.results if r.id == "Q6")
    assert q6.status == "PASS"
    assert "temperature_0" not in q6.metrics["subtests"] and "seed" not in q6.metrics["subtests"]


def test_without_reference_q7_is_info(ref):
    sr = run(Oracle(), None)
    assert statuses(sr)["Q7"] == "INFO"


def test_cost_at_declared_price(ref):
    L = listing()
    sr = run(Oracle(), ref)
    cost = L.cost_usd(sr.prompt_tokens, sr.completion_tokens)
    assert cost == pytest.approx(sr.prompt_tokens * 0.15e-6 + sr.completion_tokens * 0.60e-6)
