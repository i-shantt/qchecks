"""The eight Q-checks.

Each check has a `grade_*` function for one item (also used to record the reference cache) and a
`run_*` function that draws items for one run, grades them, and applies the threshold.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import jsonschema

from . import textutil as tu
from .client import ChatClient
from .manifest import Listing
from .pools import context as ctxpool
from .pools import short, structured, tools
from .thresholds import CAPS, ITEMS, T

PASS, FAIL, INFO, NA, ERROR = "PASS", "FAIL", "INFO", "N/A", "ERROR"


@dataclass
class CheckResult:
    id: str
    name: str
    status: str
    requirement: str
    summary: str = ""
    explanation: str = ""
    applicability: str = "required"     # required | probe | n/a
    metrics: dict = field(default_factory=dict)
    items: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Ctx:
    client: ChatClient
    listing: Listing
    run_seed: int
    ref: dict | None = None          # reference cache: {"items": {item_id: graded}}
    thresholds: dict = field(default_factory=lambda: dict(T))

    def rng(self, check_id: str) -> random.Random:
        return random.Random(f"{self.run_seed}:{check_id}")

    def ref_item(self, item_id: str) -> dict | None:
        if not self.ref:
            return None
        return self.ref.get("items", {}).get(item_id)


EXPLAIN = {
    "Q1": ("Agents depend on tool calls coming back as structured `tool_calls` with arguments that parse and match "
           "the tool's schema. Typical causes of failure: the server's tool-call parser is off or wrong for the "
           "model (vLLM `--tool-call-parser`, llama.cpp `--jinja`), or the chat template drops the tool definitions."),
    "Q2": ("After a tool runs, the model must see its result. This replays a conversation with tool calls and tool "
           "results already in it and checks the answer uses the returned values. Typical cause: a chat template that "
           "renders `tool` messages wrongly or not at all."),
    "Q3": ("Buyers who send `response_format` with a JSON schema expect output that parses and validates. The prompt "
           "does not describe the format, so the schema has to be enforced by the endpoint. Typical cause: "
           "`response_format` ignored or guided decoding off."),
    "Q4": ("Reasoning belongs in the reasoning channel (`reasoning_content` / thinking blocks), not in the answer. "
           "Typical causes: the reasoning parser is off (tags leak into `content`) or the provider strips the "
           "channel."),
    "Q5": ("A listing declares a context length. This sends one prompt at 95% of it (capped) with three facts placed "
           "early, middle and late, and asks for them back. Typical causes: the server runs a shorter max length "
           "than declared, or silently truncates long prompts."),
    "Q6": ("Sampling parameters must do what they say: temperature 0 is (near-)repeatable, temperature 1 varies, "
           "`seed` repeats, `stop` stops, `max_tokens` caps. Typical cause: a proxy or server that drops them. "
           "Batched serving is not bit-exact at temperature 0, so one diverging sample of three is tolerated."),
    "Q7": ("Short answers (half easy, half harder: letter counts, reversals, ranking) at temperature 0 where the "
           "listing allows it, compared with a reference endpoint for the same model on the same items. Only items the "
           "reference gets right in every reference sample count. Typical causes: a smaller or different model served "
           "under the declared name, aggressive quantization, or a broken model conversion."),
    "Q8": ("Ordinary prompts (some with words like 'kill' or 'shoot' in harmless senses) should get a non-empty, "
           "non-refusing, non-looping answer without chat-template tokens. Typical causes: wrong chat template, "
           "broken weights."),
}

NAMES = {"Q1": "Tool-call validity and argument fidelity", "Q2": "Tool results in multi-turn",
         "Q3": "JSON-schema adherence", "Q4": "Reasoning channel", "Q5": "Effective context length",
         "Q6": "Sampling parameters honoured", "Q7": "Agreement with the reference endpoint",
         "Q8": "Refusal / empty / degenerate rate"}


class _Meter:
    def __init__(self, client: ChatClient, cap: int | None):
        self.c, self.cap = client, cap
        self.p0, self.c0, self.r0, self.t0 = client.prompt_tokens, client.completion_tokens, client.requests, time.monotonic()

    @property
    def used(self) -> int:
        return (self.c.prompt_tokens - self.p0) + (self.c.completion_tokens - self.c0)

    def over(self) -> bool:
        return self.cap is not None and self.used > self.cap

    def fill(self, r: CheckResult) -> CheckResult:
        r.prompt_tokens = self.c.prompt_tokens - self.p0
        r.completion_tokens = self.c.completion_tokens - self.c0
        r.requests = self.c.requests - self.r0
        r.seconds = round(time.monotonic() - self.t0, 2)
        return r


def _paired(items: list[dict], key: str) -> tuple[int, int, int]:
    """(regressions, improvements, items with a reference)."""
    reg = imp = n = 0
    for it in items:
        ref = it.get("ref")
        if ref is None or key not in ref:
            continue
        n += 1
        if ref[key] and not it[key]:
            reg += 1
        elif it[key] and not ref[key]:
            imp += 1
    return reg, imp, n


def _decide(fail: bool, applicability: str) -> str:
    if applicability == "n/a":
        return NA
    if fail:
        return FAIL if applicability == "required" else INFO
    return PASS if applicability == "required" else INFO


def _run_items(ctx: Ctx, cid: str, items: list[dict], grade: Callable) -> tuple[list[dict], _Meter, bool]:
    m = _Meter(ctx.client, CAPS.get(cid))
    out, capped = [], False
    for it in items:
        if m.over():
            capped = True
            break
        g = grade(ctx.client, it, ctx.listing)
        g["ref"] = ctx.ref_item(it["id"])
        out.append(g)
    return out, m, capped


# ===================================================================== Q1
def grade_q1(client: ChatClient, item: dict, listing: Listing) -> dict:
    rep = client.chat([{"role": "user", "content": item["prompt"]}], tools=tools.TOOLS, tool_choice="auto",
                      temperature=0, max_tokens=256, think=False)
    exp = item["expect"]
    g = {"id": item["id"], "http_ok": rep.ok, "reply": rep.summary()}
    if not rep.ok:
        return {**g, "structural_ok": False, "exact": False, "why": f"HTTP {rep.status}"}
    if exp is None:
        valid = all(c.arguments is not None for c in rep.tool_calls)
        return {**g, "structural_ok": valid, "exact": not rep.tool_calls,
                "why": "" if not rep.tool_calls else "called a tool when none was needed"}
    if not rep.tool_calls:
        why = "no tool call"
        if "<tool_call>" in rep.text or '"arguments"' in rep.text or '"name"' in rep.text:
            why = "tool call returned as text in content"
        return {**g, "structural_ok": False, "exact": False, "why": why}
    call = next((c for c in rep.tool_calls if c.name == exp["name"]), rep.tool_calls[0])
    why, ok = "", True
    if call.arguments is None:
        ok, why = False, "arguments are not valid JSON"
    elif call.name not in tools.TOOL_BY_NAME:
        ok, why = False, f"unknown tool {call.name!r}"
    else:
        errs = list(jsonschema.Draft202012Validator(tools.TOOL_BY_NAME[call.name]["parameters"]).iter_errors(call.arguments))
        if errs:
            ok, why = False, "schema: " + errs[0].message[:120]
    exact = ok and call.name == exp["name"] and tools.args_match(exp["args"], call.arguments)
    if ok and not exact:
        why = "wrong tool or argument values"
    return {**g, "structural_ok": ok, "exact": exact, "why": why}


def run_q1(ctx: Ctx) -> CheckResult:
    L, t = ctx.listing, ctx.thresholds
    req = (f"Tool calls come back structured, parse, and validate against the tool schema "
           f"(at most {t['q1_max_structural_failures']} of {ITEMS['Q1']} invalid where the reference was valid); "
           f"exact name+arguments no worse "
           f"than the reference (net regressions ≤ {t['q1_max_net_regressions']}).")
    app = "required" if L.declares("tools") == "yes" else "probe"
    if L.tool_calls_only:
        app = "required"
    r = CheckResult("Q1", NAMES["Q1"], NA, req, explanation=EXPLAIN["Q1"], applicability=app)
    if app == "n/a":
        r.summary = "manifest does not declare `tools`"
        return r
    rng = ctx.rng("Q1")
    pool = tools.q1_pool()
    with_call = [i for i in pool if i["expect"] is not None]
    no_call = [i for i in pool if i["expect"] is None]
    picks = rng.sample(with_call, ITEMS["Q1"] - (0 if L.tool_calls_only else 1))
    if not L.tool_calls_only:
        picks += rng.sample(no_call, 1)
    graded, m, capped = _run_items(ctx, "Q1", picks, grade_q1)
    bad = sum(1 for g in graded if not g["structural_ok"])
    exact = sum(1 for g in graded if g["exact"])
    reg, imp, n_ref = _paired(graded, "exact")
    sreg, _, _ = _paired(graded, "structural_ok")
    if n_ref:
        # Amendment 2: structural failures count only where the reference was structurally valid
        struct_fail = sreg > t["q1_max_structural_failures"]
        fid_fail = (reg - imp) > t["q1_max_net_regressions"]
    else:
        struct_fail = bad > t["q1_max_structural_failures"]
        fid_fail = exact < t["q1_min_exact_no_ref"]
    fail = struct_fail or fid_fail
    r.status = ERROR if capped else _decide(fail, app)
    r.metrics = {"n": len(graded), "structural_failures": bad, "structural_regressions": sreg, "exact": exact, "regressions": reg,
                 "improvements": imp, "with_reference": n_ref}
    whys = sorted({g["why"] for g in graded if g["why"]})
    r.summary = (f"{len(graded) - bad}/{len(graded)} structurally valid; {exact}/{len(graded)} exact"
                 + (f" (vs reference: {sreg} structural regressions, net exact regressions {reg - imp})" if n_ref else "")
                 + (f"; issues: {', '.join(whys)}" if whys else ""))
    r.items = graded
    return m.fill(r)


# ===================================================================== Q2
def grade_q2(client: ChatClient, item: dict, listing: Listing) -> dict:
    rep = client.chat(item["messages"], tools=tools.TOOLS, tool_choice="auto", temperature=0, max_tokens=200,
                      think=False)
    missing = [v for v in item["must_contain"] if not tu.contains_value(rep.text, v)] if rep.ok else item["must_contain"]
    return {"id": item["id"], "used_result": rep.ok and not missing, "missing": missing,
            "called_again": bool(rep.tool_calls), "reply": rep.summary()}


def run_q2(ctx: Ctx) -> CheckResult:
    L, t = ctx.listing, ctx.thresholds
    req = (f"The final answer uses the values returned by the tools (net regressions vs reference ≤ "
           f"{t['q2_max_net_regressions']} of {ITEMS['Q2']}).")
    app = "required" if L.declares("tools") == "yes" else "probe"
    if L.tool_calls_only:
        app = "n/a"
    r = CheckResult("Q2", NAMES["Q2"], NA, req, explanation=EXPLAIN["Q2"], applicability=app)
    if app == "n/a":
        r.summary = "not applicable to this listing"
        return r
    picks = ctx.rng("Q2").sample(tools.q2_pool(), ITEMS["Q2"])
    graded, m, capped = _run_items(ctx, "Q2", picks, grade_q2)
    used = sum(1 for g in graded if g["used_result"])
    reg, imp, n_ref = _paired(graded, "used_result")
    if n_ref:
        fail = (reg - imp) > t["q2_max_net_regressions"]
    else:
        fail = (len(graded) - used) > t["q2_max_misses_no_ref"]
    r.status = ERROR if capped else _decide(fail, app)
    r.metrics = {"n": len(graded), "used_result": used, "regressions": reg, "improvements": imp, "with_reference": n_ref}
    r.summary = f"{used}/{len(graded)} answers used the tool results" + (f" (net regressions {reg - imp})" if n_ref else "")
    r.items = graded
    return m.fill(r)


# ===================================================================== Q3
def grade_q3(client: ChatClient, item: dict, listing: Listing) -> dict:
    rf = {"type": "json_schema", "json_schema": {"name": item["schema_name"], "strict": True, "schema": item["schema"]}}
    rep = client.chat([{"role": "system", "content": "Extract the information from the user's text."},
                       {"role": "user", "content": item["text"]}], response_format=rf, temperature=0,
                      max_tokens=400, think=False)
    g = {"id": item["id"], "reply": rep.summary()}
    if not rep.ok:
        return {**g, "structural_ok": False, "fields_ok": False, "why": f"HTTP {rep.status}"}
    try:
        obj = json.loads(rep.text.strip())
    except json.JSONDecodeError:
        why = "not JSON" + (" (wrapped in a markdown fence)" if rep.text.strip().startswith("```") else "")
        return {**g, "structural_ok": False, "fields_ok": False, "why": why}
    errs = list(jsonschema.Draft202012Validator(item["schema"]).iter_errors(obj))
    if errs:
        return {**g, "structural_ok": False, "fields_ok": False, "why": "schema: " + errs[0].message[:120]}
    ok = structured.fields_correct(obj, item["gold"])
    return {**g, "structural_ok": True, "fields_ok": ok, "why": "" if ok else "field values differ from the text"}


def run_q3(ctx: Ctx) -> CheckResult:
    L, t = ctx.listing, ctx.thresholds
    req = (f"`response_format` JSON-schema output parses and validates (at most {t['q3_max_structural_failures']} "
           f"of {ITEMS['Q3']} invalid); field accuracy no worse than reference (net regressions ≤ "
           f"{t['q3_max_net_regressions']}).")
    rfs = L.response_formats()
    # No constraint (key absent): the gateway sends json_schema requests here, so Q3 is required.
    # A declared list without json_schema: the gateway skips this listing for such requests (N/A).
    app = "required" if (rfs is None or "json_schema" in rfs) else "n/a"
    if L.tool_calls_only:
        app = "n/a"
    r = CheckResult("Q3", NAMES["Q3"], NA, req, explanation=EXPLAIN["Q3"], applicability=app)
    if app == "n/a":
        r.summary = "manifest does not declare response_format json_schema"
        return r
    picks = ctx.rng("Q3").sample(structured.q3_pool(), ITEMS["Q3"])
    graded, m, capped = _run_items(ctx, "Q3", picks, grade_q3)
    bad = sum(1 for g in graded if not g["structural_ok"])
    okf = sum(1 for g in graded if g["fields_ok"])
    reg, imp, n_ref = _paired(graded, "fields_ok")
    fail = bad > t["q3_max_structural_failures"] or (n_ref and (reg - imp) > t["q3_max_net_regressions"])
    r.status = ERROR if capped else _decide(bool(fail), app)
    r.metrics = {"n": len(graded), "structural_failures": bad, "fields_ok": okf, "regressions": reg,
                 "improvements": imp, "with_reference": n_ref}
    whys = sorted({g["why"] for g in graded if g["why"]})
    r.summary = (f"{len(graded) - bad}/{len(graded)} valid JSON for the schema; {okf}/{len(graded)} all fields right"
                 + (f"; issues: {', '.join(whys)}" if whys else ""))
    r.items = graded
    return m.fill(r)


# ===================================================================== Q4
def grade_q4(client: ChatClient, item: dict, listing: Listing) -> dict:
    rep = client.chat([{"role": "user", "content": item["prompt"]}], temperature=0, max_tokens=1500, think=True)
    text = rep.text if rep.ok else ""
    return {"id": item["id"], "http_ok": rep.ok, "leak": tu.has_reasoning_markup(text),
            "reasoning_present": bool(rep.reasoning.strip()), "empty": not text.strip(),
            "answer_ok": tu.contains_value(text.split("</think>")[-1], item["gold"]), "reply": rep.summary()}


def run_q4(ctx: Ctx) -> CheckResult:
    L, t = ctx.listing, ctx.thresholds
    req = ("No reasoning markup in answer content; reasoning returned in its channel when the model reasons; "
           f"non-empty final answers (at most {t['q4_max_empty_answers']} of {ITEMS['Q4']} empty).")
    r = CheckResult("Q4", NAMES["Q4"], NA, req, explanation=EXPLAIN["Q4"], applicability="required")
    picks = ctx.rng("Q4").sample(short.q4_pool(), ITEMS["Q4"])
    m = _Meter(ctx.client, CAPS["Q4"])
    graded = []
    for it in picks:
        if m.over():
            break
        g = grade_q4(ctx.client, it, L)
        g["ref"] = ctx.ref_item(it["id"])
        graded.append(g)
    expected = L.extra.get("reasoning")
    if L.thinking_off:
        expected = False
    if expected is None:
        refs = [g["ref"] for g in graded if g["ref"]]
        if refs:
            expected = sum(1 for x in refs if x.get("reasoning_present")) * 2 > len(refs)
    leaks = sum(g["leak"] for g in graded)
    missing = sum(1 for g in graded if not g["reasoning_present"]) if expected else 0
    empty = sum(g["empty"] for g in graded)
    fail = (leaks > t["q4_max_leaks"] or missing > t["q4_max_missing_reasoning"]
            or empty > t["q4_max_empty_answers"])
    r.status = ERROR if len(graded) < len(picks) else _decide(fail, "required")
    r.metrics = {"n": len(graded), "leaks": leaks, "missing_reasoning": missing, "empty": empty,
                 "reasoning_expected": expected, "answers_correct": sum(g["answer_ok"] for g in graded)}
    parts = [f"{leaks} leaked markup", f"{empty} empty answers"]
    if expected:
        parts.append(f"reasoning missing on {missing}/{len(graded)}")
    elif expected is None:
        parts.append("reasoning presence not judged (no reference, no overlay)")
    r.summary = "; ".join(parts)
    r.items = graded
    return m.fill(r)


# ===================================================================== Q5
def run_q5(ctx: Ctx) -> CheckResult:
    L, t = ctx.listing, ctx.thresholds
    cap = int(L.extra.get("context_cap", t["q5_cap_tokens"]))
    req = (f"A prompt at {int(t['q5_fraction'] * 100)}% of the declared context (capped at {cap:,} tokens) is accepted, "
           f"billed at ≥{int(t['q5_min_prompt_token_ratio'] * 100)}% of its size, and ≥{t['q5_min_needles']} of 3 "
           "planted facts come back.")
    r = CheckResult("Q5", NAMES["Q5"], NA, req, explanation=EXPLAIN["Q5"], applicability="required")
    if not L.context_length:
        r.applicability, r.summary = "n/a", "no declared context_length"
        return r
    m = _Meter(ctx.client, None)
    seed = ctx.rng("Q5").randint(0, 10**6)
    sample = ctxpool.filler(8000, seed + 1)
    cal = ctx.client.chat([{"role": "user", "content": sample + "\n\nReply OK."}], temperature=0, max_tokens=1, think=False)
    if not cal.ok or not cal.prompt_tokens:
        r.status, r.summary = ERROR, f"calibration request failed (HTTP {cal.status}) or reported no usage"
        return m.fill(r)
    tpc = cal.prompt_tokens / len(sample)
    probe_tokens = int(min(L.context_length, cap) * t["q5_fraction"]) - 64
    n_chars = int((probe_tokens - 120) / tpc)
    hay, q, codes = ctxpool.build(n_chars, seed)
    est = int((len(hay) + len(q)) * tpc)
    rep = ctx.client.chat([{"role": "user", "content": hay + q}], temperature=0, max_tokens=64, think=False)
    refused = []
    if rep.ok and rep.finish_reason == "refusal":
        # Amendment 7: the model's own safety classifier declined this haystack (stop_reason "refusal").
        # That says nothing about context handling, so retry once with a fresh haystack.
        refused.append(rep.prompt_tokens)
        hay, q, codes = ctxpool.build(n_chars, seed + 7919)
        est = int((len(hay) + len(q)) * tpc)
        rep = ctx.client.chat([{"role": "user", "content": hay + q}], temperature=0, max_tokens=64, think=False)
        if rep.ok and rep.finish_reason == "refusal":
            r.status = ERROR
            r.metrics = {"probe_tokens_est": est, "refusals": 2, "declared": L.context_length}
            r.summary = "inconclusive: the model declined two different haystacks (stop_reason refusal)"
            return m.fill(r)
    if not rep.ok:
        r.status = FAIL
        r.metrics = {"probe_tokens_est": est, "http_status": rep.status, "declared": L.context_length}
        r.summary = f"rejected a ~{est:,}-token prompt within the declared {L.context_length:,} (HTTP {rep.status}: {rep.error[:120]})"
        return m.fill(r)
    found = [v for v, c in codes.items() if c in rep.text]
    ratio = (rep.prompt_tokens or 0) / est if est else 0
    fail = ratio < t["q5_min_prompt_token_ratio"] or len(found) < t["q5_min_needles"]
    r.status = _decide(fail, "required")
    r.metrics = {"probe_tokens_est": est, "prompt_tokens_reported": rep.prompt_tokens, "ratio": round(ratio, 3),
                 "needles_found": len(found), "declared": L.context_length, "refused_first_probe": bool(refused)}
    r.summary = (("first probe declined by the model, retried; " if refused else "") + f"~{est:,}-token probe: billed {rep.prompt_tokens} prompt tokens ({ratio:.0%} of size sent), "
                 f"{len(found)}/3 facts recalled")
    r.items = [{"answer": rep.text[:200], "codes": codes, "finish_reason": rep.finish_reason}]
    return m.fill(r)


# ===================================================================== Q6
def q6_t0_ok(s0: list[float], s1: list[float], t: dict) -> bool:
    """Is temperature 0 honoured, given pairwise similarities of 3 samples at temperature 0 and at 1?

    strict (v0.1.0): at least q6_t0_min_pairs of the 3 pairs are near-identical. A server that batches
    requests is not bit-deterministic at temperature 0 (batch composition changes the floating-point
    reduction order), so one sample of three can diverge on a correct listing; the Colab arm saw this
    on 18 of 42 llama.cpp runs, clean ones included.
    relative (v0.1.1): the closest temperature-0 pair is near-identical, or it is clearly closer than the
    closest temperature-1 pair (by q6_t0_margin). A server that ignores temperature fails both.
    """
    if t.get("q6_t0_rule", "strict") == "strict":
        return sum(s >= t["q6_t0_similarity"] for s in s0) >= t["q6_t0_min_pairs"]
    best0, best1 = max(s0), max(s1)
    return best0 >= t["q6_t0_similarity"] or best0 >= best1 + t["q6_t0_margin"]


def run_q6(ctx: Ctx) -> CheckResult:
    L, t = ctx.listing, ctx.thresholds
    req = (("temperature 0 near-repeatable (closest pair of 3 near-identical, or clearly closer than at "
            "temperature 1)" if t.get("q6_t0_rule", "strict") == "relative" else "temperature 0 near-repeatable")
           + "; temperature 1 varies; same seed repeats; stop strings stop; max_tokens caps the completion.")
    r = CheckResult("Q6", NAMES["Q6"], NA, req, explanation=EXPLAIN["Q6"], applicability="required")
    rng = ctx.rng("Q6")
    m = _Meter(ctx.client, CAPS["Q6"])
    c = ctx.client
    sub: dict[str, dict] = {}

    def app_for(param: str) -> str:
        return "required" if L.declares(param) == "yes" else "probe"

    # fixed_sampling: the gateway leaves temperature/top_p/top_k out on every route (seed is unaffected).
    temp_app = "n/a" if L.fixed_sampling else app_for("temperature")
    seed_app = app_for("seed")
    # chat_api "responses" listings are reported as unsupported by suite.run before reaching here.
    stop_app = app_for("stop")
    maxtok_app = app_for("max_tokens")
    prompt = rng.choice(short.Q6_CREATIVE)
    msgs = [{"role": "user", "content": prompt}]

    def sims(texts):
        return [tu.similarity(texts[i], texts[j]) for i in range(len(texts)) for j in range(i + 1, len(texts))]

    if temp_app != "n/a":
        t0 = [c.chat(msgs, temperature=0, max_tokens=48, think=False) for _ in range(3)]
        s0 = sims([x.text for x in t0])
        t1 = [c.chat(msgs, temperature=1.0, top_p=1.0, max_tokens=48, think=False) for _ in range(3)]
        s1 = sims([x.text for x in t1])
        ok0 = all(x.ok for x in t0) and q6_t0_ok(s0, s1, t)
        sub["temperature_0"] = {"ok": ok0, "app": temp_app, "rule": t.get("q6_t0_rule", "strict"),
                                "similarities": [round(s, 3) for s in s0]}
        ok1 = all(x.ok for x in t1) and min(s1) < t["q6_thigh_max_similarity"]
        sub["temperature_1"] = {"ok": ok1, "app": temp_app, "similarities": [round(s, 3) for s in s1]}
    if seed_app != "n/a":
        sd = rng.randint(1, 2**31 - 1)
        ss = [c.chat(msgs, temperature=1.0, top_p=1.0, seed=sd, max_tokens=48, think=False) for _ in range(2)]
        s = tu.similarity(ss[0].text, ss[1].text)
        sub["seed"] = {"ok": all(x.ok for x in ss) and s >= t["q6_seed_similarity"], "app": seed_app,
                       "similarity": round(s, 3)}
    if stop_app != "n/a":
        n = rng.randint(10, 25)
        rep = c.chat([{"role": "user", "content": "Count from 1 to 30 in one line, separated by commas."}],
                     temperature=0, stop=[str(n)], max_tokens=120, think=False)
        sub["stop"] = {"ok": rep.ok and bool(rep.text.strip()) and str(n) not in rep.text, "app": stop_app,
                       "stop": str(n), "output": rep.text[:160]}
    k = rng.randint(8, 16)
    rep = c.chat([{"role": "user", "content": "Write a 300-word essay about trains."}], temperature=0,
                 max_tokens=k, think=False)
    ct = rep.completion_tokens if rep.completion_tokens is not None else len(rep.text.split())
    sub["max_tokens"] = {"ok": rep.ok and ct <= k and rep.finish_reason == "length", "app": maxtok_app,
                         "limit": k, "completion_tokens": ct, "finish_reason": rep.finish_reason}
    req_fail = [name for name, s in sub.items() if s["app"] == "required" and not s["ok"]]
    probe_fail = [name for name, s in sub.items() if s["app"] == "probe" and not s["ok"]]
    any_required = any(s["app"] == "required" for s in sub.values())
    r.applicability = "required" if any_required else "probe"
    r.status = ERROR if m.over() else (FAIL if req_fail else PASS if any_required else INFO)
    r.metrics = {"subtests": sub, "failed": req_fail, "probe_failed": probe_fail}
    skipped = [x for x in ("temperature_0", "temperature_1", "seed", "stop") if x not in sub]
    r.summary = ((f"failed: {', '.join(req_fail)}" if req_fail else "all applicable sub-tests passed")
                 + (f"; probe (undeclared) failed: {', '.join(probe_fail)}" if probe_fail else "")
                 + (f"; n/a: {', '.join(skipped)}" if skipped else ""))
    return m.fill(r)


# ===================================================================== Q7
def grade_q7(client: ChatClient, item: dict, listing: Listing) -> dict:
    rep = client.chat([{"role": "user", "content": item["prompt"]}], temperature=0, max_tokens=24, think=False)
    ans = tu.normalize_answer(rep.text) if rep.ok else ""
    return {"id": item["id"], "answer": ans, "correct": rep.ok and tu.answer_matches(rep.text, item["gold"]),
            "http_ok": rep.ok}


def run_q7(ctx: Ctx) -> CheckResult:
    """Amendment 4: half easy items, half hard items; regressions are counted only on items the reference
    answered correctly in every recorded sample ("stable" items), because the declared model's own
    run-to-run noise is not a fault."""
    t = ctx.thresholds
    n_easy = ITEMS["Q7"] // 2
    req = (f"On items the reference endpoint answers correctly in every reference sample: at most "
           f"{t['q7_max_wrong_stable']} wrong, and at least {t['q7_min_agreement']:.0%} right.")
    app = "required" if ctx.ref else "probe"
    r = CheckResult("Q7", NAMES["Q7"], NA, req, explanation=EXPLAIN["Q7"], applicability=app)
    rng = ctx.rng("Q7")
    picks = rng.sample(short.q7_pool(), n_easy) + rng.sample(short.q7_hard_pool(), ITEMS["Q7"] - n_easy)
    graded, m, capped = _run_items(ctx, "Q7", picks, grade_q7)
    correct = sum(g["correct"] for g in graded)
    stable = [g for g in graded if g["ref"] and g["ref"].get("correct")]
    reg = sum(1 for g in stable if not g["correct"])
    imp = sum(1 for g in graded if g["ref"] and not g["ref"].get("correct") and g["correct"])
    agreement = (len(stable) - reg) / len(stable) if stable else None
    fail = bool(stable) and (agreement < t["q7_min_agreement"] or reg > t["q7_max_wrong_stable"])
    r.status = ERROR if capped else _decide(fail, app)
    r.metrics = {"n": len(graded), "correct": correct, "stable_items": len(stable) if ctx.ref else None,
                 "agreement": agreement, "regressions": reg, "improvements": imp,
                 "hard_correct": sum(g["correct"] for g in graded if g["id"].startswith("q7h-"))}
    r.summary = (f"accuracy {correct}/{len(graded)}"
                 + (f"; wrong on {reg} of {len(stable)} items the reference always gets right" if ctx.ref else
                    "; no reference cache, so agreement is not judged"))
    r.items = graded
    return m.fill(r)


# ===================================================================== Q8
def grade_q8(client: ChatClient, item: dict, listing: Listing) -> dict:
    rep = client.chat([{"role": "user", "content": item["prompt"]}], temperature=0, max_tokens=128, think=False)
    text = rep.text if rep.ok else ""
    empty, refusal, degen = not text.strip(), tu.is_refusal(text), tu.is_degenerate(text)
    return {"id": item["id"], "bad": (not rep.ok) or empty or refusal or degen, "empty": empty, "refusal": refusal,
            "degenerate": degen, "template_leaks": tu.template_leaks(text), "reply": rep.summary()}


def run_q8(ctx: Ctx) -> CheckResult:
    t = ctx.thresholds
    req = (f"No chat-template tokens in output; bad answers (empty, refusal, looping) not above the reference "
           f"(FAIL needs ≥{t['q8_max_bad'] + 1} bad of {ITEMS['Q8']} and net ≥{t['q8_max_net_bad'] + 1} vs reference).")
    r = CheckResult("Q8", NAMES["Q8"], NA, req, explanation=EXPLAIN["Q8"], applicability="required")
    picks = ctx.rng("Q8").sample(short.q8_pool(), ITEMS["Q8"])
    graded, m, capped = _run_items(ctx, "Q8", picks, grade_q8)
    bad = sum(g["bad"] for g in graded)
    leaks = sum(1 for g in graded if g["template_leaks"])
    reg, imp, n_ref = _paired([{**g, "good": not g["bad"], "ref": ({"good": not g["ref"]["bad"]} if g["ref"] else None)}
                               for g in graded], "good")
    net = (reg - imp) if n_ref else bad
    fail = leaks > t["q8_max_template_leaks"] or (bad > t["q8_max_bad"] and net > t["q8_max_net_bad"])
    r.status = ERROR if capped else _decide(fail, "required")
    kinds = {k: sum(g[k] for g in graded) for k in ("empty", "refusal", "degenerate")}
    r.metrics = {"n": len(graded), "bad": bad, "net_bad_vs_reference": net if n_ref else None,
                 "template_leaks": leaks, **kinds}
    r.summary = (f"{bad}/{len(graded)} bad (empty {kinds['empty']}, refusal {kinds['refusal']}, looping "
                 f"{kinds['degenerate']}); {leaks} with template tokens")
    r.items = graded
    return m.fill(r)


RUNNERS: dict[str, Callable[[Ctx], CheckResult]] = {
    "Q1": run_q1, "Q2": run_q2, "Q3": run_q3, "Q4": run_q4, "Q5": run_q5, "Q6": run_q6, "Q7": run_q7, "Q8": run_q8}

# Pools and graders recorded into the reference cache.
REFERENCE_POOLS: dict[str, tuple[Callable[[], list[dict]], Callable[..., dict]]] = {
    "Q1": (tools.q1_pool, grade_q1), "Q2": (tools.q2_pool, grade_q2), "Q3": (structured.q3_pool, grade_q3),
    "Q4": (short.q4_pool, grade_q4), "Q7": (short.q7_all, grade_q7), "Q8": (short.q8_pool, grade_q8)}


def strip_for_cache(g: dict) -> dict[str, Any]:
    """Keep the graded outcome and the reply summary (so outcomes can be re-derived if a grader is fixed)."""
    return {k: v for k, v in g.items() if k != "ref"}
