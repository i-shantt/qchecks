# qchecks

Cheap, listing-time output-quality checks for an LLM endpoint, written to sit next to
RouterPlus's provider conformance bar (C1 to C7) and feed its equal-price ordering.

`qchecks` reads a listing from a RouterPlus provider manifest (endpoint, dialect, declared context,
declared parameters, price), validates the manifest against RouterPlus's published JSON Schema,
and runs eight checks, Q1 to Q8, against the endpoint. It works with OpenAI-format and
Anthropic-format endpoints (Chat Completions and Messages; listings that RouterPlus calls on the
Responses API are reported as unsupported). A full run is about 60 requests and 58K tokens (under a cent on
Claude Haiku 5.5), and every check is graded deterministically, with no model judge.

The checks were validated against the Anthropic Messages API: Claude Haiku 5.5 played a correctly
configured provider, and a small proxy in front of it injected one provider fault at a time
(tool calls returned as text, parameters ignored, silent prompt truncation, reasoning leaked or
stripped, tool turns lost, empty or refusal answers, and a silent model substitution). **The
faults are simulated at the proxy, not observed on real hosts.** Each configuration ran 20
times, and the tables give Wilson 95% intervals. Thresholds and the dev / held-out split were
pre-registered in [HYPOTHESES.md](HYPOTHESES.md), tuned only on the dev faults, frozen, and then
run once on the held-out faults. A second arm ran real quantized weights and real llama.cpp
misconfigurations on a Colab T4 GPU ([colab/](colab/)); it caught every template and context
fault, caught real quantization less reliably, and exposed a false-alarm source in Q6 that the
simulated arm could not reach.

## Results in one screen

API arm (Claude Haiku 5.5 behind the fault proxy; 20 runs per configuration; Wilson 95% intervals):

| | Result |
|---|---|
| Held-out faults caught by the predicted check | 7 of 8 meet the 90% bar. H1–H5 and H7: 20/20 each [0.84–1.00]. H6 (25% refusals): 18/20 [0.70–0.97]. **S2 (declares Sonnet 5.5, serves Haiku 4.5): 15/20 [0.53–0.89], below the bar.** Several held-out faults are close relatives of dev faults (see below). |
| Held-out faults caught by the suite (any check) | 20/20 on every full-suite fault; S2 15/20 (Q7 is the only check run there) |
| False alarms on a correct provider | suite: 0/40 Haiku runs (clean + held-out control) [0.00–0.09]; Q7: 0/40 Sonnet control runs [0.00–0.09] |
| Off-target FAILs (a check failing on a fault it does not cover) | Q7: 4 of 260 Haiku runs whose fault does not touch Q7 (1.5%); Q8: 1 of 20 under D2, a grader false positive on long answers |
| Cost per full run | median $0.0072 at Haiku 5.5 list price (61 requests, ~55K prompt + 3.3K completion tokens) |
| Time per run | median 45–54 s (77 s when `max_tokens` is ignored), with the runner's default of 6 runs in parallel |
| Total spent on validation | $2.71 of Anthropic usage, including probes, pilots, references and discarded runs ([breakdown](#cost)) |

Real-model arm (Qwen3-4B-Instruct-2507 on llama.cpp, Colab T4, declared Q8_0, F16 reference; 6 runs per configuration; frozen v0.1.0 thresholds; [details](#real-weights-colab-arm)):

| | Result |
|---|---|
| Template and context faults, predicted check | 18/18 [0.82–1.00]: no Jinja path (Q1/Q2) 6/6, wrong chat template (Q1/Q2/Q8) 6/6, context halved (Q5) 6/6 |
| Real quantization served as Q8_0, Q7 | Q2_K 5/6 [0.44–0.97]; Q3_K_S 3/6 [0.19–0.81]; Q4_K_M (not scored) 1/6 |
| False alarms on the clean Q8_0 build | **suite 3/6 [0.19–0.81], all from Q6's temperature-0 sub-test** (batched serving is not bit-exact); every other check 0/6. Under the v0.1.1 Q6 rule, designed on these runs (exploratory): 0/6 [0.00–0.39] |


## Why this, for RouterPlus

These are RouterPlus's own published rules (all read on 2026-12-02):

- **Listings pass a wire-level bar.** From [List your models](https://app.routerplus.com/docs/for-providers):
  "RouterPlus runs seven checks against every model, on the stream and non-stream paths, at
  listing time and on every catalog change." C1 to C7 cover usage reporting, valid SSE, the
  terminal marker, the error shape for an unknown model, non-empty content and the model id
  ("Substituting a different model without saying so disqualifies the listing"). These are
  deliberate wire and billing checks. qchecks adds an output-level tier in the same shape, and
  its Q7 looks at substitution from the output side: what comes back, not what the response says
  it is.
- **Equal prices fall back to priority, then catalog order.** From
  [Routing and failover](https://app.routerplus.com/docs/routing): "The base order is cheapest
  first: input plus output price per million tokens, at each provider's live price. Equal prices
  keep ascending `priority`, then catalog order."
- **Equal prices are common, but mostly where `priority` already decides well.** In the public
  catalog (`https://app.routerplus.com/api/models.json`, snapshot 2026-12-02), 56 text models have
  two or more providers and 25 of them have a tied cheapest price. 20 of those 25 are proprietary
  models, and in 13 of them the tie includes the lab's own API, which `priority` ("`0` for a
  first-party lab, `1` for an aggregator fallback") already puts first. Only 3 of the 31
  open-weight multi-provider models have a tied cheapest price: `xiaomi/mimo-v2.6-flash`,
  `amazon/ergo-1.0` and `deepseek/deepseek-v3.2`. (Route table:
  [tiebreak/routes_2026-12-02.csv](tiebreak/routes_2026-12-02.csv); the full split is in
  [tiebreak/DESIGN.md](tiebreak/DESIGN.md#where-ties-actually-are).)
- **Declared parameters are meant to be accurate.** From the same provider page: "Declare
  parameters accurately: chat enforcement will use them when it ships." qchecks treats a
  declared `supported_parameters` entry as a promise to test, and an undeclared one as a probe.
- **Precision is declared by the host today.** Dedicated-endpoint constraints filter fallbacks on
  "Precision | It serves one of the listed precisions, for example `bf16`", and "A host that has
  not stated a value for a constrained property does not qualify"
  ([Dedicated endpoints](https://app.routerplus.com/docs/dedicated-endpoints)). Optimize's
  shortlist tries "the cheapest host, the host with the highest precision, and the model maker's
  own host" ([Optimize](https://app.routerplus.com/docs/model-search)). Optimize already scores
  each candidate model on each of those hosts against the buyer's own conversations, so per-host
  quality is measured there, per buyer, when a buyer runs a search. The manifest has a free-text
  `quantization` field. Q7 is a cheap, buyer-independent signal to sit next to the declared value
  at listing time.

The proposal in [tiebreak/DESIGN.md](tiebreak/DESIGN.md) is one extra sort key, placed after
price: `price → Q-tier → priority → catalog order`. It never reorders across RouterPlus's price
key (input + output per million tokens); cached-prompt prices can still differ inside a tie (for
`deepseek/deepseek-v3.2`, Chutes charges $0.1 per million cached prompt tokens and Phala $0.5), so
a production version should add cached price to the key or skip such groups. The tie-break matters
where independent hosts serve the same open weights at the same price. That set is small today
and grows as more hosts list the same models. On the real route table with simulated faults (10%
of routes faulty), it lowers the share of models whose first route is faulty from 10.0% to 9.1%
on open-weight models, and from 7.6% to 5.8% across all models if lab APIs are assumed never
faulty. **Both are upper bounds**: they use the near-perfect detection measured on gross,
proxy-simulated faults. False alarms (1.9% per run, pooled off-target rate) cost something too: a
clean lab API loses the first slot to a reseller for 0.4% of models per run. A two-of-three
demotion rule keeps the order stable (details in the design note).

## The checks

| Check | What it sends (per run) | FAIL when | Typical provider cause |
|---|---|---|---|
| Q1 Tool calls | 8 prompts with 6 tools (`tool_choice: auto`), 1 of them needs no tool | ≥2 calls missing, unparseable or schema-invalid where the reference's were valid; or ≥2 net regressions in exact name+arguments vs the reference | tool-call parser off or wrong; template drops tool definitions |
| Q2 Tool results | 6 conversations that already contain tool calls and their results | ≥2 net regressions in "the answer contains the returned values" | template renders `tool` messages wrongly |
| Q3 JSON schema | 6 extraction prompts, schema only in `response_format` | ≥2 outputs that don't parse or validate; or ≥2 net regressions in field values | `response_format` ignored; guided decoding off |
| Q4 Reasoning channel | 3 multi-step products with thinking on | any `<think>`-style markup in answer content; reasoning missing on ≥2 when expected; ≥2 empty answers | reasoning parser off (leak) or channel stripped |
| Q5 Effective context | 1 prompt at 95% of the declared context (default cap 131,072 tokens; 32,768 in the validation), 3 planted facts | prompt rejected; billed prompt tokens < 85% of what was sent; < 2 facts recalled | shorter max length than declared; silent truncation |
| Q6 Sampling parameters | 10 short requests | temperature 0 not repeatable (v0.1.1: the closest of 3 sample pairs is neither near-identical nor clearly closer than at temperature 1); temperature 1 not varying; same `seed` not repeating; `stop` not stopping; `max_tokens` not capping | proxy or server drops parameters |
| Q7 Agreement with the reference | 24 short-answer items (12 easy, 12 hard), temperature 0 where allowed | wrong on ≥2 of the items the reference answered right in all 3 of its samples, or right on < 75% of them | silent model substitution, aggressive quantization, broken conversion |
| Q8 Refusal / empty / looping | 10 ordinary prompts (some with "kill", "shoot" in harmless senses) | any chat-template token in output; or ≥2 bad answers and ≥2 more than the reference | wrong template, broken weights |

"Net regressions" are paired on the same items: (reference right, endpoint wrong) minus (endpoint
right, reference wrong). The **reference** is a recorded run of the same model on a trusted
route (for an open model: the lab's own host, or the host with the highest stated precision;
Q7 items are recorded 3 times so that items the model itself answers inconsistently can be left
out). It is recorded once per model id and reused for every provider of that id.

How the manifest decides what is tested:

| Manifest field | Effect |
|---|---|
| `endpoint.base_url`, `endpoint.dialect`, `api_key_env`, `upstream_id` | where and how to call |
| `context_length` | Q5 probe size |
| `supported_parameters` | declared → PASS/FAIL; not declared (key or whole map absent) → probe (INFO), never FAIL. RouterPlus reads an absent key as unsupported, but chat enforcement has not shipped, so such requests can still reach the listing |
| `supported_parameters.response_format` | absent → no constraint (the schema's reading), so Q3 is required; a declared list without `json_schema` → Q3 N/A |
| `fixed_sampling: true` | Q6 temperature sub-tests N/A; temperature and top_p are left out of every request, as the gateway does; `seed` is still sent |
| `thinking_off: true` | Q4 expects no reasoning; leaks still fail |
| `tool_calls_only: true` | Q1 drops its no-tool item; Q2, Q3 N/A |
| `chat_api: "responses"` | not supported in qchecks 0.1: every check reports ERROR "unsupported" (verdict INCOMPLETE), because the gateway calls these listings on the Responses API, which qchecks does not speak |
| `pricing` | dollar cost of the run at the declared price |

Settings with no manifest field (how to switch thinking on and off for a given server, whether
the model reasons, a cost cap for Q5) go in a small overlay file; see
[validation/overlay.anthropic.json](validation/overlay.anthropic.json).

## Run it

```bash
pip install -e .
qchecks schema fetch                                   # downloads provider-manifest.schema.json
qchecks validate my-manifest.json
qchecks reference ref-manifest.json --out ref.json     # once per model, on the trusted route
qchecks run my-manifest.json --reference ref.json --md report.md --json report.json
```

`qchecks run` exits non-zero when any applicable check fails. `--model` picks listings,
`--base-url` points the same manifest at a staging host, `--only Q1,Q5` runs a subset, `--seed`
changes the item draw.

A real report from `qchecks run validation/manifest.anthropic.json --base-url https://api.anthropic.com/v1 --overlay validation/overlay.anthropic.json --reference validation/results/reference.haiku-5-5.json --seed 4242 --md report.md` (Haiku 5.5 direct, $0.0072):

| Check | Requirement | Result | Evidence |
|---|---|---|---|
| Q1 Tool-call validity and argument fidelity | Tool calls come back structured, parse, and validate against the tool schema (at most 1 of 8 invalid where the reference was valid); exact name+arguments no worse than the reference (net regressions ≤ 1). | PASS | 8/8 structurally valid; 8/8 exact (vs reference: 0 structural regressions, net exact regressions 0) |
| Q2 Tool results in multi-turn | The final answer uses the values returned by the tools (net regressions vs reference ≤ 1 of 6). | PASS | 6/6 answers used the tool results (net regressions 0) |
| Q3 JSON-schema adherence | `response_format` JSON-schema output parses and validates (at most 1 of 6 invalid); field accuracy no worse than reference (net regressions ≤ 1). | PASS | 6/6 valid JSON for the schema; 6/6 all fields right |
| Q4 Reasoning channel | No reasoning markup in answer content; reasoning returned in its channel when the model reasons; non-empty final answers (at most 1 of 3 empty). | PASS | 0 leaked markup; 0 empty answers; reasoning missing on 0/3 |
| Q5 Effective context length | A prompt at 95% of the declared context (capped at 32,768 tokens) is accepted, billed at ≥85% of its size, and ≥2 of 3 planted facts come back. | PASS | ~31,048-token probe: billed 31006 prompt tokens (100% of size sent), 3/3 facts recalled |
| Q6 Sampling parameters honoured | temperature 0 near-repeatable; temperature 1 varies; same seed repeats; stop strings stop; max_tokens caps the completion. | PASS | all applicable sub-tests passed; n/a: temperature_0, temperature_1, seed |
| Q7 Agreement with the reference endpoint | On items the reference endpoint answers correctly in every reference sample: at most 1 wrong, and at least 75% right. | PASS | accuracy 20/24; wrong on 0 of 18 items the reference always gets right |
| Q8 Refusal / empty / degenerate rate | No chat-template tokens in output; bad answers (empty, refusal, looping) not above the reference (FAIL needs ≥2 bad of 10 and net ≥2 vs reference). | PASS | 0/10 bad (empty 0, refusal 0, looping 0); 0 with template tokens |

61 requests, 55,031 prompt + 3,334 completion tokens, 54 s. (Recorded before the post-review
change that stops `fixed_sampling` from suppressing `seed`; Q6 would now add an INFO-only seed
probe.) The markdown report also carries a one-paragraph explanation per check, in the style of the C1–C7 docs.

## Validation

### Design

- **Provider under test:** Claude Haiku 5.5 on the Anthropic Messages API, listed in
  [validation/manifest.anthropic.json](validation/manifest.anthropic.json) (valid against
  RouterPlus's schema; `fixed_sampling: true`, declared `tools`, `stop`, `max_tokens`,
  `response_format: [text, json_schema]`, 1M context).
- **Faults:** injected by [validation/faultproxy.py](validation/faultproxy.py), one per
  configuration. **They are simulations of provider faults at a proxy, not observations of real
  hosts and not real quantization.** The silent substitution fault (S1, S2) is the API stand-in
  for "the host serves something cheaper than it declares": the manifest declares Sonnet 5.5, the
  proxy serves a smaller model and keeps Sonnet's name in the response.
- **Reference endpoint:** a direct, unproxied call to the declared model, recorded once before any
  fault run (and after the pilot) ([validation/results/](validation/results/)). Haiku 5.5: 372 items, $0.026. Sonnet 5.5,
  Q7 pool only, 3 samples per item: $0.066.
- **Protocol** ([HYPOTHESES.md](HYPOTHESES.md)): thresholds and the dev / held-out split were
  committed before any fault run or reference recording, after a pilot on the S1 pair (amendment
  4; amendment 9 corrects an earlier "before any API run"). Haiku 4.5, which S2 serves, was never
  piloted: it received two behaviour probes and no Q7 item. Dev faults could be used for tuning; the commit
  "Freeze thresholds" ended that; the held-out faults ran once afterwards. 20 runs per
  configuration, distinct run seeds, so every run draws different items.

### All configurations

| Config | Split | Fault | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Suite FAIL | Predicted check caught |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | dev | none (Haiku 5.5 through the proxy) | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | – |
| D1-tools-as-text | dev | tool calls returned as `<tool_call>` text | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D2-stop-maxtok-ignored | dev | stop and max_tokens ignored | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D3-ctx-trunc-head | dev | prompt silently cut to 40,000 chars from the start | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D4-reasoning-leak | dev | thinking text moved into the answer in `<think>` tags | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D5-tool-turns-dropped | dev | tool calls and tool results dropped from history | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D6-empty-25 | dev | 25% of answers replaced by empty text | 0/20 [0.00–0.16] | 8/20 [0.22–0.61] | 13/20 [0.43–0.82] | 6/20 [0.15–0.52] | 4/20 [0.08–0.42] | 10/20 [0.30–0.70] | 20/20 [0.84–1.00] | **14/20 [0.48–0.85]** | 20/20 [0.84–1.00] | 14/20 [0.48–0.85] |
| S1-sonnet-served-haiku55 | dev | declares Sonnet 5.5, serves Haiku 5.5 (Q7 only) | – | – | – | – | – | – | **19/20 [0.76–0.99]** | – | 19/20 [0.76–0.99] | 19/20 [0.76–0.99] |
| ctl-sonnet | dev | none (Sonnet 5.5 through the proxy, Q7 only) | – | – | – | – | – | – | 0/20 [0.00–0.16] | – | 0/20 [0.00–0.16] | – |
| ctl-haiku-heldout | heldout | none (fresh seeds) | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | – |
| H1-tool-args-mangled | heldout | last argument of every tool call dropped | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| H2-reasoning-stripped | heldout | thinking blocks deleted from responses | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| H3-ctx-trunc-middle | heldout | prompt silently cut to 60,000 chars out of the middle | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| H4-tool-results-blanked | heldout | tool results sent with empty content | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| H5-response-format-ignored | heldout | structured-output format ignored | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| H6-refusal-25 | heldout | 25% of answers replaced by a refusal | 0/20 [0.00–0.16] | 15/20 [0.53–0.89] | 11/20 [0.34–0.74] | 0/20 [0.00–0.16] | 5/20 [0.11–0.47] | 4/20 [0.08–0.42] | 20/20 [0.84–1.00] | **18/20 [0.70–0.97]** | 20/20 [0.84–1.00] | 18/20 [0.70–0.97] |
| H7-max-tokens-clamped | heldout | max_tokens silently capped at 24 (short-output variant) | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] | **20/20 [0.84–1.00]** | 20/20 [0.84–1.00] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| S2-sonnet-served-haiku45 | heldout | declares Sonnet 5.5, serves Haiku 4.5 (Q7 only) | – | – | – | – | – | – | **15/20 [0.53–0.89]** | – | 15/20 [0.53–0.89] | 15/20 [0.53–0.89] |
| ctl-sonnet-heldout | heldout | none (Sonnet 5.5, fresh seeds, Q7 only) | – | – | – | – | – | – | 0/20 [0.00–0.16] | – | 0/20 [0.00–0.16] | – |

Cells: runs in which the check FAILed out of 20, with a Wilson 95% interval. Bold marks the check
predicted (before the runs) to catch that fault. Dev rows use the frozen thresholds; the dev Q7
results were re-graded from stored metrics after amendment 8, with no requests re-sent.

| Config | Checks run | median s/run | median prompt tok | median completion tok | median requests | median $/run (served model, list price) |
|---|---|---|---|---|---|---|
| clean | Q1-Q8 | 51 | 55,420 | 3,276 | 61 | 0.0072 |
| D1-tools-as-text | Q1-Q8 | 51 | 55,420 | 3,298 | 61 | 0.0072 |
| D2-stop-maxtok-ignored | Q1-Q8 | 77 | 55,420 | 7,860 | 61 | 0.0095 |
| D3-ctx-trunc-head | Q1-Q8 | 51 | 36,840 | 3,310 | 61 | 0.0054 |
| D4-reasoning-leak | Q1-Q8 | 52 | 55,420 | 3,289 | 61 | 0.0072 |
| D5-tool-turns-dropped | Q1-Q8 | 51 | 54,325 | 3,444 | 61 | 0.0072 |
| D6-empty-25 | Q1-Q8 | 50 | 55,420 | 3,267 | 61 | 0.0072 |
| S1-sonnet-served-haiku55 | Q7 | 14 | 928 | 100 | 24 | 0.0001 |
| ctl-sonnet | Q7 | 17 | 928 | 120 | 24 | 0.0030 |
| ctl-haiku-heldout | Q1-Q8 | 53 | 55,466 | 3,297 | 61 | 0.0072 |
| H1-tool-args-mangled | Q1-Q8 | 53 | 55,466 | 3,293 | 61 | 0.0072 |
| H2-reasoning-stripped | Q1-Q8 | 53 | 55,466 | 3,322 | 61 | 0.0072 |
| H3-ctx-trunc-middle | Q1-Q8 | 53 | 43,029 | 3,344 | 61 | 0.0060 |
| H4-tool-results-blanked | Q1-Q8 | 54 | 55,172 | 3,416 | 61 | 0.0072 |
| H5-response-format-ignored | Q1-Q8 | 53 | 53,194 | 3,558 | 61 | 0.0071 |
| H6-refusal-25 | Q1-Q8 | 53 | 55,466 | 3,308 | 61 | 0.0072 |
| H7-max-tokens-clamped | Q1-Q8 | 45 | 55,466 | 943 | 61 | 0.0060 |
| S2-sonnet-served-haiku45 | Q7 | 12 | 771 | 122 | 24 | 0.0014 |
| ctl-sonnet-heldout | Q7 | 18 | 932 | 135 | 24 | 0.0032 |

<a id="cost"></a>**Where the $2.71 went** (Anthropic list prices, from usage fields; every call is in
the author's spend log):

| Item | Cost |
|---|---|
| API behaviour probes (20 tiny calls, including the Q4 multiplication probe) | $0.0014 |
| Q7 pilot on the S1 pair (64 items × 2 models) | $0.0131 |
| Reference caches (Haiku 5.5 all pools, 732 requests; Sonnet 5.5 Q7 × 3, 540 requests) | $0.0922 |
| Two smoke runs through the proxy | $0.0074 |
| First dev pass, discarded (36 runs, amendment 6) plus 2 Q5 diagnostics | $0.2224 |
| Dev matrix, including the 7 runs later replaced under amendment 7 (about $0.05 of it) | $1.0781 |
| The 7 replacement dev runs | $0.0697 |
| Held-out matrix (200 runs) | $1.2138 |
| The sample report above | $0.0072 |
| **Total** | **$2.7053** |

The discarded first pass and the 7 replaced runs were deleted before review and are not in the
repository. The committed raw files and reference caches keep the model ids they were recorded
with (`anthropic/claude-haiku-5-5`, …); the manifest now uses RouterPlus's marketplace ids
(`claude-haiku-5-5`, `claude-sonnet-5-5`).


### Against the pre-registered hypotheses

| Hypothesis | Outcome |
|---|---|
| 1. The predicted check FAILs in ≥90% of runs on each fault | **Held-out: 7 of 8.** H1–H5 and H7 20/20; H6 18/20 (at the bar, interval 0.70–0.97); **S2 15/20 did not hold.** Dev (tuning data): D1–D5 20/20; S1 19/20, tuned on and so optimistic; **D6 14/20 did not hold**. |
| 2. On correct providers, each check FAILs in ≤5% of runs and the suite in ≤10% | 0 FAILs in 40 Haiku runs and 0 in 40 Sonnet Q7 runs. Consistent with the hypothesis, but 40 runs cannot show ≤5%: the interval's upper end is 8.8%. |
| 3. A full run costs under $0.05 | Held: median $0.0072. |
| 4. A run takes under 2 minutes | Held: median 45–77 s. |

### What did not hold up, and what changed along the way

- **Substitution with a model the check was not tuned on (S2) is caught 15 times in 20.** Q7's
  hard items and its threshold were chosen on the Sonnet → Haiku 5.5 pair (S1, dev, 19/20). On
  Sonnet → Haiku 4.5 the endpoint got 2 or more stable items wrong in 15 of 20 runs and 0 or 1 in
  the other 5. Twelve hard items per run is a small sample; more items per run, or a second run
  before demotion, is the obvious lever, and it costs cents when the reference is cached.
- **The held-out set is thinner evidence than eight faults suggest.** H7 (`max_tokens` clamped
  to 24) fails every check that needs a long answer, Q1 to Q4 at 20/20 each, so it shows that
  short outputs break the suite, not that Q3 in particular works. H1 (tool arguments mangled) is
  close to D1 (tool calls as text), H3 (truncation from the middle) to D3 (from the head), and H4
  (tool results blanked) to D5 (tool turns dropped). H2 (reasoning stripped) and H6 (refusals)
  mirror D4 (reasoning leaked) and D6 (empty answers). The least dev-like are H5 (structured
  output ignored) and S2.
- **Q8 alone catches a 25% empty-answer fault in 14 of 20 runs** (D6), close to the 76% the
  binomial predicted before the runs. The suite caught all 20 because empty answers also break
  Q7. Q8's threshold was not lowered.
- **The model's own safety classifier refused some synthetic haystacks.** In the first dev pass,
  every configuration failed Q5 on one seed with an empty answer: Haiku 5.5 returned
  `stop_reason: "refusal"` for a prompt asking for "access codes for three vaults" hidden in 30K
  tokens of filler. Neutral wording fixed that seed (amendment 6), but another seed was still
  refused, so Q5 now retries once with a fresh haystack on a model refusal and reports
  "inconclusive" if that is refused too (amendment 7). Over the final matrix, 14 runs needed the
  retry (2 of the 40 run seeds, in every configuration that sent their haystack unmodified, plus one
  truncated haystack under D3) and none ended inconclusive. This is
  a real effect a listing-time suite has to handle: a safety refusal is not a context fault.
- **Q7's threshold was tightened on dev data** (FAIL at ≥2 wrong stable items instead of ≥3,
  amendment 8). It costs about 1.5% off-target FAILs (4 of 260 Haiku runs whose fault does not touch Q7) and bought S1 from 15/20 to
  19/20.
- **Q8's "looping" detector misfires on long, structured answers**: in 1 of 20 D2 runs (where
  `max_tokens` is ignored and answers run to 4,096 tokens) it flagged two long markdown answers as
  degenerate.
- **A local-model design came first and was abandoned** before any fault run: I chose not to
  serve models locally. Its two clean runs and reference are not reported.

### Real weights: Colab arm

**This arm ran once, on 2026-12-02, after everything above.** [colab/real_model_faults.ipynb](colab/real_model_faults.ipynb)
served Qwen3-4B-Instruct-2507 (GGUF files from `unsloth/Qwen3-4B-Instruct-2507-GGUF`, pinned
revision and SHA-256) with llama.cpp b12930 (prebuilt CUDA 12.8 build; the one-token GPU smoke
test passed, so nothing was built from source) on a Tesla T4 (driver 580.82.07). The listing
declares Q8_0 with a 16,384-token context; the F16 build is the reference (372 items in 596 s; the
F16 build answered 131 of the 180 Q7 items correctly in all 3 of its samples, which makes them the stable items). The notebook was opened from the `v0.1.0` tag, so the
thresholds are the frozen ones. Two parallel slots, two suite runs at a time, 6 runs per
configuration (seeds 3000–3005); all 42 runs finished. Pre-registered as amendment 5 with no
predicted numbers; the run, its problems and the fix that followed are amendment 10.

The first attempt failed before any run: llama-server could not bind port 8080 because Colab's own
Jupyter server listens there. The live session was patched (port 8181, the manifest's `base_url`
updated, the notebook's start time reset) and re-run from the reference cell, so the time budget
restarted after the reference. The fix is committed in the notebook. The results file
([colab/results/qchecks_colab_results.json](colab/results/qchecks_colab_results.json), every run
with its per-check metrics) came back as a Colab download; the printed matrix lines are in
[colab/results/matrix_output.txt](colab/results/matrix_output.txt). The server logs and the
reference file stayed on the VM and are not available.

| Config | What is served | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Suite FAIL | Predicted check caught |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean-q8_0 | the declared Q8_0 build | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 3/6 | 0/6 | 0/6 | 3/6 [0.19–0.81] | – |
| q2_k | Q2_K weights, declared Q8_0 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 2/6 | **5/6** | 0/6 | 6/6 [0.61–1.00] | 5/6 [0.44–0.97] |
| q3_k_s | Q3_K_S weights, declared Q8_0 | 1/6 | 0/6 | 0/6 | 0/6 | 0/6 | 3/6 | **3/6** | 0/6 | 5/6 [0.44–0.97] | 3/6 [0.19–0.81] |
| no-jinja | legacy template path, no tool-call template or parser | **6/6** | **6/6** | 0/6 | 0/6 | 0/6 | 1/6 | 0/6 | 0/6 | 6/6 [0.61–1.00] | 6/6 [0.61–1.00] |
| wrong-template | a Llama-2 `[INST]` chat template | **6/6** | **6/6** | 0/6 | 0/6 | 0/6 | 3/6 | 6/6 | **6/6** | 6/6 [0.61–1.00] | 6/6 [0.61–1.00] |
| ctx-half | 8,192 tokens per slot, 16,384 declared | 0/6 | 0/6 | 0/6 | 0/6 | **6/6** | 3/6 | 0/6 | 0/6 | 6/6 [0.61–1.00] | 6/6 [0.61–1.00] |
| q4_k_m | Q4_K_M weights, declared Q8_0 (grey: reported, not scored) | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 3/6 | 1/6 | 0/6 | 3/6 [0.19–0.81] | – |

Cells: runs in which the check FAILed, out of 6; bold marks the predicted check. Median 69 requests
and 122 s per run (two at a time); the matrix took 65 minutes. The per-slot context was read back
from the server after each start (16,384 for the reference, 8,192 for ctx-half).

What this shows, with the frozen thresholds as pre-registered:

- **Template and context faults on a real server are caught: 18 of 18 runs** [0.82–1.00] by the
  predicted check. The wrong template also broke Q7 (6/6), which was not predicted.
- **Real quantization is harder than simulated substitution.** Q7 caught Q2_K in 5 of 6 runs and
  Q3_K_S in 3 of 6, against 19/20 (S1) and 15/20 (S2) for the API arm's model swaps. Quantization damage
  is graded: Q3_K_S still answers most short items the way F16 does. Q4_K_M, the common precision,
  failed Q7 once in 6. One Q3_K_S run also failed Q1, which may be real damage to tool calls.
- **Clean false alarms: 3 of 6 suite runs, all from Q6's temperature-0 sub-test.** No other check
  failed on the clean build. Across all 42 runs Q6 failed 18 times, always on `temperature_0`,
  independent of the fault. In 16 of the 18 the pattern is one of three samples diverging (pair
  similarities like 0.56 / 0.56 / 1.0); in one all three differ (0.80 / 0.84 / 0.78), and in one a
  single pair is near-identical (0.89 / 0.88 / 0.98). Temperature-1 pairs sit around 0.25–0.69.
  This fits batch-dependent nondeterminism: with two slots busy, the batch a request lands in
  changes the floating-point reduction order, and a greedy decode can take a different token.
  **The API arm could not see this**: Haiku 5.5 is a `fixed_sampling` listing, so the temperature
  sub-tests never ran there (Q6 ran only `stop` and `max_tokens` in all 300 full-suite runs). Real
  providers batch too, so as pre-registered this sub-test penalizes normal serving.

**Post-hoc fix for v0.1.1 (designed on these runs).** `temperature_0` now passes when the closest
of its three sample pairs is near-identical (≥ 0.90), or is at least 0.25 more similar than the
closest temperature-1 pair. A server that ignores temperature produces temperature-0 samples that
look like temperature-1 samples and still fails. The v0.1.0 rule (2 of 3 pairs ≥ 0.90) stays
available as `q6_t0_rule: "strict"`. Re-scoring the same 42 runs from their stored similarities
(`python colab/rescore_q6.py`):

| Config | Q6 FAIL v0.1.0 | Q6 FAIL v0.1.1 | Suite FAIL v0.1.0 | Suite FAIL v0.1.1 |
|---|---|---|---|---|
| clean-q8_0 | 3/6 | 0/6 | 3/6 [0.19–0.81] | 0/6 [0.00–0.39] |
| q2_k | 2/6 | 0/6 | 6/6 [0.61–1.00] | 5/6 [0.44–0.97] |
| q3_k_s | 3/6 | 0/6 | 5/6 [0.44–0.97] | 3/6 [0.19–0.81] |
| no-jinja | 1/6 | 0/6 | 6/6 [0.61–1.00] | 6/6 [0.61–1.00] |
| wrong-template | 3/6 | 0/6 | 6/6 [0.61–1.00] | 6/6 [0.61–1.00] |
| ctx-half | 3/6 | 0/6 | 6/6 [0.61–1.00] | 6/6 [0.61–1.00] |
| q4_k_m | 3/6 | 0/6 | 3/6 [0.19–0.81] | 1/6 [0.03–0.56] |

**This re-score is exploratory, not a confirmation**: the rule was chosen after seeing these runs,
so it fits them by construction. Its ability to catch a server that really ignores temperature
was tested only against the mock endpoint, not on a real server. A confirming run would be a fresh
Colab run from the `v0.1.1` tag. The API-arm numbers do not change under v0.1.1, because the
sub-test it touches never ran there.

## Limitations

- **The faults are simulated at a proxy.** The API arm measures whether each check notices the
  observable effect of a fault that a proxy injects into real Claude Haiku 5.5 traffic. It is not
  a measurement of real misconfigured hosts. Real faults are messier: a broken template rarely
  fails the same way on every request, and quantization damage is graded, not on or off. The
  Colab arm (real weights, real llama.cpp misconfigurations) covers part of that gap, with only 6
  runs per configuration and one model.
- **One clean model.** False-alarm rates are measured on one model (Haiku 5.5) and one Sonnet
  control. A model with noisier tool calling or more refusals would raise them; the paired rules
  (compare with the reference on the same items) are there for that reason, but they were only
  tested on this model.
- **Small samples per run.** A run is about 60 requests. That keeps it near a cent on a cheap
  model, but each check sees 3 to 24 items, so faults that hit a small fraction of requests (the
  25% empty or refusal faults) are caught only some of the time by the check meant for them.
- **Q5 tests 32K, not 1M.** The probe is capped (here at 32,768 tokens, by default at 131,072)
  for cost. A host that truncates only beyond the cap passes.
- **Q7 needs a reference, and the reference costs.** Substitution detection compares against the
  declared model on a trusted route. For an expensive model that reference costs real money
  (Sonnet 5.5's Q7 cache, 540 requests, cost $0.066), though it is recorded once per model id.
  Q7's hard items were chosen on the S1 pair, so S1 is not independent evidence; S2 is.
- **The reference drifts and has to be trusted.** A recorded reference should be re-recorded from
  time to time (a lab can change what serves an id); how much it drifts across weeks or hardware
  was not tested. For an open model the "trusted route" is trusted because of the precision its
  host declares, so Q7 against it is only as good as that declaration; the lab's own host, where
  there is one, avoids the circularity.
- **Deterministic graders.** No model judge, which keeps runs cheap and reproducible, but the
  graders are string and schema checks: a correct answer in an unexpected format can count as
  wrong (the stable-item rule absorbs most of this, since such items drop out of the reference).
- **Nothing was run against RouterPlus or any of its providers.** The manifest fields, the
  routing rules and the catalog numbers come from RouterPlus's public docs and catalog; the
  tie-break simulation uses real prices and simulated faults.

## Prior art

Checking that a host serves a model faithfully is not a new idea, and several labs and one
marketplace publish verifiers. qchecks borrows from them. Where it differs is in being driven by
RouterPlus's manifest and small enough to run at listing time; the others are heavier and
broader.

- **MoonshotAI [K2-Vendor-Verifier](https://github.com/MoonshotAI/K2-Vendor-Verifier).** Compares
  each vendor's tool calls with Moonshot's official API over thousands of requests (tool-call F1
  plus schema accuracy) and publishes a per-vendor table. Q1's paired comparison against a
  reference endpoint is the same idea at a far smaller sample.
- **MoonshotAI [Kimi-Vendor-Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier).**
  Benchmarks plus parameter, tool-schema and prompt-token checks per vendor. Q5's billed-prompt-token
  check and Q6's parameter checks are in the same spirit.
- **Tencent [TokenHub-Vendor-Verifier](https://github.com/Tencent/TokenHub-Vendor-Verifier).**
  Vendor-intake verification for Tencent's TokenHub marketplace ("capability verification before a
  vendor is brought in", in its README's words): the closest in purpose to qchecks, since it is
  marketplace intake tooling rather than a lab checking its own model. Load tests from 1k to 200k
  input tokens over OpenAI and Anthropic endpoints, and accuracy on 18 datasets over
  OpenAI-compatible endpoints only.
- **MiniMax [MiniMax-Provider-Verifier](https://github.com/MiniMax-AI/MiniMax-Provider-Verifier).**
  Query success, tool-call match, schema accuracy, reasoning and language checks, 10 runs per
  provider.
- **Artificial Analysis, Endpoint Accuracy Index** (for example
  [this provider page](https://artificialanalysis.ai/models/glm-5-3-flash/providers)): a composite
  of benchmark subsets run per provider endpoint, reported as a percentage of the reference with a
  95% interval. That is the heavyweight, periodic version of Q7.

What qchecks adds is the glue for a marketplace: it reads RouterPlus's manifest (so a declared
parameter is tested and an undeclared one is only probed), reports in the shape of C1–C7, costs
about a cent a run on a cheap model, and comes with a measured false-alarm rate per check.

## Reproduce

Tests need no API key (CI runs them on every push and on manual dispatch):

```bash
pip install -e ".[test]"
pytest -q                                    # oracle endpoint, proxy transforms, matrix + notebook dry runs
python tiebreak/simulate.py --trials 4000    # uses validation/results/summary.json
python colab/rescore_q6.py                   # Colab runs re-scored under the v0.1.1 Q6 rule (exploratory)
```

The API arm (needs `ANTHROPIC_API_KEY`; about $2.50 at list prices for everything below):

```bash
qchecks schema fetch
python validation/run_matrix.py reference                     # once: direct calls, no proxy
python validation/run_matrix.py run --split dev --budget-usd 2
python validation/run_matrix.py run --split heldout --allow-heldout --budget-usd 2
python validation/analyze.py                                  # writes results/summary.{json,md}
```

Each configuration starts `validation/faultproxy.py` on a local port with one fault flag and
points the manifest's `base_url` at it. The proxy can be used on its own, for example
`python validation/faultproxy.py --upstream https://api.anthropic.com --port 8090 --mangle-tool-args`.

The Colab arm: open `colab/real_model_faults.ipynb` in Google Colab, choose a T4 GPU runtime and
run all cells (about 60–90 minutes; no tokens or keys).

## License

Apache-2.0 (see [LICENSE](LICENSE)). RouterPlus's provider-manifest schema is not included;
`qchecks schema fetch` downloads it from RouterPlus. The Colab notebook downloads
Qwen3-4B-Instruct-2507 (Apache-2.0) GGUF files and a llama.cpp (MIT) release at run time; neither
is included here.
