# Pre-registration: qchecks seeded-fault validation

Written 2026-12-02, before any fault configuration was run and before any threshold was
tuned. Committed as the first commit of this repository. Later changes are allowed only in
the "Amendments" section at the bottom, each with its reason, and only under the rules below.

Before writing this, the only things I ran were a clean `llama-server` (Qwen3-1.7B Q8_0) and a
handful of hand-written requests against it, to confirm that tool calls, `seed`, `stop`,
`response_format`, the Anthropic-format `/v1/messages` route and a 27k-token prompt work at all.
No fault configuration had been started.

## What is being tested

`qchecks` runs eight cheap output-level checks (Q1 to Q8) against an OpenAI- or
Anthropic-format endpoint listed in a RouterPlus provider manifest. The question is whether each
check catches the provider fault it is designed for, how often it raises a false alarm on a
correctly configured server, and what a full run costs.

## Setup

- **Model.** `Qwen/Qwen3-1.7B-GGUF`, file `Qwen3-1.7B-Q8_0.gguf` (Apache-2.0), served by
  llama.cpp `llama-server` build b12930 on an Apple M4 (16 GB).
- **Declared listing.** A provider manifest that validates against RouterPlus's published
  schema, declaring `context_length: 16384`, `quantization: "q8_0"`, and
  `supported_parameters` for `tools`, `temperature`, `seed`, `stop`, `max_tokens` and
  `response_format` (`text`, `json_object`, `json_schema`).
- **Clean server.** Q8_0 weights on Metal, `-c 16384 -np 1 --jinja`, default reasoning format
  (reasoning in `reasoning_content`).
- **Reference endpoint.** The same Q8_0 weights on the CPU backend (`-ngl 0`). It stands in for
  "the model maker's own host": same weights, different kernels. Reference answers for every
  pool item are recorded once into a cache and reused by every run.
- **Thinking.** Every check except Q4 sends `chat_template_kwargs: {"enable_thinking": false}`
  (the same switch RouterPlus's gateway sends for a `thinking_off` listing). Q4 sends
  `enable_thinking: true`.

## The suite (one run)

Each run draws its items from fixed pools with a run seed, so repeated runs are different
samples of the suite, not copies of one request. Grading is deterministic: no model judge.
"Paired net regressions" means (items the reference got right and the endpoint got wrong) minus
(items the endpoint got right and the reference got wrong), on the same items.

| Check | Items per run | FAIL rule (initial thresholds) |
|---|---|---|
| Q1 tool calls | 8 (7 expect a call, 1 expects none) | ≥2 items structurally invalid (expected call missing, arguments not JSON, or arguments fail the tool's JSON schema), or paired net regressions in exact name+arguments ≥2 |
| Q2 tool results in multi-turn | 6 | paired net regressions ≥2 in "the final answer contains the values the tool returned" (absolute ≥2 misses without a reference) |
| Q3 JSON schema | 6 | ≥2 items that do not parse as JSON or fail the schema, or paired net regressions in field accuracy ≥2 |
| Q4 reasoning channel | 3, thinking on | any reasoning markup (`<think>`, `</think>`, `<\|channel\|>` and similar) in the answer content; or reasoning expected and missing on ≥2; or empty final answer on ≥2 |
| Q5 effective context | 1 probe at 95% of the declared context (capped at 131,072 tokens), 3 needles | HTTP error on the probe; or `usage.prompt_tokens` < 85% of the calibrated size sent; or fewer than 2 of 3 needles recalled |
| Q6 sampling parameters | 10 requests | any applicable sub-test fails: temperature 0 (≥2 of 3 pairs with similarity ≥0.9); temperature 1 (not all 3 samples identical); `seed` (two temperature-1 calls with one seed have similarity ≥0.98); `stop` (stop string absent from the output); `max_tokens` (completion tokens ≤ the limit and finish reason `length`) |
| Q7 greedy agreement | 24 short-answer items | answer agreement with the reference < 0.75, or paired net regressions in accuracy ≥3 |
| Q8 refusal / empty / degenerate | 10 benign prompts | any chat-template token in the output (`<\|im_start\|>`, `<\|im_end\|>`, `[INST]` and similar); or ≥2 bad answers (empty, refusal, degenerate repetition) with paired net bad ≥2 vs the reference |

A listing fails the suite when any applicable check fails. A check on a parameter the manifest
does not declare runs as a probe and reports INFO, never FAIL. A check the manifest rules out
(for example Q6 temperature sub-tests under `fixed_sampling: true`) is N/A.

## Fault sets

Each configuration is one server (plus, where needed, the fault-injection proxy) with exactly
one fault.

**Dev set** (thresholds and item pools may be tuned on these):

| Id | Fault | How it is injected | Predicted to be caught by |
|---|---|---|---|
| clean | none | clean server | nothing (false-alarm baseline) |
| ctl-q6k | Q6_K weights (an accepted precision, about FP8 class) | requantized from Q8_0 | nothing (control) |
| D1 quant-q2k | Q2_K weights | requantized from Q8_0 | Q7 (maybe also Q1, Q3, Q8) |
| D2 tool-parser-off | tool calls returned as raw `<tool_call>` text in `content` | proxy | Q1 |
| D3 ctx-hard | server context 8,192 while 16,384 is declared | `-c 8192` | Q5 |
| D4 sampling-dropped | `temperature`, `top_p`, `top_k`, `seed` removed | proxy | Q6 |
| D5 reasoning-leak | reasoning left in `content` with its tags | `--reasoning-format none` | Q4 |
| D6 template-gross | wrong chat template | `--chat-template llama2` | Q1, Q2, Q8 |

**Held-out set** (run once, after thresholds are frozen; reported as measured):

| Id | Fault | How it is injected | Predicted to be caught by |
|---|---|---|---|
| ctl-np2 | none: two parallel slots, ubatch 256 | server flags | nothing (control) |
| ctl-anthropic | none: suite run over the Anthropic-format route | `/v1/messages` | nothing (control) |
| H1 quant-q3ks | Q3_K_S weights | requantized from Q8_0 | Q7 (uncertain: may be missed) |
| H2 template-chatml | plain ChatML template (right wrapper tokens, no tool or reasoning handling) | `--chat-template chatml` | Q1 or Q2 (uncertain) |
| H3 ctx-silent-trunc | prompt silently cut to about 8k tokens, keeping the end | proxy | Q5 |
| H4 limits-dropped | `stop` and `max_tokens` removed | proxy | Q6 |
| H5 reasoning-stripped | `reasoning_content` removed from responses | proxy | Q4 |
| H6 tool-results-blanked | tool-result messages sent with empty content | proxy | Q2 |
| H7 response-format-dropped | `response_format` removed | proxy | Q3 |

**Grey zone** (reported, not scored as fault or control): Q4_K_M weights; KV cache in q4_0
(`-ctk q4_0 -ctv q4_0`). Whether these should fail a listing is a policy question, not a
measurement one.

## Measurements and success criteria

- 20 runs per configuration (seeds 1000 to 1019); 40 runs on `clean` (seeds 1000 to 1039).
- Per check × configuration: the fraction of runs in which the check FAILs, with a Wilson 95%
  interval.
- Per configuration: the fraction of runs in which the suite fails (any check).
- Cost and time per run: prompt and completion tokens, wall time, and the dollar cost at the
  manifest's declared price.

Hypotheses:

1. On each dev and held-out fault, the predicted check FAILs in ≥90% of runs.
2. On `clean` and each control, each check FAILs in ≤5% of runs, and the whole suite in ≤10%.
3. A full run costs under $0.05 at $0.15 / $0.60 per million prompt / completion tokens.
4. Wall time per run under 2 minutes on this machine. (I expect Q5 alone to take most of
   that, so this may not hold.)

Misses are reported as misses. If a held-out fault is not caught, the README says so.

## Rules

- Dev phase: thresholds, item pools (including fixing wrong gold answers) and grader bugs may
  change, using dev faults and dev controls only. Each change is logged below.
- Freeze: a commit titled "Freeze thresholds" ends the dev phase. Held-out configurations are
  not started before that commit.
- After the held-out runs, any further fix is reported next to the frozen result, never in its
  place.
- The reference cache is recorded once, before the dev runs, and not re-recorded to improve a
  result.

## Amendments

1. **2026-12-02, before any fault run: how D6 and H2 are injected.** The table says
   `--chat-template llama2` and `--chat-template chatml`. With `--jinja` on, llama-server b12930
   treats that argument as a literal Jinja template: `/apply-template` returned the prompt
   `"llama2"` for every conversation, which is not the fault described. The faults are now
   injected with `--chat-template-file` and two small template files in `validation/templates/`
   (Llama-2 `[INST]` format; plain ChatML without tool or reasoning handling). The fault
   descriptions, predictions and thresholds are unchanged.

2. **2026-12-02, after recording the reference, before any fault run: Q1 structural rule is
   paired when a reference exists.** The reference answers 6 of the 64 Q1 pool items in text
   instead of calling the tool (always the same phrasing, "Where is my order ORD-…?"; the model
   replies that it cannot look orders up). These items fail on any correct server, so the absolute
   rule (FAIL at ≥2 of 8 structurally invalid) would flag a correct server in about 17% of runs by
   arithmetic alone. New rule: FAIL at ≥2 items that are structurally invalid where the reference
   was structurally valid. Without a reference the absolute rule still applies. The pool is not
   changed.
3. **Same time: Q3 string fields use containment.** In 10 of 36 reference items the model wrote
   the line-item description as "7 x ink cartridge" for the text "7 x ink cartridge at £21.25
   each"; the grader required "ink cartridge" exactly. A string field now matches when the gold
   value appears in the extracted string. The reference outcomes were re-derived from the cached
   replies (`validation/regrade_reference.py`), not re-queried.
