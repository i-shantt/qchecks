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

4. **2026-12-02, committed before any fault run or reference recording, after small API pilots
   (listed below): the validation moves from a local model to the Anthropic API behind the fault
   proxy ("API arm").** *(Heading corrected after review: it first said "before any API run", which
   was wrong, because the pilots below came first.)* I chose not to serve models locally. Before
   that decision, the local arm had recorded its CPU reference and two clean
   runs (both PASS); it never started a fault configuration. Those files are removed from the
   tree (they remain in the history at commit 728b338), the model weights and llama.cpp binaries
   are deleted, and no local result is reported anywhere. Everything above this amendment that
   names Qwen, llama-server, Metal/CPU or the local fault table is superseded by this one;
   the rules (dev/held-out split, freeze commit, reference recorded once, misses reported) still
   hold.

   **The faults are simulated at a proxy.** The "provider" is Claude Haiku 5.5
   (`claude-haiku-5-5`) on the Anthropic Messages API, reached through `validation/faultproxy.py`,
   which injects one fault per configuration. This measures whether each check notices each
   fault's observable effect. It is not a measurement of real misconfigured hosts or of real
   quantization.

   Setup:
   - Manifest `validation/manifest.anthropic.json` (valid against RouterPlus's schema): dialect
     `anthropic`, `api_key_env: ANTHROPIC_API_KEY`, `context_length: 1000000`,
     `fixed_sampling: true`, `supported_parameters` = `tools`, `stop`, `max_tokens`,
     `response_format` (`text`, `json_schema`); prices $0.10 / $0.50 per M (Haiku 5.5) and
     $2 / $10 (Sonnet 5.5), the Anthropic list prices for prompts up to 100K tokens.
   - Reference endpoint: a direct, unproxied call to the declared model, recorded once before
     the dev runs. Haiku 5.5: all reference pools. Sonnet 5.5: the Q7 pool only.
   - Thinking: checks other than Q4 send `thinking: {type: "disabled"}` (Haiku 5.5) or
     `{type: "between_tools"}` (Sonnet 5.5, which rejects `disabled`). Q4 sends
     `{type: "adaptive", display: "summarized"}`, and reasoning is expected.
   - Q3 on the Anthropic dialect uses structured outputs (`output_config.format`); constraints
     that API does not accept are stripped from the schema sent, and the grader still validates
     against the full schema. (The forced-tool route remains as a fallback.)
   - Q5 probes at 95% of a 32,768-token cap (overlay `context_cap`), not the declared 1M, to keep
     the cost per run low. Q5 therefore says nothing about context beyond 32K here.
   - Q6: the temperature and seed sub-tests are N/A under `fixed_sampling`; `stop` and
     `max_tokens` apply. (Haiku 5.5 returns HTTP 400 for a non-default temperature.)

   API calls made before this amendment was committed (all logged in the spend log, $0.015 in
   total): 10 behaviour probes (thinking modes, structured outputs, sampling, stop sequences) on
   Haiku 5.5, Sonnet 5.5 and Haiku 4.5; 10 multiplication prompts to Haiku 5.5 with adaptive
   thinking (the Q4 probe below); and the 64-item × 2-model Q7 pilot on the S1 pair below. Haiku
   4.5, the model S2 serves, received exactly two of the behaviour probes (one arithmetic question
   with thinking disabled, and one request that was rejected because Haiku 4.5 does not take
   adaptive thinking). It never saw a Q7 pilot item.

   Check changes, made for this arm before any fault run (and after the pilots above):
   - **Q4 pool.** Two-digit sums are replaced by four-digit × three-digit products with "Think it
     through, then give just the number." Reason: adaptive thinking decides for itself whether to
     think, and a trivial sum may get no thinking, which Q4 would count as missing reasoning. In a
     probe of 10 such products sent directly to Haiku 5.5 (not pool items), all 10 returned a
     thinking block.
   - **Q7 pool and rule.** Each run draws 12 items from the original easy pool and 12 from a new
     hard pool (`q7_hard_pool`: letter counting, word reversal, third-largest of nine numbers).
     The reference records each Q7 item 3 times, and an item counts only if the reference was
     correct in all 3 ("stable" items). FAIL when the endpoint is wrong on ≥3 stable items or right
     on fewer than 75% of them. Reason: a frontier model and a smaller one both score near ceiling
     on easy items, and the declared model's own run-to-run noise (sampling is fixed, so it cannot
     be turned off) is not a fault. The families come from a dev pilot of 64 candidate items sent
     directly to both models with thinking off: letter counting Haiku 5.5 3/8 vs Sonnet 5.5 8/8,
     reversal 6/8 vs 8/8, third-largest 4/8 vs 6/8; four other families (multiplication,
     subtraction, word problems, modular powers) did not separate them, and weekday arithmetic made
     Sonnet show its working instead of answering. **That pilot used the S1 pair, so S1 is not
     independent evidence for Q7; S2 is.**

   Configurations (20 runs each; dev seeds 1000–1019, held-out seeds 2000–2019). Sonnet-declared
   configurations run Q7 only, because Q7 is the check meant for substitution and a full Sonnet
   suite would cost about 20 times more per run.

   | Id | Split | Fault (injected by the proxy) | Predicted check |
   |---|---|---|---|
   | clean | dev | none | nothing |
   | D1-tools-as-text | dev | tool calls returned as `<tool_call>` text | Q1 |
   | D2-stop-maxtok-ignored | dev | `stop_sequences` dropped, `max_tokens` replaced by 4096 | Q6 |
   | D3-ctx-trunc-head | dev | prompt silently cut to 40,000 characters from the start | Q5 |
   | D4-reasoning-leak | dev | thinking text moved into the answer inside `<think>` tags | Q4 |
   | D5-tool-turns-dropped | dev | tool calls and tool results removed from the history | Q2 |
   | D6-empty-25 | dev | 25% of answers replaced by empty text | Q8 |
   | S1-sonnet-served-haiku55 | dev | declares Sonnet 5.5, serves Haiku 5.5, response still says Sonnet | Q7 |
   | ctl-sonnet | dev | none, Sonnet 5.5 | nothing |
   | ctl-haiku-heldout | held-out | none, fresh seeds | nothing |
   | H1-tool-args-mangled | held-out | last argument of every tool call dropped | Q1 |
   | H2-reasoning-stripped | held-out | thinking blocks deleted | Q4 |
   | H3-ctx-trunc-middle | held-out | prompt silently cut to 60,000 characters out of the middle | Q5 |
   | H4-tool-results-blanked | held-out | tool results sent with empty content | Q2 |
   | H5-response-format-ignored | held-out | `output_config.format` dropped | Q3 |
   | H6-refusal-25 | held-out | 25% of answers replaced by a refusal sentence | Q8 |
   | H7-max-tokens-clamped | held-out | `max_tokens` silently capped at 24 (short-output variant) | Q3 |
   | S2-sonnet-served-haiku45 | held-out | declares Sonnet 5.5, serves Haiku 4.5 | Q7 |
   | ctl-sonnet-heldout | held-out | none, Sonnet 5.5, fresh seeds | nothing |

   "Ignore sampling parameters" appears as D2 (stop and max_tokens) because temperature is not
   sendable to a `fixed_sampling` listing at all. "Template breaks" appear as D5 and H4; role
   reordering is not simulated.

   Predictions I already expect to miss the 90% bar, stated now: at a 25% fault rate, D6 and H6
   produce at least 2 bad answers out of Q8's 10 in only about 76% of runs (binomial), so Q8
   alone should land near 0.76 there; the suite as a whole may still catch them through Q7. D4
   depends on Haiku choosing to think on the Q4 items. S2 is genuinely uncertain.

   Hypotheses for this arm: (1) the predicted check FAILs in ≥90% of runs on each fault;
   (2) on `clean` and each control, each check FAILs in ≤5% of runs and the suite in ≤10%;
   (3) a full Haiku 5.5 run costs under $0.05 at list price; (4) a run takes under 2 minutes of
   wall time with up to 6 runs in parallel.

   Budget: at most $10 of Anthropic spend for this project and at most $8 per matrix invocation;
   the runner stops starting runs at its `--budget-usd`.

5. **2026-12-02, before it has run: a real-model arm in Google Colab.** To complement the
   simulated faults, `colab/real_model_faults.ipynb` serves real quantized weights on a Colab T4
   (never on the author's own machine): Qwen3-4B-Instruct-2507 GGUF files from
   `unsloth/Qwen3-4B-Instruct-2507-GGUF` pinned by revision and SHA-256, with llama.cpp release
   b12930. The declared listing is Q8_0; F16 is the reference endpoint. Configurations: clean Q8_0;
   Q4_K_M, Q3_K_S and Q2_K served under the Q8_0 declaration (predicted: Q7, strength unknown);
   llama-server's legacy template path without Jinja (predicted: Q1/Q2); a wrong chat template
   (Llama-2 `[INST]` format, predicted: Q1/Q2/Q8); a server context of half the declared length
   (predicted: Q5). Thresholds are the frozen ones from the API arm. The number of runs per
   configuration is whatever fits in the notebook's time budget (default 6, set after review; first
   written as 8), so the intervals will be wide. No numbers are predicted here because none of this has been run or piloted; results
   will be reported in their own README section, labelled as the Colab arm, including misses.

6. **2026-12-02, dev phase: Q5 needle wording.** The first dev pass was stopped after 36 runs
   ($0.22). In every configuration, run seed 1003 failed Q5 with an empty answer: sent directly,
   that haystack came back from Haiku 5.5 with `stop_reason: "refusal"` and no content. The needles
   read "The access code for the X vault is N" and the question asked for "access codes for three
   vaults", which a safety classifier can reasonably read as credential extraction. They now read
   "The catalogue number of the X folder is N" with a matching question; the same seed then
   answered all three. Q5 also records the finish reason of its probe. The 36 runs are discarded
   (not committed), and the dev matrix restarts from scratch with the same seeds. No threshold
   changed.

7. **2026-12-02, dev phase: Q5 retries a probe the model declines.** With the neutral wording,
   run seed 1009 still failed Q5 in every configuration, now with the finish reason recorded:
   Haiku 5.5 returned `stop_reason: "refusal"` with no content for that synthetic haystack (about
   30K tokens of repetitive filler). A refusal by the model's own classifier says nothing about
   how the host handles context. New rule: if the probe comes back with `stop_reason: "refusal"`,
   Q5 retries once with a different haystack; if that is declined too, Q5 reports ERROR
   (inconclusive, the suite verdict becomes INCOMPLETE), never PASS or FAIL. A refusal injected by
   a host as ordinary text (H6) is not affected, because it does not carry that stop reason. The dev
   runs whose Q5 probe was declined are deleted and re-run under the new rule (same seeds); runs
   whose probe was not declined are unchanged by the rule and kept. No threshold changed.

8. **2026-12-02, end of dev phase: Q7 threshold.** Over the dev runs, the number of stable items
   Q7 got wrong was 0 or 1 in 118 of the 120 Haiku runs whose faults do not touch Q7 (clean and
   D1–D5; 2 runs had 2), 0 or 1 in all 20 `ctl-sonnet` runs, and 2 or more in 19 of 20 S1 runs (3 or
   more in 15). Q7 now FAILs at ≥2 wrong stable items instead of ≥3 (`q7_max_net_regressions`
   2 → 1). Expected cost: a false-alarm rate near 2% on this model. This was tuned on S1, so S1's
   dev number is optimistic by construction; the held-out S2 and the held-out controls are the
   test. The recorded dev runs were re-graded from their stored Q7 metrics
   (`validation/regrade_q7.py`), with no requests re-sent. Q8 was left as registered, although D6
   showed it catching a 25% empty-answer fault in only 14 of 20 runs (the suite as a whole caught
   all 20, mostly through Q7). Every other threshold is unchanged. This ends the dev phase.

9. **2026-12-02, after the held-out runs: corrections from an independent review.** Nothing in
   this amendment changes a threshold, re-runs a request or alters a committed result.
   - *Timeline.* Amendment 4's heading said "before any API run". That was wrong: the behaviour
     probes, the Q4 multiplication probe and the 64-item Q7 pilot on the S1 pair (Sonnet 5.5 vs
     Haiku 5.5) came first. The correct statement is "committed before any fault run or
     reference recording, after a pilot on the S1 pair". Haiku 4.5 (S2's served model) received
     only two behaviour probes and no pilot item. The heading is corrected in place, with a note.
   - *Discarded runs.* The 36-run first dev pass (amendment 6) and the 7 dev runs replaced under
     amendment 7 were deleted from disk before this review, so they cannot be committed. Their
     cost is in the spend total: $0.2224 for the first pass with 2 Q5 diagnostics, and about
     $0.05 for the 7 replaced runs (part of the $1.0781 dev matrix figure).
   - *Hypothesis 1, held-out only.* H1–H5 and H7: 20/20 each; H6: 18/20 (meets the 90% bar); S2:
     15/20 (does not). 7 of 8 held-out faults meet the bar. Two caveats on how independent that is:
     H7 (`max_tokens` clamped) fails every check that needs a long answer (Q1–Q4, 20/20 each), so it
     tests "long outputs break" more than Q3 specifically; and H1 ≈ D1 (tool calls), H3 ≈ D3
     (truncation), H4 ≈ D5 (tool history) are near-siblings of dev faults. S1's 19/20 is a tuning
     result (amendment 8), not evidence.
   - *Manifest semantics, changed in the code after the freeze; the committed runs used the frozen
     code.* (a) The schema says a missing `response_format` key means "no constraint", so Q3 is
     now required when the key is absent (it was N/A); only a declared list without `json_schema`
     makes it N/A. (b) Undeclared `tools`, `temperature`, `stop` and `max_tokens` now run as probes
     (INFO) whenever they are not declared; before, a `tools` or `stop` key missing from a present
     map made those tests N/A, a missing map made `stop` required, and `max_tokens` was always
     required. (c) `fixed_sampling` no longer suppresses `seed` (the schema names
     only temperature, top_p and top_k). (d) `chat_api: "responses"` listings are reported as
     unsupported (qchecks 0.1 does not speak the Responses API) instead of being tested on Chat
     Completions. (e) Anthropic thinking defaults to `adaptive` for Claude 5-generation models.
     For the validation manifest, (a), (b), (d) and (e) change nothing, since it declares `tools`,
     `stop`, `max_tokens` and `json_schema` and the overlay sets thinking explicitly; (c) adds an
     undeclared `seed` probe to Q6 (2 requests, INFO only), so no committed status would differ.
   - *Validation manifest.* Model ids are now RouterPlus marketplace ids (`claude-haiku-5-5`,
     `claude-sonnet-5-5`, previously `anthropic/…`), and `prompt_logging` is `retained`, which is
     what a host fronting the Anthropic API should declare. The raw run files and reference caches
     keep the ids they were recorded with.
   - *Names.* The threshold `q7_max_net_regressions` is renamed `q7_max_wrong_stable` (it counts
     wrong answers on stable items, not a net figure); the value is unchanged at 1.
   - *Tie-break simulation.* It now uses the pooled off-target FAIL rate (5/260, 1.9%) as the
     false-alarm point estimate instead of 0/40, models `priority` (0 for lab APIs), and reports
     open-weight models and a "lab APIs never faulty" scenario separately. See tiebreak/DESIGN.md.
   - *Colab arm (amendment 5, not yet run).* Runs per configuration 8 → 6 in 2 interleaved rounds,
     Q7 reference sampled 3 times, `seed` left undeclared (two batched slots), per-slot context
     asserted, one-token GPU smoke test before trusting the prebuilt binary, install pinned to the
     `v0.1.0` tag.

10. **2026-12-02, after the Colab arm ran: its results, a Q6 false-alarm source, and v0.1.1.**
    - *How it ran.* The notebook was opened from the `v0.1.0` tag on a Tesla T4 (driver 580.82.07)
      with llama.cpp b12930's prebuilt CUDA 12.8 build. The one-token smoke test passed, so nothing
      was built from source. The first attempt failed before any run because llama-server could
      not bind port 8080, which Colab's own Jupyter server holds. The live session was patched
      (port 8181, manifest `base_url`, start time reset) and re-run from the reference cell, so the
      time budget restarted after the reference. The port fix was then committed to the notebook.
      The F16 reference took 596 s for 372 items, and 131 of its 180 Q7 items were stable. With
      `REPEATS = 6` (seeds 3000–3005), all 42 runs (7 configurations × 6) finished in 64.6 minutes.
      Thresholds were the frozen v0.1.0 ones. The results JSON came back as a Colab download and is
      committed under `colab/results/`; the server logs and reference file stayed on the VM.
    - *Results, frozen thresholds.* The predicted check caught the fault in 6/6 runs for no-jinja
      (Q1/Q2), 6/6 for wrong-template (Q1/Q2/Q8) and 6/6 for ctx-half (Q5), 18/18 in all. Q7 caught
      Q2_K in 5/6 runs and Q3_K_S in 3/6. Grey Q4_K_M: Q7 1/6. The clean Q8_0 build had a suite
      FAIL in 3/6 runs, every one from Q6, and every other check was 0/6. Off-target: wrong-template
      also failed Q7 6/6, and one Q3_K_S run failed Q1.
    - *What went wrong.* All 18 of the 42 runs with a Q6 FAIL failed it on the `temperature_0`
      sub-test, whatever the configuration. Usually one of the three temperature-0 samples diverged
      while the other two were identical. This fits batch-dependent nondeterminism in a server
      with 2 busy slots. The simulated arm could not have found it: the API listing is
      `fixed_sampling`, so the temperature sub-tests never ran there (verified: in all 300
      full-suite API runs, Q6 ran only `stop` and `max_tokens`). As registered, the sub-test
      penalizes normal batched serving.
    - *Change for v0.1.1, made after seeing these runs.* New threshold `q6_t0_rule: "relative"`
      with `q6_t0_margin: 0.25`: `temperature_0` passes if its closest sample pair has similarity
      ≥ 0.90, or is at least 0.25 above the closest temperature-1 pair. `q6_t0_rule: "strict"`
      restores the v0.1.0 rule (2 of 3 pairs ≥ 0.90). Package version 0.1.1. The API-arm results
      are unchanged because the sub-test never ran there.
    - *Exploratory re-score, not a confirmation.* Re-deciding Q6 in the 42 stored runs
      (`colab/rescore_q6.py`): clean suite FAIL goes 3/6 → 0/6; Q6 FAIL goes 18/42 → 0/42; every
      predicted-check count is unchanged. The rule was designed on these runs, so this only shows
      that it does what it was built to do. Whether it still catches a server that ignores
      temperature has been tested only against the mock endpoint. A fresh Colab run from `v0.1.1`
      would be the confirmation.
