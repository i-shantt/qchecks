# Design note: a quality tier as the tie-break inside equal-price routes

## What RouterPlus documents today

From https://app.routerplus.com/docs/routing (read 2026-12-02):

> **Order.** The base order is cheapest first: input plus output price per million tokens, at
> each provider's live price.
> - Equal prices keep ascending `priority`, then catalog order.

and from https://app.routerplus.com/docs/for-providers:

> `provider.priority` orders the providers of one model: `0` for a first-party lab, `1` for an
> aggregator fallback. Routing tries the lower number first.

Listings are admitted by the conformance bar (C1 to C7), which RouterPlus runs "against every
model, on the stream and non-stream paths, at listing time and on every catalog change". Those
checks cover usage, streaming, error shape, non-empty content and the model id. They are wire and
billing checks. This note proposes one extra key in the ordering, fed by a cheap output-level
suite (qchecks Q1 to Q8) run at the same moments as C1 to C7.

## The proposal

Insert one key between price and `priority`:

```
price (input + output per M)  →  Q-tier  →  priority  →  catalog order
```

- **Q-tier** is 0 when the listing's latest Q-suite verdict is PASS, 1 when it is FAIL.
  INFO results (checks on parameters the manifest does not declare) never demote.
- Because the new key sits *after* price, it never reorders across RouterPlus's price key (input
  plus output per million tokens); the simulator asserts this. It is not a promise that no
  request costs more: routes with the same input and output price can differ in cached-prompt
  price (for example `deepseek/deepseek-v3.2`: Chutes $1 / $1 with cached prompts at $0.1, Phala
  $1 / $1 with cached prompts at $0.5), and moving a buyer between hosts also breaks prompt-cache
  locality. A production version would either add cached price to the key or skip the tie-break
  inside groups whose cache prices differ.
- The health filter, failover, `provider.order`, `provider.only` and routing policies are
  unchanged. A key under a routing policy keeps its saved order.
- To keep the order from flapping on one noisy run, demote after two failing runs of the last
  three (simulated below), and re-run the suite on every catalog change, the same trigger C1 to C7
  use.

What it is not: it is not a gate. A failing listing still serves when it is the cheapest route,
or when the routes ahead of it are cooling down. Whether a failing Q-check should also block a
listing (like C7) is a separate policy decision. The simulator includes a "gate" policy only to
show what that would cost.

## Where the data comes from

- **Declared capabilities** come from the manifest itself: `context_length`, `supported_parameters`
  (including `response_format` values), `fixed_sampling`, `thinking_off`, `tool_calls_only`,
  `chat_api`. qchecks treats a declared parameter as a promise (PASS/FAIL) and an undeclared one
  as a probe (INFO); only a `response_format` list that leaves out `json_schema` makes Q3 N/A,
  because there the schema says the gateway skips the route. The for-providers page already asks providers to
  "Declare parameters accurately: chat enforcement will use them when it ships"; Q3 and Q6 are a
  way to check those declarations.
- **The reference** for Q1 to Q3, Q7 and Q8 is one recorded run per model id on a trusted route
  (for an open model, the lab's own host or the host with the highest stated precision). It is
  recorded once and reused for every provider of that id, so its cost is amortised over the 2 to
  18 providers a model has in today's catalog. Two caveats. It has to be re-recorded from time to
  time (a lab can update weights behind the same id, and drift of a recorded reference across
  weeks or hardware is untested here). And for an open model the trusted route is trusted
  because of the precision its host declares, so a host that misstates its own precision would
  poison the reference for everyone; picking the lab's own host where one exists avoids that.

## Where ties actually are

In the public catalog snapshot (`/api/models.json`, 2026-12-02; `routes_2026-12-02.csv`), 56 text
models have two or more providers and 25 of them have a tied cheapest price. The split matters:

| Weights (catalog `weights`) | Multi-provider models | Cheapest price tied | of which the tie includes the lab's own API |
|---|---|---|---|
| proprietary | 21 | 20 | 13 (5 Claude models with `anthropic`, 8 GPT models with `openai`) |
| open | 31 | 3 (`xiaomi/mimo-v2.6-flash`, `amazon/ergo-1.0`, `deepseek/deepseek-v3.2`) | 0 |
| not stated | 4 | 2 (`inclusionai/ling-3.0-flash`, `meta/muse-spark-open`) | 0 |

Most ties today are a proprietary model's lab API tied with resellers of the same API, and
`priority` ("`0` for a first-party lab, `1` for an aggregator fallback") already puts the lab
first there. The other 7 proprietary ties are reseller-only (three older Claude models and four
Gemini models, each served by `deepinfra-labs` and `inference-net-chat`); there, proxy-type faults
(parameters dropped, tool calls translated badly), which is what the API arm simulates, are the
plausible failure. The case the tie-break is really for, independent hosts serving the same open
weights at the same price where quantization and template faults live, is 3 models today. It
grows as more hosts list the same open models, but it is small now.

## Numbers

From `python tiebreak/simulate.py --trials 4000` (output in `simulation.json`). The route table is
real. **Which listings are faulty is simulated, not observed: no RouterPlus provider was tested.**
A route is faulty with prior probability f; a faulty route is flagged at the suite detection rate
measured for a randomly drawn fault type in the API arm (1.0 for 13 of 15 fault types, 0.95 for
S1, 0.75 for S2); a clean route is flagged at a false-alarm rate. The point estimate for that rate
is the pooled off-target FAIL rate, 5 of 260 Haiku full-suite runs (1.9%) in which Q7 or Q8 failed
on a fault that targets neither; the stability rows also use its Wilson upper bound (4.4%). `priority`
is not in `/api/models.json`; the simulator takes 0 for `anthropic`, `openai` and `mistral-ai`
and 1 for everyone else, as the for-providers page describes.

**These are upper bounds.** The simulated faults are gross and detection is near 1. Real faults
are subtler, so real detection, and with it the tie-break's effect, will be lower.

Share of models whose first route is faulty, at f = 0.10:

| Scenario | Models | Documented order | With the Q-tier tie-break | Gate (drop flagged routes) | Gate's first-route price vs today |
|---|---|---|---|---|---|
| Open-weight models only | 31 | 0.100 | 0.091 | 0.005 | ×1.04 |
| All models, lab APIs never faulty (f = 0 for priority-0 routes) | 56 | 0.076 | 0.058 | 0.006 | ×1.03 |
| All models, every route equally likely faulty (the earlier framing; not realistic) | 56 | 0.100 | 0.060 | 0.009 | ×1.03 |

Other priors (open-weight only / all with labs clean): at f = 0.05, 0.051 → 0.046 / 0.039 →
0.029; at f = 0.20, 0.200 → 0.184 / 0.153 → 0.120.

So on open-weight models the tie-break removes about 9% of faulty first routes today, because only
3 of 31 have a tied cheapest price. With lab APIs assumed clean, the gain across all models comes
from the 12 ties that do not include a lab API. It also has a cost the documented order does not:
when a clean lab API is falsely flagged, a reseller takes the first slot, which happens for 0.4%
of models per run at the 1.9% false-alarm rate. The gate removes almost all faulty first routes
but moves traffic to more expensive routes, which is a different policy decision.

Stability (all routes clean, how often the first route changes between two suite runs):

| Scenario | False-alarm rate | Demote on one failing run | Demote on two of the last three |
|---|---|---|---|
| Open-weight models only | 1.9% (point) | 0.35% | 0.02% |
| | 4.4% (upper 95%) | 0.82% | 0.10% |
| All models | 1.9% (point) | 1.6% | 0.10% |
| | 4.4% (upper 95%) | 3.6% | 0.51% |
