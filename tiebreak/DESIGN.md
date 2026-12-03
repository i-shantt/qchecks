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
- Because the new key sits *after* price, it only reorders routes inside a group of equal price.
  No buyer pays more than under today's order, on any request. The simulator asserts this.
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
  `chat_api`. qchecks treats a declared parameter as a promise (PASS/FAIL), an undeclared one as
  a probe (INFO), and a ruled-out one as N/A. The for-providers page already asks providers to
  "Declare parameters accurately: chat enforcement will use them when it ships"; Q3 and Q6 are a
  way to check those declarations.
- **The reference** for Q1 to Q3, Q7 and Q8 is one recorded run per model id on a trusted route
  (for an open model, the lab's own host or the host with the highest stated precision). It is
  recorded once and reused for every provider of that id, so its cost is amortised over the 2 to
  18 providers a model has in today's catalog.

## Numbers

From `python tiebreak/simulate.py --trials 4000` (output in `simulation.json`). The route table is
real (public catalog `/api/models.json`, snapshot 2026-12-02, `routes_2026-12-02.csv`; 56 text
models with two or more providers). **Which listings are faulty is simulated, not observed: no
RouterPlus provider was tested.** Each route is faulty with prior probability f; a faulty route is
flagged at the suite detection rate measured for a randomly drawn fault type in the API-arm
validation (1.0 for 13 of 15 fault types, 0.95 for S1, 0.75 for S2), and a clean route at the
measured false-alarm rate (0 of 40 runs).

| Fault prior f | First route faulty, documented order | with the Q-tier tie-break | gate (drop flagged routes) | gate's first-route price vs today |
|---|---|---|---|---|
| 0.05 | 0.050 | 0.030 | 0.003 | ×1.012 |
| 0.10 | 0.100 | 0.060 | 0.008 | ×1.025 |
| 0.20 | 0.200 | 0.127 | 0.028 | ×1.052 |

The tie-break removes about 40% of faulty first routes at no price change. It cannot do more,
because for 31 of the 56 models the cheapest route has no equal-price peer, and a tie-break that
respects price never touches those. The gate removes almost all of them, but moves traffic to
more expensive routes, which is a different policy decision.

Stability: with the measured false-alarm rate (0/40) no clean route is ever demoted. At the upper
end of that rate's 95% interval (8.8%), demoting on a single failing run changes the first route of
an all-clean model in 6.7% of runs; the two-of-three rule cuts that to 1.9%.
