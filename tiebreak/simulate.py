"""Simulate a quality tie-break inside equal-price routes.

RouterPlus's documented order (https://app.routerplus.com/docs/routing): "The base order is
cheapest first: input plus output price per million tokens, at each provider's live price.
Equal prices keep ascending `priority`, then catalog order." And (docs/for-providers):
"`provider.priority` orders the providers of one model: `0` for a first-party lab, `1` for an
aggregator fallback."

Policies compared, all after the health filter:
  documented   price -> priority -> catalog order
  tiebreak     price -> Q-tier (suite passed first) -> priority -> catalog order
               (never reorders across RouterPlus's price key, input + output per M; cached-prompt
               prices can still differ inside a group, and reordering can break cache locality)
  gate         drop routes whose suite failed (unless all failed) -> documented order
               (for comparison: it can move traffic to a more expensive route)

The route table is real (public catalog snapshot). Which listings are faulty is NOT known and is
simulated: a route is faulty with probability f; a faulty route is flagged at the detection rate of
a randomly drawn fault type from the API-arm validation; a clean route is flagged at a false-alarm
rate. The measured detection rates are near 1 because the simulated faults are gross, so every
result here is an upper bound on what the tie-break buys.

`priority` is not published in /api/models.json. It is assumed 0 for the model maker's own API
(provider ids in LABS) and 1 for every other host, as the for-providers page describes.

Scenarios:
  open_weight      open-weight models only (independent hosts serving the same weights)
  all_labs_clean   every multi-provider model, but first-party lab routes are never faulty
                   (f = 0 for priority-0 routes; they can still be falsely flagged)
  all_naive        every route equally likely to be faulty (the earlier, misleading framing;
                   kept for comparison only)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMARY = HERE.parent / "validation" / "results" / "summary.json"
LABS = {"anthropic", "openai", "mistral-ai"}   # first-party lab APIs present in the snapshot
OPEN = "open"


def load_routes(path: Path) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["price"] = Decimal(r["prompt_usd_per_m"]) + Decimal(r["completion_usd_per_m"])
            r["catalog_position"] = int(r["catalog_position"])
            r["priority"] = 0 if r["provider_id"] in LABS else 1
            by_model[r["model_id"]].append(r)
    return {m: rs for m, rs in by_model.items() if len(rs) >= 2}


def tie_stats(models: dict[str, list[dict]]) -> dict:
    def stats(ms):
        first_tied, any_tie, sizes, lab_in_tie = [], 0, [], 0
        for m, rs in ms.items():
            groups = defaultdict(list)
            for r in rs:
                groups[r["price"]].append(r)
            if any(len(g) > 1 for g in groups.values()):
                any_tie += 1
            cheapest = groups[min(groups)]
            if len(cheapest) > 1:
                first_tied.append(m)
                sizes.append(len(cheapest))
                lab_in_tie += any(r["priority"] == 0 for r in cheapest)
        return {"models": len(ms), "cheapest_price_tied": len(first_tied), "any_price_tie": any_tie,
                "cheapest_tie_includes_lab_api": lab_in_tie, "cheapest_tie_group_sizes": sorted(sizes, reverse=True),
                "cheapest_tied_models": sorted(first_tied)}

    by_kind = defaultdict(dict)
    for m, rs in models.items():
        by_kind[rs[0]["weights"] or "unknown"][m] = rs
    return {"all": stats(models), **{k: stats(v) for k, v in sorted(by_kind.items())}}


def load_rates(path: Path | None) -> dict:
    """Detection per fault type; false-alarm point estimate = pooled off-target FAIL rate."""
    if not (path and path.exists()):
        return {"detection": {"illustrative": 0.9}, "false_alarm": 0.02,
                "source": "illustrative defaults (no validation summary found)"}
    s = json.loads(path.read_text())
    det = {c: v["suite_fail_rate"] for c, v in s["configs"].items() if v["kind"] == "fault"}
    ot = s["off_target"]
    k, n = ot["fails"], ot["runs"]
    clean = [v for v in s["configs"].values() if v["kind"] in ("clean", "control") and v.get("full_suite", True)]
    ck, cn = sum(v["suite_fail_k"] for v in clean), sum(v["n"] for v in clean)
    return {"detection": det, "false_alarm": k / n, "false_alarm_definition": ot["definition"],
            "false_alarm_k": k, "false_alarm_n": n, "false_alarm_upper95": wilson_upper(k, n),
            "clean_suite_fail_k": ck, "clean_suite_fail_n": cn, "clean_upper95": wilson_upper(ck, cn),
            "source": str(path.relative_to(HERE.parent))}


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    return centre + half


def order(rs: list[dict], policy: str, flagged: dict[str, bool]) -> list[dict]:
    if policy == "documented":
        return sorted(rs, key=lambda r: (r["price"], r["priority"], r["catalog_position"]))
    if policy == "tiebreak":
        return sorted(rs, key=lambda r: (r["price"], flagged[r["provider_id"]], r["priority"], r["catalog_position"]))
    if policy == "gate":
        kept = [r for r in rs if not flagged[r["provider_id"]]] or rs
        return sorted(kept, key=lambda r: (r["price"], r["priority"], r["catalog_position"]))
    raise ValueError(policy)


def simulate(models, rates, f: float, fa: float, trials: int, labs_clean: bool, seed: int = 0) -> dict:
    rng = random.Random(seed)
    types = list(rates["detection"].items())
    pols = ["documented", "tiebreak", "gate"]
    exposure = {p: 0 for p in pols}
    price_ratio = {p: 0.0 for p in pols}
    lab_demoted = 0
    n = 0
    for _ in range(trials):
        for rs in models.values():
            faulty, flagged = {}, {}
            for r in rs:
                pid = r["provider_id"]
                faulty[pid] = rng.random() < (0.0 if (labs_clean and r["priority"] == 0) else f)
                if faulty[pid]:
                    _, det = rng.choice(types)
                    flagged[pid] = rng.random() < det
                else:
                    flagged[pid] = rng.random() < fa
            doc = order(rs, "documented", flagged)[0]
            base = doc["price"]
            for p in pols:
                first = order(rs, p, flagged)[0]
                exposure[p] += faulty[first["provider_id"]]
                price_ratio[p] += float(first["price"] / base) if base else 1.0
            tb = order(rs, "tiebreak", flagged)[0]
            lab_demoted += doc["priority"] == 0 and tb["priority"] != 0
            n += 1
    out = {"fault_prior": f, "false_alarm": fa, "first_route_faulty": {p: exposure[p] / n for p in pols},
           "mean_first_route_price_vs_documented": {p: price_ratio[p] / n for p in pols},
           "lab_first_route_demoted_by_tiebreak": lab_demoted / n}
    assert out["mean_first_route_price_vs_documented"]["tiebreak"] == 1.0   # never crosses the price key
    return out


def stability(models, fa: float, trials: int, seed: int = 1) -> dict:
    """How often the first route changes between two suite runs when nothing about the providers changed
    (all clean), for single-run tiers and for a 2-of-3 rule (demote after 2 failing runs of the last 3)."""
    rng = random.Random(seed)

    def flags(rule):
        if rule == "single":
            return rng.random() < fa
        return sum(rng.random() < fa for _ in range(3)) >= 2

    out = {}
    for rule in ("single", "two_of_three"):
        changes = n = 0
        for _ in range(trials):
            for rs in models.values():
                a = order(rs, "tiebreak", {r["provider_id"]: flags(rule) for r in rs})[0]["provider_id"]
                b = order(rs, "tiebreak", {r["provider_id"]: flags(rule) for r in rs})[0]["provider_id"]
                changes += a != b
                n += 1
        out[rule] = changes / n
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default=str(HERE / "routes_2026-12-02.csv"))
    ap.add_argument("--rates", default=str(SUMMARY))
    ap.add_argument("--trials", type=int, default=4000)
    ap.add_argument("--out", default=str(HERE / "simulation.json"))
    a = ap.parse_args()
    models = load_routes(Path(a.routes))
    rates = load_rates(Path(a.rates))
    open_models = {m: rs for m, rs in models.items() if rs[0]["weights"] == OPEN}
    scen = {"open_weight": (open_models, False), "all_labs_clean": (models, True), "all_naive": (models, False)}
    res = {"ties": tie_stats(models), "rates": rates, "scenarios": {}}
    for name, (ms, labs_clean) in scen.items():
        res["scenarios"][name] = {
            "models": len(ms),
            "policies": [simulate(ms, rates, f, rates["false_alarm"], a.trials, labs_clean) for f in (0.05, 0.10, 0.20)],
            "stability": {"at_point_estimate": stability(ms, rates["false_alarm"], a.trials),
                          "at_upper95": stability(ms, rates["false_alarm_upper95"], a.trials)}}
    Path(a.out).write_text(json.dumps(res, indent=1))

    t = res["ties"]
    for k in ("all", "open", "proprietary", "unknown"):
        if k in t:
            x = t[k]
            print(f"{k:12s} {x['models']:3d} multi-provider models; cheapest price tied in {x['cheapest_price_tied']} "
                  f"(lab API in the tie: {x['cheapest_tie_includes_lab_api']}); any tie in {x['any_price_tie']}")
    print(f"rates: {rates['source']}; false alarm point {rates['false_alarm']:.3f} "
          f"({rates['false_alarm_k']}/{rates['false_alarm_n']}), upper95 {rates['false_alarm_upper95']:.3f}")
    for name, sc in res["scenarios"].items():
        print(f"== {name} ({sc['models']} models)")
        for pol in sc["policies"]:
            e, pr = pol["first_route_faulty"], pol["mean_first_route_price_vs_documented"]
            print(f"  f={pol['fault_prior']:.2f}  first route faulty: documented {e['documented']:.4f}  "
                  f"tiebreak {e['tiebreak']:.4f}  gate {e['gate']:.4f}  gate price x{pr['gate']:.3f}  "
                  f"lab demoted {pol['lab_first_route_demoted_by_tiebreak']:.4f}")
        print("  flips (all clean):", sc["stability"])


if __name__ == "__main__":
    main()
