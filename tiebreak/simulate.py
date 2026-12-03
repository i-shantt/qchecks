"""Simulate a quality tie-break inside equal-price routes.

RouterPlus's documented order (https://app.routerplus.com/docs/routing): "The base order is
cheapest first: input plus output price per million tokens, at each provider's live price.
Equal prices keep ascending `priority`, then catalog order."

Policies compared, all after the health filter:
  documented   price -> priority/catalog order
  tiebreak     price -> Q-tier (suite passed first) -> priority/catalog order
               (reorders only inside a group of equal price, so no buyer pays more)
  gate         drop routes whose suite failed (unless all failed) -> documented order
               (for comparison: it can move traffic to a more expensive route)

The route table is real (public catalog snapshot). Which listings are faulty is NOT known and is
simulated: each route is faulty with probability f, and the suite flags it with the detection rate
measured in the seeded-fault validation (validation/results/summary.json); a clean route is
flagged with the measured false-alarm rate. `priority` is not published in /api/models.json, so
the position in `providers[]` stands in for "priority, then catalog order".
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


def load_routes(path: Path) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["price"] = Decimal(r["prompt_usd_per_m"]) + Decimal(r["completion_usd_per_m"])
            r["catalog_position"] = int(r["catalog_position"])
            by_model[r["model_id"]].append(r)
    return {m: rs for m, rs in by_model.items() if len(rs) >= 2}


def tie_stats(models: dict[str, list[dict]]) -> dict:
    first_tied = 0
    any_tie = 0
    group_sizes = []
    first_group_sizes = []
    for rs in models.values():
        prices = sorted(r["price"] for r in rs)
        groups = defaultdict(int)
        for p in prices:
            groups[p] += 1
        tied = [n for n in groups.values() if n > 1]
        group_sizes += tied
        if tied:
            any_tie += 1
        if groups[prices[0]] > 1:
            first_tied += 1
            first_group_sizes.append(groups[prices[0]])
    return {"multi_provider_text_models": len(models), "models_with_any_price_tie": any_tie,
            "models_whose_cheapest_price_is_tied": first_tied,
            "largest_tie_group": max(group_sizes) if group_sizes else 0,
            "cheapest_tie_group_sizes": sorted(first_group_sizes, reverse=True)}


def load_rates(path: Path | None) -> dict:
    if path and path.exists():
        s = json.loads(path.read_text())
        det = {c: v["suite_fail_rate"] for c, v in s["configs"].items() if v["kind"] == "fault"}
        # false alarms from full-suite clean/control runs only (Q7-only controls would understate them)
        clean = [v for v in s["configs"].values() if v["kind"] in ("clean", "control") and v.get("full_suite", True)]
        k, n = sum(v["suite_fail_k"] for v in clean), sum(v["n"] for v in clean)
        z = 1.96   # Wilson upper bound, for a pessimistic stability estimate
        centre = (k / n + z * z / (2 * n)) / (1 + z * z / n)
        half = z * ((k / n * (1 - k / n) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
        return {"detection": det, "false_alarm": k / max(1, n), "false_alarm_k": k, "false_alarm_n": n,
                "false_alarm_upper95": centre + half, "source": str(path.relative_to(HERE.parent))}
    return {"detection": {"illustrative": 0.9}, "false_alarm": 0.05,
            "source": "illustrative defaults (no validation summary found)"}


def order(rs: list[dict], policy: str, flagged: dict[str, bool]) -> list[dict]:
    if policy == "documented":
        return sorted(rs, key=lambda r: (r["price"], r["catalog_position"]))
    if policy == "tiebreak":
        return sorted(rs, key=lambda r: (r["price"], flagged[r["provider_id"]], r["catalog_position"]))
    if policy == "gate":
        kept = [r for r in rs if not flagged[r["provider_id"]]] or rs
        return sorted(kept, key=lambda r: (r["price"], r["catalog_position"]))
    raise ValueError(policy)


def simulate(models, rates, f: float, trials: int, seed: int = 0) -> dict:
    rng = random.Random(seed)
    types = list(rates["detection"].items())
    pols = ["documented", "tiebreak", "gate"]
    exposure = {p: 0 for p in pols}
    price_ratio = {p: 0.0 for p in pols}
    n = 0
    for _ in range(trials):
        for rs in models.values():
            faulty, flagged = {}, {}
            for r in rs:
                pid = r["provider_id"]
                faulty[pid] = rng.random() < f
                if faulty[pid]:
                    _, det = rng.choice(types)
                    flagged[pid] = rng.random() < det
                else:
                    flagged[pid] = rng.random() < rates["false_alarm"]
            base = order(rs, "documented", flagged)[0]["price"]
            for p in pols:
                first = order(rs, p, flagged)[0]
                exposure[p] += faulty[first["provider_id"]]
                price_ratio[p] += float(first["price"] / base) if base else 1.0
            n += 1
    return {"fault_prior": f, "first_route_faulty": {p: exposure[p] / n for p in pols},
            "mean_first_route_price_vs_documented": {p: price_ratio[p] / n for p in pols}}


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
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--out", default=str(HERE / "simulation.json"))
    a = ap.parse_args()
    models = load_routes(Path(a.routes))
    rates = load_rates(Path(a.rates))
    res = {"ties": tie_stats(models), "rates": rates,
           "policies": [simulate(models, rates, f, a.trials) for f in (0.05, 0.10, 0.20)],
           "rank_flip_rate_all_clean": stability(models, rates["false_alarm"], a.trials)}
    if "false_alarm_upper95" in rates:
        res["rank_flip_rate_all_clean_at_upper95"] = stability(models, rates["false_alarm_upper95"], a.trials)
    for pol in res["policies"]:
        assert pol["mean_first_route_price_vs_documented"]["tiebreak"] == 1.0  # never pays more
    Path(a.out).write_text(json.dumps(res, indent=1))
    t = res["ties"]
    print(f"{t['multi_provider_text_models']} multi-provider text models; cheapest price tied in "
          f"{t['models_whose_cheapest_price_is_tied']}; any tie in {t['models_with_any_price_tie']}")
    print(f"rates: {rates['source']}; false alarm {rates['false_alarm']:.3f}")
    for pol in res["policies"]:
        e = pol["first_route_faulty"]
        pr = pol["mean_first_route_price_vs_documented"]
        print(f"f={pol['fault_prior']:.2f}  first route faulty: documented {e['documented']:.4f}  "
              f"tiebreak {e['tiebreak']:.4f}  gate {e['gate']:.4f}   gate price x{pr['gate']:.3f}")
    print("first-route flips between runs (all clean):", res["rank_flip_rate_all_clean"])
    if "rank_flip_rate_all_clean_at_upper95" in res:
        print(f"... at the false-alarm upper bound {rates['false_alarm_upper95']:.3f}:",
              res["rank_flip_rate_all_clean_at_upper95"])


if __name__ == "__main__":
    main()
