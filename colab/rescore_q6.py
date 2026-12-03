"""Exploratory re-score of the Colab arm's 42 runs under the v0.1.1 Q6 temperature-0 rule.

EXPLORATORY, NOT A CONFIRMATION: the v0.1.1 rule was designed after looking at these runs
(HYPOTHESES.md amendment 10). Only Q6's temperature_0 sub-test is re-decided, from the
similarities stored in each run; no other check and no request changes. The stored similarities
are rounded to 3 decimals.

  python colab/rescore_q6.py [colab/results/qchecks_colab_results.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from qchecks.checks import q6_t0_ok
from qchecks.stats import wilson
from qchecks.thresholds import T

HERE = Path(__file__).resolve().parent


def rescore(run: dict, t: dict) -> dict:
    """Return {check id: status} with Q6 re-decided under thresholds t."""
    out = {c["id"]: c["status"] for c in run["checks"]}
    q6 = next(c for c in run["checks"] if c["id"] == "Q6")
    sub = q6["metrics"]["subtests"]
    if "temperature_0" in sub and q6["status"] in ("PASS", "FAIL"):
        ok0 = q6_t0_ok(sub["temperature_0"]["similarities"], sub["temperature_1"]["similarities"], t)
        req_fail = [n for n, s in sub.items() if s["app"] == "required"
                    and not (ok0 if n == "temperature_0" else s["ok"])]
        out["Q6"] = "FAIL" if req_fail else "PASS"
    return out


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "qchecks_colab_results.json"
    d = json.loads(path.read_text())
    configs = [c["name"] for c in d["configs"]]
    strict = {**T, "q6_t0_rule": "strict"}
    rows = []
    for name in configs:
        runs = [r for r in d["runs"] if r["config"] == name]
        n = len(runs)
        row = {"config": name, "n": n}
        for label, t in (("v0.1.0", strict), ("v0.1.1", T)):
            st = [rescore(r, t) for r in runs]
            q6 = sum(s["Q6"] == "FAIL" for s in st)
            suite = sum(any(v == "FAIL" for v in s.values()) for s in st)
            row[label] = {"q6_fail": q6, "suite_fail": suite, "suite_ci": wilson(suite, n)}
        # sanity: the strict re-score must reproduce what the notebook recorded
        assert row["v0.1.0"]["q6_fail"] == sum(
            next(c for c in r["checks"] if c["id"] == "Q6")["status"] == "FAIL" for r in runs), name
        rows.append(row)
    print("EXPLORATORY: rule designed on these runs.\n")
    print("| Config | Q6 FAIL v0.1.0 | Q6 FAIL v0.1.1 | Suite FAIL v0.1.0 | Suite FAIL v0.1.1 |")
    print("|---|---|---|---|---|")
    for r in rows:
        a, b = r["v0.1.0"], r["v0.1.1"]
        fmt = lambda x: f"{x['suite_fail']}/{r['n']} [{x['suite_ci'][0]:.2f}–{x['suite_ci'][1]:.2f}]"
        print(f"| {r['config']} | {a['q6_fail']}/{r['n']} | {b['q6_fail']}/{r['n']} | {fmt(a)} | {fmt(b)} |")
    out = HERE / "results" / "rescore_q6_v0.1.1.json"
    out.write_text(json.dumps({"note": "exploratory; the v0.1.1 rule was designed on these runs",
                               "thresholds": {k: T[k] for k in T if k.startswith("q6_")}, "rows": rows}, indent=1))
    print(f"\nwrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
